"""Fixed-protocol evaluation of the schedule-expert model.

Why a separate tool: an evaluation that samples two completions with a random seed cannot
distinguish "training helped" from sampling noise.  Here every instance is evaluated with
the same number of samples and the same seeds, and the *base* model and the LoRA-tuned model
go through exactly the same code path, so the comparison is paired.

Reported per instance:
  PDR      best of the four classic dispatching rules (no model, 4 simulations)
  base@K   best of K samples from the untrained model
  lora@K   best of K samples from the tuned model (same seeds)
  mean@K   mean makespan of the K samples, which measures the policy rather than the
           best-of-K selection

    python tools/eval_rule_model.py --instances ChenFig5_11,new4x3_2222 --k 8
    python tools/eval_rule_model.py --adapter runs/grpo/lora.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsi.agent import execute  # noqa: E402
from rsi.prompt_rule import build_messages_v2  # noqa: E402
from rsi.program import DispatchProgram, seed_programs  # noqa: E402
from rsi.rollout import Roller  # noqa: E402

CLASSIC = [p for p in seed_programs() if p.name in ("SPT", "SRPT", "LRPT", "FIFO")]
MODEL = "/home/kyle/models/Qwen3-4B-Instruct-2507"


def load_adapter(model, path: str) -> int:
    """Copy LoRA tensors back into the wrapped model."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    lora = blob["lora"]
    own = model.state_dict()
    n = 0
    for k, v in lora.items():
        if k in own and own[k].shape == v.shape:
            with torch.no_grad():
                own[k].copy_(v.to(own[k].dtype).to(own[k].device))
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--instances", default="Chen2011Big_11112,ChenFig5_11,ChenFig6_111,new4x3_2222")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--out", default="runs/grpo/eval.json")
    args = ap.parse_args()

    from tools.train_grpo import add_lora, parse_rule, set_lora
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    model.eval()
    add_lora(model, 8, 16)
    set_lora(model, False)                       # base model first
    if args.adapter:
        n = load_adapter(model, args.adapter)
        print(f"loaded {n} LoRA tensors from {args.adapter}")

    names = [x for x in args.instances.split(",") if x]
    rollers = {n: Roller(n) for n in names}

    def sample(name: str, use_lora: bool) -> List[Optional[float]]:
        r_ = rollers[name]
        fa, fs = [], {}
        for p in CLASSIC:
            sc = r_.score(p)
            if sc < 1e5:
                fa.append(p.name)
                fs[p.name] = float(sc)
        msgs = build_messages_v2(r_.pf, fa, fs)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        enc = tok(text, return_tensors="pt").to("cuda")
        set_lora(model, use_lora)
        torch.manual_seed(args.seed)             # same seeds for both models
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True,
                                 temperature=args.temperature, top_p=0.98,
                                 num_return_sequences=args.k, pad_token_id=tok.pad_token_id)
        vals: List[Optional[float]] = []
        for i in range(args.k):
            t = tok.decode(out[i][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            w = parse_rule(t)
            if not w:
                vals.append(None)
                continue
            ms, _a, _ = execute(rollers[name], [], [], DispatchProgram(weights=w, name="x").project())
            vals.append(ms)
        return vals

    rows = []
    print(f"{'instance':22s}{'PDR':>7s}{'base@K':>8s}{'lora@K':>8s}"
          f"{'base mean':>11s}{'lora mean':>11s}{'feas base/lora':>16s}")
    for name in names:
        r = rollers[name]
        pdr = float(min(r.score(p) for p in CLASSIC))
        base = sample(name, False)
        lora = sample(name, True) if args.adapter else base
        bf = [x for x in base if x is not None]
        lf = [x for x in lora if x is not None]
        # Survivor-only statistics flatter any policy that deadlocks often: a rule that
        # dies is simply dropped from the mean.  A deadlock is charged the worst makespan a
        # feasible schedule can have (total work, i.e. fully serial), so the honest numbers
        # are the ones below.
        W = float(r.pf.job_work.sum())
        bh = [x if x is not None else W for x in base]
        lh = [x if x is not None else W for x in lora]
        # the deployed procedure keeps the best of the K samples *and* the classic rules,
        # so this is the number that matters
        row = {"instance": name, "pdr": pdr,
               "base_delivered": min(min(bh), pdr), "lora_delivered": min(min(lh), pdr),
               "base_honest_mean": round(sum(bh) / len(bh), 2),
               "lora_honest_mean": round(sum(lh) / len(lh), 2),
               "base_honest_best": min(bh), "lora_honest_best": min(lh),
               "base_best": min(bf) if bf else None, "lora_best": min(lf) if lf else None,
               "base_mean": round(sum(bf) / len(bf), 2) if bf else None,
               "lora_mean": round(sum(lf) / len(lf), 2) if lf else None,
               "base_feasible": f"{len(bf)}/{len(base)}",
               "lora_feasible": f"{len(lf)}/{len(lora)}",
               "base_samples": base, "lora_samples": lora}
        rows.append(row)

        def f(v):
            return f"{v:.0f}" if v is not None else "-"

        def g(v):
            return f"{v:.1f}" if v is not None else "-"

        feas = f"{row['base_feasible']}/{row['lora_feasible']}"
        print(f"{name:22s}{pdr:7.0f}{f(row['base_best']):>8s}{f(row['lora_best']):>8s}"
              f"{g(row['base_mean']):>11s}{g(row['lora_mean']):>11s}{feas:>16s}")

    def agg_h(key: str) -> float:
        vals = [(row["pdr"] - row[key]) / row["pdr"] * 100 for row in rows]
        return sum(vals) / len(vals) if vals else 0.0

    def agg(key: str, ref: str = "pdr") -> Optional[float]:
        vals = [(row[ref] - row[key]) / row[ref] * 100 for row in rows if row[key] is not None]
        return sum(vals) / len(vals) if vals else None

    print(f"\nmean improvement of best-of-{args.k} over PDR: "
          f"base {agg('base_best'):+.2f}%  lora {agg('lora_best'):+.2f}%")
    print(f"mean makespan improvement over PDR:        "
          f"base {agg('base_mean'):+.2f}%  lora {agg('lora_mean'):+.2f}%")
    print(f"honest mean (deadlock charged total work) over PDR:  "
          f"base {agg_h('base_honest_mean'):+.2f}%  lora {agg_h('lora_honest_mean'):+.2f}%")
    print(f"delivered (best of K samples and PDR) over PDR:      "
          f"base {agg_h('base_delivered'):+.2f}%  lora {agg_h('lora_delivered'):+.2f}%")
    print(f"honest best-of-K over PDR:                           "
          f"base {agg_h('base_honest_best'):+.2f}%  lora {agg_h('lora_honest_best'):+.2f}%")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"args": vars(args), "rows": rows}, fh, indent=2, ensure_ascii=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
