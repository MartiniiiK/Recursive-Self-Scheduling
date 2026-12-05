"""GRPO training for the scheduling expert, using the net-description prompt.

No `trl`, no `peft`, no `datasets`: the installed stack has transformers 5.x and nothing
else, and a 4B model cannot be fully fine-tuned in 24 GB anyway.  What is implemented here
is deliberately small and explicit:

* **LoRA by hand.**  Every attention / MLP projection gets ``W x + (alpha/r) B A x`` with
  ``B`` initialised to zero, so the wrapped model is *exactly* the base model at step 0.
  That also gives a free reference policy for the KL term: switching the adapters off
  reproduces the initial weights, so no second copy of the model is needed.

* **GRPO objective.**  For one system description we sample ``G`` rules, execute every one
  in the Petri-net simulator, and use the group's own mean and standard deviation as the
  baseline:

      A_i = (r_i - mean(r)) / (std(r) + eps)
      L   = -mean_i [ min(rho_i A_i, clip(rho_i, 1-eps, 1+eps) A_i) ]
            + beta * mean_i [ log pi_theta(y_i) - log pi_ref(y_i) ]

  Groups whose rewards are all equal carry no signal (this happens constantly: a whole
  group of deadlocking rules).  They are detected and skipped rather than trained on,
  because their standardised advantage is noise divided by noise.

* **Verifiable reward.**  ``r = -makespan`` of the schedule the rule actually produces, or
  the delivered makespan min(sample, anchor).  The model never sees
  the reward during generation and cannot influence how it is computed.

Only the completion tokens contribute to the loss, and the language-model head is applied
to those positions only, which is what keeps the activation memory small enough for a 24 GB
card at a 2.8k-token prompt.

    python tools/train_grpo.py --steps 60 --group 8 --instances 24
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsi.agent import execute  # noqa: E402
from rsi.features import FEATURE_NAMES  # noqa: E402
from rsi.net_desc import describe  # noqa: E402
from rsi.prompt_rule import anchor_weights, build_messages_v2  # noqa: E402
from rsi.program import DispatchProgram, seed_programs  # noqa: E402
from rsi.rollout import Roller  # noqa: E402

MODEL = "/home/kyle/models/Qwen3-4B-Instruct-2507"
JSON_RE = re.compile(r"\{[^{}]*\}", re.S)
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
CLASSIC = [p for p in seed_programs() if p.name in ("SPT", "SRPT", "LRPT", "FIFO")]


# --------------------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    """y = W x + (alpha/r) * B A x, with the base layer frozen and B initialised to 0."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features,
                                               dtype=base.weight.dtype,
                                               device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r,
                                               dtype=base.weight.dtype,
                                               device=base.weight.device))
        nn.init.normal_(self.lora_A, std=0.02)
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        # (B, T, in) -> (B, T, r) -> (B, T, out)
        return out + torch.matmul(torch.matmul(x, self.lora_A.t()), self.lora_B.t()) * self.scale


def add_lora(model: nn.Module, r: int, alpha: int) -> int:
    replaced = 0
    for layer in model.model.layers:
        for name in TARGETS:
            mod = getattr(layer.self_attn if name in ("q_proj", "k_proj", "v_proj", "o_proj")
                          else layer.mlp, name, None)
            if isinstance(mod, nn.Linear):
                parent = (layer.self_attn if name in ("q_proj", "k_proj", "v_proj", "o_proj")
                          else layer.mlp)
                setattr(parent, name, LoRALinear(mod, r, alpha))
                replaced += 1
    return replaced


def lora_modules(model: nn.Module) -> List[LoRALinear]:
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def set_lora(model: nn.Module, on: bool) -> None:
    for m in lora_modules(model):
        m.enabled = on


# ---------------------------------------------------------------------- reward
def extract_json(text: str) -> Optional[str]:
    r"""Return the outermost balanced JSON object in `text`.

    A non-greedy ``\{[^{}]*\}`` regex matches the *inner* object of a nested answer such as
    ``{"anchor": "SRPT", "delta": {"t_cp": 0.5}}``, and the anchor is then silently lost.
    Braces inside string literals are skipped so a quoted "{" cannot unbalance the scan.
    """
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def parse_rule(text: str) -> Dict[str, float]:
    """Accepts both output formats: {"anchor","delta"} or a bare weight object."""
    if not text:
        return {}
    blob = extract_json(text)
    if not blob:
        return {}
    try:
        raw = json.loads(blob)
    except Exception:
        return {}
    if isinstance(raw.get("anchor"), str):
        delta = raw.get("delta") or {}
        if not isinstance(delta, dict):
            delta = {}
        clean: Dict[str, float] = {}
        for k, v in delta.items():
            try:
                clean[str(k)] = float(v)
            except (TypeError, ValueError):
                continue
        return anchor_weights(str(raw["anchor"]).strip().upper(), clean)
    out: Dict[str, float] = {}
    for k, v in raw.items():
        if k not in FEATURE_NAMES or k == "b_nn":
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if abs(fv) > 1e-9:
            out[k] = max(-3.0, min(3.0, fv))
    return out


def feasible_anchors(roller: Roller) -> Tuple[List[str], Dict[str, float]]:
    """Which classic rules actually produce a schedule on this system (<=4 simulations)."""
    names, scores = [], {}
    for p in CLASSIC:
        sc = roller.score(p)
        if sc < 1e5:
            names.append(p.name)
            scores[p.name] = float(sc)
    return names, scores


def build_env(names: List[str]) -> Tuple[Dict[str, Roller], Dict[str, float]]:
    """Roller per instance plus `anchor`, the makespan the sampler can always deliver.

    The deployed procedure is "sample K rules, simulate each, keep the best".  The four
    classic rules are themselves four samples, so the procedure can never return worse than
    the best of them.  Rewarding a sample by its own makespan ignores that safety net and
    makes a slow-but-legal rule look worse than a rule that dies late, which is exactly the
    failure the previous round of training exhibited.  Rewarding by the *delivered* makespan
    min(sample, anchor) keeps every reward on one scale: 0 for "no better than the anchors",
    positive only for a genuine improvement.
    """
    rollers: Dict[str, Roller] = {}
    anchor: Dict[str, float] = {}
    progs = {p.name: p for p in seed_programs() if p.name in ("SPT", "SRPT", "LRPT", "FIFO")}
    for n in names:
        r = Roller(n)
        rollers[n] = r
        best = float(min(r.score(p) for p in progs.values()))
        work = float(r.pf.job_work.sum())
        # if even the best classic rule deadlocks, `best` is the failure sentinel; total work
        # is then the worst makespan a feasible schedule can have, so it is the safe stand-in
        anchor[n] = best if best < 1e5 else work
    return rollers, anchor


TIE = 1e-3            # strict upper bound on the deadlock tie-break, in makespan units


def rule_reward(text: str, inst: str, rollers: Dict[str, Roller],
                anchor: Dict[str, float]) -> Tuple[float, Optional[float], bool]:
    """Negative delivered makespan: r = -min(sample, anchor).

    A sample that deadlocks delivers the anchor, i.e. reward 0 relative to it, and is broken
    apart from the other deadlocks only by how far it got.  The tie-break is scaled by a
    factor below 1 makespan unit, so it can never lift a deadlock above a legal-but-slow
    sample, and it never masks a real improvement.
    """
    w = parse_rule(text)
    r = rollers[inst]
    a = anchor[inst]
    if w:
        prog = DispatchProgram(weights=w, name="sampled").project()
        ms, acts, _ = execute(r, [], [], prog)
        if ms is not None:
            return -min(float(ms), a), float(ms), True
        done = 0.0
        for t in acts:
            pl = r.pf.op_place_of[t] if t < r.pf.n_t else -1
            if pl >= 0:
                done += float(r.pf.op_times[pl])
        progress = min(1.0, done / max(float(r.pf.job_work.sum()), 1e-9))
    else:
        progress = 0.0
    return -a - TIE * a * (1.0 - progress), None, False


# ------------------------------------------------------------------- log-probs
def completion_logprobs(model, input_ids: torch.Tensor, attn: torch.Tensor,
                        n_completion: int) -> torch.Tensor:
    """Sum of log-probabilities of the completion tokens, per sequence.

    The language-model head is applied only to the completion positions, which is what
    keeps a 2.8k-token prompt affordable.
    """
    hidden = model.model(input_ids=input_ids, attention_mask=attn,
                         use_cache=False).last_hidden_state
    tail = hidden[:, -n_completion:, :]
    logits = model.lm_head(tail).float()                      # (B, L, V)
    logp = torch.log_softmax(logits, dim=-1)
    tgt = input_ids[:, -n_completion:]
    picked = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)   # (B, L)
    mask = attn[:, -n_completion:].to(picked.dtype)
    return (picked * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)


# ------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=3)
    ap.add_argument("--instances", type=int, default=24)
    ap.add_argument("--train-list", default="")
    ap.add_argument("--holdout", default="Chen2011Big_11112,ChenFig5_11,ChenFig6_111,new4x3_2222")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--inner-epochs", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--out", default="runs/grpo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--order", default="ease", choices=["ease", "as-is"])
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("loading model ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    model.eval()
    for p_ in model.parameters():          # freeze everything first
        p_.requires_grad_(False)
    n = add_lora(model, args.lora_r, args.lora_alpha)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"LoRA on {n} projections, {sum(p.numel() for p in trainable)/1e6:.2f}M "
          f"trainable params", flush=True)
    try:
        model.gradient_checkpointing_enable()
    except Exception as exc:  # noqa: BLE001
        print("gradient checkpointing unavailable:", exc)

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)

    # ---- instances
    root = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles"
    all_names = sorted({os.path.basename(f)[: -len("_init.txt")]
                        for f in glob.glob(os.path.join(root, "*_init.txt"))
                        if not re.search(r"[^\x00-\x7F]", os.path.basename(f))})
    holdout = [x for x in args.holdout.split(",") if x]
    pool_names = [x for x in all_names if x not in holdout]
    if args.train_list:
        train = [x for x in args.train_list.split(",") if x]
    else:
        train = pool_names[: args.instances]
    rollers, anchor = build_env(train + holdout)

    if args.order == "ease":
        rng = random.Random(args.seed)

        def feasibility(name: str, k: int = 8) -> float:
            r = rollers[name]
            ok = 0
            for _i in range(k):
                w = {f: rng.gauss(0.0, 0.8) for f in FEATURE_NAMES if f != "b_nn"}
                ms, _a, _ = execute(r, [], [], DispatchProgram(weights=w, name="q").project())
                ok += int(ms is not None)
            return ok / k

        scored = sorted(((feasibility(n), -rollers[n].pf.n_t, n) for n in train), reverse=True)
        train = [n for _f, _s, n in scored]
        print("curriculum (feasibility of 8 random rules, easiest first):", flush=True)
        for f, _s, n in scored:
            print(f"   {n:22s} {f:.2f}", flush=True)
    print(f"train on {len(train)} instances, hold out {len(holdout)}", flush=True)

    # ---- prompts
    prompts: Dict[str, str] = {}
    for name in train + holdout:
        fa, fs = feasible_anchors(rollers[name])
        msgs = build_messages_v2(rollers[name].pf, fa, fs)
        prompts[name] = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def tokenize(texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        return enc["input_ids"].cuda(), enc["attention_mask"].cuda()

    best_seen: Dict[str, float] = {}

    def evaluate(names: List[str], group: int = 4, tag: str = "") -> None:
        model.eval()
        tot_gap = 0.0
        print(f"  [eval {tag}]", end="", flush=True)
        for name in names:
            ids, attn = tokenize([prompts[name]])
            with torch.no_grad():
                out = model.generate(input_ids=ids, attention_mask=attn,
                                     max_new_tokens=args.max_new_tokens,
                                     do_sample=True, temperature=args.temperature,
                                     top_p=1.0, num_return_sequences=group,
                                     pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)
            ms_list = [rule_reward(t, name, rollers, anchor)[1] for t in texts]
            feas = [m for m in ms_list if m is not None]
            best = min(feas) if feas else None
            ref = float(anchor[name])
            if best is not None:
                best_seen[name] = min(best_seen.get(name, 1e18), best)
                tot_gap += best / max(ref, 1e-9) - 1.0
                print(f" {name}={best:.0f}(PDR {ref:.0f})", end="", flush=True)
            else:
                print(f" {name}=none", end="", flush=True)
        print(f"  mean gap vs PDR {100*tot_gap/max(len(names),1):+.1f}%", flush=True)
        model.train()

    if args.eval_every < 10**6:
        evaluate(holdout, group=2, tag="step 0")

    # ---- training
    #  One step samples several prompts, each with its own group of G rules.  Advantages
    #  are computed *within* a prompt (so different instances never share a baseline) and
    #  from the group's ranks rather than its raw rewards: a group in which one sample is
    #  feasible and nine deadlock would otherwise dominate the gradient through the sheer
    #  size of the deadlock penalty.
    history: List[dict] = []
    order = list(train)
    random.Random(args.seed).shuffle(order)
    t0 = time.time()
    skipped = 0
    cursor = 0
    G = args.group
    half = (G - 1) / 2.0

    def group_for(name: str):
        ids, attn = tokenize([prompts[name]])
        model.eval()
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=attn,
                                 max_new_tokens=args.max_new_tokens,
                                 do_sample=True, temperature=args.temperature,
                                 top_p=0.98, num_return_sequences=G,
                                 pad_token_id=tok.pad_token_id)
        comp_ids = out[:, ids.shape[1]:]
        texts = tok.batch_decode(comp_ids, skip_special_tokens=True)
        scored = []
        for t in texts:
            r, ms, ok = rule_reward(t, name, rollers, anchor)
            scored.append({"ok": ok, "ms": ms, "r": r})
        # the reward already folds "did it survive" and "was it fast" into one number, so
        # ranking on the reward alone is the consistent ordering
        keys = [-sc["r"] for sc in scored]
        orderidx = sorted(range(G), key=lambda i: keys[i])
        rank = [0.0] * G
        pos = 0
        while pos < G:
            nxt = pos
            while nxt + 1 < G and keys[orderidx[nxt + 1]] == keys[orderidx[pos]]:
                nxt += 1
            avg = (pos + nxt) / 2.0
            for j in range(pos, nxt + 1):
                rank[orderidx[j]] = avg
            pos = nxt + 1
        if max(rank) - min(rank) < 1e-9:
            return None
        adv = torch.tensor([(half - r_) / half for r_ in rank], dtype=torch.float32)
        full = torch.cat([ids.expand(G, -1), comp_ids], dim=1)
        full_attn = torch.cat([attn.expand(G, -1),
                               (comp_ids != tok.pad_token_id).long()], dim=1)
        feas = [sc["ms"] for sc in scored if sc["ok"]]
        stats = {"instance": name, "feasible": len(feas), "group": G,
                 "best": min(feas) if feas else None,
                 "mean_ms": (sum(feas) / len(feas)) if feas else None,
                 "pdr": float(anchor[name])}
        return adv.to(comp_ids.device), full, full_attn, comp_ids.shape[1], stats

    for step in range(args.steps):
        groups = []
        stats_all = []
        for _k in range(args.prompts_per_step):
            for _try in range(3):
                name = order[cursor % len(order)]
                cursor += 1
                g = group_for(name)
                if g is not None:
                    groups.append(g)
                    stats_all.append(g[4])
                    break
            else:
                skipped += 1
        if not groups:
            print(f"step {step:3d} no usable group -> skip", flush=True)
            continue

        # Prompts have different lengths, so each group is scored on its own and the
        # gradients are accumulated over groups before one optimizer step.  That keeps the
        # activation memory of a single group while still averaging over prompts.
        kl_acc = 0.0
        loss_acc = 0.0
        opt.zero_grad(set_to_none=True)
        for adv, full, full_attn, n_comp, _stats in groups:
            set_lora(model, True)
            model.eval()
            with torch.no_grad():
                logp_old = completion_logprobs(model, full, full_attn, n_comp)
                set_lora(model, False)
                logp_ref = completion_logprobs(model, full, full_attn, n_comp)
                set_lora(model, True)
            model.train()
            logp = completion_logprobs(model, full, full_attn, n_comp)
            ratio = torch.exp(logp - logp_old)
            surr = torch.min(ratio * adv, torch.clamp(ratio, 1 - args.eps,
                                                      1 + args.eps) * adv)
            # k3 estimator: always >= 0 per token, so it cannot be minimised by making the
            # policy's own samples less likely (which is what the naive difference does)
            d = logp_ref - logp
            kl = (torch.exp(d) - d - 1.0).mean()
            loss = (-surr.mean() + args.beta * kl) / len(groups)
            loss.backward()
            kl_acc += float(kl.detach())
            loss_acc += float(loss.detach())
        set_lora(model, True)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        kl_val = kl_acc / len(groups)

        desc = " ".join(f"{s['instance'][:12]}:{s['feasible']}/{s['group']}"
                        f"@{(f'{s[chr(98)+chr(101)+chr(115)+chr(116)]:.0f}' if s['best'] else '-')}"
                        for s in stats_all)
        bests = [s["best"] for s in stats_all if s["best"]]
        rec = {"step": step, "groups": stats_all,
               "best_overall": min(bests) if bests else None,
               "kl": round(kl_val, 5),
               "loss": round(loss_acc, 4),
               "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"step {step:3d} {desc:58s} kl={rec['kl']:+.4f} "
              f"loss={rec['loss']:+.3f} ({rec['seconds']:.0f}s)", flush=True)

        if (step + 1) % args.eval_every == 0:
            torch.save({"lora": {k: v.detach().cpu() for k, v in model.state_dict().items()
                                 if "lora_" in k},
                        "args": vars(args), "history": history},
                       os.path.join(args.out, f"lora_step{step+1}.pt"))

    torch.save({"lora": {k: v.detach().cpu() for k, v in model.state_dict().items()
                         if "lora_" in k},
                "args": vars(args), "history": history},
               os.path.join(args.out, "lora.pt"))
    with open(os.path.join(args.out, "history.json"), "w") as fh:
        json.dump(history, fh, indent=2)
    print(f"\ndone: {len(history)} updates, {skipped} skipped, "
          f"{time.time()-t0:.0f}s total -> {args.out}/lora.pt")


if __name__ == "__main__":
    main()
