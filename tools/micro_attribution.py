"""Attribute the outcome of a micro-round run to memory or to weights.

The question this answers is the one a "self-evolving agent" claim stands or falls on:
when the final policy proposes better schedules, is that because it *read* the published
results (memory), because its *weights* changed (learning), both, or neither?

The design is a 2x2 crossing of the two factors with everything else held fixed:

    memory  M0 = nothing published      M1 = everything the run published
    policy  P0 = the adapter before the micro-rounds (the SFT checkpoint)
            P1 = the adapter after the last block update

Each cell draws the same number of plans at the same temperature from the same prompt
template, differing only in the evidence text and the adapter.  Makespan is read from the
shielded decoder, so a cell cannot be credited with an infeasible schedule.

Reported per cell: min, p10, p25, median, p75 plus a deterministic greedy decode.  The
greedy row matters because it is free of sampling noise; the sampled rows carry their own
binomial uncertainty at n=128.

Usage
    python tools/micro_attribution.py --run runs/micro/armA_pub1 \
        --sft runs/micro/micro_sft_11112_v2.pt --draws 128
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lab  # noqa: E402  (must precede torch: preloads the conda libstdc++)

import numpy as np                                                    # noqa: E402
import torch                                                          # noqa: E402

from lab.full_schedule import (Net, build_index, decode, abstract_enabled,  # noqa: E402
                               abstract_fire, job_marking)
from lab.micro_session import MicroConfig, MicroRunner                # noqa: E402
from rsi.lora_lm import LoRAConfig, StepLoRAPolicy, _GrammarMask      # noqa: E402


def final_adapter(run_dir: str) -> str:
    paths = sorted(glob.glob(os.path.join(run_dir, "adapter_block*.pt")))
    if not paths:
        raise FileNotFoundError(f"no adapter_block*.pt in {run_dir}")
    return paths[-1]


def summarise(Js, label: str) -> dict:
    a = np.array(sorted(j for j in Js if j is not None), dtype=float)
    if a.size == 0:
        return {"cell": label, "n": 0}
    return {"cell": label, "n": int(a.size), "min": float(a.min()),
            "p10": float(np.percentile(a, 10)), "p25": float(np.percentile(a, 25)),
            "median": float(np.median(a)), "p75": float(np.percentile(a, 75)),
            "max": float(a.max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="micro-round output directory")
    ap.add_argument("--sft", required=True, help="adapter used before the micro-rounds")
    ap.add_argument("--adapter", default="", help="final adapter (default: last block)")
    ap.add_argument("--draws", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--instance", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False

    cfg_path = os.path.join(args.run, "micro_config.json")
    with open(cfg_path) as f:
        saved = json.load(f)
    instance = args.instance or saved["instance"]
    net = Net.read(instance)
    index = build_index(net)

    final = args.adapter or final_adapter(args.run)
    print(f"[attr] instance={instance} H={net.H} sft={args.sft} final={final}",
          flush=True)

    policies = {}
    for name, path in (("P0", args.sft), ("P1", final)):
        pol = StepLoRAPolicy(saved.get("model", "/home/kyle/models/Qwen3-4B-Instruct-2507"),
                             LoRAConfig(r=16, lr=2e-4, max_prompt_tokens=3072))
        pol.load(path)
        pol.model.eval()
        policies[name] = pol

    # Evidence packets come from the run's own store, so "what was published" is not
    # re-invented here.
    cfg = MicroConfig(instance=instance, out_dir=args.run, seed=int(saved.get("seed", 0)))
    reader = MicroRunner(policies["P0"], net, index, cfg)
    mem = {}
    for name, through in (("M0", 0), ("M1", 10 ** 6)):
        text, _ids = reader.evidence_text(through)
        mem[name] = text

    def allowed(prefix):
        jm = job_marking(net, net.start)
        for t in prefix:
            jm = abstract_fire(net, jm, int(t))
        return [int(x) for x in np.nonzero(abstract_enabled(net, jm))[0]]

    def greedy(pol, prompt):
        labels = pol.schedule_labels(net.n_t)
        rev = {t: i for i, t in enumerate(labels)}
        ids = torch.tensor([prompt]).to(pol.device)
        enc = pol.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            max_new_tokens=net.H, min_new_tokens=net.H, do_sample=False,
            pad_token_id=pol.tok.pad_token_id, return_dict_in_generate=True,
            logits_processor=[_GrammarMask(labels, rev, [len(prompt)], allowed, net.H)])
        plan = [rev[int(x)] for x in enc.sequences[0, len(prompt):].tolist()]
        d = decode(net, plan, index)
        return d.J

    cells, rows = {}, []
    for pname, pol in policies.items():
        for mname, text in mem.items():
            hp = reader.plan_prompt(text, None, guided=False)
            prompt = pol.encode_schedule_prompt(
                [{"role": "system", "content": "You schedule jobs on a timed Petri net."},
                 {"role": "user", "content": _user_text(reader, text, instance, net)}])
            t0 = time.time()
            out = pol.sample_schedule_batch(
                [prompt] * int(args.draws), allowed, net.H, net.n_t,
                temperature=args.temperature, batch_size=args.micro_batch)
            Js = [decode(net, d["plan"], index).J for d in out]
            g = greedy(pol, prompt)
            cell = f"{pname}/{mname}"
            row = summarise(Js, cell)
            row["greedy"] = g
            row["seconds"] = round(time.time() - t0, 1)
            row["evidence_chars"] = len(text)
            rows.append(row)
            cells[cell] = Js
            print(f"[attr] {cell}: n={row['n']} min={row['min']:.0f} "
                  f"p10={row['p10']:.0f} p25={row['p25']:.0f} med={row['median']:.0f} "
                  f"p75={row['p75']:.0f} greedy={g:.0f} {row['seconds']}s", flush=True)

    # Paired contrasts on the two factors, plus the difference in differences.
    def med(k):
        return float(np.median(cells[k]))

    summary = {
        "instance": instance, "draws": int(args.draws),
        "temperature": args.temperature, "run": args.run, "sft": args.sft,
        "final_adapter": final, "cells": rows,
        "memory_effect_at_P0": med("P0/M1") - med("P0/M0"),
        "memory_effect_at_P1": med("P1/M1") - med("P1/M0"),
        "weight_effect_at_M0": med("P1/M0") - med("P0/M0"),
        "weight_effect_at_M1": med("P1/M1") - med("P0/M1"),
        "difference_in_differences": ((med("P1/M1") - med("P1/M0"))
                                      - (med("P0/M1") - med("P0/M0"))),
        "evidence_preview": {k: v[:400] for k, v in mem.items()},
    }
    out = args.out or os.path.join(args.run, "attribution.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print("\n[attr] median makespan per cell")
    for r in rows:
        print(f"  {r['cell']}: med={r['median']:.0f} greedy={r['greedy']:.0f}")
    print(f"[attr] memory effect (M1-M0): at P0 {summary['memory_effect_at_P0']:+.1f}, "
          f"at P1 {summary['memory_effect_at_P1']:+.1f}")
    print(f"[attr] weight effect (P1-P0): at M0 {summary['weight_effect_at_M0']:+.1f}, "
          f"at M1 {summary['weight_effect_at_M1']:+.1f}")
    print(f"[attr] difference in differences: {summary['difference_in_differences']:+.1f}")
    print(f"[attr] wrote {out}")


def _user_text(reader: MicroRunner, evidence: str, instance: str, net) -> str:
    """The non-guided plan prompt with explicitly supplied evidence."""
    parts = [f"Instance {instance}: {net.n_t} transitions, {net.H} firings to finish.",
             evidence,
             "Emit the complete firing sequence: one transition label per firing, "
             f"exactly {net.H} labels, in the order the transitions should fire."]
    return "\n\n".join(parts)


if __name__ == "__main__":
    main()
