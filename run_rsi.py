"""Run the RSI loop over a sequence of PN scheduling instances and report makespan.

    python run_rsi.py --instances ChenFig5_11 ChenFig6_111 new4x3_2222 --budget 80

The report is written to ``runs/<timestamp>/report.json`` and printed as a table.
Set ``RSI_LLM_BASE_URL``, ``RSI_LLM_MODEL``, ``RSI_LLM_API_KEY`` to use an
OpenAI-compatible chat model as the mutation operator instead of the built-in
evolutionary one.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime
from typing import Dict, List

from rsi.evaluator import Evaluator
from rsi.loop import GlobalMemory, improve_instance, meta_reflect
from rsi.proposer import EvoProposer, LLMProposer


TRAIN = ["ChenFig5_11", "ChenFig5_22", "ChenFig6_111", "ChenFig6_222",
         "new4x3_1111", "new4x3_2111", "new4x3_2211", "Chen2011Big_11112"]
HELDOUT = ["ChenFig5_33", "ChenFig5_44", "ChenFig5_55", "ChenFig6_333",
           "ChenFig6_444", "new4x3_2222", "Chen2011Big_22222", "Chen2011Big_33333"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="*", default=None)
    ap.add_argument("--budget", type=int, default=80, help="program evaluations per instance")
    ap.add_argument("--passes", type=int, default=1,
                    help="repeat the instance sequence; later passes reuse the accumulated memory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    instances: List[str] = args.instances or TRAIN
    rng = random.Random(args.seed)

    llm = LLMProposer.from_env(rng)
    if llm is not None:
        proposer = llm
        kind = f"llm:{llm.model}"
    else:
        proposer = EvoProposer(rng)
        kind = "evo"
    print(f"[RSI] proposer={kind} budget={args.budget} instances={instances} passes={args.passes}")

    evaluator = Evaluator()
    memory = GlobalMemory()
    results = []

    order = [inst for _ in range(max(1, args.passes)) for inst in instances]
    for i, inst in enumerate(order):
        print(f"\n[RSI] === cycle {i+1}/{len(order)} (pass {i // len(instances) + 1}): {inst} ===")
        if isinstance(proposer, EvoProposer) or isinstance(proposer, LLMProposer):
            proposer_prior = memory.prior()
            if isinstance(proposer, EvoProposer):
                proposer.prior = proposer_prior
            else:
                proposer.fallback.prior = proposer_prior  # type: ignore[assignment]
        t0 = time.time()
        cyc = improve_instance(evaluator, inst, memory, proposer, rng,
                               evals_budget=args.budget, verbose=not args.quiet)
        meta_reflect(memory, cyc)
        dt = time.time() - t0
        gain = 100.0 * (cyc.baseline - cyc.best) / max(cyc.baseline, 1e-9)
        print(f"[RSI] {inst}: baseline={cyc.baseline:.1f} best={cyc.best:.1f} "
              f"gain={gain:+.2f}% evals={cyc.evals} accepted={cyc.accepted} ({dt:.1f}s)")
        results.append({
            "instance": inst,
            "pass": i // len(instances) + 1,
            "baseline": cyc.baseline,
            "best": cyc.best,
            "gain_pct": round(gain, 3),
            "gain_per_eval": round(gain * cyc.baseline / max(cyc.evals, 1), 4),
            "evals": cyc.evals,
            "accepted": cyc.accepted,
            "accepted_improving": cyc.accepted_early,
            "program": cyc.best_program,
            "operator_attempts": cyc.operator_attempts,
            "operator_accepted": cyc.operator_accepted,
            "seconds": round(dt, 1),
        })

    total_b = sum(r["baseline"] for r in results)
    total_o = sum(r["best"] for r in results)
    print("\n" + "=" * 76)
    print(f"{'instance':22s} {'pass':>4s} {'baseline':>9s} {'RSI':>8s} {'gain%':>8s} {'evals':>6s} {'sec':>6s}")
    for r in results:
        print(f"{r['instance']:22s} {r['pass']:4d} {r['baseline']:9.1f} {r['best']:8.1f} "
              f"{r['gain_pct']:+8.2f} {r['evals']:6d} {r['seconds']:6.1f}")
    print("-" * 76)
    print(f"{'TOTAL':22s} {0:4d} {total_b:9.1f} {total_o:8.1f} "
          f"{100.0 * (total_b - total_o) / max(total_b, 1e-9):+8.2f}")
    if args.passes > 1:
        print("-" * 76)
        for p in range(1, args.passes + 1):
            rows = [r for r in results if r["pass"] == p]
            if not rows:
                continue
            tb = sum(r["baseline"] for r in rows)
            to = sum(r["best"] for r in rows)
            te = sum(r["evals"] for r in rows)
            print(f"pass {p}: baseline={tb:.1f} rsi={to:.1f} gain={100.0*(tb-to)/max(tb,1e-9):+.2f}% "
                  f"evals={te} gain_per_eval={(tb-to)/max(te,1):.4f}")
    print("=" * 76)

    out_dir = args.out or os.path.join("runs", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "proposer": kind,
        "budget": args.budget,
        "seed": args.seed,
        "total_baseline": total_b,
        "total_rsi": total_o,
        "gain_pct": round(100.0 * (total_b - total_o) / max(total_b, 1e-9), 3),
        "results": results,
        "memory_cycles": memory.cycles,
        "insights": [i.text for i in sorted(memory.insights, key=lambda x: -x.precision)],
        "operator_prior_final": {k: round(v, 4) for k, v in memory.prior().items()},
    }
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[RSI] report -> {os.path.join(out_dir, 'report.json')}")


if __name__ == "__main__":
    main()
