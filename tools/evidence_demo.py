"""Step 1 of the FORGE implementation: Cost-MCTS evidence collection, no LLM.

    python tools/evidence_demo.py --budget 120 --seconds 90

Reports, per coarse seed and per instance:
  seed makespan -> MCTS best found, node/merge statistics, and the harvested
  divergence evidence that the frozen model will later be asked to diagnose.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsi.mcts import CostMCTS  # noqa: E402
from rsi.program import seed_programs  # noqa: E402
from rsi.rollout import INF, Roller  # noqa: E402

INSTANCES = ["ChenFig5_11", "ChenFig6_111", "new4x3_2222", "Chen2011Big_11112"]
SEEDS = ["SPT", "LRPT", "FIFO"]


def gat_reference(name: str) -> float:
    from rsi.evaluator import Evaluator
    from rsi.program import DispatchProgram
    return Evaluator().run(name, DispatchProgram(weights={"b_nn": 1.0})).score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", default=SEEDS)
    ap.add_argument("--budget", type=int, default=120)
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--c-puct", type=float, default=1.0)
    ap.add_argument("--out", default="runs/evidence")
    args = ap.parse_args()

    instances = args.instances or INSTANCES
    programs = {p.name: p for p in seed_programs()}
    os.makedirs(args.out, exist_ok=True)

    print(f"{'instance':22s}{'seed':6s}{'seed_ms':>9s}{'mcts_best':>10s}{'gain%':>8s}"
          f"{'nodes':>7s}{'merge%':>8s}{'divNodes':>9s}{'medGain':>9s}{'sec':>7s}")
    summary = []
    for name in instances:
        roller = Roller(name)
        ref = gat_reference(name)
        print(f"\n--- {name}   GAT={ref:.1f}  P={roller.pf.n_p} T={roller.pf.n_t}")
        for s in args.seeds:
            prog = programs[s]
            mcts = CostMCTS(roller, prog, c_puct=args.c_puct)
            st = mcts.search(args.budget, max_seconds=args.seconds)
            ev = mcts.harvest(top_k=6)
            seed_ms = st["seed_cost"]
            best = st["best_cost"]
            gain = (seed_ms - best) / seed_ms * 100 if (seed_ms and best) else float("nan")
            print(f"{name:22s}{s:6s}{(seed_ms or float('inf')):9.1f}{best:10.1f}"
                  f"{gain:+8.1f}{st['nodes']:7d}{st['merge_rate']*100:7.1f}%"
                  f"{ev['n_divergence_nodes']:9d}{ev['median_gain']:9.1f}{st['seconds']:7.1f}")
            payload = {"gat": ref, **ev}
            with open(os.path.join(args.out, f"{name}_{s}.json"), "w") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
            summary.append({"instance": name, "seed": s, "seed_ms": seed_ms, "best": best,
                            "gain_pct": gain, "gat": ref, "stats": st})
    print("\n=== summary ===")
    ok = [r for r in summary if r["gain_pct"] == r["gain_pct"]]
    if ok:
        import statistics as st
        print(f"median gain over seed/instance pairs: {st.median([r['gain_pct'] for r in ok]):+.1f}%")
        print(f"median merge rate: {st.median([r['stats']['merge_rate'] for r in ok])*100:.1f}%")
        print(f"total rollouts: {sum(r['stats']['rollouts'] for r in ok)}")
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
