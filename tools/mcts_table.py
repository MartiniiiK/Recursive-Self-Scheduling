#!/usr/bin/env python3
"""Cost-MCTS baseline: best makespan found under a fixed search budget.

MCTS is a search method, not a learner, so it contributes a single deterministic
schedule per instance and its "mean makespan" column is that same number (there is
no terminal policy to average).  The budget is expressed in both iterations and
wall-clock seconds so the number cannot be inflated by a faster machine, and the
PDR seed it starts from is recorded, because an MCTS result is only meaningful
next to the rollouts it was allowed to spend.

Usage::

    python tools/mcts_table.py --all-rss --iters 300 --minutes 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")

FLEET_INSTANCES = [
    "ChenFig5_11", "ChenFig5_22", "ChenFig5_33", "ChenFig5_44", "ChenFig5_55",
    "ChenFig6_111", "ChenFig6_222", "ChenFig6_333", "ChenFig6_444",
    "Chen2011Big_11112", "Chen2011Big_22222",
    "new4x3_1111", "new4x3_2111", "new4x3_2211", "new4x3_2221", "new4x3_2222",
    "xiong98_1111", "xiong98_1212", "xiong98_2121", "xiong98_2222",
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="*", default=None)
    ap.add_argument("--all-rss", action="store_true")
    ap.add_argument("--iters", type=int, default=300,
                    help="MCTS iterations per default policy")
    ap.add_argument("--minutes", type=float, default=5.0,
                    help="wall-clock limit per (instance, policy)")
    ap.add_argument("--pdr-json", default=str(ROOT / "runs" / "pdr_table.json"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "mcts_table.json"))
    args = ap.parse_args(argv)

    import rss                                                       # noqa: F401
    from rss.baselines.mcts import CostMCTS
    from rss.core.program import DispatchProgram
    from rss.core.rollout import Roller

    # The shipped seed set scores SRPT/LRPT on the critical path and has no LPT,
    # so using it here would give MCTS a rollout policy that is neither the
    # baseline's rule nor always feasible.  These are the same five rules as
    # lab.pdr_exact, expressed on the feature columns the rollout already
    # computes: t_op is the operation time, t_jobrem the remaining work of the
    # job, t_fifo the waiting rank (larger = waited longer).
    POLICIES = {
        "SPT": DispatchProgram(weights={"t_op": -1.0}, name="SPT"),
        "LPT": DispatchProgram(weights={"t_op": 1.0}, name="LPT"),
        "SRPT": DispatchProgram(weights={"t_jobrem": -1.0}, name="SRPT"),
        "LRPT": DispatchProgram(weights={"t_jobrem": 1.0}, name="LRPT"),
        "FIFO": DispatchProgram(weights={"t_fifo": 1.0}, name="FIFO"),
    }

    names = args.instances or (FLEET_INSTANCES if args.all_rss else [])
    if not names:
        raise SystemExit("give --instances ... or --all-rss")
    pdr = {}
    p = Path(args.pdr_json)
    if p.exists():
        pdr = json.loads(p.read_text())
    progs = POLICIES
    out_path = Path(args.out)
    rows = json.loads(out_path.read_text()) if out_path.exists() else {}

    for name in names:
        roller = Roller(name)
        entry = pdr.get(name, {}) or {}
        best_rule = ((entry.get("naive") or entry.get("safe") or {})
                     .get("best_rule"))
        policies = []
        if best_rule in progs:
            policies.append(best_rule)
        for fallback in ("FIFO", "SPT", "LPT", "SRPT", "LRPT"):
            if fallback in progs and fallback not in policies:
                policies.append(fallback)
        per_policy = {}
        best = None
        t0 = time.time()
        for pol_name in policies:
            mcts = CostMCTS(roller, progs[pol_name])
            st = mcts.search(args.iters, max_seconds=args.minutes * 60.0)
            per_policy[pol_name] = st
            if st.get("best_cost") is not None:
                best = st["best_cost"] if best is None else min(best, st["best_cost"])
            print(f"{name:22s} {pol_name:5s} seed {st.get('seed_cost')} "
                  f"best {st.get('best_cost')} iters {st.get('iterations')} "
                  f"{st.get('seconds')}s", flush=True)
        rows[name] = {"best": best, "seed_rule": best_rule,
                      "policies": list(per_policy), "per_policy": per_policy,
                      "iters": args.iters,
                      "minutes": args.minutes,
                      "total_seconds": round(time.time() - t0, 2)}
        print(f"{name:22s} MCTS best {best} "
              f"({rows[name]['total_seconds']}s total)", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
