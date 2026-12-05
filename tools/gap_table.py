"""The table that matters: everything against the exact optimum.

Columns
  PDR     best of the four classic dispatching rules (SPT / SRPT / LRPT / FIFO)
  GAT     the per-instance trained graph-attention + PPO checkpoint, greedy argmax
  MCTS    Cost-MCTS from the best PDR seed, 300 iterations x 3 default policies
  OPT     exact optimum (Dijkstra on the timed reachable graph)

    python tools/gap_table.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsi.forge import classic_programs  # noqa: E402
from rsi.harness import Controller, Harness  # noqa: E402
from rsi.mcts import CostMCTS  # noqa: E402
from rsi.program import DispatchProgram, seed_programs  # noqa: E402
from rsi.rollout import INF, Roller  # noqa: E402

CHECKPOINTED = [
    "ChenFig5_11", "ChenFig5_22", "ChenFig5_33", "ChenFig5_44", "ChenFig5_55",
    "ChenFig6_111", "ChenFig6_222", "ChenFig6_333", "ChenFig6_444",
    "Chen2011Big_11112", "Chen2011Big_22222", "Chen2011Big_33333",
    "new4x3_1111", "new4x3_2111", "new4x3_2211", "new4x3_2222",
]


def gat_score(name: str) -> Optional[float]:
    try:
        from rsi.evaluator import Evaluator
        res = Evaluator().run(name, DispatchProgram(weights={"b_nn": 1.0}, name="gat"))
        return res.makespan if res.success else None
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    try:
        with open("runs/forge/optimum.json") as fh:
            opt = {r["instance"]: r["optimum"] for r in json.load(fh)}
    except FileNotFoundError:
        opt = {}

    progs = {p.name: p for p in seed_programs()}
    classic = classic_programs()

    rows = []
    print(f"{'instance':20s}{'PDR':>8s}{'GAT':>8s}{'MCTS':>8s}{'OPT':>8s}"
          f"{'PDR gap':>9s}{'GAT gap':>9s}{'MCTS gap':>10s}{'sec':>7s}")
    for n in CHECKPOINTED:
        r = Roller(n)
        t0 = time.time()

        pdr = {k: r.score(p) for k, p in classic.items()}
        pdr_name = min(pdr, key=lambda k: pdr[k])
        pdr_best = pdr[pdr_name]

        gat = gat_score(n)

        best_seed = min(pdr, key=lambda k: pdr[k])
        h = Harness(rule=dict(classic[best_seed].weights),
                    controller=Controller(cf_per_round=300, search_seconds=60.0,
                                          seeds=["harness", "SPT", "LRPT"]))
        mcts_val: Optional[float] = None
        best = INF
        for sname in h.controller.seeds:
            prog = h.program() if sname == "harness" else progs.get(sname)
            if prog is None:
                continue
            m = CostMCTS(r, prog, c_puct=h.controller.c_puct,
                         prior_temperature=h.controller.prior_temperature)
            st = m.search(300, max_seconds=60.0)
            if st["best_cost"] is not None:
                best = min(best, st["best_cost"])
            if st["seed_cost"] is not None:
                best = min(best, st["seed_cost"])
        if best < INF:
            mcts_val = best

        o = opt.get(n)
        def gap(v):
            if v is None or not o:
                return None
            return 100.0 * (v - o) / o
        rows.append({"instance": n, "pdr": pdr_best, "pdr_rule": pdr_name, "gat": gat,
                     "mcts": mcts_val, "optimum": o,
                     "pdr_gap": gap(pdr_best), "gat_gap": gap(gat),
                     "mcts_gap": gap(mcts_val), "seconds": round(time.time() - t0, 2)})

        def fmt(v, pct=None):
            return "  -  " if v is None else f"{v:8.1f}" if pct is None else f"{pct:+8.1f}%"
        print(f"{n:20s}{fmt(pdr_best)}{fmt(gat)}{fmt(mcts_val)}{fmt(o)}"
              f"{fmt(None, gap(pdr_best))}{fmt(None, gap(gat))}{fmt(None, gap(mcts_val))}"
              f"{rows[-1]['seconds']:7.2f}")

    os.makedirs("runs/forge", exist_ok=True)
    with open("runs/forge/gap_table.json", "w") as fh:
        json.dump(rows, fh, indent=2)

    # ------------------------------------------------------------- aggregate
    import statistics as st
    for key, label in (("pdr_gap", "best PDR"), ("gat_gap", "GAT (per-instance trained)"),
                       ("mcts_gap", "Cost-MCTS from a PDR seed")):
        vals = [r[key] for r in rows if r[key] is not None]
        if vals:
            print(f"  {label:32s} median gap {st.median(vals):+7.2f}%   "
                  f"mean {sum(vals)/len(vals):+7.2f}%   worst {max(vals):+7.2f}%")
    solved = [r for r in rows if r["optimum"] is not None]
    print(f"  exact optima available for {len(solved)}/{len(rows)} instances")


if __name__ == "__main__":
    main()
