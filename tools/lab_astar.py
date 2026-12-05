"""Offline A* diagnostic (not run by the suite, not shown to the agent).

    python tools/lab_astar.py --instances Chen2011Big_11112 \
        --node-budget 200000 --time-budget 600 --out runs/lab/astar

Use this only when a report needs a rough "how much room is left" reference.
It never feeds the round loop, the prompts, or the stopping rule: the agent is
not told about any optimality bound, and we do not require A* to solve the
instance.  Its heuristic is weak on most instances, which is expected.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, "/home/kyle/RSS")

from lab.astar import astar
from lab.exec import run_rule
from rsi.agent import rule_programs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="+",
                    default=["Chen2011Big_11112", "Chen2011Big_33333",
                             "ChenFig6_444", "new4x3_2222"])
    ap.add_argument("--node-budget", type=int, default=200_000)
    ap.add_argument("--time-budget", type=float, default=600.0)
    ap.add_argument("--out", default="runs/lab/astar")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for inst in args.instances:
        best_rule, best_name = None, ""
        for name in rule_programs():
            tr = run_rule(inst, name)
            if tr.J is not None and (best_rule is None or tr.J < best_rule):
                best_rule, best_name = tr.J, name
        got = astar(inst, node_budget=args.node_budget,
                    time_budget=args.time_budget)
        got["best_rule_J"] = best_rule
        got["best_rule"] = best_name
        rows.append(got)
        print(f"[astar] {inst}: {got['certificate']} best={got['best_J']} "
              f"lb={got['lower_bound']} expanded={got['expanded']} "
              f"({got['seconds']}s) rule={best_name}:{best_rule}", flush=True)

    with open(os.path.join(args.out, "astar.json"), "w") as f:
        json.dump(rows, f, indent=1, default=float)
    lines = ["# A* 对照（预算受限）", "",
             "| 实例 | 证书 | A* 最优 J | 开表下界 f | 展开节点 | 仿真发射 | "
             "最优规则 | 规则 J | 秒 |",
             "|---|---|---:|---:|---:|---:|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['instance']} | {r['certificate']} | {r['best_J']} | "
                     f"{r['lower_bound']} | {r['expanded']} | {r['sim_steps']} | "
                     f"{r['best_rule']} | {r['best_rule_J']} | {r['seconds']} |")
    with open(os.path.join(args.out, "astar.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {args.out}/astar.md", flush=True)


if __name__ == "__main__":
    main()
