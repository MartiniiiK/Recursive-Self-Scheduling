"""Print the PDR reference next to a finished run's delivered makespans.

    python tools/lab_pdr.py --json runs/lab/rounds_s0_adaptive/rounds_tree_s0.json
    python tools/lab_pdr.py --json runs/lab/ab_h1_epochs1_s0/result.json --out x.md

Display only.  SPT / SRPT / LRPT / FIFO are the classic priority-dispatching
rules (SPT is the greedy shortest-processing-time rule) and ``PPO-greedy`` is the
shipped PPO network decoded with argmax.  None of these numbers is used by the
self-evolution loop: they are never shown to the agent, never select a candidate,
and never decide when to stop.
"""

from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, "/home/kyle/RSS")

from lab.report import pdr_reference_md


def _finals(res: dict) -> dict:
    if "instances" in res:                       # round-level result
        return {x["instance"]: x.get("final_J") for x in res["instances"]}
    last = None
    for it in res.get("iters", []):              # ablation result
        if "eval" in it:
            last = it["eval"]
    rows = (last or {}).get("held", {}).get("per_instance", {})
    return {k: v.get("best_of_k") for k, v in rows.items()}


def _instances(res: dict) -> list:
    if "instances" in res:
        return [x["instance"] for x in res["instances"]]
    return list(_finals(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, nargs="+",
                    help="one or more result JSONs (rounds or ablation)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    blocks = []
    for path in args.json:
        with open(path) as f:
            res = json.load(f)
        name = path.split("/")[-1]
        blocks.append(f"## {name}\n\n" + pdr_reference_md(_instances(res),
                                                         _finals(res)))
    text = ("# 最终结果与 PDR 参照\n\n"
            "PDR 只用于显示，便于预判结果量级；它不是 RSI 的依据，\n"
            "Agent 与控制器都看不到这些数字。\n\n" + "\n\n".join(blocks) + "\n")
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
