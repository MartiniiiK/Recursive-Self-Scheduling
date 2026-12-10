"""Exact optimum for a timed Petri net by Dijkstra on the timed reachable graph.

Why this is exact: the future evolution from a timed state depends only on (M, R), and
the objective is the accumulated sum of clock advances.  Both are monotone in the arrival
clock, so a state reached later can never yield a better schedule.  Keeping the earliest
arrival per (M, R) and expanding in arrival order is therefore an exact shortest-path
computation in the number of simulated transitions.

The goal must be removed from the minimum-cost queue before its makespan can
be reported. A search that reaches its time or expansion limit has no optimum value.

    python tools/optimum.py                 # the 16 instances that have checkpoints
    python tools/optimum.py --all           # every instance in PNfiles
    python tools/optimum.py --cap 3000000   # stop after N expanded states
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rss.baselines.classical import shortest_schedule  # noqa: E402
from rss.core.sim import Config, PN  # noqa: E402

CHECKPOINTED = [
    "ChenFig5_11", "ChenFig5_22", "ChenFig5_33", "ChenFig5_44", "ChenFig5_55",
    "ChenFig6_111", "ChenFig6_222", "ChenFig6_333", "ChenFig6_444",
    "Chen2011Big_11112", "Chen2011Big_22222", "Chen2011Big_33333",
    "new4x3_1111", "new4x3_2111", "new4x3_2211", "new4x3_2222",
]


def all_instances() -> List[str]:
    root = Config.PN_FILES_DIR
    names = set()
    for f in glob.glob(os.path.join(root, "*_init.txt")):
        base = os.path.basename(f)[: -len("_init.txt")]
        if re.search(r"[^\x00-\x7F]", base):
            continue
        names.add(base)
    return sorted(names)


def optimum(name: str, cap: Optional[int] = 3_000_000, need_path: bool = False,
            max_seconds: Optional[float] = None) -> Dict[str, object]:
    """Return a proven optimum, or a distinct time/cap/infeasibility status."""
    result = shortest_schedule(PN(name), cap=cap, need_path=need_path,
                               max_seconds=max_seconds)
    return {"instance": name, **result}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--cap", type=int, default=3_000_000)
    ap.add_argument("--minutes", type=float, default=0.0,
                    help="per-instance wall-clock limit; 0 means no limit")
    ap.add_argument("--instances", nargs="*", default=None)
    ap.add_argument("--out", default="runs/forge/optimum.json")
    args = ap.parse_args()

    names = args.instances or (all_instances() if args.all else CHECKPOINTED)
    rows = []
    if os.path.exists(args.out):                     # merge, never overwrite
        try:
            with open(args.out) as fh:
                old = json.load(fh)
            rows = [r for r in old if r.get("instance") not in set(names)]
        except (json.JSONDecodeError, OSError):
            rows = []
    limit = args.minutes * 60.0 if args.minutes > 0 else None
    print(f"{'instance':22s}{'optimum':>9s}{'expanded':>10s}{'edges':>10s}{'sec':>8s}"
          f"{'exact':>7s}")
    for n in names:
        try:
            row = optimum(n, cap=args.cap, max_seconds=limit)
        except Exception as exc:  # noqa: BLE001
            print(f"{n:22s}  failed: {type(exc).__name__}: {exc}")
            continue
        rows.append(row)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:          # incremental: never lose finished rows
            json.dump(rows, fh, indent=2)
        opt = row["optimum"]
        extra = "" if opt is not None else f"  lb={row.get('lower_bound')} {row.get('reason','')}"
        print(f"{n:22s}{(opt if opt is not None else float('nan')):9.1f}"
              f"{row['expanded']:10d}{row['edges']:10d}{row['seconds']:8.2f}"
              f"{str(row['exact']):>7s}{extra}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(rows, fh, indent=2)
    ok = [r for r in rows if r["optimum"] is not None]
    if ok:
        print(f"\n{len(ok)}/{len(rows)} solved exactly; total "
              f"{sum(r['seconds'] for r in ok):.1f}s for {sum(r['edges'] for r in ok):,} "
              f"transitions")


if __name__ == "__main__":
    main()
