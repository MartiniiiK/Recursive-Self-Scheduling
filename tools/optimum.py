"""Exact optimum for a timed Petri net by Dijkstra on the timed reachable graph.

Why this is exact: the future evolution from a timed state depends only on (M, R), and
the objective is the accumulated sum of clock advances.  Both are monotone in the arrival
clock, so a state reached later can never yield a better schedule.  Keeping the earliest
arrival per (M, R) and expanding in arrival order is therefore an exact shortest-path
computation in the number of simulated transitions.

If this is cheap -- and it is, see the printed timings -- then the recorded makespans of
learned dispatch policies can be compared against the truth rather than against each
other, and no search heuristic can be credited with "improvement" that is really just
exhaustiveness.

    python tools/optimum.py                 # the 16 instances that have checkpoints
    python tools/optimum.py --all           # every instance in PNfiles
    python tools/optimum.py --cap 3000000   # stop after N expanded states
"""
from __future__ import annotations

import argparse
import glob
import heapq
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rss.core.rollout import INF, Roller  # noqa: E402

CHECKPOINTED = [
    "ChenFig5_11", "ChenFig5_22", "ChenFig5_33", "ChenFig5_44", "ChenFig5_55",
    "ChenFig6_111", "ChenFig6_222", "ChenFig6_333", "ChenFig6_444",
    "Chen2011Big_11112", "Chen2011Big_22222", "Chen2011Big_33333",
    "new4x3_1111", "new4x3_2111", "new4x3_2211", "new4x3_2222",
]


def all_instances() -> List[str]:
    root = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles"
    names = set()
    for f in glob.glob(os.path.join(root, "*_init.txt")):
        base = os.path.basename(f)[: -len("_init.txt")]
        if re.search(r"[^\x00-\x7F]", base):
            continue
        names.add(base)
    return sorted(names)


def optimum(name: str, cap: int = 3_000_000, need_path: bool = False,
            max_seconds: Optional[float] = None) -> Dict[str, object]:
    """Dijkstra over timed states.  Returns the exact optimal makespan.

    Dijkstra pops states in non-decreasing arrival clock, so when the expansion
    cap or the wall-clock limit stops the search, the smallest clock still in the
    queue is a **valid lower bound** on the optimum.  Reporting that bound is what
    lets the table say "not proven within ten minutes, but at least L" instead of
    leaving the cell empty or filling it with a guess.
    """
    r = Roller(name)
    key0 = Roller.state_key(r.M0, r.R0)
    best: Dict[Tuple[int, ...], float] = {key0: 0.0}
    parent: Dict[Tuple[int, ...], Tuple[Tuple[int, ...], int]] = {}
    heap: List[Tuple[float, int, Tuple[int, ...], np.ndarray, np.ndarray]] = [
        (0.0, 0, key0, np.array(r.M0, copy=True), np.array(r.R0, copy=True))]
    counter = 1
    expanded = 0
    edges = 0
    t0 = time.time()

    while heap:
        clock, _, key, M, R = heapq.heappop(heap)
        if clock > best.get(key, INF) + 1e-9:
            continue
        sim = r.reset(M, R)
        mask = r.enabled(sim)
        acts = [int(a) for a in np.where(mask[: r.pf.n_t] > 0)[0]]
        if not acts:
            if bool(sim.pn.is_goal(sim.M, sim.R)):
                out = {"instance": name, "optimum": round(clock, 3),
                       "expanded": expanded, "edges": edges,
                       "seconds": round(time.time() - t0, 2), "exact": True}
                if need_path:
                    path, cur = [], key
                    while cur in parent:
                        cur, a = parent[cur]
                        path.append(a)
                    out["optimal_actions"] = list(reversed(path))
                return out
            continue
        expanded += 1
        if expanded > cap:
            return {"instance": name, "optimum": None, "expanded": expanded,
                    "edges": edges, "seconds": round(time.time() - t0, 2),
                    "exact": False, "lower_bound": _lower_bound(heap),
                    "reason": f"cap {cap} reached"}
        if max_seconds is not None and (time.time() - t0) > max_seconds:
            return {"instance": name, "optimum": None, "expanded": expanded,
                    "edges": edges, "seconds": round(time.time() - t0, 2),
                    "exact": False, "lower_bound": _lower_bound(heap),
                    "reason": f"time limit {max_seconds:.0f}s reached"}
        for a in acts:
            edges += 1
            d, done, ok, M2, R2 = r.step_at(M, R, a)
            c2 = clock + d
            if done:
                if ok:
                    out = {"instance": name, "optimum": round(c2, 3),
                           "expanded": expanded, "edges": edges,
                           "seconds": round(time.time() - t0, 2), "exact": True}
                    if need_path:
                        path, cur = [a], key
                        while cur in parent:
                            cur, a2 = parent[cur]
                            path.append(a2)
                        out["optimal_actions"] = list(reversed(path))
                    return out
                continue
            k2 = Roller.state_key(M2, R2)
            if c2 < best.get(k2, INF) - 1e-9:
                best[k2] = c2
                if need_path:
                    parent[k2] = (key, a)
                heapq.heappush(heap, (c2, counter, k2, M2, R2))
                counter += 1
    return {"instance": name, "optimum": None, "expanded": expanded, "edges": edges,
            "seconds": round(time.time() - t0, 2), "exact": True, "reason": "no goal"}


def _lower_bound(heap) -> Optional[float]:
    """Smallest arrival clock left in the queue: a valid bound on the optimum."""
    best = None
    for entry in heap:
        c = float(entry[0])
        if best is None or c < best:
            best = c
    return None if best is None else round(best, 3)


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
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:          # incremental: never lose finished rows
            json.dump(rows, fh, indent=2)
        opt = row["optimum"]
        extra = "" if opt is not None else f"  lb={row.get('lower_bound')} {row.get('reason','')}"
        print(f"{n:22s}{(opt if opt is not None else float('nan')):9.1f}"
              f"{row['expanded']:10d}{row['edges']:10d}{row['seconds']:8.2f}"
              f"{str(row['exact']):>7s}{extra}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(rows, fh, indent=2)
    ok = [r for r in rows if r["optimum"] is not None]
    if ok:
        print(f"\n{len(ok)}/{len(rows)} solved exactly; total "
              f"{sum(r['seconds'] for r in ok):.1f}s for {sum(r['edges'] for r in ok):,} "
              f"transitions")


if __name__ == "__main__":
    main()
