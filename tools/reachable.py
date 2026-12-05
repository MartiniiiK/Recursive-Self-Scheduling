"""How big is the reachable state space, really?

If the timed reachable tree of an instance has only a few hundred states, then exact
optimal scheduling costs almost nothing and any "improvement" attributed to a search
heuristic or a self-improving harness is really just exhaustiveness.  This must be
measured before any claim about search intelligence is made.

    python tools/reachable.py
"""
from __future__ import annotations

import os
import sys
import time
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rss.core.rollout import INF, Roller  # noqa: E402

INSTANCES = ["ChenFig5_11", "ChenFig5_22", "ChenFig5_33",
             "ChenFig6_111", "new4x3_2222", "Chen2011Big_11112",
             "ChenFig5_44", "ChenFig6_444", "new4x3_2211"]


def explore(name: str, cap: int = 400_000) -> dict:
    """Breadth-first enumeration of every reachable timed state, with optimal cost."""
    r = Roller(name)
    key0 = Roller.state_key(r.M0, r.R0)
    dist = {key0: 0.0}                    # earliest clock at which a state is reachable
    q = deque([(np.array(r.M0, copy=True), np.array(r.R0, copy=True), 0.0)])
    edges = 0
    goals: list = []
    t0 = time.time()
    while q and len(dist) < cap:
        M, R, clock = q.popleft()
        sim = r.reset(M, R)
        mask = r.enabled(sim)
        acts = [int(a) for a in np.where(mask[: r.pf.n_t] > 0)[0]]
        if not acts:
            if bool(sim.pn.is_goal(sim.M, sim.R)):
                goals.append(clock)
            continue
        for a in acts:
            edges += 1
            d, done, ok, M2, R2 = r.step_at(M, R, a)
            c2 = clock + d
            k2 = Roller.state_key(M2, R2)
            if done:
                if ok:
                    goals.append(c2)
                continue
            # a state is kept at its earliest arrival clock: later arrivals can only be
            # worse for a makespan objective
            if k2 not in dist or c2 < dist[k2] - 1e-9:
                if k2 in dist:
                    edges -= 0
                dist[k2] = c2
                q.append((M2, R2, c2))
    return {"instance": name, "states": len(dist), "edges": edges,
            "optimum": min(goals) if goals else None, "n_goals": len(goals),
            "seconds": round(time.time() - t0, 2), "capped": len(dist) >= cap}


def main() -> None:
    print(f"{'instance':22s}{'states':>9s}{'edges':>9s}{'optimum':>9s}{'#goals':>8s}"
          f"{'sec':>7s}")
    for n in INSTANCES:
        try:
            row = explore(n)
        except Exception as exc:  # noqa: BLE001
            print(f"{n:22s}  failed: {exc}")
            continue
        print(f"{row['instance']:22s}{row['states']:9d}{row['edges']:9d}"
              f"{(row['optimum'] if row['optimum'] is not None else float('nan')):9.1f}"
              f"{row['n_goals']:8d}{row['seconds']:7.2f}"
              + ("   CAPPED" if row["capped"] else ""))


if __name__ == "__main__":
    main()
