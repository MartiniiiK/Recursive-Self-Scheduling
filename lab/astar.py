"""OFFLINE DIAGNOSTIC ONLY -- never part of the round loop.

This module is deliberately outside the self-evolution path.  Its results are
never written into a prompt, never used to decide how many rounds to run or when
to stop, and never used as the primary criterion.  The loop's job is to keep
finding shorter verified trajectories; an optimality bound is not an input to
that decision.  Requiring a per-system admissible heuristic to run A* is also not
a realistic engineering requirement for this project, so A* is kept only as a
post-hoc "how much room might be left" reference for reports.

Budgeted A* over the timed Petri net.

Edges are the environment's own transitions, so the cost of an edge is the exact
clock increment; there is no model and no sampling.  The heuristic is

    h(s) = max_j ( job_work[j] - fired_work_j(s) ),

the remaining processing time of the busiest job.  It is admissible: each of a
job's operations must be fired on the path, and the clock cannot advance by less
than the job's remaining processing (a token that is not charged by its own
firing has already been charged by the firings that decremented it).  It is
weak, which is exactly why the experiment reports the node budget and the
certificate state instead of pretending A* finished.

Certificates:
  ``proved_optimal``   -- the goal was popped; with an admissible h it is optimal.
  ``budget_exhausted`` -- the node/time budget ran out; ``lower_bound`` is the
                          smallest f in the open list, ``best_J`` is unknown.
  ``infeasible``       -- the open list emptied without reaching the goal.
"""

from __future__ import annotations

import heapq
import itertools
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from rsi.rollout import Roller


def _key(M: np.ndarray, R: np.ndarray) -> bytes:
    return (np.asarray(M, dtype=np.int64).tobytes()
            + np.asarray(R, dtype=np.float32).tobytes())


def astar(instance: str, node_budget: int = 200_000,
          time_budget: float = 900.0,
          max_steps: int = 4000) -> dict:
    roller = Roller(instance)
    pn = roller.pf.pn
    n_jobs = int(roller.pf.n_jobs)
    job_work = np.asarray(roller.pf.job_work, dtype=np.float64)

    M0 = np.array(roller.M0, copy=True)
    R0 = np.array(roller.R0, copy=True)

    def h(fired: Tuple[float, ...]) -> float:
        rem = job_work - np.asarray(fired, dtype=np.float64)
        return float(max(rem.max(), 0.0))

    fired0 = tuple(0.0 for _ in range(n_jobs))
    tie = itertools.count()
    open_heap: List[Tuple[float, int, float, bytes, np.ndarray, np.ndarray,
                          Tuple[float, ...]]] = []
    heapq.heappush(open_heap, (h(fired0), next(tie), 0.0, _key(M0, R0),
                               M0, R0, fired0))
    best_g: Dict[bytes, float] = {_key(M0, R0): 0.0}

    expanded = 0
    sim_steps = 0
    t0 = time.time()
    status = "budget_exhausted"
    goal_J: Optional[float] = None
    lower_bound: Optional[float] = h(fired0)

    while open_heap:
        if expanded >= node_budget or (time.time() - t0) > time_budget:
            lower_bound = min((e[0] for e in open_heap), default=None)
            status = "budget_exhausted"
            break
        f, _t, g, key, M, R, fired = heapq.heappop(open_heap)
        if g > best_g.get(key, float("inf")) + 1e-9:
            continue
        expanded += 1
        if pn.is_goal(M, R):
            goal_J = g
            status = "proved_optimal"
            break
        mask = pn.get_enabled_transitions(M)
        enabled = np.where(np.asarray(mask) > 0)[0]
        if enabled.size == 0:
            continue
        for a in enabled:
            a = int(a)
            M2, R2, delta = pn.step(M, R, a)
            sim_steps += 1
            g2 = g + float(delta)
            k2 = _key(M2, R2)
            old = best_g.get(k2)
            if old is not None and old <= g2 + 1e-12:
                continue
            best_g[k2] = g2
            j = int(roller.pf.job_of[a])
            fw = list(fired)
            if 0 <= j < n_jobs and roller.pf.op_place_of[a] >= 0:
                fw[j] += float(roller.pf.op_times[roller.pf.op_place_of[a]])
            fw_t = tuple(fw)
            g2 = min(g2, 1e9)
            heapq.heappush(open_heap, (g2 + h(fw_t), next(tie), g2, k2,
                                       M2, R2, fw_t))
    else:
        status = "infeasible"

    return {"instance": instance, "status": status, "best_J": goal_J,
            "lower_bound": lower_bound, "expanded": expanded,
            "sim_steps": sim_steps, "seen_states": len(best_g),
            "seconds": round(time.time() - t0, 1),
            "node_budget": node_budget,
            "certificate": ("proved_optimal" if status == "proved_optimal"
                            else status)}
