"""Classical dispatch and exact makespan search on the benchmark's place-timed PN."""
from collections import deque
import heapq
import math
import time

import numpy as np


def dispatch(pn, rule):
    """Non-delay dispatch. A decision is made at the earliest possible firing time."""
    if rule not in ("FIFO", "SPT", "LPT"):
        raise ValueError(f"unknown dispatch rule: {rule}")
    marking, residual = pn.get_initial_state()
    resource = (pn.StartM > 0) & (pn.StartM == pn.GoalM)
    arcs = []
    for t in range(pn.N_T):
        source = np.flatnonzero((pn.LMINUS[:, t] > 0) & ~resource)
        dest = np.flatnonzero((pn.LPLUS[:, t] > 0) & ~resource)
        if (len(source) != 1 or len(dest) != 1 or
                pn.LMINUS[source[0], t] != 1 or pn.LPLUS[dest[0], t] != 1):
            raise ValueError(f"T{t}: expected exactly one input and one output job token")
        arcs.append((source[0], dest[0]))
    # The PN consumes the oldest token (last occupied residual slot) first.
    ready = {}
    for p in np.flatnonzero(~resource):
        ready[p] = deque(float(residual[p, k]) if k < residual.shape[1] else 0.0
                         for k in reversed(range(int(marking[p]))))
    actions = []
    clock = 0.0
    while not pn.is_goal(marking, residual):
        enabled = np.flatnonzero(pn.get_enabled_transitions(marking))
        if not len(enabled):
            return dict(outcome="deadlock", makespan=None, actions=actions)
        choices = []
        for action in enabled:
            t = int(action)
            source, dest = arcs[t]
            # The simulator gives the exact waiting time before this firing. No
            # successor feasibility, future workload or downstream score is used.
            _, _, wait = pn.step(marking, residual, t)
            if rule == "FIFO":
                priority = ready[source][0]
            else:
                duration = float(pn.operationTimes[dest])
                priority = duration if rule == "SPT" else -duration
            choices.append((float(wait), priority, t))
        _, _, chosen = min(choices)
        marking, residual, delta = pn.step(marking, residual, chosen)
        clock += float(delta)
        source, dest = arcs[chosen]
        ready[source].popleft()
        ready[dest].append(clock + float(pn.operationTimes[dest]))
        actions.append(chosen)
    return dict(outcome="completed", makespan=clock, actions=actions)


def shortest_schedule(pn, *, max_seconds, cap=None, need_path=True):
    """Dijkstra on full (marking, residual clocks) states with nonnegative edge costs."""
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be positive and finite")
    if cap is not None and cap < 0:
        raise ValueError("cap must be nonnegative")
    start = time.monotonic()
    deadline = start + max_seconds if max_seconds is not None else math.inf
    m0, r0 = pn.get_initial_state()
    initial = (m0.tobytes(), r0.tobytes())
    best = {initial: 0.0}
    parent = {}
    heap = [(0.0, 0, initial)]
    expanded = edges = 0

    def result(status, value=None, **extra):
        return dict(status=status, optimum=value, exact=status in ("optimal", "infeasible"),
                    expanded=expanded, edges=edges, seconds=time.monotonic()-start, **extra)

    while heap:
        if time.monotonic() >= deadline:
            return result("timeout", lower_bound=heap[0][0], reason="time limit reached")
        clock, _, key = heapq.heappop(heap)
        if clock != best[key]:
            continue
        # The simulator's raw dtypes and every residual slot are retained. Its
        # goal test can inspect slots beyond the currently occupied tokens.
        marking = np.frombuffer(key[0], m0.dtype).reshape(m0.shape)
        residual = np.frombuffer(key[1], r0.dtype).reshape(r0.shape)
        if pn.is_goal(marking, residual):
            if time.monotonic() >= deadline:
                return result("timeout", lower_bound=clock, reason="time limit reached")
            out = result("optimal", clock)
            if need_path:
                path = []
                while key != initial:
                    key, action = parent[key]
                    path.append(action)
                out["optimal_actions"] = path[::-1]
            return out
        if cap is not None and expanded >= cap:
            return result("state_limit", lower_bound=clock, reason=f"cap {cap} reached")
        expanded += 1
        for action in np.flatnonzero(pn.get_enabled_transitions(marking)):
            if time.monotonic() >= deadline:
                return result("timeout", lower_bound=clock, reason="time limit reached")
            t = int(action)
            m, r, delta = pn.step(marking, residual, t)
            if delta < 0 or not math.isfinite(delta):
                raise ValueError(f"T{t}: invalid clock increment {delta}")
            cost = clock + float(delta)
            edges += 1
            successor = (m.tobytes(), r.tobytes())
            if cost < best.get(successor, math.inf):
                best[successor] = cost
                if need_path:
                    parent[successor] = (key, t)
                heapq.heappush(heap, (cost, edges, successor))
    if time.monotonic() >= deadline:
        return result("timeout", reason="time limit reached")
    return result("infeasible", reason="no reachable goal")


def verify(pn, actions, outcome, makespan):
    """Replay the selected actions from the input files' initial timed state."""
    m, r = pn.get_initial_state()
    clock = 0.0
    for t in actions:
        if pn.is_goal(m, r) or not pn.get_enabled_transitions(m)[t]:
            raise ValueError(f"illegal firing during replay: T{t}")
        m, r, elapsed = pn.step(m, r, t)
        clock += float(elapsed)
    if outcome in ("completed", "optimal"):
        if not pn.is_goal(m, r) or clock != makespan:
            raise ValueError("replay did not reproduce the goal and reported makespan")
    elif outcome != "deadlock" or pn.is_goal(m, r) or np.any(pn.get_enabled_transitions(m)):
        raise ValueError("replay did not reproduce the reported deadlock")
