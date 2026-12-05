"""Resource-order windows: a reordering that is small enough to be exact.

The other operators edit one decision and hope the continuation carries it, or
graft a verified suffix.  Neither can express "these two operations both want the
same machine, and the schedule is slower because the wrong one went first".  A
window does exactly that and nothing more:

* it takes the anchor's next ``horizon`` firings as a **multiset**, so the amount
  of work inside the window is fixed;
* it adds **one precedence constraint** between two operation starts that compete
  for the same resource place;
* it searches the legal orders of that multiset under that constraint with a small
  beam, ranking by the clock at the end of the window (the anchor's remaining
  suffix is the same for every beam, so it cannot distinguish them);
* the schedule it produces is handed back as a concrete plan, and everything is
  still judged by a full replay from the initial marking.

Why the constraint is worth anything: two starts that need the same resource place
can only both be enabled when the place holds enough tokens, so firing one takes
the token the other needs.  That is checked here, not assumed -- the candidate pair
is accepted only if the demand of the two together exceeds what the place holds,
and only after firing one and observing what happens to the other's enabledness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class WindowSpec:
    """One reordering to try: run ``early`` before ``late`` on ``resource``."""

    pos: int                 # anchor position of the firing being displaced
    resource: int            # the shared resource place
    early: int               # transition that should take the resource first
    late: int                # the anchor's action at ``pos``
    wait: float              # the anchor's clock advance at ``pos`` (why we look)
    cause: str = ""          # critical-chain cause, when one was known
    early_at: int = -1       # first position of ``early`` in the anchor


def _resource_places(pf, t: int) -> List[int]:
    return [int(p) for p in pf.pre_places[t] if bool(pf.is_res[p])]


def _conflict(pf, M: Sequence[int], p: int, a: int, b: int) -> bool:
    """Do the two transitions want more of place ``p`` than it holds?

    This is the condition that makes the order matter.  If the place has enough
    tokens for both, firing either leaves the other enabled and the reordering
    changes nothing but the timing.
    """
    want = int(pf.lminus[p, a]) + int(pf.lminus[p, b])
    return want > int(M[p])


def find_windows(trace, roller, max_windows: int = 2,
                 horizon: int = 12, min_wait: float = 1e-9) -> List[WindowSpec]:
    """Anchor positions where a resource-order swap is worth a window.

    Scans the anchor in firing order, keeps positions where
    (a) the anchor advances the clock (something is waiting),
    (b) another currently enabled start competes for the same resource place,
    (c) the two together need more of that place than it holds, and
    (d) the competitor in fact fires later in the anchor, so swapping is a real
        reordering and not a no-op.
    """
    if trace is None or not trace.actions:
        return []
    pf = roller.pf
    pn = roller.pn
    M = np.array(roller.M0, copy=True)
    R = np.array(roller.R0, copy=True)
    out: List[WindowSpec] = []
    seen_res: set = set()
    acts = [int(a) for a in trace.actions]
    first_pos: Dict[int, int] = {}
    for k, a in enumerate(acts):
        first_pos.setdefault(a, k)
    for k, a in enumerate(acts):
        if len(out) >= max_windows:
            break
        delta = float(trace.deltas[k]) if k < len(trace.deltas) else 0.0
        sim = roller.reset(M, R)
        mask = roller.enabled(sim)
        enabled = [int(t) for t in np.nonzero(mask)[0]]
        res_a = _resource_places(pf, a)
        if res_a and delta > min_wait:
            for b in enabled:
                if b == a or pf.op_place_of[b] < 0:
                    continue
                shared = [p for p in _resource_places(pf, b) if p in res_a]
                if not shared:
                    continue
                p = shared[0]
                if p in seen_res:
                    continue
                # the competitor must start later in the anchor, otherwise the
                # anchor is already doing what the window would do
                if first_pos.get(b, 10 ** 9) <= k:
                    continue
                if not _conflict(pf, M, p, a, b):
                    continue
                # fire the anchor's action and see whether the competitor is still
                # enabled: if it is, the place had room and the swap is empty
                _d, done, success, M2, R2 = roller.step_at(M, R, a)
                if done:
                    continue
                sim2 = roller.reset(M2, R2)
                still = bool(roller.enabled(sim2)[b])
                if still:
                    continue
                out.append(WindowSpec(pos=k, resource=int(p), early=int(b),
                                      late=int(a), wait=delta,
                                      early_at=int(first_pos[b]),
                                      cause="resource_wait"))
                seen_res.add(int(p))
                break
        mask_now = roller.enabled(roller.reset(M, R))
        if not bool(mask_now[a]):
            break
        step = roller.step_at(M, R, a)
        M, R = np.array(step[3], copy=True), np.array(step[4], copy=True)
        if step[1]:
            break
    _ = pn
    return out


def build_window(trace, roller, spec: WindowSpec, horizon: int = 12,
                 beam: int = 3, max_expand: int = 192,
                 max_span: int = 48, max_steps: int = 4000) -> Optional[dict]:
    """Find a legal prefix that fires ``early`` before ``late``.

    The window is a *prefix*, not a re-plan: replay the anchor up to
    ``spec.pos``, force the two competing starts into the opposite order, stop as
    soon as both have fired.  The policy finishes the schedule.

    Two earlier versions were wrong in instructive ways.

    *Fix the anchor's next ``horizon`` firings as a multiset and permute only
    those.*  Infeasible in practice: the multiset depends on firings outside the
    window, so a constrained order routinely reaches a state where nothing still
    pending is enabled.  Measured on ``Chen2011Big_11112``, the first window
    dead-ended with two pending actions and only an out-of-window action enabled.

    *Beam search with a per-depth budget, ranked by clock.*  The path that
    satisfies the constraint is usually the one with the **larger** intermediate
    clock (the machine waits for the preferred job), so ranking by clock prunes
    exactly the branch that works.  Measured on ``ChenFig6_444``: the swap is
    reachable at depth 14, yet the beam had already dropped it by depth 2.

    So the search is now a bounded depth-first search per first action, ordering
    children by (does it fire a constrained event, then clock), and it collects up
    to ``beam`` solutions with **distinct first dispatches** so the cheapest
    ordering is chosen among *orderings*, not among clock values.  The budget is
    ``max_expand`` simulated successors per window.
    """
    if trace is None:
        return None
    acts = [int(a) for a in trace.actions]
    pos = int(spec.pos)
    if pos < 0 or pos >= len(acts):
        return None
    prefix = acts[:pos]
    early, late = int(spec.early), int(spec.late)
    depth_cap = min(int(max_span), max(int(horizon), 4 * (int(spec.early_at) - pos if spec.early_at > pos else 1) + 8))

    M = np.array(roller.M0, copy=True)
    R = np.array(roller.R0, copy=True)
    clock = 0.0
    for a in prefix:
        # ``success`` in the step info is False for every non-terminal step, so it
        # cannot be used as an error flag.  Enabledness has to be checked
        # explicitly, and only ``done and not success`` means the run ended badly.
        mask = roller.enabled(roller.reset(M, R))
        if not bool(mask[a]):
            return None
        d, done, ok, M2, R2 = roller.step_at(M, R, a)
        if done and not ok:
            return None
        clock += float(d)
        M, R = np.array(M2, copy=True), np.array(R2, copy=True)

    budget = {"left": int(max_expand)}
    solutions: List[dict] = []
    # To fire ``late`` its own predecessors have to fire first, so while the
    # constraint is open the useful actions are ``late`` itself, then the
    # transitions that feed it, then anything.  A blind depth-first search spends
    # its whole budget on legal but irrelevant actions: the swap is reachable at
    # depth 14 on ``ChenFig6_444`` and a 192-expansion DFS still missed it, while
    # this priority order finds it immediately.
    pf = roller.pf
    preds = {u for u in range(int(pf.n_t)) if late in (pf.succ[u] or [])}

    def chase(M, R, clock, fired, chosen, first):
        """Follow the priority order until both constrained events have fired."""
        while budget["left"] > 0 and len(chosen) < depth_cap:
            if early in fired and late in fired:
                return {"plan": prefix + list(chosen), "tail": [],
                        "clock": float(clock), "steps": len(chosen),
                        "first_dispatch": int(first),
                        "resource": int(spec.resource), "early": early,
                        "late": late, "window_len": len(chosen)}
            sim = roller.reset(M, R)
            enabled = [int(t) for t in np.nonzero(roller.enabled(sim))[0]]
            if not enabled:
                return None
            allowed = [a for a in enabled if (early in fired) or a != late]
            if not allowed:
                return None
            scored = []
            for a in allowed:
                if budget["left"] <= 0:
                    break
                budget["left"] -= 1
                d, done, ok, M2, R2 = roller.step_at(M, R, a)
                if done and not ok:
                    continue
                pri = 0 if a in (early, late) else (1 if a in preds else 2)
                scored.append((pri, float(d), a, M2, R2))
            if not scored:
                return None
            scored.sort(key=lambda x: (x[0], x[1]))
            pri, d, a, M2, R2 = scored[0]
            fired = set(fired)
            fired.add(a)
            chosen = list(chosen) + [a]
            clock = clock + d
            M, R = np.array(M2, copy=True), np.array(R2, copy=True)
        return None

    # try each possible first action, cheapest first, so the first dispatch is a
    # real choice and not whatever the scan happened to reach first
    sim0 = roller.reset(M, R)
    firsts = [int(t) for t in np.nonzero(roller.enabled(sim0))[0]]
    firsts = [a for a in firsts if a != late] or firsts
    scored = []
    for a in firsts:
        d, done, ok, M2, R2 = roller.step_at(M, R, a)
        if done and not ok:
            continue
        pri = 0 if a in (early, late) else (1 if a in preds else 2)
        scored.append((pri, float(d), a, M2, R2))
    scored.sort(key=lambda x: (x[0], x[1]))
    for pri, d, a, M2, R2 in scored:
        if budget["left"] <= 0 or len(solutions) >= max(1, int(beam)):
            break
        budget["left"] -= 1
        got = chase(np.array(M2, copy=True), np.array(R2, copy=True), clock + d,
                    {a}, [a], a)
        if got is not None:
            solutions.append(got)

    if not solutions:
        return None
    by_first: Dict[int, dict] = {}
    for c in solutions:
        f = c["first_dispatch"]
        if f not in by_first or c["clock"] < by_first[f]["clock"]:
            by_first[f] = c
    ranked = sorted(by_first.values(), key=lambda c: c["clock"])
    best = ranked[0]
    best["alternatives"] = [(c["first_dispatch"], round(c["clock"], 3))
                            for c in ranked[:3]]
    best["expand_used"] = int(max_expand) - budget["left"]
    _ = max_steps
    return best
