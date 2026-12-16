"""Physical observations at one firing. No simulation, ranking, or credit assignment.

Live observations use the immediate successors already measured by _messages.
Historical observations use adjacent states in the verified witness. In both
cases the clock in a state is the time *before* the firing advances the clock.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MoveFact:
    action: int
    arrival_clock: float
    wait: float
    take: tuple[tuple[int, int], ...]
    give: tuple[tuple[int, int], ...]
    # One entry per previously running, unconsumed token, including expired
    # windows. Repeated places are a multiset, never inferred batch identities.
    overlap: tuple[tuple[int, int, float], ...] | None
    enabled_before: tuple[int, ...]
    ready_before: tuple[int, ...]
    post_marking: tuple[int, ...] | None
    post_residual: tuple[float, ...] | None
    enabled_after: tuple[int, ...] | None
    ready_after: tuple[int, ...] | None
    newly_enabled: tuple[int, ...] | None
    disabled: tuple[int, ...] | None
    newly_ready: tuple[int, ...] | None
    lost_ready: tuple[int, ...] | None
    release_ready: tuple[int, ...] | None
    remaining_shortages: tuple[tuple[int, tuple[tuple[int, int], ...]], ...] | None
    draw_id: str | None = None
    cut: int | None = None

    @property
    def firing_clock(self):
        return self.arrival_clock + self.wait


def missing_requirements(net, marking, t):
    """Missing job inputs and machine units, including any required by self-loops."""
    def missing(places):
        return tuple((int(p), int(net.minus[p, t]) - int(marking[p])) for p in places
                     if net.minus[p, t] > marking[p])
    return missing(net.job_places), missing(net.resource_places)


def _menus(net, m, r):
    enabled = set(map(int, np.flatnonzero(net.enabled(m))))
    # PN.step reads slot M[p]-1 of timed input places, including only tracked
    # slots. A structural enabling can still require positive clock advance.
    timed = np.flatnonzero((np.asarray(net.op_time) > 0) & (m > 0) & (m <= r.shape[1]))
    waiting = timed[r[timed, m[timed]-1] > 0]
    if not len(waiting):
        return enabled, enabled
    return enabled, enabled.difference(map(int, np.flatnonzero(net.minus[waiting].any(axis=0))))


def _overlap(net, topology, m, r, action, wait):
    move = topology.moves.get(action)
    if move is None:
        return None
    _, dest = move
    duration = float(net.op_time[dest])
    if duration <= 0:
        return ()
    out = []
    for p in net.job_places:
        # Inputs consume the oldest (tail) slots. Do not include the token
        # the action is about to insert, or clocks beyond the marked slots.
        count = int(m[p]) - int(net.minus[p, action])
        if count <= 0 or net.op_time[p] <= 0:
            continue
        if count > r.shape[1]:
            return None
        for residual in r[p, :count]:
            if residual > 0:
                out.append((int(p), int(dest), min(duration, max(0., float(residual)-wait))))
    return tuple(out)


def _released(net, topology, m, r, t, give, after, ready):
    """Identify only pre-existing, ready inputs blocked by the released capacity.

    A newly produced input, a timer expiring during the wait, and a structural
    enabling with another missing machine are not evidence of a ready start.
    No subsequent action is presumed to have fired.
    """
    released = {p for p, units in give if units > net.minus[p, t]}
    if not released:
        return (), ()
    freed, short = [], []
    for a, (src, _) in topology.moves.items():
        if not any(net.minus[p, a] > m[p] for p in released):
            continue
        # At least one already-ready input must survive this transition.
        n = int(m[src]) - int(net.minus[src, t])
        if n <= 0 or (net.op_time[src] > 0 and (n > r.shape[1] or r[src, n-1] > 0)):
            continue
        if a in ready:
            freed.append(int(a))
        else:
            _, missing = missing_requirements(net, after, a)
            if missing:
                short.append((int(a), missing))
    return tuple(sorted(freed)), tuple(sorted(short))


def _observe(net, topology, m, r, clock, menus, action, wait, post, draw=None, cut=None):
    before, ready = menus
    def arcs(matrix):
        return tuple((int(p), int(matrix[p, action])) for p in topology.resources if matrix[p, action])
    give = arcs(net.plus)
    fields = dict(action=action, arrival_clock=float(clock), wait=wait,
                  draw_id=draw, cut=cut, take=arcs(net.minus), give=give,
                  overlap=_overlap(net, topology, m, r, action, wait),
                  enabled_before=tuple(sorted(before)), ready_before=tuple(sorted(ready)))
    if post is None:
        return MoveFact(**fields, post_marking=None, post_residual=None,
                        enabled_after=None, ready_after=None, newly_enabled=None, disabled=None,
                        newly_ready=None, lost_ready=None, release_ready=None, remaining_shortages=None)
    after = np.asarray(post[0], dtype=np.int64).reshape(-1)
    timers = np.asarray(post[1], dtype=float).reshape(r.shape)
    following, ready_after = _menus(net, after, timers)
    freed, short = _released(net, topology, m, r, action, give, after, ready_after)
    return MoveFact(**fields, post_marking=tuple(after.tolist()), post_residual=tuple(timers.ravel().tolist()),
                    enabled_after=tuple(sorted(following)), ready_after=tuple(sorted(ready_after)),
                    newly_enabled=tuple(sorted(following-before)), disabled=tuple(sorted(before-following)),
                    newly_ready=tuple(sorted(ready_after-ready)), lost_ready=tuple(sorted(ready-ready_after)),
                    release_ready=freed, remaining_shortages=short)


def observe_moves(net, topology, state, outcomes):
    """Describe every measured (wait, post_marking, post_residual) in outcomes."""
    m = np.asarray(state.marking, dtype=np.int64).reshape(-1)
    r = np.asarray(state.residual, dtype=float).reshape(len(m), -1)
    menus = _menus(net, m, r)
    return {int(t): _observe(net, topology, m, r, state.clock, menus, int(t), float(w), (after, timers))
            for t, (w, after, timers) in outcomes.items()}


def historical_event(net, topology, case, k):
    """Read a real event by (draw, cut), never by its firing count or progress."""
    mark, residual, clock, wait = case.steps[k]
    m = np.asarray(mark, dtype=np.int64).reshape(-1)
    r = np.asarray(residual, dtype=float).reshape(len(m), -1)
    post = None
    if k+1 in case.steps:
        post = case.steps[k+1][:2]
    elif k+1 == len(case.actions):
        post = getattr(case, "end_state", None)
    return _observe(net, topology, m, r, clock, _menus(net, m, r), int(case.actions[k]),
                    float(wait), post, case.draw, int(k))


def move_text(fact, compact=False):
    """Render factual deltas, with no sorting by value or preference."""
    def places(pairs):
        return ",".join(f"p{p}" if n == 1 else f"p{p}x{n}" for p, n in pairs)

    parts = [f"T{fact.action} +{fact.wait:g}"]
    for verb, arcs in (("take", fact.take), ("return", fact.give)):
        if arcs:
            parts.append(verb + " " + places(arcs))
    if fact.post_marking is None:
        parts.append("post-state unknown")
    else:
        for key, ids in (("enabled+", fact.newly_enabled), ("enabled-", fact.disabled),
                         ("ready+", fact.newly_ready), ("ready-", fact.lost_ready),
                         ("release-ready", fact.release_ready)):
            if ids:
                parts.append(key + " " + ",".join(f"T{t}" for t in ids))
        for t, missing in fact.remaining_shortages:
            parts.append(f"T{t} lacks {places(missing)}")
    if fact.overlap is None:
        parts.append("overlap unknown")
    elif fact.overlap:
        parts.append("overlap " + ",".join(
            f"p{old}={n:g}" if compact else f"p{old}/p{new}={n:g}"
            for old, new, n in fact.overlap))
    return " ".join(parts)
