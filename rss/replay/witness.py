"""Witness pairs over complete schedules.

The micro-round loop's first version handed the model a handful of makespans plus the
first ten labels of the best plan.  That is a report, not evidence: it does not say which
two routes differed, where, or by how much, so nothing in it can be checked against the
next batch.  This module builds the thing that can be checked -- a *pair* of routes with a
stated difference.

Three kinds exist, and they are not interchangeable:

``state_pair``
    Two different action prefixes reach the **same exact** state ``(marking, R)``.  Because
    the simulator is time-translation invariant and the state is complete, the rest of each
    route is comparable: the one that arrived earlier did not automatically finish earlier,
    and the difference ``(J_a - g_a) - (J_b - g_b)`` is the suffix cost of the remaining
    work.  This is the only kind that supports a precise claim.

``divergence``
    Two routes that are identical up to step *k* and then fire different transitions.  What
    changed is a single decision, but what follows also changed, so the difference in
    makespan cannot be attributed to that decision alone.  Reported as a candidate
    mechanism, never as a measurement.

``claim_contrast``
    Two completed routes in which the claimed resource order holds in one and fails in the
    other.  This is what grades last round's judgement on real schedules rather than on the
    claim's own text.

When nothing comparable exists the answer is ``unknown`` with the legal resource/event
domain attached, because the alternative is a prompt that invites the model to invent a
counterexample.

Nothing here calls the model, reads a reference makespan, or searches for a better
schedule; the index only stores what the simulator already produced.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from rss.replay.hypothesis import event_position, occurrence_index


@dataclass
class WitnessTrace:
    """One complete (or failed) schedule, as stored evidence."""
    trace_id: str
    round_idx: int
    lane: str
    actions: List[int]                  # what actually happened
    plan: List[int]                     # what the model proposed
    deltas: List[float]
    g: List[float]                      # cumulative clock after each firing
    states: List[Tuple[int, ...]]       # marking after each firing
    rs: List[Tuple[float, ...]]         # resource clock vector after each firing
    J: Optional[float]
    outcome: str
    moved: int = 0
    inserted: int = 0
    source: str = "model"               # model | bootstrap
    policy_id: str = ""

    # ------------------------------------------------------------------ helpers
    def clock_at(self, steps: int) -> float:
        """Cumulative clock after ``steps`` firings (0 means the initial state)."""
        k = int(steps)
        if k <= 0:
            return 0.0
        return float(self.g[min(k, len(self.g)) - 1])

    def state_key(self, steps: int) -> Tuple:
        """Exact state after ``steps`` firings: marking **and** resource clock.

        Two routes that reach the same marking with different clocks are *not* at the same
        state, and pretending otherwise is how a comparison turns into a fabrication.
        """
        k = int(steps)
        if k <= 0:
            return ("start",)
        if k > len(self.states):
            return ("end", tuple(self.states[-1]) if self.states else ())
        return (tuple(self.states[k - 1]), tuple(self.rs[k - 1]))

    def suffix_cost(self, steps: int) -> Optional[float]:
        """Remaining clock from step ``steps`` -- only defined for a completed run."""
        if self.J is None:
            return None
        return float(self.J) - self.clock_at(steps)

    def window(self, lo: int, hi: int) -> List[int]:
        lo = max(0, int(lo))
        hi = min(len(self.actions), int(hi))
        return [int(t) for t in self.actions[lo:hi]]

    def event_steps(self, transition: int, occurrence: int = 0) -> Optional[int]:
        pos = event_position(self.actions, (int(transition), int(occurrence)))
        return None if pos is None else int(pos)

    def to_dict(self) -> dict:
        return {"trace_id": self.trace_id, "round": self.round_idx, "lane": self.lane,
                "J": self.J, "outcome": self.outcome, "moved": self.moved,
                "inserted": self.inserted, "source": self.source,
                "policy_id": self.policy_id, "steps": len(self.actions),
                "plan_hash": _hash(self.plan), "actual_hash": _hash(self.actions)}


def _hash(seq: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(x)) for x in seq).encode()).hexdigest()[:16]


@dataclass
class WitnessPair:
    """Two routes plus the stated difference between them."""
    kind: str                            # state_pair | divergence | claim_contrast | unknown
    trace_ids: List[str] = field(default_factory=list)
    prefix_or_state_ref: Dict[str, object] = field(default_factory=dict)
    alternatives: List[Dict[str, object]] = field(default_factory=list)
    outcomes: List[Dict[str, object]] = field(default_factory=list)
    interval: Dict[str, object] = field(default_factory=dict)
    relation: Optional[str] = None       # before | after | None (for claim_contrast)
    magnitude: Optional[float] = None    # exact clock difference when it is exact
    exact: bool = False                  # True only for state_pair
    note: str = ""

    def to_dict(self) -> dict:
        return {"kind": self.kind, "trace_ids": list(self.trace_ids),
                "prefix_or_state_ref": self.prefix_or_state_ref,
                "alternatives": self.alternatives, "outcomes": self.outcomes,
                "interval": self.interval, "relation": self.relation,
                "magnitude": self.magnitude, "exact": self.exact, "note": self.note}


class WitnessIndex:
    """Accumulates routes and answers "which two differ, and where".

    A route is stored once per distinct actual action string; a duplicate draw is still a
    draw (it is billed and counted) but it adds no independent support, which is the rule
    the report has to obey when it counts evidence.
    """

    def __init__(self, net=None) -> None:
        self.net = net
        self.traces: Dict[str, WitnessTrace] = {}
        self.order: List[str] = []
        self._states: Dict[Tuple, List[Tuple[str, int]]] = {}
        self._by_actions: Dict[str, str] = {}
        self.dead_ends: List[dict] = []

    # -------------------------------------------------------------------- adding
    def add(self, wt: WitnessTrace) -> None:
        if wt.trace_id in self.traces:
            return
        self.traces[wt.trace_id] = wt
        self.order.append(wt.trace_id)
        key = _hash(wt.actions)
        self._by_actions.setdefault(key, wt.trace_id)
        for k in range(1, len(wt.states) + 1):
            self._states.setdefault(wt.state_key(k), []).append((wt.trace_id, k))
        if wt.outcome != "completed":
            self.dead_ends.append({"trace_id": wt.trace_id, "outcome": wt.outcome,
                                   "steps": len(wt.actions)})

    def add_decoded(self, trace_id: str, round_idx: int, lane: str, plan: Sequence[int],
                    dec, source: str = "model", policy_id: str = "") -> WitnessTrace:
        wt = WitnessTrace(trace_id=str(trace_id), round_idx=int(round_idx),
                          lane=str(lane), actions=[int(t) for t in dec.actions],
                          plan=[int(t) for t in plan],
                          deltas=[float(x) for x in getattr(dec, "deltas", [])],
                          g=[float(x) for x in getattr(dec, "g", [])],
                          states=[tuple(int(y) for y in m)
                                  for m in getattr(dec, "markings", [])],
                          rs=[tuple(r)
                              for r in getattr(dec, "rs", [])],
                          J=(None if dec.J is None else float(dec.J)),
                          outcome=str(dec.outcome), moved=int(dec.reordered),
                          inserted=int(dec.repairs), source=str(source),
                          policy_id=str(policy_id))
        self.add(wt)
        return wt

    def duplicate_of(self, actions: Sequence[int]) -> Optional[str]:
        return self._by_actions.get(_hash(actions))

    def completed(self) -> List[WitnessTrace]:
        return [self.traces[t] for t in self.order
                if self.traces[t].J is not None and self.traces[t].outcome == "completed"]

    # ------------------------------------------------------------------ lookups
    def exact_state_pairs(self, limit: int = 2,
                          exclude: Iterable[str] = ()) -> List[WitnessPair]:
        """Different prefixes that reach the same exact state, with suffix costs."""
        skip = set(exclude)
        out: List[WitnessPair] = []
        for key, hits in self._states.items():
            if not isinstance(key, tuple) or len(key) != 2 or len(hits) < 2:
                continue
            best = None
            for i in range(len(hits)):
                for j in range(i + 1, len(hits)):
                    a, ka = hits[i]
                    b, kb = hits[j]
                    if a == b or a in skip or b in skip:
                        continue
                    ta, tb = self.traces[a], self.traces[b]
                    if ta.actions[:ka] == tb.actions[:kb]:
                        continue                     # same prefix: not a separate route
                    if ta.J is None or tb.J is None:
                        continue
                    # Near-goal states are the ones that collide most often and teach the
                    # least: their suffix cost is ~0 on both sides, so the pair says
                    # nothing about which route used its time better.  Require real work
                    # left on both sides before calling the pair informative.
                    sa, sb = ta.suffix_cost(ka) or 0.0, tb.suffix_cost(kb) or 0.0
                    if sa <= 0.0 or sb <= 0.0:
                        continue
                    # Two more degeneracies have to be excluded, both diagnosed from a real
                    # run.  (1) Clock 0: the first firings cost nothing, so *every*
                    # permutation of the opening zero-delta operations reaches the same
                    # state at clock 0, and the pair then compares two futures rather than
                    # two arrivals -- it "explains" a gap it cannot explain.  (2) A state
                    # reached after a handful of firings is nearly the start state, so the
                    # comparison is not about the decisions that mattered.  Require elapsed
                    # time on both sides and a state that is actually part-way through.
                    ca, cb = ta.clock_at(ka), tb.clock_at(kb)
                    if ca <= 0.0 or cb <= 0.0:
                        continue
                    depth = max(6, int(0.25 * max(len(ta.actions), len(tb.actions))))
                    if ka < depth or kb < depth:
                        continue
                    # Rank by how differently the two routes spent time reaching one state;
                    # the suffix difference is reported but cannot order the pairs, because
                    # it is a property of the future, not of the arrival.
                    score = abs(ca - cb)
                    cand = (score, a, ka, b, kb)
                    if best is None or cand[0] > best[0]:
                        best = cand
            if best is None:
                continue
            _s, a, ka, b, kb = best
            ta, tb = self.traces[a], self.traces[b]
            pair = WitnessPair(
                kind="state_pair", trace_ids=[a, b],
                prefix_or_state_ref={"state_key": str(key)[:120],
                                     "arrival_step": {a: ka, b: kb},
                                     "arrival_clock": {a: round(ta.clock_at(ka), 3),
                                                       b: round(tb.clock_at(kb), 3)}},
                alternatives=[{"trace_id": a, "prefix": ta.actions[:ka],
                               "prefix_len": ka},
                              {"trace_id": b, "prefix": tb.actions[:kb],
                               "prefix_len": kb}],
                outcomes=[{"trace_id": a, "J": ta.J, "suffix_cost":
                           round(ta.suffix_cost(ka) or 0.0, 3)},
                          {"trace_id": b, "J": tb.J, "suffix_cost":
                           round(tb.suffix_cost(kb) or 0.0, 3)}],
                interval={"from_step": min(ka, kb), "to_step": max(ka, kb),
                          "note": "same exact state reached by two different prefixes"},
                magnitude=round((ta.suffix_cost(ka) or 0.0)
                                - (tb.suffix_cost(kb) or 0.0), 3),
                exact=True,
                note=("both routes are at the same (marking, clock) state; "
                      "the suffix difference is exact"))
            out.append(pair)
            if len(out) >= limit:
                break
        return out

    def divergence_pairs(self, limit: int = 2,
                         exclude: Iterable[str] = ()) -> List[WitnessPair]:
        """Same prefix, different next firing, different outcome."""
        skip = set(exclude)
        comp = self.completed()
        out: List[WitnessPair] = []
        for i in range(len(comp)):
            for j in range(i + 1, len(comp)):
                a, b = comp[i], comp[j]
                if a.trace_id in skip or b.trace_id in skip:
                    continue
                k = _prefix_len(a.actions, b.actions)
                if k <= 0 or k >= min(len(a.actions), len(b.actions)):
                    continue
                if a.actions[k] == b.actions[k]:
                    continue
                span = _differing_span(a, b, k)
                out.append(WitnessPair(
                    kind="divergence", trace_ids=[a.trace_id, b.trace_id],
                    prefix_or_state_ref={"prefix": a.actions[:k], "prefix_len": k,
                                         "clock_at_split": round(a.clock_at(k), 3)},
                    alternatives=[{"trace_id": a.trace_id, "chose": a.actions[k],
                                   "then": a.window(k, k + span)},
                                  {"trace_id": b.trace_id, "chose": b.actions[k],
                                   "then": b.window(k, k + span)}],
                    outcomes=[{"trace_id": a.trace_id, "J": a.J},
                              {"trace_id": b.trace_id, "J": b.J}],
                    interval={"from_step": k, "to_step": k + span},
                    magnitude=round(abs(float(a.J) - float(b.J)), 3),
                    exact=False,
                    note=("identical up to step %d, then different firings; the rest of "
                          "each route changed as well, so the makespan gap is not "
                          "attributable to that single decision" % k)))
                if len(out) >= limit:
                    return out
        return out

    def claim_contrast(self, claim, limit: int = 2,
                       exclude: Iterable[str] = ()) -> List[WitnessPair]:
        """Two completed routes: the claimed order holds in one, fails in the other."""
        if claim is None or getattr(claim, "event_left", None) is None:
            return []
        skip = set(exclude)
        holds: List[WitnessTrace] = []
        breaks: List[WitnessTrace] = []
        for wt in self.completed():
            if wt.trace_id in skip:
                continue
            pl = wt.event_steps(*claim.event_left)
            pr = wt.event_steps(*claim.event_right)
            if pl is None or pr is None:
                continue
            (holds if pl < pr else breaks).append(wt)
        if not holds or not breaks:
            return []
        best_h = max(holds, key=lambda t: t.J)          # slowest route that obeyed
        best_b = min(breaks, key=lambda t: t.J)         # fastest route that violated
        lo = min(best_h.event_steps(*claim.event_left),
                 best_h.event_steps(*claim.event_right),
                 best_b.event_steps(*claim.event_left),
                 best_b.event_steps(*claim.event_right))
        hi = max(best_h.event_steps(*claim.event_left),
                 best_h.event_steps(*claim.event_right),
                 best_b.event_steps(*claim.event_left),
                 best_b.event_steps(*claim.event_right))
        span = max(2, min(6, hi - lo + 1))
        jh, jb = float(best_h.J), float(best_b.J)
        return [WitnessPair(
            kind="claim_contrast", trace_ids=[best_h.trace_id, best_b.trace_id],
            prefix_or_state_ref={"claim": claim.render(), "resource":
                                 int(claim.resource_id),
                                 "events": {"left": list(claim.event_left),
                                            "right": list(claim.event_right)}},
            alternatives=[{"trace_id": best_h.trace_id, "relation": "before",
                           "steps": {int(claim.event_left[0]):
                                     best_h.event_steps(*claim.event_left),
                                     int(claim.event_right[0]):
                                     best_h.event_steps(*claim.event_right)},
                           "window": best_h.window(lo, lo + span)},
                          {"trace_id": best_b.trace_id, "relation": "after",
                           "steps": {int(claim.event_left[0]):
                                     best_b.event_steps(*claim.event_left),
                                     int(claim.event_right[0]):
                                     best_b.event_steps(*claim.event_right)},
                           "window": best_b.window(lo, lo + span)}],
            outcomes=[{"trace_id": best_h.trace_id, "J": jh, "relation": "before"},
                      {"trace_id": best_b.trace_id, "J": jb, "relation": "after"}],
            interval={"from_step": lo, "to_step": lo + span},
            relation=("before" if jh <= jb else "after"),
            magnitude=round(jh - jb, 3),
            exact=False,
            note=("completed routes only; the relation is read from the executed "
                  "sequence, not from the plan"))]


def _prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if int(x) != int(y):
            break
        n += 1
    return n


def _differing_span(a: WitnessTrace, b: WitnessTrace, k: int) -> int:
    """How long the two routes stay different after the split."""
    n = 0
    for x, y in zip(a.actions[k:], b.actions[k:]):
        n += 1
        if int(x) == int(y):
            break
    return max(1, n)


def lookup_witness_pair(view: WitnessIndex, focus: Optional[dict] = None,
                        limit: int = 1) -> List[WitnessPair]:
    """Return witness pairs under the fixed priority rule.

    The order is the one the design fixes, not an adaptive choice:

    1. settle the previous judgement (a contrast on the claimed relation),
    2. a comparable witness on the incumbent's critical wait (same-state pairs),
    3. a structurally different route (same-prefix divergence).

    Only when a level has several items does ranking matter, and it is by stable id, so two
    runs of the same log produce the same packet.
    """
    focus = dict(focus or {})
    claim = focus.get("claim")
    exclude = set(focus.get("exclude") or ())

    level1 = view.claim_contrast(claim, limit=limit, exclude=exclude) if claim else []
    if level1:
        return sorted(level1, key=lambda p: (p.trace_ids[0], p.trace_ids[1]))
    level2 = sorted(view.exact_state_pairs(limit=limit * 2, exclude=exclude),
                    key=lambda p: (-abs(p.magnitude or 0.0), p.trace_ids))
    if level2:
        return level2[:limit]
    level3 = sorted(view.divergence_pairs(limit=limit * 2, exclude=exclude),
                    key=lambda p: (-abs(p.magnitude or 0.0), p.trace_ids))
    if level3:
        return level3[:limit]
    return []
