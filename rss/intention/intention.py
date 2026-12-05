"""Intention-to-execution: resource-order relations, relation sets and their posterior.

This module is the mechanism described in §3.3 of the paper, written as a standalone unit so
it can be tested without a language model or a GPU.  Four objects carry the whole design:

``Relation``
    ``ϱ = (p, e_a, e_b)``: "when both events take a token from resource place ``p``, fire
    ``e_a`` before ``e_b``".  An event is a transition *occurrence* ``e = (t, o)``, because
    the same transition fires several times in one schedule and only the occurrence carries
    a position.

``RelationSet``
    ``h = {ϱ_1, ..., ϱ_b}`` with ``1 <= b <= B_h``.  This is the scheduling intention.  Two
    relations on different resources are still coordinated by the set, and the set is what
    the guided channel is given.

``Posterior``
    Per-relation Beta counts ``(α_ϱ, β_ϱ)``.  The paper's original ``w_r(h)`` was defined on
    *exact* relation sets, which cannot work: with ``B_h = 3`` over a few dozen events the
    number of possible sets is combinatorial, so in 48 rounds almost every set is tested
    once, ``|Z| = 1`` and the score is a constant.  Estimating on relations instead lets one
    observation be reused by every set that contains the relation, which is exactly what
    "the intention evolves" needs.  The set score keeps the paper's additive form with a
    length shrink: ``w(h) = |h|^(-1/2) * Σ log(α_ϱ / β_ϱ)``.

``select``
    ``π_r(h) ∝ P_r(h) exp(w_r(h))`` with the paper's ``ε`` mixture.  ``P`` comes from the
    policy's labels; ``w`` comes from the posterior.  The two channels are kept separate on
    purpose: the selection prompt carries retrieved evidence and candidate descriptions
    only, so the same history is not counted twice.

Evidence: ``relation_pool`` turns two verified executions with different makespans into
relation hypotheses.  It never invents a relation that the data does not show; each one is
attached to the route pair that witnessed it, the makespan gap between them and the number
of pairs that support it, so "evidence-grounded" is checkable rather than asserted.

Nothing here touches the simulator.  ``validate`` only checks the four conditions the paper
states, and the docstring of each function says why each one is there.
"""

from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- relation
#: How many relation sets one round may offer, including the abstain option.
DEFAULT_MAX_SETS = 6


@dataclass(frozen=True, order=True)
class Relation:
    """One resource-order preference ``(p, e_a, e_b)``.

    Ordering is enabled so a set can be normalised by sorting: ``{ϱ_1, ϱ_2}`` and
    ``{ϱ_2, ϱ_1}`` must produce the same key, otherwise the same intention would be counted
    as two different ones.
    """

    place: int
    left: Tuple[int, int]          # (transition, occurrence)
    right: Tuple[int, int]

    # ------------------------------------------------------------------ forms
    def key(self) -> str:
        return f"p{int(self.place)}:{self.left[0]}.{self.left[1]}>{self.right[0]}.{self.right[1]}"

    def swap(self) -> "Relation":
        """The same pair in the opposite order.  Revision by reversal uses this."""
        return Relation(int(self.place), tuple(self.right), tuple(self.left))

    def touches(self, other: "Relation") -> bool:
        return bool({self.left, self.right} & {other.left, other.right})

    def render(self, net=None) -> str:
        p = f"P{int(self.place)}"
        if net is not None and getattr(net, "name", None) is not None:
            p = f"{p} of {net.name}"
        return (f"resource {p}: fire T{self.left[0]}[{self.left[1]}] before "
                f"T{self.right[0]}[{self.right[1]}]")

    def to_dict(self) -> dict:
        return {"place": int(self.place), "left": [int(self.left[0]), int(self.left[1])],
                "right": [int(self.right[0]), int(self.right[1])]}

    @classmethod
    def from_dict(cls, d: Mapping) -> "Relation":
        return cls(int(d["place"]), (int(d["left"][0]), int(d["left"][1])),
                   (int(d["right"][0]), int(d["right"][1])))


@dataclass(frozen=True)
class RelationSet:
    """A bounded, de-duplicated set of coordinated relations."""

    relations: Tuple[Relation, ...]

    # ------------------------------------------------------------------ forms
    def __post_init__(self) -> None:
        object.__setattr__(self, "relations", tuple(sorted(set(self.relations))))

    def __len__(self) -> int:
        return len(self.relations)

    def __iter__(self):
        return iter(self.relations)

    def key(self) -> str:
        return "|".join(r.key() for r in self.relations) or "empty"

    def render(self, budget: int = 3, net=None) -> str:
        """Fixed-height text for the guided prompt.

        ``budget`` lines are always emitted, padding with ``(none)`` so the guided block has
        the same length in every round.  A block that grew with the number of relations
        would change the prompt length together with the mechanism, and then the two could
        not be told apart.
        """
        rows = [f"{i + 1}. {r.render(net)}" for i, r in enumerate(self.relations)]
        rows = rows[:max(1, int(budget))]
        while len(rows) < max(1, int(budget)):
            rows.append(f"{len(rows) + 1}. (none)")
        return "\n".join(rows)

    def plus(self, r: Relation) -> "RelationSet":
        return RelationSet(tuple(self.relations) + (r,))

    def minus(self, r: Relation) -> "RelationSet":
        return RelationSet(tuple(x for x in self.relations if x != r))

    def to_dict(self) -> dict:
        return {"relations": [r.to_dict() for r in self.relations], "key": self.key()}

    @classmethod
    def from_dict(cls, d: Mapping) -> "RelationSet":
        return cls(tuple(Relation.from_dict(x) for x in d.get("relations") or []))

    @classmethod
    def of(cls, *relations: Relation) -> "RelationSet":
        return cls(tuple(relations))


# ------------------------------------------------------------------------ validation
def resource_of_transition(net) -> Dict[int, Optional[int]]:
    """Map each transition to the resource place it consumes, if it consumes one.

    A place is a reusable resource exactly when it starts and ends with the same token count
    (``lab.full_schedule.Net.read`` enforces that), so reading ``minus`` is enough and no
    heuristic is involved.  A transition with no resource input returns ``None`` and cannot
    appear in a relation.
    """
    res = set(int(p) for p in getattr(net, "resource_places", []) or [])
    out: Dict[int, Optional[int]] = {}
    minus = net.minus
    for t in range(int(net.n_t)):
        found = [int(p) for p in res if int(minus[p][t]) > 0]
        out[int(t)] = found[0] if len(found) == 1 else None
    return out


def _cycle(relations: Sequence[Relation]) -> Optional[Tuple[Tuple[int, int], ...]]:
    """Return one cycle in the combined precedence graph, or ``None``.

    Two relations may disagree, and a set of three may form ``a -> b -> c -> a``.  Neither
    can be realised by any schedule, so both must be rejected before the set is offered.
    Depth-first search is enough because the graph is tiny (at most ``2 * B_h`` nodes).
    """
    edges: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for r in relations:
        edges.setdefault(r.left, []).append(r.right)
        edges.setdefault(r.right, [])
    state: Dict[Tuple[int, int], int] = {}
    stack: List[Tuple[int, int]] = []

    def walk(node):
        state[node] = 1
        stack.append(node)
        for nxt in edges.get(node, ()):
            if state.get(nxt) == 1:
                return tuple(stack[stack.index(nxt):]) + (nxt,)
            if state.get(nxt, 0) == 0:
                got = walk(nxt)
                if got is not None:
                    return got
        stack.pop()
        state[node] = 2
        return None

    for node in list(edges):
        if state.get(node, 0) == 0:
            got = walk(node)
            if got is not None:
                return got
    return None


def validate(h: RelationSet, net, domain: Optional[Iterable[int]] = None,
             budget: int = 3) -> Tuple[bool, str]:
    """The four checks §3.3 promises, plus the size cap.

    Each one exists because the alternative is an intention that cannot be executed or
    cannot be falsified:

    1. ``|h| <= B_h`` -- an unbounded set stops being a hypothesis and becomes the schedule.
    2. both events differ -- ``(t, o)`` before itself is a tautology, not a claim.
    3. both events take a token from the stated place -- otherwise "resource p" is a label
       the data does not support.
    4. every event lies in the supplied event domain -- a relation about an event the domain
       does not contain cannot be evaluated this round.
    5. the combined order is acyclic -- a cycle is unsatisfiable, so a zero realisation rate
       would measure the set rather than the scheduling.
    """
    if len(h) == 0:
        return False, "empty relation set"
    if len(h) > max(1, int(budget)):
        return False, f"{len(h)} relations exceeds B_h={budget}"
    res = resource_of_transition(net)
    allowed = None if domain is None else {int(x) for x in domain}
    for r in h:
        if r.left == r.right:
            return False, f"{r.key()}: an event cannot precede itself"
        for e in (r.left, r.right):
            got = res.get(int(e[0]))
            if got is None:
                return False, f"{r.key()}: T{e[0]} consumes no single resource token"
            if int(got) != int(r.place):
                return False, (f"{r.key()}: T{e[0]} consumes P{got}, "
                               f"not P{r.place}")
            if allowed is not None and int(e[0]) not in allowed:
                return False, f"{r.key()}: T{e[0]} is outside the event domain"
    cyc = _cycle(tuple(h))
    if cyc is not None:
        return False, "cyclic order: " + " -> ".join(f"T{e[0]}[{e[1]}]" for e in cyc)
    return True, "ok"


# -------------------------------------------------------------------------- evidence
def _positions(actions: Sequence[int]) -> Dict[Tuple[int, int], int]:
    """``(transition, occurrence) -> position`` for one execution."""
    out: Dict[Tuple[int, int], int] = {}
    seen: Dict[int, int] = {}
    for k, t in enumerate(actions):
        t = int(t)
        o = seen.get(t, 0)
        out[(t, o)] = int(k)
        seen[t] = o + 1
    return out


def relation_pool(routes: Mapping[str, object], net, *, max_pairs: int = 8,
                  delta_min: float = 0.05, sigma: float = 1.0,
                  max_relations: int = 24) -> List[dict]:
    """Extract relations from verified executions whose makespans differ.

    The comparison is non-parametric and bounded: every pair of executions whose makespans
differ by at least ``delta_min * sigma`` is a piece of evidence, and the widest gaps are read
first.  A relation is emitted for every event pair that the two executions order differently
while both events take a token from the same resource.  The direction follows the cheaper
execution of the pair, which is the only defensible direction: preferring the order the
cheap execution used is the hypothesis, and the gap is the evidence.

    Ranking by gap, rather than comparing the best route with the next few, matters more than
    it looks.  On a real run the eight next-best routes were all within two time units of the
    best and agreed with it on every shared resource, while the executions that disagreed sat
    fourteen units away; the pool came back empty for seven rounds even though the executions
    plainly disagreed.  Widest-first finds them at a bounded cost.

    Returns a list of dicts, richest first, each carrying the witnessing route pair so a
    reviewer can go back to the two executions.
    """
    items = [(str(k), v) for k, v in routes.items()]
    if len(items) < 2:
        return []
    items.sort(key=lambda kv: (float(kv[1].J), kv[0]))
    res = resource_of_transition(net)
    gap_floor = float(delta_min) * float(sigma)
    # Widest gaps first, across every pair, bounded by a heap so a run with hundreds of
    # verified routes costs a bounded amount of work per round.
    budget = 4 * max(1, int(max_pairs))
    cand = heapq.nlargest(
        budget,
        ((float(items[j][1].J) - float(items[i][1].J), i, j)
         for i in range(len(items)) for j in range(i + 1, len(items))
         if float(items[j][1].J) - float(items[i][1].J) >= gap_floor))
    cand = [c for c in cand if c[0] > 0.0]
    cand.sort(key=lambda c: (-c[0], c[1], c[2]))
    pos_cache: Dict[int, Dict[Tuple[int, int], int]] = {}
    group_cache: Dict[int, Dict[int, List[Tuple[int, int]]]] = {}

    def positions(idx: int) -> Dict[Tuple[int, int], int]:
        if idx not in pos_cache:
            pos_cache[idx] = _positions(items[idx][1].actions)
        return pos_cache[idx]

    def groups(idx: int) -> Dict[int, List[Tuple[int, int]]]:
        if idx not in group_cache:
            out: Dict[int, List[Tuple[int, int]]] = {}
            for e in positions(idx):
                p = res.get(e[0])
                if p is not None:
                    out.setdefault(int(p), []).append(e)
            group_cache[idx] = out
        return group_cache[idx]

    seen: Dict[str, dict] = {}
    for gap, i, j in cand:
        cheap_id, other_id = items[i][0], items[j][0]
        pos_cheap, pos_other = positions(i), positions(j)
        for place, events in groups(i).items():
            live = [e for e in events if e in pos_other]
            for a, e1 in enumerate(live):
                for e2 in live[a + 1:]:
                    if pos_cheap[e1] > pos_cheap[e2]:
                        e1, e2 = e2, e1
                    o1, o2 = pos_other[e1], pos_other[e2]
                    if not (o2 < o1):
                        continue
                    rel = Relation(int(place), e1, e2)
                    k = rel.key()
                    entry = seen.get(k)
                    if entry is None:
                        seen[k] = {"relation": rel, "support": 1, "delta_ms": gap,
                                   "cheap": cheap_id, "expensive": other_id,
                                   "evidence": [(cheap_id, other_id)]}
                    else:
                        entry["support"] += 1
                        entry["delta_ms"] = max(entry["delta_ms"], gap)
                        entry["evidence"].append((cheap_id, other_id))
    out = list(seen.values())
    out.sort(key=lambda d: (-int(d["support"]), -float(d["delta_ms"]), d["relation"].key()))
    return out[:max(1, int(max_relations))]


def anchored_relation_pool(
        completions: Sequence[Tuple[str, float, Sequence[int]]], net, *,
        max_pairs: int = 8, max_relations: int = 24) -> List[dict]:
    """Extract order contrasts from one exact timed state's verified completions.

    Each input gives a trace ID, remaining cost from the queried state, and its
    firing suffix. The caller verifies the common state and the completions.
    Occurrences are zero-based within each suffix, independent of its past prefix.
    The result uses the ``relation_pool`` record format, with ``delta_ms`` measured
    in remaining-cost units and evidence listing the cheaper trace first.
    """
    if max_pairs <= 0 or max_relations <= 0:
        return []
    ranked = sorted((float(cost), str(trace_id), tuple(map(int, actions)))
                    for trace_id, cost, actions in completions)
    best_by_suffix = {}
    for cost, trace_id, actions in ranked:
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("verified remaining costs must be finite and non-negative")
        best_by_suffix.setdefault(actions, (cost, trace_id, actions))
    items = list(best_by_suffix.values())
    pairs = heapq.nsmallest(max_pairs, (
        (items[i][0] - items[j][0], i, j)
        for i, j in combinations(range(len(items)), 2)
        if items[i][0] < items[j][0]
    ))
    if not pairs:
        return []

    positions = [_positions(actions) for _, _, actions in items]
    places = sorted(set(map(int, net.resource_places)))
    relations: Dict[Relation, dict] = {}
    for neg_gap, i, j in pairs:
        cheaper = positions[i]
        costlier = positions[j]
        witness = (items[i][1], items[j][1])
        for place in places:
            events = [event for event in cheaper if event in costlier
                      and net.minus[place][event[0]] > 0]
            for before, after in combinations(events, 2):
                if costlier[before] < costlier[after]:
                    continue
                relation = Relation(place, before, after)
                entry = relations.setdefault(relation, {
                    "relation": relation, "support": 0, "delta_ms": -neg_gap,
                    "cheap": witness[0], "expensive": witness[1], "evidence": [],
                })
                entry["support"] += 1
                entry["evidence"].append(witness)
    return sorted(relations.values(), key=lambda row: (
        -row["support"], -row["delta_ms"], row["relation"].key()
    ))[:max_relations]


@dataclass
class Candidate:
    """A relation set offered to the selector, with the model prior attached later."""

    relation_set: Optional[RelationSet]      # ``None`` is the abstain option
    kind: str                                # single | pair | triple | extend | prune | flip | abstain
    prior: float = 0.0
    bonus: float = 0.0
    prob: float = 0.0

    def render(self) -> str:
        if self.relation_set is None:
            return "no intention this round (explore without an order preference)"
        return "; ".join(r.render() for r in self.relation_set)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "prior": float(self.prior),
                "bonus": float(self.bonus), "prob": float(self.prob),
                "relations": (self.relation_set.to_dict()
                              if self.relation_set is not None else None)}


def candidates(pool: Sequence[dict], current: Optional[RelationSet] = None, *,
               budget: int = 3, max_sets: int = DEFAULT_MAX_SETS, net=None,
               domain: Optional[Iterable[int]] = None,
               allow_abstain: bool = True) -> List[Candidate]:
    """Build a fixed-size candidate menu from the evidence pool.

    The menu is what the paper calls ``H_r``: it must be small enough to fit the label
    budget and must contain both an extension and a revision of the current intention,
    otherwise "the model proposes new hypotheses or revises existing ones" has no way to
    happen.  Every set goes through :func:`validate`; an invalid one is dropped rather than
    repaired, because a repaired set is no longer the model's hypothesis.
    """
    ranked = [d["relation"] for d in pool]
    out: List[Candidate] = []
    keys = set()

    def add(h, kind):
        if h is None or len(h) == 0:
            return
        k = h.key()
        if k in keys:
            return
        ok, _ = validate(h, net, domain, budget) if net is not None else (True, "ok")
        if not ok:
            return
        keys.add(k)
        out.append(Candidate(h, kind))

    if ranked:
        add(RelationSet.of(ranked[0]), "single")
        if len(ranked) >= 2:
            add(RelationSet.of(*ranked[:2]), "pair")
        if len(ranked) >= 3:
            add(RelationSet.of(*ranked[:3]), "triple")
        if current is not None and len(current) > 0:
            add(current.plus(ranked[0]), "extend")
            if len(current) > 1:
                weakest = current.relations[-1]
                add(current.minus(weakest), "prune")
            add(current.plus(ranked[0]).minus(current.relations[0]), "swap")
            add(RelationSet(tuple(current.relations[:-1]) + (current.relations[-1].swap(),)),
                "flip")
    out = out[:max(1, int(max_sets))]
    if allow_abstain:
        out.append(Candidate(None, "abstain"))
    return out


# ------------------------------------------------------------------------- posterior
class AnchoredPosterior:
    """Recent signed feedback for exact relation sets at one timed state."""

    def __init__(self, *, fb_window: int = 8, fb_prior: float = 2.0) -> None:
        if fb_window < 1 or not math.isfinite(fb_prior) or fb_prior <= 0:
            raise ValueError("anchored feedback requires a positive window and prior")
        self.fb_window = int(fb_window)
        self.fb_prior = float(fb_prior)
        self._history: Dict[str, List[Tuple[int, float]]] = {}

    def score(self, h: Optional[RelationSet]) -> float:
        if not h:
            return 0.0
        return self._score(h.key())

    def _score(self, key: str) -> float:
        values = self._history.get(key, [])
        return sum(score for _, score in values) / (self.fb_prior + len(values))

    def _record(self, key: str, z: float, round_idx: int) -> bool:
        if not math.isfinite(z) or not -1.0 <= z <= 1.0:
            raise ValueError("anchored feedback must be finite and in [-1, 1]")
        observation = (int(round_idx), float(z))
        history = self._history.setdefault(key, [])
        if history and observation[0] <= history[-1][0]:
            if observation == history[-1]:
                return False
            raise ValueError("anchored feedback rounds must increase within a relation set")
        history.append(observation)
        del history[:-self.fb_window]
        return True

    def update(self, h: Optional[RelationSet], z: Optional[float], round_idx: int) -> dict:
        """Credit the tested set once after a paired comparison."""
        if not h or z is None:
            return {"updated": 0}
        return {"updated": int(self._record(h.key(), z, round_idx))}

    def rows(self) -> List[dict]:
        return [{"key": key, "score": self._score(key), "n_feedback": len(history),
                 "last_round": history[-1][0]}
                for key, history in sorted(self._history.items())]

    def state(self) -> dict:
        return {"fb_window": self.fb_window, "fb_prior": self.fb_prior,
                "history": {key: [list(observation) for observation in history]
                            for key, history in self._history.items()}}

    @classmethod
    def load_state(cls, state: Mapping) -> "AnchoredPosterior":
        posterior = cls(fb_window=int(state["fb_window"]), fb_prior=float(state["fb_prior"]))
        for key, history in state["history"].items():
            for round_idx, score in history:
                posterior._record(str(key), float(score), int(round_idx))
        return posterior


class Posterior:
    """Per-relation Beta counts with a rolling window of feedback.

    ``α`` and ``β`` are stored as a base plus a list of increments, and the list is cut to
    ``fb_window`` entries, so ``w`` follows the paper's "retains the most recent ``H_fb``
    feedback scores" without losing the ability to audit older rounds.  ``fb_prior`` is the
    prior strength ``ν``: the base is ``ν/2`` on each side, so the default ``ν = 2`` gives
    ``α = β = 1`` and ``log(α/β) = 0`` before any evidence arrives.
    """

    def __init__(self, *, fb_window: int = 8, fb_prior: float = 2.0,
                 prior: Optional[Mapping[str, Tuple[float, float]]] = None) -> None:
        self.fb_window = max(1, int(fb_window))
        self.base = max(0.5, float(fb_prior) / 2.0)
        self.hist: Dict[str, List[List[float]]] = {}
        self.counts: Dict[str, int] = {}
        self.full: Dict[str, List[float]] = {}
        self.last_round: Dict[str, int] = {}
        self._prior = {str(k): (float(v[0]), float(v[1]))
                       for k, v in (prior or {}).items()}

    # ------------------------------------------------------------------ maths
    def _base(self, key: str) -> Tuple[float, float]:
        if key in self._prior:
            a, b = self._prior[key]
            return max(1e-6, a), max(1e-6, b)
        return self.base, self.base

    def ab(self, key: str) -> Tuple[float, float]:
        """Effective ``(α, β)`` inside the window."""
        a0, b0 = self._base(key)
        a, b = a0, b0
        for _, da, db in self.hist.get(key, ()):
            a += da
            b += db
        return a, b

    def ab_full(self, key: str) -> Tuple[float, float]:
        """Effective ``(α, β)`` over every round, for the appendix table."""
        a0, b0 = self._base(key)
        full = self.full.get(key)
        if full is None:
            return self.ab(key)
        return a0 + full[0], b0 + full[1]

    def score(self, h: RelationSet) -> float:
        """``w(h) = |h|^{-1/2} * Σ log(α/β)``, the paper's score with relation credit."""
        if h is None or len(h) == 0:
            return 0.0
        total = 0.0
        for r in h:
            a, b = self.ab(r.key())
            total += math.log(a / b)
        return total / math.sqrt(len(h))

    def interval(self, h: RelationSet) -> Tuple[float, float]:
        """Approximate 95% interval of ``w(h)`` for reporting, not for selection.

        ``Var(log α/β)`` is about ``1/α + 1/β`` for a Beta posterior, so the set interval is
        the sum of those variances scaled by the same length shrink.  It is an
        approximation and is labelled as one in the report.
        """
        if h is None or len(h) == 0:
            return 0.0, 0.0
        var = 0.0
        for r in h:
            a, b = self.ab(r.key())
            var += 1.0 / a + 1.0 / b
        half = 1.96 * math.sqrt(max(var, 1e-12)) / math.sqrt(len(h))
        mid = self.score(h)
        return mid - half, mid + half

    # ------------------------------------------------------------------ update
    def update(self, h: RelationSet, per_relation: Mapping[str, Tuple[int, int]],
               delta_bar: float, round_idx: int) -> dict:
        """One round of evidence, credited to each relation that was actually executable.

        ``per_relation[key] = (applicable, fulfilled)`` counts the guided executions in
        which both events appeared and, among those, the ones that fired in the stated
        order.  A relation that never applied receives nothing -- neither credit nor blame
        -- which is the whole point of the ``applicable`` denominator: an event that did not
        occur is not evidence against the order.

        The round's credit is the realisation rate ``χ = fulfilled / applicable`` scaled by
        the signed improvement, so a relation only gains mass when it was both executed as
        stated *and* the round went better.
        """
        if h is None or len(h) == 0:
            return {"updated": 0, "reason": "no intention"}
        pos = max(0.0, float(delta_bar))
        neg = max(0.0, -float(delta_bar))
        touched = 0
        for r in h:
            k = r.key()
            app, ful = (int(per_relation.get(k, (0, 0))[0]),
                        int(per_relation.get(k, (0, 0))[1]))
            self.counts[k] = self.counts.get(k, 0) + (1 if app else 0)
            self.last_round[k] = int(round_idx)
            if app <= 0:
                continue
            rate = float(ful) / float(app)
            da = rate * pos
            # A worse round is evidence against the order no matter how faithfully it was
            # followed: the earlier rule scaled the negative branch by ``1 - rate`` too, so
            # an intention that was executed exactly and still lost received no blame at
            # all -- the one case where a hypothesis is most clearly wrong.
            db = neg
            if da == 0.0 and db == 0.0:
                continue
            self.hist.setdefault(k, []).append([int(round_idx), da, db])
            self.hist[k] = self.hist[k][-self.fb_window:]
            full = self.full.setdefault(k, [0.0, 0.0])
            full[0] += da
            full[1] += db
            touched += 1
        return {"updated": touched, "delta_bar": float(delta_bar),
                "relations": len(h)}

    # ------------------------------------------------------------------- state
    def state(self) -> dict:
        return {"fb_window": self.fb_window, "fb_prior": self.base * 2.0,
                "hist": self.hist, "counts": self.counts, "full": self.full,
                "last_round": self.last_round,
                "prior": {k: list(v) for k, v in self._prior.items()}}

    @classmethod
    def load_state(cls, d: Mapping) -> "Posterior":
        out = cls(fb_window=int(d.get("fb_window") or 8),
                  fb_prior=float(d.get("fb_prior") or 2.0),
                  prior={k: tuple(v) for k, v in (d.get("prior") or {}).items()})
        out.hist = {str(k): [[float(x) for x in row] for row in v]
                    for k, v in (d.get("hist") or {}).items()}
        out.counts = {str(k): int(v) for k, v in (d.get("counts") or {}).items()}
        out.full = {str(k): [float(x) for x in v] for k, v in (d.get("full") or {}).items()}
        out.last_round = {str(k): int(v) for k, v in (d.get("last_round") or {}).items()}
        return out

    def rows(self) -> List[dict]:
        """One row per relation ever scored, for the appendix table."""
        out = []
        keys = set(self.counts) | set(self.hist) | set(self.full) | set(self._prior)
        for k in sorted(keys):
            a, b = self.ab(k)
            fa, fb = self.ab_full(k)
            out.append({"key": k, "alpha": a, "beta": b,
                        "alpha_full": fa, "beta_full": fb,
                        "n_applicable": self.counts.get(k, 0),
                        "score": math.log(a / b),
                        "mean": a / (a + b),
                        "last_round": self.last_round.get(k, 0)})
        return out


# ------------------------------------------------------------------------- selection
def select(cands: Sequence[Candidate], posterior: Posterior, rng, *,
           epsilon: float = 0.1, round_idx: int = 0) -> dict:
    """Sample one candidate under ``π ∝ P exp(w)`` with the paper's ε mixture.

    ``P`` must already be on ``cands`` (the caller attaches it), and ``w`` is the posterior
    score.  The abstain option carries ``w = 0``, so it is neither rewarded nor punished by
    history: abstaining is a decision about this round's evidence, not a claim about an
    order.
    """
    if not cands:
        raise ValueError("select needs at least one candidate")
    bonus = []
    raw = []
    for c in cands:
        w = posterior.score(c.relation_set) if c.relation_set is not None else 0.0
        c.bonus = float(w)
        bonus.append(float(w))
        raw.append(max(1e-12, float(c.prior)) * math.exp(min(50.0, max(-50.0, w))))
    total = sum(raw)
    mix = [r / total for r in raw]
    n = len(cands)
    # ``ε = 1`` is allowed on purpose: the smoke test uses it to check that the mixture
    # really is the convex combination the paper writes, with no hidden floor.
    eps = min(1.0, max(0.0, float(epsilon)))
    pi = [(1.0 - eps) * m + eps / n for m in mix]
    s = sum(pi)
    pi = [x / s for x in pi]
    idx = int(rng.choice(n, p=pi)) if hasattr(rng, "choice") else _np_choice(rng, pi)
    for c, p in zip(cands, pi):
        c.prob = float(p)
    return {"index": idx, "candidate": cands[idx], "probs": pi, "bonus": bonus,
            "logp": math.log(max(pi[idx], 1e-12)), "prior": [c.prior for c in cands],
            "round": int(round_idx)}


def _np_choice(rng, pi):
    import numpy as np
    return int(np.random.default_rng(int(rng)).choice(len(pi), p=pi))


# ---------------------------------------------------------------------- rendering
def render_menu(cands: Sequence[Candidate], labels: str = "ABCDEFGHIJKLMNOP") -> str:
    rows = [f"{labels[i]}) {c.render()}" for i, c in enumerate(cands)]
    return "\n".join(rows)


def relation_evidence(rows: Sequence[dict], h: RelationSet) -> Dict[str, Tuple[int, int]]:
    """``(applicable, fulfilled)`` per relation for a batch of executed plans.

    A relation is applicable in one execution when *both* its occurrences are present; it is
    fulfilled when the left one comes first.  Missing occurrences yield no observation at
    all, which is the correction §3.2 asks for: treating "the event never happened" as "the
    order was violated" would blame the intention for the plan's own shape.
    """
    out: Dict[str, Tuple[int, int]] = {r.key(): (0, 0) for r in h}
    for row in rows:
        actions = [int(t) for t in (row.get("actual") or row.get("plan") or [])]
        if not actions:
            continue
        pos = _positions(actions)
        for r in h:
            k = r.key()
            a = pos.get(r.left)
            b = pos.get(r.right)
            app, ful = out[k]
            if a is None or b is None:
                continue
            out[k] = (app + 1, ful + (1 if a < b else 0))
    return out


def realization(rows: Sequence[dict], h: RelationSet) -> dict:
    """``f`` under the applicable denominator, plus the old denominator for comparison.

    ``f_old`` uses ``|G| * |h|`` as the denominator, which is what the paper currently
    prints.  Reporting both is what lets the appendix show the correction is a correction
    and not a coincidence.
    """
    per = relation_evidence(rows, h)
    app = sum(v[0] for v in per.values())
    ful = sum(v[1] for v in per.values())
    denom_old = max(1, len(rows) * max(1, len(h)))
    return {"applicable": app, "fulfilled": ful,
            "f": (ful / app if app else None),
            "f_old": ful / denom_old,
            "unevaluable": app == 0,
            "per_relation": per}


# ------------------------------------------------------------------------- helpers
def dump_state(posterior: Posterior, path: str) -> None:
    with open(path, "w") as f:
        json.dump(posterior.state(), f, indent=1)


def load_posterior(path: str, *, fb_window: int = 8, fb_prior: float = 2.0) -> Posterior:
    try:
        with open(path) as f:
            return Posterior.load_state(json.load(f))
    except (OSError, ValueError, KeyError):
        return Posterior(fb_window=fb_window, fb_prior=fb_prior)


__all__ = ["Relation", "RelationSet", "Candidate", "Posterior", "AnchoredPosterior",
           "DEFAULT_MAX_SETS",
           "resource_of_transition", "validate", "relation_pool", "anchored_relation_pool",
           "candidates", "select",
           "render_menu", "relation_evidence", "realization", "dump_state",
           "load_posterior"]
