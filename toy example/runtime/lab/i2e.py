"""Occurrence-level resource intentions and paired execution feedback for RSS."""

from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from itertools import combinations
from typing import Sequence

import numpy as np

from .hypothesis import contended_resources


Event = tuple[int, int]


@dataclass(frozen=True, order=True)
class Relation:
    resource: int
    before: Event
    after: Event

    def reverse(self) -> Relation:
        return Relation(self.resource, self.after, self.before)

    def render(self) -> str:
        early, late = self.before, self.after
        return f"P{self.resource}: T{early[0]}#{early[1]} before T{late[0]}#{late[1]}"

    def to_dict(self) -> dict:
        return {"resource": self.resource, "before": list(self.before), "after": list(self.after)}


Intention = tuple[Relation, ...]


@dataclass(frozen=True)
class EvidenceComparison:
    """Comparable verified executions, ordered by the cost of the compared segments.

    Full firing sequences preserve global occurrence indices. Starts and optional
    stops select the segment on each execution that actually supplies evidence.
    """

    better: Sequence[int]
    other: Sequence[int]
    start: int = 0
    other_start: int | None = None
    gap: float = 1.0
    stop: int | None = None
    other_stop: int | None = None


def _positions(actions: Sequence[int]) -> dict[Event, int]:
    occurrence: dict[int, int] = defaultdict(int)
    positions = {}
    for index, action in enumerate(actions):
        transition = int(action)
        positions[(transition, occurrence[transition])] = index
        occurrence[transition] += 1
    return positions


def _acyclic(relations: Sequence[Relation]) -> bool:
    predecessors: dict[Event, set[Event]] = defaultdict(set)
    occurrences: dict[int, set[Event]] = defaultdict(set)
    for relation in relations:
        predecessors[relation.after].add(relation.before)
        for event in (relation.before, relation.after):
            occurrences[event[0]].add(event)
    # Occurrences of the same transition already have a fixed relative order.
    for events in occurrences.values():
        ordered = sorted(events)
        for early, late in zip(ordered, ordered[1:]):
            predecessors[late].add(early)
    try:
        tuple(TopologicalSorter(predecessors).static_order())
    except CycleError:
        return False
    return True


def _contrasts(resources, comparison: EvidenceComparison) -> tuple[Relation, ...]:
    good = _positions(comparison.better)
    bad = _positions(comparison.other)
    good_end = len(comparison.better) if comparison.stop is None else comparison.stop
    bad_start = comparison.start if comparison.other_start is None else comparison.other_start
    bad_end = len(comparison.other) if comparison.other_stop is None else comparison.other_stop
    shared = [event for event in good.keys() & bad.keys()
              if comparison.start <= good[event] < good_end and bad_start <= bad[event] < bad_end]
    shared.sort(key=good.__getitem__)
    result = []
    for resource, transitions in resources.items():
        resource_events = [event for event in shared if event[0] in transitions]
        for before, after in combinations(resource_events, 2):
            if bad[before] > bad[after]:
                result.append(Relation(resource, before, after))
    return tuple(sorted(result, key=lambda rel: (good[rel.before], good[rel.after], rel)))


def render_intention(intention: Intention) -> str:
    return "; ".join(relation.render() for relation in intention) if intention else "Abstain"


@dataclass(frozen=True)
class IntentionDomain:
    """A bounded set of resource/event orders grounded in recorded comparisons."""

    relations: tuple[Relation, ...]
    preferred_sets: tuple[Intention, ...]
    maximum_relations: int = 3

    @classmethod
    def from_evidence(cls, net, comparisons: Sequence[EvidenceComparison], *,
                      maximum_relations: int = 3, relation_limit: int = 24,
                      retained: Sequence[Intention] = ()) -> IntentionDomain:
        if maximum_relations < 1 or relation_limit < 2:
            raise ValueError("intention size must be positive and the domain must fit both orders")
        resources = {int(resource): set(transitions)
                     for resource, transitions in contended_resources(net).items()}
        priority: dict[Relation, float] = defaultdict(float)
        groups = []
        for comparison in comparisons:
            if not math.isfinite(comparison.gap) or comparison.gap <= 0:
                continue
            contrasted = _contrasts(resources, comparison)
            if not contrasted:
                continue
            groups.append((comparison.gap, contrasted))
            for rank, relation in enumerate(contrasted):
                priority[relation] += comparison.gap / (rank + 1)
        # Previous tests can contribute valid resource-occurrence references even
        # when this round selected a different replay anchor.
        ranked = []
        for intention in retained:
            for relation in intention:
                consumers = resources.get(relation.resource, set())
                if (relation.before != relation.after
                        and all(event[0] in consumers and event[1] >= 0
                                for event in (relation.before, relation.after))):
                    ranked.append(relation)
        ranked.extend(sorted(priority, key=lambda relation: (-priority[relation], relation)))
        available: dict[Relation, None] = {}
        for relation in ranked:
            if relation in available:
                continue
            if len(available) + 2 > relation_limit:
                break
            available[relation] = None
            available[relation.reverse()] = None
        preferred = tuple(tuple(relation for relation in relations if relation in available)
                          for _, relations in sorted(groups, key=lambda group: -group[0]))
        return cls(tuple(available), preferred, maximum_relations)

    def validate(self, relations: Sequence[Relation]) -> Intention:
        if len(relations) > self.maximum_relations or len(set(relations)) != len(relations):
            raise ValueError("intention exceeds the relation limit or repeats a relation")
        if not set(relations).issubset(self.relations):
            raise ValueError("intention refers to an unevidenced resource order")
        if not _acyclic(relations):
            raise ValueError("intention contains a cycle in its event order")
        return tuple(sorted(relations))

    def render(self) -> str:
        return "\n".join(["0. Finish or abstain"] +
                         [f"{label}. {rel.render()}" for label, rel in enumerate(self.relations, 1)])

    def proposal_allowed(self, prefix: Sequence[int]) -> list[int]:
        """Masked choices for a model-emitted relation set, with zero as a terminator."""
        if not prefix:
            selected = ()
        elif 0 in prefix:
            return [0]
        else:
            selected = self.from_labels(prefix)
        if len(selected) >= self.maximum_relations:
            return [0]
        return [0] + [label for label, relation in enumerate(self.relations, 1)
                      if relation not in selected and _acyclic((*selected, relation))]

    def from_labels(self, labels: Sequence[int]) -> Intention:
        selected = []
        finished = False
        for label in labels:
            if label == 0:
                finished = True
                continue
            if finished or not 1 <= label <= len(self.relations):
                raise ValueError("unexpected intention relation label")
            selected.append(self.relations[label - 1])
        return self.validate(selected)

    def parse(self, text: str, previous: Intention = ()) -> Intention:
        """Parse a structured relation set, abstention, or a revision by relation IDs."""
        proposal = json.loads(text)
        if not isinstance(proposal, dict):
            raise ValueError("intention proposal must be a JSON object")
        if proposal.keys() == {"abstain"} and proposal["abstain"] is True:
            return ()

        def read_ids(labels):
            if not isinstance(labels, list) or any(
                type(label) is not int or not 1 <= label <= len(self.relations) for label in labels
            ):
                raise ValueError("intention relation IDs must belong to the supplied domain")
            relations = [self.relations[label - 1] for label in labels]
            if len(set(relations)) != len(relations):
                raise ValueError("intention proposal repeats a relation ID")
            return relations

        if proposal.keys() == {"relations"}:
            return self.validate(read_ids(proposal["relations"]))
        if not proposal or not proposal.keys() <= {"add", "remove", "reverse"}:
            raise ValueError("expected a relation set or add/remove/reverse edits")
        remove = read_ids(proposal.get("remove", []))
        reverse = read_ids(proposal.get("reverse", []))
        add = read_ids(proposal.get("add", []))
        changed = set(remove) | set(reverse)
        if (not changed.issubset(previous) or set(remove) & set(reverse)
                or not (changed or add)):
            raise ValueError("revision edits must identify an existing relation exactly once")
        return self.validate([rel for rel in previous if rel not in changed]
                             + [rel.reverse() for rel in reverse] + add)

    def candidates(self, previous: Intention = (), limit: int = 7, *,
                   proposed: Intention = ()) -> list[Intention]:
        """Prioritize evidence-backed coordinated orders and recent revisions."""
        if limit < 1:
            raise ValueError("intention menu must include abstention")
        options: list[Intention] = [()]

        def include(candidate):
            if not candidate or len(options) >= limit:
                return
            try:
                option = self.validate(candidate)
            except ValueError:
                return
            if option not in options:
                options.append(option)

        include(proposed)
        include(previous)
        for orders in self.preferred_sets[:2]:
            # Favor a bundle spanning different resources when such orders are observed
            # in the same better execution. Keep their observed orientations.
            by_resource = {}
            for relation in orders:
                by_resource.setdefault(relation.resource, relation)
            coordinated = dict.fromkeys([*by_resource.values(), *orders])
            include(tuple(coordinated)[:self.maximum_relations])
        if previous:
            include(previous[:-1])
            include((*previous[:-1], previous[-1].reverse()))
            for relation in self.relations:
                if relation not in previous and _acyclic((*previous, relation)):
                    include((*previous, relation))
                    break
        for relation in self.relations:
            include((relation,))
            if len(options) == limit:
                break
        return options


def execution_utility(J: float | None, work_scale: float, outcome: str = "completed",
                      replay_ok: bool = True) -> float:
    if not math.isfinite(work_scale) or work_scale <= 0:
        raise ValueError("work scale must be positive and finite")
    if J is None or outcome != "completed" or not replay_ok:
        return 0.0
    if not math.isfinite(J) or J < 0:
        raise ValueError("a verified makespan must be nonnegative and finite")
    return 1.0 + work_scale / (work_scale + J)


def feedback_scale(utilities: Sequence[float], minimum: float = 0.05) -> float:
    if not math.isfinite(minimum) or minimum <= 0:
        raise ValueError("minimum feedback scale must be positive and finite")
    if len(utilities) == 0:
        return float(minimum)
    q1, q3 = np.percentile(utilities, [25, 75])
    return max(float(q3 - q1), float(minimum))


def paired_feedback(guided: Sequence[dict], open_: Sequence[dict], intention: Intention,
                    work_scale: float, delta_scale: float, subgroup_size: int) -> dict:
    """Evaluate fixed paired slots and count realized orders on verified executions."""
    if (subgroup_size <= 1 or len(guided) != len(open_) or not guided
            or len(guided) % subgroup_size):
        raise ValueError("paired channels require equal, nonempty, complete fixed subgroups")
    if not math.isfinite(delta_scale) or delta_scale <= 0:
        raise ValueError("feedback scale must be positive and finite")

    def utilities(rows):
        return [execution_utility(row.get("J"), work_scale, row.get("outcome", ""),
                                  bool(row.get("replay_ok", False))) for row in rows]

    guided_values = utilities(guided)
    open_values = utilities(open_)
    deltas = [max(guided_values[start:start + subgroup_size])
              - max(open_values[start:start + subgroup_size])
              for start in range(0, len(guided), subgroup_size)]
    delta = sum(deltas) / len(deltas)
    normalized = max(-1.0, min(1.0, delta / delta_scale))
    def count_realized(rows, values):
        realized = applicable = 0
        for row, utility in zip(rows, values):
            if not utility:
                continue
            positions = _positions(row.get("actual", row.get("actions", ())))
            for relation in intention:
                if relation.before in positions and relation.after in positions:
                    applicable += 1
                    realized += int(positions[relation.before] < positions[relation.after])
        return realized, applicable

    realized, applicable = count_realized(guided, guided_values) if intention else (0, 0)
    fulfillment = realized / (len(guided) * len(intention)) if intention else None
    open_fulfillment, feedback = None, None
    if fulfillment is not None:
        open_count, _ = count_realized(open_, open_values)
        open_fulfillment = open_count / (len(open_) * len(intention))
        feedback = min(normalized, 0.0) + fulfillment * max(normalized, 0.0)
    return {"delta": delta, "normalized_delta": normalized, "realization": fulfillment,
            "open_realization": open_fulfillment,
            "feedback": feedback, "evaluable": bool(intention and (applicable or delta < 0)),
            "fulfilled": realized, "applicable": applicable, "subgroup_deltas": deltas,
            "guided_utilities": guided_values, "open_utilities": open_values}


class IntentionHistory:
    """Recent execution feedback keyed by the complete canonical relation set."""

    def __init__(self, window: int = 8, prior_n: float = 2.0, explore: float = 0.1):
        if window < 1 or prior_n <= 0 or not 0 <= explore <= 1:
            raise ValueError("invalid intention history or exploration parameters")
        self.window = window
        self.prior_n = prior_n
        self.explore = explore
        self._values: dict[Intention, deque[float]] = {}

    def bonus(self, intention: Intention) -> float:
        values = self._values.get(tuple(sorted(intention)), ())
        return sum(values) / (self.prior_n + len(values))

    def probabilities(self, candidates: Sequence[Intention], logits: Sequence[float]) -> np.ndarray:
        values = np.asarray(logits, dtype=float)
        if not candidates or values.shape != (len(candidates),) or not np.isfinite(values).all():
            raise ValueError("provide one finite selection-label score per candidate")
        values = values + np.asarray([self.bonus(option) for option in candidates])
        posterior = np.exp(values - max(values))
        return (1.0 - self.explore) * posterior / posterior.sum() + self.explore / len(candidates)

    def record(self, intention: Intention, feedback: dict) -> bool:
        if not intention:
            return False
        score = float(feedback["feedback"])
        if not -1.0 <= score <= 1.0:
            raise ValueError("intention feedback must be finite and in [-1, 1]")
        values = self._values.setdefault(tuple(sorted(intention)), deque(maxlen=self.window))
        values.append(score)
        return True

    def state(self) -> list[dict]:
        return [{"relations": [relation.to_dict() for relation in intention], "feedback": list(scores)}
                for intention, scores in self._values.items()]
