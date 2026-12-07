"""Incremental memory over verified firing prefixes and complete timed states."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import inf, isclose, isfinite
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Tuple

from .composition import RouteRef, SegmentRef, content_id, replay_exact, trace_of

if TYPE_CHECKING:
    from .witness import WitnessTrace


@dataclass
class _Node:
    parent: Optional[int]
    action: Optional[int]
    state: tuple
    depth: int
    delta: float
    g: float
    children: Dict[int, int] = field(default_factory=dict)
    child_ids: List[int] = field(default_factory=list)
    D: float = inf
    best_route: Optional[str] = None


@dataclass(frozen=True)
class ReplayRecord:
    node: int
    g: float
    D: float
    cost: float
    segment: SegmentRef
    action: Optional[int] = None
    delta: Optional[float] = None

    def to_dict(self) -> dict:
        return {"node": self.node, "g": self.g, "D": self.D,
                "cost": self.cost, "segment": self.segment.to_dict(),
                "action": self.action, "delta": self.delta}


@dataclass(frozen=True)
class ReplayResult:
    node: int
    mode: str
    budget: int
    inspected: int
    bucket_size: int
    records: Tuple[ReplayRecord, ...]

    def to_dict(self) -> dict:
        return {"node": self.node, "mode": self.mode, "budget": self.budget,
                "inspected": self.inspected, "bucket_size": self.bucket_size,
                "records": [record.to_dict() for record in self.records]}


@dataclass(frozen=True)
class ReplayCandidate:
    actions: Tuple[int, ...]
    parents: Tuple[SegmentRef, ...]
    expected_cost: float


class DynamicReplay:
    """Prefix memory with append-only timed-state buckets and local scan cursors.

    Insert only independently verified completions from one instance. The same
    deterministic firing prefix is stored once, while different prefixes keep
    their own arrival time even if their timed state is identical.
    """

    def __init__(self, instance: str, initial_state: tuple,
                 inspection_limit: int = 8) -> None:
        if inspection_limit < 0:
            raise ValueError("inspection limit must be nonnegative")
        self.instance = instance
        self.inspection_limit = int(inspection_limit)
        self.nodes = [_Node(None, None, initial_state, 0, 0.0, 0.0)]
        self._at = {initial_state: [0]}
        self._routes: Dict[str, RouteRef] = {}
        self._terminals: Dict[str, int] = {}
        self._route_ids: List[str] = []
        self._route_ordinals: Dict[str, int] = {}
        self._content = set()
        self._cursors: Dict[Tuple[int, str], int] = {}

    def insert(self, ref: RouteRef) -> bool:
        trace = ref.trace
        actions = ref.actions
        terminal_cost = float(ref.J)
        if (not actions or trace.outcome != "completed" or trace.J is None
                or not isfinite(terminal_cost) or terminal_cost < 0
                or not isclose(trace.J, terminal_cost, rel_tol=0, abs_tol=1e-6)
                or any(len(column) != len(actions)
                       for column in (trace.deltas, trace.g, trace.states, trace.rs))):
            raise ValueError("dynamic replay requires a complete verified route")

        # Check the reused prefix and every measured clock before mutating the tree.
        steps = []
        path = [0]
        parent = 0
        g = 0.0
        have_prefix = True
        for depth, (action, delta) in enumerate(zip(actions, ref.deltas), 1):
            g += delta
            state = ref.state_at(depth)
            if (not isfinite(delta) or delta < 0
                    or not isclose(g, ref.arrival(depth), rel_tol=0, abs_tol=1e-6)):
                raise ValueError(f"inconsistent elapsed time at firing {depth}")
            steps.append((action, state, delta, g))
            if have_prefix:
                child = self.nodes[parent].children.get(action)
                if child is None:
                    have_prefix = False
                    continue
                node = self.nodes[child]
                if (state != node.state
                        or not isclose(delta, node.delta, rel_tol=0, abs_tol=1e-6)):
                    raise ValueError(f"inconsistent timed state at shared firing {depth}")
                path.append(child)
                parent = child
        if not isclose(g, terminal_cost, rel_tol=0, abs_tol=1e-6):
            raise ValueError("route makespan disagrees with the recorded firing times")
        if len(path) == len(actions) + 1:
            return False
        if ref.route_id in self._routes:
            raise ValueError(f"route ID {ref.route_id!r} already names another order")

        for depth in range(len(path), len(steps) + 1):
            action, state, delta, g = steps[depth - 1]
            child = len(self.nodes)
            self.nodes.append(_Node(parent, action, state, depth, delta, g))
            self.nodes[parent].children[action] = child
            self.nodes[parent].child_ids.append(child)
            self._at.setdefault(state, []).append(child)
            path.append(child)
            parent = child

        self._routes[ref.route_id] = ref
        self._terminals[ref.route_id] = path[-1]
        self._route_ordinals[ref.route_id] = len(self._route_ids)
        self._route_ids.append(ref.route_id)
        self._content.add(content_id(self.instance, actions))
        for node_id in path:
            node = self.nodes[node_id]
            remaining = max(0.0, terminal_cost - node.g)
            if remaining < node.D:
                node.D = remaining
                node.best_route = ref.route_id
        return True

    @property
    def route_count(self) -> int:
        return len(self._route_ids)

    def route_at(self, ordinal: int) -> RouteRef:
        """Access one archived route by its zero-based, stable insertion ordinal."""
        if not 0 <= ordinal < self.route_count:
            raise IndexError(f"unknown route ordinal {ordinal}")
        return self._routes[self._route_ids[ordinal]]

    def route_ordinal(self, route_id: str) -> int:
        return self._route_ordinals[route_id]

    def path_nodes(self, route_id: str) -> List[int]:
        """Return the decision node at each cutoff of one route, starting at the root."""
        path = []
        node_id = self._terminals[route_id]
        while self.nodes[node_id].parent is not None:
            node_id = self.nodes[node_id].parent
            path.append(node_id)
        return path[::-1]

    def state_at(self, node_id: int) -> tuple:
        """Return the complete timed state, including the initial state's clock vector."""
        return self.nodes[node_id].state

    def describe(self, node_id: int) -> dict:
        node = self.nodes[node_id]
        return {"node": node_id, "depth": node.depth, "g": node.g,
                "D": None if node.best_route is None else node.D,
                "child_count": len(node.children), "state_count": len(self._at[node.state]),
                "action": node.action}

    def anchor_segment(self, result: ReplayResult) -> Optional[SegmentRef]:
        """Representative continuation of the anchor's own prefix."""
        node = self.nodes[result.node]
        if node.best_route is None:
            return None
        route = self._routes[node.best_route]
        if node.depth == route.n:
            return None
        return route.segment(node.depth, route.n)

    def query(self, node: int, mode: str, budget: int) -> ReplayResult:
        if not 0 <= node < len(self.nodes):
            raise ValueError(f"unknown replay node {node}")
        if mode not in ("branch", "state"):
            raise ValueError(f"unknown replay mode {mode!r}")
        if not 0 <= budget <= self.inspection_limit:
            raise ValueError(f"replay budget must be in [0, {self.inspection_limit}]")
        anchor = self.nodes[node]
        entries = anchor.child_ids if mode == "branch" else self._at[anchor.state]
        inspected = min(budget, len(entries))
        cursor_key = (node, mode)
        cursor = self._cursors.get(cursor_key, 0)
        records = []
        for offset in range(inspected):
            node_id = entries[(cursor + offset) % len(entries)]
            source = self.nodes[node_id]
            if node_id == node or source.best_route is None:
                continue
            route = self._routes[source.best_route]
            lo = anchor.depth if mode == "branch" else source.depth
            if lo == route.n:
                continue
            if mode == "branch":
                records.append(ReplayRecord(node_id, source.g, source.D,
                                            source.g - anchor.g + source.D,
                                            route.segment(lo, route.n),
                                            source.action, source.delta))
            else:
                records.append(ReplayRecord(node_id, source.g, source.D, source.D,
                                            route.segment(lo, route.n)))
        if inspected:
            # Keep the next absolute index, so candidates appended just after the
            # old last entry are visible before wrapping to the start.
            self._cursors[cursor_key] = cursor % len(entries) + inspected
        return ReplayResult(node, mode, budget, inspected, len(entries), tuple(records))

    def actions(self, segment: SegmentRef) -> List[int]:
        return self._routes[segment.route_id].trace.actions[segment.lo:segment.hi]

    def route(self, segment: SegmentRef) -> RouteRef:
        return self._routes[segment.route_id]

    def render(self, result: ReplayResult, labels: Optional[Mapping[int, str]] = None,
               action_limit: int = 10) -> str:
        anchor = self.nodes[result.node]
        lines = [f"Replay {result.mode} at node {result.node}, depth {anchor.depth}, "
                 f"g={anchor.g:g} ({result.inspected}/{result.bucket_size} inspected)."]
        for record in result.records:
            suffix = self.actions(record.segment)
            head = suffix[:action_limit]
            sequence = " ".join((labels or {}).get(t, f"T{t}") for t in head)
            if len(suffix) > len(head):
                sequence += f" … ({len(suffix)} firings)"
            timing = (f"delta={record.delta:g}, child D={record.D:g}, "
                      if result.mode == "branch" else f"arrival={record.g:g}, ")
            lines.append(f"Node {record.node}, {timing}remaining={record.cost:g}; "
                         f"{record.segment.render()}: {sequence}")
        if not result.records:
            lines.append("No eligible continuation in the inspected records.")
        return "\n".join(lines)

    def reuse_plan(self, result: ReplayResult, record: ReplayRecord) -> Optional[ReplayCandidate]:
        """Materialize one retrieved continuation at the queried prefix."""
        if result.mode not in ("branch", "state") or record not in result.records:
            return None
        anchor = self.nodes[result.node]
        segment = record.segment
        source = self._routes[segment.route_id]
        source_state = source.state_at(segment.lo) if segment.lo else self.nodes[0].state
        if (anchor.best_route is None or anchor.state != source_state or segment.hi != source.n
                or (result.mode == "branch" and self.nodes[record.node].parent != result.node)):
            return None
        parents = (segment,)
        if anchor.depth:
            prefix = self._routes[anchor.best_route].segment(0, anchor.depth)
            parents = (prefix, segment)
        actions = tuple(action for parent in parents for action in self.actions(parent))
        return ReplayCandidate(actions, parents, anchor.g + source.remaining(segment.lo))

    def candidate(self, result: ReplayResult, record: ReplayRecord) -> Optional[ReplayCandidate]:
        """Return one novel directly reusable exact-state splice."""
        if result.mode != "state":
            return None
        plan = self.reuse_plan(result, record)
        if plan is None or content_id(self.instance, plan.actions) in self._content:
            return None
        return plan

    def matches_suffix(self, result: ReplayResult, record: ReplayRecord,
                       trace: WitnessTrace) -> bool:
        """Check whether a verified execution uses this suffix at its required timed state."""
        if trace.outcome != "completed" or trace.J is None or record not in result.records:
            return False
        tail = self.actions(record.segment)
        depth = len(trace.actions) - len(tail)
        if depth < 0 or list(trace.actions[depth:]) != tail:
            return False
        actual_state = trace.state_key(depth) if depth else self.nodes[0].state
        return self.state_at(result.node) == actual_state

    def verify_candidate(self, candidate: ReplayCandidate, pn, H: int,
                         work_total: float = 1.0) -> dict:
        """Run the exact concatenated order from the initial TPN state."""
        out = {"ok": False, "reason": "", "J": None, "actions": list(candidate.actions),
               "parents": [parent.to_dict() for parent in candidate.parents],
               "replay": None, "trace": None}
        if len(candidate.actions) != H:
            out["reason"] = f"composed order has {len(candidate.actions)} firings, expected {H}"
            return out
        replay = replay_exact(pn, candidate.actions)
        out["replay"] = replay
        if replay["problems"]:
            out["reason"] = replay["problems"][0]
            return out
        if replay["J"] is None or not isclose(replay["J"], candidate.expected_cost,
                                              rel_tol=0, abs_tol=1e-6):
            out["reason"] = "strict replay disagrees with the state-matched makespan"
            return out
        out.update(ok=True, J=float(replay["J"]),
                   trace=trace_of(self.instance, replay, work_total=work_total))
        return out
