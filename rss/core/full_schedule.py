"""Whole-schedule proposals: the plan language, the live set, and the decoder.

The previous proposal was an opening plan of eight firings.  That is not enough: the
three instances need 36, 64 and 84 firings to finish, so eight firings decide a small
part of the schedule, and the credit assigned to those eight steps is contaminated by
whatever the policy happens to do afterwards.  This module replaces the object being
proposed with a *complete event-priority sequence* -- one transition id per firing,
covering every lot -- and adds the two facts that make such a plan meaningful.

**Fact 1 (representation).**  Every physically feasible schedule can be written as a
plan and decoded back to itself.  After dropping the reusable-resource arcs, each
transition moves exactly one job token from one job place to its successor, so a plan is
a set of per-lot route traversals interleaved in some order.  Feeding a verified action
sequence to :func:`decode` therefore reproduces it exactly: at every step the earliest
still-pending event is legal and its successor keeps a suffix that still reaches the
goal.  This holds by construction, not because a model was trained well.

**Fact 2 (shielding).**  On these three nets the set of markings that can still reach
the goal can be enumerated offline.  Firing only into that set removes transitions that
provably lead to a dead end while keeping *every* feasible schedule, because any
complete feasible path never leaves the set.  The level function
``PHI(M) = sum_p d(p) M[p]`` increases by exactly one per firing, so a walk inside the set
cannot loop and reaches the goal within ``H`` firings.

Both facts carry assumptions, and the assumptions are asserted here rather than assumed:
the job-token flow, the levels, the resource classification and the time semantics are
all checked at load, and a net that violates one is rejected instead of silently
mis-compiled.
"""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


class StructureError(RuntimeError):
    """The net does not satisfy the conditions the plan language relies on."""


# --------------------------------------------------------------------------- net
@dataclass
class Net:
    """The static structure a whole-schedule plan needs."""
    name: str
    n_p: int
    n_t: int
    start: np.ndarray                  # (P,) int
    goal: np.ndarray                   # (P,) int
    minus: np.ndarray                  # (P, T) int
    plus: np.ndarray                   # (P, T) int
    op_time: np.ndarray                # (P,) int
    resource_places: List[int] = field(default_factory=list)
    job_places: List[int] = field(default_factory=list)
    level: Dict[int, int] = field(default_factory=dict)
    #: every depth at which a job place can be reached; more than one entry
    #: means the job has alternative routes
    levels: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    flexible: bool = False             # a job may take more than one route
    H: int = 0                         # firings needed by a complete schedule
    H_max: int = 0                     # longest route: H == H_max when fixed
    n_resources: int = 0
    n_lots: int = 0
    fingerprint: str = ""
    checks: Dict[str, object] = field(default_factory=dict)

    # ---------------------------------------------------------------- properties
    @property
    def delta(self) -> np.ndarray:
        return self.plus - self.minus

    def phi(self, M: Sequence[int]) -> int:
        """``sum_p d(p) M[p]`` -- grows by one on every firing."""
        return int(sum(self.level.get(p, 0) * int(M[p]) for p in self.job_places))

    def marking_key(self, M: Sequence[int]) -> Tuple[int, ...]:
        return tuple(int(x) for x in M)

    # ------------------------------------------------------------------- loading
    @classmethod
    def read(cls, name: str) -> "Net":
        """Read one instance through the simulator's own parser.

        The matrices are taken from ``core.Sim(name).pn`` so that the compile and the
        simulator can never disagree about the net.  Everything after that is asserted:
        this function refuses to return a net whose structure does not match what the
        plan language and the shielding guarantee require.
        """
        from rss.core.sim import Sim                      # local import: torch is loaded there

        pn = Sim(name).pn
        start = np.asarray(pn.StartM).ravel().astype(np.int64)
        goal = np.asarray(pn.GoalM).ravel().astype(np.int64)
        minus = np.asarray(pn.LMINUS).astype(np.int64)
        plus = np.asarray(pn.LPLUS).astype(np.int64)
        op_time = np.asarray(pn.operationTimes).ravel().astype(np.int64)
        n_p, n_t = int(pn.N_P), int(pn.N_T)
        if minus.shape != (n_p, n_t) or plus.shape != (n_p, n_t):
            raise StructureError(f"{name}: matrix shape {minus.shape} != ({n_p},{n_t})")

        # A place is a reusable resource exactly when it starts and ends with the same
        # non-zero token count -- the parser's own rule (PN.py:94-108).  Guessing from
        # the index order instead misclassifies places such as p14 in ChenFig5_77.
        res = [p for p in range(n_p)
               if start[p] != 0 and goal[p] != 0 and start[p] == goal[p]]
        job = [p for p in range(n_p) if p not in set(res)]
        if len(res) != int(pn.N_P_R):
            raise StructureError(f"{name}: resource places {len(res)} != N_P_R {pn.N_P_R}")

        net = cls(name=name, n_p=n_p, n_t=n_t, start=start, goal=goal, minus=minus,
                  plus=plus, op_time=op_time, resource_places=res, job_places=job)

        # Assertion 1: after dropping resource arcs, every transition moves exactly one
        # job token, one in and one out.  Without this a "plan" is not a set of route
        # traversals and Fact 1 does not follow.
        d = net.delta
        inc = (d[job, :] > 0).sum(axis=0)
        dec = (d[job, :] < 0).sum(axis=0)
        bad = [t for t in range(n_t) if inc[t] != 1 or dec[t] != 1]
        if bad:
            raise StructureError(f"{name}: transitions {bad[:6]} do not move exactly "
                                 "one job token in and one out")

        # Assertion 2: an integer level exists with d(v) = d(u) + 1 on every job arc.
        # A place reached at several depths means the job has alternative routes;
        # that is recorded rather than rejected.
        level, routes, flexible, levels = _levels(net)
        net.level = level
        net.levels = levels
        net.flexible = bool(flexible)
        net.checks["levels"] = {"n_levels": len(set(level.values())),
                                "max_level": max(level.values()) if level else 0,
                                "flexible": bool(flexible),
                                "multi_depth_places": sum(
                                    1 for d in levels.values() if len(d) > 1)}

        # Assertion 3: H follows from the lot sizes and the route lengths.
        net.H, net.H_max = _firings(net)
        net.n_resources = len(res)
        net.n_lots = int(sum(start[p] for p in job
                             if any(d[p, t] < 0 for t in range(n_t))))
        net.checks["H"] = net.H
        net.checks["H_max"] = net.H_max
        net.checks["routes"] = routes
        net.fingerprint = _fingerprint(net)
        return net

    @property
    def H_bound(self) -> int:
        """Largest firing count a complete schedule can need.

        Equal to ``H`` on a fixed-route net.  On a flexible net a job may take
        its longer route, so budgets and step caps use this bound while ``H``
        keeps the shortest-route count.
        """
        return int(self.H_max or self.H)

    # ------------------------------------------------------------------ semantics
    def enabled(self, M: Sequence[int]) -> np.ndarray:
        """Physical enabling: only the marking matters (PN.get_enabled_transitions)."""
        m = np.asarray(M, dtype=np.int64)
        return np.all((self.minus == 0) | (m[:, None] >= self.minus), axis=0)

    def fire(self, M: Sequence[int], t: int) -> Tuple[int, ...]:
        m = np.asarray(M, dtype=np.int64) + self.delta[:, int(t)]
        return tuple(int(x) for x in m)


def _levels(net: Net):
    """Assign a level to every job place, allowing alternative routes.

    A place whose job flow splits and later merges is reachable at more than one
    depth.  That happens when a job has alternative process routes, e.g.
    Huang2012Fig1, where the token either finishes in two firings or in four and
    both branches end at the same completion place.  Such a net is still a valid
    scheduling instance, so instead of rejecting it this returns the *minimum*
    depth for every place, records the full set of depths, and sets
    ``net.flexible``.  Fixed-route nets keep exactly one depth per place, so
    nothing changes for them.
    """
    succ: Dict[int, List[int]] = {}
    for t in range(net.n_t):
        col = net.delta[:, t]
        src = [p for p in net.job_places if col[p] < 0]
        dst = [p for p in net.job_places if col[p] > 0]
        succ.setdefault(src[0], []).append(dst[0])

    roots = [p for p in net.job_places
             if net.start[p] > 0 and not any(p in v for v in succ.values())]
    depths: Dict[int, set] = {p: {0} for p in roots}
    queue = deque(roots)
    relax = 0
    while queue:
        u = queue.popleft()
        relax += 1
        if relax > 100000:
            raise StructureError(f"{net.name}: the job flow does not settle; "
                                 "it is cyclic")
        for v in succ.get(u, ()):
            want = {d + 1 for d in depths[u]} - depths.get(v, set())
            if want:
                depths.setdefault(v, set()).update(want)
                queue.append(v)
    missing = [p for p in net.job_places if p not in depths]
    if missing:
        raise StructureError(f"{net.name}: job places {missing[:6]} have no level")

    flexible = any(len(d) > 1 for d in depths.values())
    level = {p: min(d) for p, d in depths.items()}
    full = {p: tuple(sorted(d)) for p, d in depths.items()}
    routes = {}
    for t in range(net.n_t):
        col = net.delta[:, t]
        src = [p for p in net.job_places if col[p] < 0][0]
        routes[t] = level[src]
    return level, routes, flexible, full


def _firings(net: Net) -> Tuple[int, int]:
    """(H_min, H_max): firings of one complete schedule.

    On a fixed-route net both entries are equal and the value is the ``H`` the
    published experiments use.  On a flexible net the jobs may take routes of
    different lengths, so a schedule's firing count depends on the assignment:
    ``H_min`` takes the shortest route for every job, ``H_max`` the longest.
    """
    sources = [p for p in net.job_places
               if net.start[p] > 0
               and not any(net.delta[p, t] > 0 for t in range(net.n_t))]
    lo = hi = 0
    for p in sources:
        a, b = _chain_lengths(net, p)
        lo += int(net.start[p]) * a
        hi += int(net.start[p]) * b
    return int(lo), int(hi)


def _chain_lengths(net: Net, src: int) -> Tuple[int, int]:
    """Shortest and longest firing count one token from ``src`` needs.

    A place can feed more than one transition when a job has alternative
    routes, so this walks the successor graph rather than a single chain.
    """
    succ: Dict[int, List[int]] = {}
    for t in range(net.n_t):
        col = net.delta[:, t]
        a = [p for p in net.job_places if col[p] < 0]
        b = [p for p in net.job_places if col[p] > 0]
        succ.setdefault(a[0], []).append(b[0])
    memo: Dict[int, Tuple[int, int]] = {}

    def walk(p: int, path: frozenset) -> Tuple[int, int]:
        if p in memo:
            return memo[p]
        if p not in succ:
            memo[p] = (0, 0)
            return memo[p]
        if p in path:
            raise StructureError(f"{net.name}: cycle in the job flow at place {p}")
        lo, hi = 10**9, -1
        for v in succ[p]:
            a, b = walk(v, path | {p})
            lo = min(lo, 1 + a)
            hi = max(hi, 1 + b)
        memo[p] = (int(lo), int(hi))
        return memo[p]

    return walk(src, frozenset())


def _fingerprint(net: Net) -> str:
    h = hashlib.sha256()
    for arr in (net.start, net.goal, net.minus, net.plus, net.op_time):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update(b"pn-semantics-v1")
    return h.hexdigest()[:24]


# ------------------------------------------------------------------ marking index
@dataclass
class Index:
    """The offline static compile: reachable markings, edges, and the live set."""
    net_fingerprint: str
    start: Tuple[int, ...]
    goal: Tuple[int, ...]
    #: marking -> list of (transition, successor marking)
    succ: Dict[Tuple[int, ...], List[Tuple[int, Tuple[int, ...]]]] = field(
        default_factory=dict)
    #: markings from which the goal is reachable
    live: set = field(default_factory=set)
    n_edges: int = 0
    truncated: bool = False
    stats: Dict[str, object] = field(default_factory=dict)

    def is_live(self, M: Sequence[int]) -> bool:
        return tuple(int(x) for x in M) in self.live


class LiveSet:
    """A set of markings packed one byte per place.

    ``build_index`` stores every marking as a Python tuple of ints and keeps the
    successor lists too, which costs well over a kilobyte per marking.  Shielding
    only ever asks "is this marking live?", so the largest instances can be
    handled by storing nothing but the live set, packed.  Because the marking
    vectors of this benchmark have at most a few tokens per place, one byte per
    place is exact.

    Membership accepts anything iterable of ints, which is what the two call
    sites in ``decode`` and ``pdr_exact`` pass, so this is a drop-in replacement
    for the plain set.
    """

    __slots__ = ("_s",)

    def __init__(self) -> None:
        self._s = set()

    @staticmethod
    def _key(M) -> bytes:
        if isinstance(M, bytes):
            return M
        return bytes(int(x) for x in M)

    def add(self, M) -> None:
        self._s.add(self._key(M))

    def __contains__(self, M) -> bool:
        return self._key(M) in self._s

    def __len__(self) -> int:
        return len(self._s)

    def __iter__(self):
        return iter(self._s)


def build_live_index(net: Net, cap: int = 400_000_000,
                     every_s: float = 120.0) -> Index:
    """Index carrying only the live set, enumerated backwards from the goal.

    The forward enumeration in ``build_index`` has to visit every marking that
    the start can reach, including the ones that cannot finish, and it keeps the
    successor lists.  On ``xiong98_4444`` that exceeds the memory of this
    machine.  The shielding guarantee does not need any of it: ``decode`` only
    tests successors for liveness, and liveness is the backwards-reachable set
    from the goal.  This function computes exactly that set, with one byte per
    place instead of a tuple, and no edges.

    The resulting ``Index`` has an empty ``succ`` and ``n_edges == 0``; that is
    fine for shielding but means edge statistics are not available, which
    ``stats["mode"]`` records.  The set is exact, so ``truncated`` is False
    unless ``cap`` is exceeded, in which case a ``StructureError`` is raised
    rather than silently weakening the guarantee.
    """
    import time

    start = tuple(int(x) for x in net.start)
    goal = tuple(int(x) for x in net.goal)
    idx = Index(net_fingerprint=net.fingerprint, start=start, goal=goal)

    plus = np.ascontiguousarray(net.plus)      # (P, T) consumed going backwards
    minus = np.ascontiguousarray(net.minus)    # (P, T) restored going backwards
    P = int(net.n_p)
    live = LiveSet()
    live.add(goal)

    def pack(block: np.ndarray) -> bytes:
        return block.astype(np.uint8).tobytes()

    rows = np.asarray(goal, dtype=np.int64).reshape(1, P)
    queue = [rows]
    head = 0
    t0 = last = time.time()
    while head < len(queue):
        block = queue[head]
        head += 1
        for t in range(net.n_t):
            need = plus[:, t]
            prev = block - need + minus[:, t]
            ok = np.all(block >= need, axis=1)
            if not ok.any():
                continue
            prev = prev[ok]
            blob = pack(prev)
            fresh = []
            for i in range(prev.shape[0]):
                key = blob[i * P:(i + 1) * P]
                if key in live:
                    continue
                live.add(key)
                fresh.append(i)
            if fresh:
                queue.append(prev[fresh])
        if len(live) > cap:
            raise StructureError(
                f"{net.name}: the live set exceeded cap={cap:,} while enumerating "
                "backwards from the goal; the instance cannot be shielded on this "
                "machine")
        if time.time() - last > every_s:
            last = time.time()
            print(f"[live] {len(live):,} markings {last - t0:.0f}s", flush=True)

    idx.live = live
    idx.stats = {"markings": len(live), "live": len(live), "edges": 0,
                 "truncated": False, "H": net.H, "dead_markings": 0,
                 "mode": "live-backward"}
    return idx


def build_index(net: Net, cap: int = 2_000_000) -> Index:
    """Enumerate the marking graph from the start, then mask it by reachability.

    The enumeration uses only marking-based enabling (time does not affect which
    transitions are enabled in this PN), so the result is a property of the net alone.
    The reverse sweep from the goal yields the live set; anything outside it is a
    transition that cannot lead to a finish and is therefore shielded.

    ``cap`` bounds the work.  Reaching the cap sets ``truncated`` and **invalidates the
    shielding guarantee** for the un-visited part, so the caller must not publish a
    certificate in that case.
    """
    start = tuple(int(x) for x in net.start)
    goal = tuple(int(x) for x in net.goal)
    idx = Index(net_fingerprint=net.fingerprint, start=start, goal=goal)
    seen = {start}
    order = [start]
    edges: List[Tuple[Tuple[int, ...], int, Tuple[int, ...]]] = []
    head = 0
    while head < len(order):
        M = order[head]
        head += 1
        outs = []
        for t in np.nonzero(net.enabled(M))[0]:
            M2 = net.fire(M, int(t))
            outs.append((int(t), M2))
            if M2 not in seen:
                seen.add(M2)
                order.append(M2)
            edges.append((M, int(t), M2))
        idx.succ[M] = outs
        if len(seen) > cap:
            idx.truncated = True
            break
    idx.n_edges = len(edges)

    # reverse sweep from the goal over the forward edges
    back: Dict[Tuple[int, ...], List[Tuple[int, ...]]] = {}
    for a, _t, b in edges:
        back.setdefault(b, []).append(a)
    if goal not in seen:
        if idx.truncated:
            raise StructureError(
                f"{net.name}: the marking graph exceeded cap={cap:,} before the "
                "goal was reached, so this run cannot certify reachability or "
                "shielding; the instance is not proven unreachable, it is only "
                "too large to index exhaustively the way build_index does")
        raise StructureError(f"{net.name}: goal marking not reachable from the start")
    live = {goal}
    q = deque([goal])
    while q:
        cur = q.popleft()
        for prev in back.get(cur, ()):
            if prev not in live:
                live.add(prev)
                q.append(prev)
    idx.live = live
    idx.stats = {"markings": len(seen), "live": len(live), "edges": len(edges),
                 "truncated": idx.truncated, "H": net.H,
                 "dead_markings": len(seen) - len(live)}
    return idx


# ---------------------------------------------------------------------- decoding
@dataclass
class Decoded:
    """One plan interpreted against the real simulator."""
    actions: List[int]
    markings: List[Tuple[int, ...]]
    J: Optional[float]
    outcome: str
    repairs: int                     # firings not present at the head of any queue
    reordered: int                   # a later event of the same transition taken early
    first_deviation: Optional[int]    # step index where the plan and execution diverge
    planned: List[int]
    stats: Dict[str, object] = field(default_factory=dict)
    #: One record per firing, in the shape ``lab.exec.Trace.steps`` expects, so the
    #: schedule can be replayed by the *production* verifier rather than by this module.
    steps: List[dict] = field(default_factory=list)
    deltas: List[float] = field(default_factory=list)
    #: Resource-clock vector after each firing, used as part of the exact state key when
    #: two routes are compared (marking alone cannot tell "arrived earlier" from
    #: "same marking, different clock").
    rs: List[Tuple[float, ...]] = field(default_factory=list)
    #: Cumulative clock after each firing (``g`` in the witness comparison).
    g: List[float] = field(default_factory=list)


@dataclass
class State:
    """A point on a verified schedule: marking, residual times, elapsed clock."""
    marking: Tuple[int, ...]
    residual: Tuple[float, ...]
    clock: float


def advance(net: Net, actions: Sequence[int], roller=None) -> State:
    """Replay ``actions`` from the initial marking and return the state it reaches.

    This is what an anchored continuation needs: the prefix of a verified schedule is
    a real state, so a suffix can be generated from it without re-deriving anything.
    The environmental judge does not change -- the composed schedule is still verified
    by replaying prefix and suffix from the initial marking.
    """
    from rss.core.rollout import Roller

    roller = roller or Roller(net.name)
    M = np.asarray(net.start, dtype=np.int64)
    R = np.array(roller.R0, copy=True)
    clock = 0.0
    for t in actions:
        delta, _done, ok, M_new, R_new = roller.step_at(M, R, int(t))
        if not ok and delta == 0.0 and not np.any(M_new):
            raise StructureError(f"{net.name}: transition {t} is not enabled on the "
                                 f"prefix being advanced")
        clock += float(delta)
        M = np.asarray(M_new).ravel().astype(np.int64)
        R = np.array(R_new, copy=True)
    return State(marking=tuple(int(x) for x in M),
                 residual=tuple(float(x) for x in np.asarray(R).ravel()),
                 clock=float(clock))


def remaining_bound(net: Net, M: Sequence[int]) -> int:
    """Largest number of firings still possible from marking ``M``.

    Used as the token budget of a suffix: the suffix is shorter than ``net.H_bound``
    because part of the schedule already happened, and forcing the original length
    would ask the model to emit firings that cannot exist.
    """
    total = 0
    for p in net.job_places:
        n = int(M[p])
        if n <= 0:
            continue
        _lo, hi = _chain_lengths(net, p)
        total += n * int(hi)
    return int(total)


def tail_time(net: Net) -> np.ndarray:
    """Shortest remaining processing time from every job place to the goal.

    ``tail[p]`` is the time a token that has just arrived at ``p`` still needs:
    ``op_time[p]`` plus the cheapest continuation.  Resource contention is ignored,
    so it is a lower bound, which is exactly what an edit-position score needs: it
    says how much a position can possibly still save, not how much it will save.

    The job flow is a DAG (``Net.read`` asserts ``d(v) = d(u) + 1``), but a cycle
    guard is kept so a malformed net degrades to ``0`` instead of recursing forever.
    """
    nxt: Dict[int, List[int]] = {}
    for t in range(net.n_t):
        col = net.delta[:, t]
        src = [p for p in net.job_places if col[p] < 0]
        dst = [p for p in net.job_places if col[p] > 0]
        if not src or not dst:
            continue
        nxt.setdefault(int(src[0]), []).append(int(dst[0]))

    out = np.zeros(net.n_p, dtype=np.float64)
    state: Dict[int, int] = {}

    def visit(p: int) -> float:
        seen = state.get(p)
        if seen == 1:                      # cycle guard
            return 0.0
        if seen == 2:
            return float(out[p])
        state[p] = 1
        after = min((visit(q) for q in nxt.get(p, [])), default=0.0)
        out[p] = float(net.op_time[p]) + float(after)
        state[p] = 2
        return float(out[p])

    for p in net.job_places:
        visit(int(p))
    return out


def remaining_time_bound(net: Net, marking: Sequence[int],
                         residual=None, tail: Optional[np.ndarray] = None,
                         shape: Optional[Tuple[int, int]] = None) -> float:
    """Lower bound on the time still needed from a timed state.

    ``max_p (R[p, k] + tail[p] - op_time[p])``: a token at ``p`` must first finish
    its own processing (``R[p, k]``) and then traverse the cheapest remaining route.
    Taking the maximum over tokens is valid because the schedule cannot finish before
    its slowest unfinished token.  Without ``residual`` the token is assumed fresh,
    which turns the bound into ``max_p tail[p]``.
    """
    tail = tail_time(net) if tail is None else tail
    m = np.asarray(marking, dtype=np.int64)
    if residual is None:
        return float(max((tail[p] for p in net.job_places if m[p] > 0), default=0.0))
    r = np.asarray(residual, dtype=np.float64)
    if shape is not None:
        r = r.reshape(int(shape[0]), int(shape[1]))
    best = 0.0
    for p in net.job_places:
        n = int(m[p])
        if n <= 0:
            continue
        rem = float(np.max(r[p, :n]))
        best = max(best, rem + float(tail[p] - net.op_time[p]))
    return float(best)


def feasible_deltas(net: Net, marking: Sequence[int], residual,
                    roller) -> List[Tuple[int, float]]:
    """Every enabled transition at a timed state, with the clock advance it forces.

    This is the quantity that makes a decision position informative: if the chosen
    transition advances the clock by ``0.9`` while another enabled one would advance it
    by ``0.2``, the position is worth an edit.  ``advance`` already computes the state,
    so the cost is one ``step_at`` per enabled transition.
    """
    M = np.asarray(marking, dtype=np.int64)
    R = np.asarray(residual, dtype=np.float64).reshape(np.asarray(roller.R0).shape)
    out: List[Tuple[int, float]] = []
    for t in np.nonzero(net.enabled(M))[0]:
        # ``step_at``'s third return value is "the goal was reached", which is False on
        # every non-terminal step.  It is not an error flag: the transition list already
        # comes from ``net.enabled``, so every entry here is fireable by construction.
        delta, _done, _ok, _M2, _R2 = roller.step_at(M, R, int(t))
        out.append((int(t), float(delta)))
    return out


def decode(net: Net, plan: Sequence[int], index: Index,
           roller=None, max_steps: Optional[int] = None) -> Decoded:
    """Interpret ``plan`` on the simulator, firing only into the live set.

    The rule is fixed and contains no model call, no reference makespan and no
    optimisation: among the legal transitions whose successor stays inside the live set,
    take the one whose next pending position in the plan is smallest.  When no legal
    transition appears in the remaining plan, fire the smallest transition id among the
    legal live ones and record an insertion.

    This is the deliberate trade-off: a plan that disagrees with the physical state still
    yields a complete, verifiable candidate, but each repair weakens how much the plan
    controls the final schedule.  The counts are returned so the report can say how often
    that happened.
    """
    return decode_from(net, plan, index, None, roller=roller, max_steps=max_steps)


def decode_from(net: Net, plan: Sequence[int], index: Index,
                start: Optional[State] = None,
                roller=None, max_steps: Optional[int] = None) -> Decoded:
    """``decode`` starting at an arbitrary verified state instead of the initial one.

    ``start=None`` is the ordinary whole-plan decode.  With a state, ``plan`` is only
    the *suffix*: the decoder boots from that marking and residual times, and the
    reported ``J`` is the total makespan (``start.clock`` plus the suffix increments)
    so it stays comparable with every other row in the tables.  ``actions`` lists only
    the firings this call made, so ``prefix + actions`` is the full schedule and can be
    verified as one plan.
    """
    from rss.core.rollout import Roller                # local: keeps the module importable

    roller = roller or Roller(net.name)
    pn = roller.pn
    if start is None:
        M = np.asarray(net.start, dtype=np.int64)
        R = np.array(roller.R0, copy=True)
        clock0 = 0.0
    else:
        M = np.asarray(start.marking, dtype=np.int64)
        R = np.asarray(start.residual, dtype=np.float64).reshape(np.asarray(roller.R0).shape)
        clock0 = float(start.clock)

    pending: Dict[int, deque] = {}
    for pos, t in enumerate(plan):
        pending.setdefault(int(t), deque()).append(pos)
    last_taken: Dict[int, int] = {}

    actions: List[int] = []
    marks: List[Tuple[int, ...]] = []
    steps: List[dict] = []
    deltas: List[float] = []
    rs: List[Tuple[float, ...]] = []
    clocks: List[float] = []
    repairs = reordered = 0
    first_dev: Optional[int] = None
    cap = int(max_steps if max_steps is not None
              else max(net.H_bound * 4, 200))
    remaining = len(plan)
    J = 0.0

    while not bool(pn.is_goal(M, R)):
        enabled = np.nonzero(net.enabled(M))[0]
        if enabled.size == 0:
            break
        cand = []
        for t in enabled:
            t = int(t)
            M2 = net.fire(M, t)
            if index is None or M2 in index.live:
                head = pending[t][0] if pending.get(t) else None
                cand.append((float("inf") if head is None else float(head), t, M2))
        if not cand:
            break
        cand.sort(key=lambda x: (x[0], x[1]))
        pos, t, _M2 = cand[0]
        enabled_before = [int(x) for x in enabled]
        M_before = [int(x) for x in M]
        if pos == float("inf"):
            repairs += 1
            if first_dev is None:
                first_dev = len(actions)
        else:
            pos_i = int(pos)
            if t in last_taken and pos_i < last_taken[t]:
                reordered += 1
            pending[t].popleft()
            last_taken[t] = pos_i
            remaining -= 1
        delta, done, _ok, M_new, R_new = roller.step_at(M, R, t)
        J += float(delta)
        actions.append(t)
        M = np.asarray(M_new).ravel().astype(np.int64)
        marks.append(tuple(int(x) for x in M))
        R = np.array(R_new, copy=True)
        steps.append({"state": {"marking": [int(x) for x in M_before]},
                      "feasible": [{"transition": int(x)} for x in enabled_before],
                      "chosen": int(t), "delta": float(delta),
                      "state_after": {"marking": [int(x) for x in M]}})
        deltas.append(float(delta))
        rs.append(tuple(np.asarray(R).ravel().tolist()))
        clocks.append(clock0 + float(J))
        if done or len(actions) >= cap:
            break

    goal = bool(pn.is_goal(M, R))
    outcome = "completed" if goal else ("deadlock" if not np.any(net.enabled(M))
                                        else "truncated")
    # Positional mismatches are the honest measure of how much the plan controlled the
    # result: the in-loop counter only sees the same transition overtaking itself, so a
    # swap between two different transitions would otherwise be invisible.
    planned_seq = [int(t) for t in plan]
    reordered = sum(1 for i, t in enumerate(actions)
                    if i < len(planned_seq) and planned_seq[i] != int(t))
    first_dev = next((i for i, t in enumerate(actions)
                      if i < len(planned_seq) and planned_seq[i] != int(t)), None)
    return Decoded(actions=actions, markings=marks, J=((clock0 + J) if goal else None),
                   outcome=outcome, repairs=repairs, reordered=reordered,
                   first_deviation=first_dev, planned=[int(t) for t in plan],
                   stats={"steps": len(actions), "plan_len": len(plan),
                          "unused": remaining, "H": net.H, "J": clock0 + J,
                          "prefix_clock": clock0,
                          "start_marking": (None if start is None
                                            else list(start.marking))},
                   steps=steps, deltas=deltas, rs=rs, g=clocks)


def as_trace(dec: Decoded, instance: str, work_total: float = 1.0):
    """Convert a decoded schedule into the production ``lab.exec.Trace``.

    The point is not convenience: ``lab.exec.verify_trace`` re-runs the simulator from
    the initial marking over ``Trace.steps`` and checks marking, enabled set, chosen
    transition, clock increment, successor and final goal.  Routing every candidate
    through that verifier is what makes "the record replays" a check rather than a
    claim.  ``Decoded`` deliberately records the same facts as it fires, so the
    conversion loses nothing.
    """
    from rss.replay.exec import Trace

    return Trace(instance=str(instance), actions=[int(t) for t in dec.actions],
                 deltas=[float(x) for x in dec.deltas],
                 feasible=[list(st.get("feasible") or []) for st in dec.steps],
                 states=[st["state"] for st in dec.steps],
                 state_after=[st["state_after"] for st in dec.steps],
                 outcome=str(dec.outcome), makespan=(None if dec.J is None
                                                    else float(dec.J)),
                 steps=[dict(st) for st in dec.steps], work_total=float(work_total))


def encode(actions: Sequence[int], net: Net) -> List[int]:
    """The canonical plan of a verified action sequence (the plan language is total).

    A plan is just the firing order, so the encoding is the identity; the function exists
    to make the round-trip explicit and to give the SFT builder one place to call.
    """
    return [int(t) for t in actions]


# ------------------------------------------------------------- abstract grammar
# Sampling and scoring need the transition mask *before* the physical run happens: the
# model writes the plan first, and the resources it will later contend for are not yet
# known.  The mask is therefore the job-flow grammar -- a transition may be written when
# the lot it advances still has a token at that transition's job pre-place -- which is
# strictly looser than the physical enabling.  Looser is the safe direction: a plan may
# name an event that the resource state will not allow yet (the decoder then reorders or
# repairs), but a plan can never be *blocked* from naming an event that a real schedule
# uses.
def abstract_sources(net: Net) -> Dict[int, int]:
    """Job pre-place of every transition (the place its token is taken from)."""
    out: Dict[int, int] = {}
    for t in range(net.n_t):
        col = net.delta[:, t]
        src = [p for p in net.job_places if col[p] < 0]
        out[t] = int(src[0])
    return out


def abstract_enabled(net: Net, job_m: Sequence[int]) -> np.ndarray:
    """Transitions the job flow allows at ``job_m`` (resources ignored)."""
    src = abstract_sources(net)
    m = np.asarray(job_m, dtype=np.int64)
    return np.array([m[src[t]] > 0 for t in range(net.n_t)], dtype=bool)


def abstract_fire(net: Net, job_m: Sequence[int], t: int) -> Tuple[int, ...]:
    """Advance the job marking by one firing; resource places are left untouched."""
    m = np.asarray(job_m, dtype=np.int64).copy()
    col = net.delta[:, t]
    for p in net.job_places:
        m[p] += int(col[p])
    return tuple(int(x) for x in m)


def job_marking(net: Net, M: Sequence[int]) -> Tuple[int, ...]:
    """Project a full marking onto the job places (resources zeroed).

    The projection is exact because every transition moves exactly one job token: firing
    a transition advances the projection by exactly one ``abstract_fire``, whatever the
    resource state was.
    """
    m = np.zeros(net.n_p, dtype=np.int64)
    for p in net.job_places:
        m[p] = int(M[p])
    return tuple(int(x) for x in m)


def plan_masks(net: Net, plan: Sequence[int]) -> List[List[int]]:
    """The allowed label set at every position of ``plan``, as the model will see it.

    Both sampling and training call this on the *same* plan ids, so the masks used to
    sample and the masks used to score a plan are the same object.  If they diverged, the
    recorded ``log q`` would belong to a different distribution than the one being
    differentiated.
    """
    jm = job_marking(net, net.start)
    masks: List[List[int]] = []
    for t in plan:
        allowed = [int(x) for x in np.nonzero(abstract_enabled(net, jm))[0]]
        masks.append(allowed)
        if int(t) not in allowed:
            raise StructureError(
                f"{net.name}: plan names transition {t} while the job flow allows "
                f"{allowed}; the plan is not a legal event sequence")
        jm = abstract_fire(net, jm, int(t))
    return masks


def check_plan(net: Net, plan: Sequence[int]) -> Dict[str, object]:
    """Validate a complete plan: legal at every position, and exactly ``H`` firings."""
    masks = plan_masks(net, plan)
    jm = job_marking(net, net.start)
    for t in plan:
        jm = abstract_fire(net, jm, int(t))
    # compare on the job projection only: ``jm`` has the resource places zeroed, while the
    # goal marking keeps the resources at their initial token counts, so comparing against
    # the full goal vector would never be true
    reached = all(int(jm[p]) == int(net.goal[p]) for p in net.job_places)
    return {"length": len(plan), "H": net.H, "length_ok": len(plan) == net.H,
            "job_goal": reached, "masks": masks,
            "ok": bool(len(plan) == net.H and reached)}
