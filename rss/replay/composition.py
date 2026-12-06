"""Route references, segment pointers and strict replay for agent compositions.

The unit an agent manipulates here is a **segment** of an already verified route, not a
makespan.  A segment is ``SegmentRef(route_id, lo, hi)`` over the zero-based half-open
interval ``[lo, hi)`` of that route's **executed** actions, and a composition is a list of
segments that the model picked one at a time:

    A[0:20) + B[20:36)

Nothing in this module ranks compositions by cost.  It only answers three questions the
model is entitled to ask, using measured facts:

1. which verified routes passed through this **exact** state ``(marking, resource clocks)``;
2. what arrival clock and remaining time each of them had there;
3. therefore which of their suffixes are legal continuations from here.

A segment that satisfies the marking but not the clock vector is not legal: the two routes
are at different points of the resource timeline, and pretending otherwise is how a
"combination" turns into a fabricated makespan.  Accepting a list of segments is not the
same as accepting the schedule they spell: :func:`replay_exact` re-runs the simulator from
the initial marking over the concatenated actions and refuses anything that does not end at
the goal after exactly ``H`` firings.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


class CompositionError(ValueError):
    """Raised when segments do not join, or a composed order does not replay."""


# ------------------------------------------------------------------------ states
def state_key(marking, clocks) -> Tuple[Tuple, Tuple]:
    """The exact state key used everywhere: marking **and** resource clocks."""
    return tuple(marking), tuple(clocks)


def pn_state(marking, clocks) -> Tuple[Tuple, Tuple]:
    return state_key(np.asarray(marking).ravel().tolist(),
                     np.asarray(clocks).ravel().tolist())


def content_id(instance: str, actions: Sequence[int]) -> str:
    """Content address of one executed order (two draws with it share this id)."""
    payload = str(instance) + "|" + ",".join(str(int(t)) for t in actions)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------- datatypes
@dataclass(frozen=True)
class SegmentRef:
    """One half-open slice of a verified route: ``route.actions[lo:hi]``."""
    route_id: str
    lo: int
    hi: int

    def __post_init__(self) -> None:
        if int(self.hi) <= int(self.lo):
            raise CompositionError(f"empty segment {self.route_id}[{self.lo}:{self.hi})")

    @property
    def length(self) -> int:
        return int(self.hi) - int(self.lo)

    def to_dict(self) -> dict:
        return {"route_id": self.route_id, "lo": int(self.lo), "hi": int(self.hi),
                "length": self.length}

    def render(self) -> str:
        return f"{self.route_id}[{self.lo}:{self.hi})"


@dataclass(frozen=True)
class RouteRef:
    """A verified execution, addressable by content and traceable to its parents."""
    route_id: str
    draw_id: str
    round: int
    origin: str                          # bootstrap | generate | compose
    J: float
    trace: object                        # lab.witness.WitnessTrace (verified, completed)
    parents: Tuple[SegmentRef, ...] = ()
    sources: Tuple[str, ...] = ()

    # ------------------------------------------------------------------ helpers
    @property
    def actions(self) -> List[int]:
        return [int(t) for t in self.trace.actions]

    @property
    def deltas(self) -> List[float]:
        return [float(x) for x in self.trace.deltas]

    @property
    def n(self) -> int:
        return len(self.trace.actions)

    def state_at(self, k: int) -> Tuple:
        """Exact state after ``k`` firings (``k = 0`` is the initial marking)."""
        k = int(k)
        if k <= 0:
            return ("start",)
        return (tuple(self.trace.states[k - 1]), tuple(self.trace.rs[k - 1]))

    def arrival(self, k: int) -> float:
        """Measured clock after ``k`` firings."""
        k = int(k)
        return 0.0 if k <= 0 else float(self.trace.g[k - 1])

    def leg(self, lo: int, hi: int) -> float:
        """Measured duration of this route's own segment ``[lo, hi)``."""
        return self.arrival(int(hi)) - self.arrival(int(lo))

    def remaining(self, k: int) -> float:
        """Measured time still to run from step ``k`` (this route's own suffix)."""
        return float(self.J) - self.arrival(k)

    def segment(self, lo: int, hi: int) -> SegmentRef:
        return SegmentRef(self.route_id, int(lo), int(hi))

    def to_dict(self) -> dict:
        return {"route_id": self.route_id, "draw_id": self.draw_id, "round": int(self.round),
                "origin": self.origin, "J": float(self.J), "steps": self.n,
                "actions": [int(t) for t in self.trace.actions],
                "deltas": [float(x) for x in self.trace.deltas],
                "parents": [p.to_dict() for p in self.parents],
                "sources": list(self.sources)}


# -------------------------------------------------------------------------- view
class RouteView:
    """Read-only index of the routes an agent may reference in round ``r``.

    Only committed rounds are inserted, so a snapshot can never reference its own output
    and no cycle can form.
    """

    def __init__(self, instance: str = "") -> None:
        self.instance = instance
        self.routes: Dict[str, RouteRef] = {}
        self.by_content: Dict[str, str] = {}
        self.at: Dict[Tuple, List[Tuple[str, int]]] = {}
        self.shared: Dict[Tuple, List[Tuple[str, int]]] = {}
        self._n_contents: Dict[Tuple, int] = {}
        self._latest: Dict[Tuple, int] = {}
        self._short: Dict[str, Tuple] = {}
        self._short_of: Dict[Tuple, str] = {}
        self.goal_keys: set = set()
        self._junction_depths: Dict[str, List[int]] = {}

    # ------------------------------------------------------------------- adding
    def add(self, ref: RouteRef) -> bool:
        """Insert one verified route; returns False for an identical content."""
        cid = content_id(self.instance, ref.actions)
        if cid in self.by_content:
            first = self.by_content[cid]
            old = self.routes[first]
            self.routes[first] = RouteRef(
                route_id=old.route_id, draw_id=old.draw_id, round=old.round,
                origin=old.origin, J=old.J, trace=old.trace, parents=old.parents,
                sources=tuple(sorted(set(old.sources) | {ref.draw_id})))
            return False
        self.by_content[cid] = ref.route_id
        self.routes[ref.route_id] = ref
        # Only the keys this route touches are updated; a full rescan per route is what made
        # the v1 index quadratic over a 48-round run.
        for k in range(ref.n + 1):
            key = ref.state_at(k)
            self.at.setdefault(key, []).append((ref.route_id, k))
            self._n_contents[key] = self._n_contents.get(key, 0) + 1
            if int(ref.round) > self._latest.get(key, -1):
                self._latest[key] = int(ref.round)
        self.goal_keys.add(ref.state_at(ref.n))
        # A newly added route can make an older route's state shared, so the cached cut
        # points are dropped rather than patched.
        self._junction_depths.clear()
        return True

    def add_verified(self, ref: RouteRef, draw_id: str) -> bool:
        """Alias the plan asks for: index a route that already replayed in full."""
        if draw_id and draw_id not in ref.sources:
            ref = RouteRef(route_id=ref.route_id, draw_id=ref.draw_id, round=ref.round,
                           origin=ref.origin, J=ref.J, trace=ref.trace,
                           parents=ref.parents, sources=tuple(sorted(set(ref.sources)
                                                                 | {draw_id})))
        return self.add(ref)

    # ------------------------------------------------------------------ queries
    def routes_through(self, key: Tuple) -> List[Tuple[str, int]]:
        return list(self.at.get(key, ()))

    def is_shared(self, key: Tuple) -> bool:
        return self._n_contents.get(key, 0) >= 2

    def latest_round(self, key: Tuple) -> int:
        return int(self._latest.get(key, -1))

    def short_id(self, key: Tuple) -> str:
        """Stable, invertible, collision-checked identifier for one exact state."""
        have = self._short_of.get(key)
        if have is not None:
            return have
        digest = hashlib.sha1(repr(key).encode()).hexdigest()
        n = 8
        while True:
            cand = digest[:n]
            if cand not in self._short or self._short[cand] == key:
                break
            n += 2
        self._short[cand] = key
        self._short_of[key] = cand
        return cand

    def key_of(self, state_id: str) -> Tuple:
        if state_id not in self._short:
            raise CompositionError(f"unknown state id {state_id!r}")
        return self._short[state_id]

    def junction_depths(self, route_id: str) -> List[int]:
        """Depths at which this route stands on a state another route also visited.

        These are the only places where a suffix may legally be handed over, so they are
        the candidate cut points offered to the model.
        """
        cached = self._junction_depths.get(route_id)
        if cached is not None:
            return cached
        ref = self.routes[route_id]
        out = [k for k in range(1, ref.n) if self.is_shared(ref.state_at(k))]
        self._junction_depths[route_id] = out
        return out

    def best_observed(self) -> Optional[RouteRef]:
        if not self.routes:
            return None
        return min(self.routes.values(), key=lambda x: (x.J, x.route_id))

    def summary(self) -> dict:
        return {"routes": len(self.routes), "contents": len(self.by_content),
                "states": len(self.at), "shared_states": len(self.shared),
                "best_J": (self.best_observed().J if self.routes else None)}


# ----------------------------------------------------------------------- pointers
def legal_segments(view: RouteView, state: Tuple, partial: Sequence[int],
                   cap: int = 12, page: int = 0) -> Tuple[List[SegmentRef], int, int]:
    """Segments that may continue from ``state`` after ``len(partial)`` firings.

    Returns ``(page_items, n_total, n_pages)``.  ``page`` selects a deterministic window, so
    a catalog larger than the label budget is paginated rather than silently truncated.  The
    order is by the segment's own measured remaining time, then by route id and boundary --
    never by a combined makespan, which the program is not allowed to pre-compute for the
    model.
    """
    k = len(partial)
    rows = sorted(view.routes_through(tuple(state)),
                  key=lambda rk: (view.routes[rk[0]].J, rk[0]))
    segs: List[SegmentRef] = []
    for rid, depth in rows:
        if depth != k:
            raise CompositionError(
                f"state is reached after {depth} firings but {k} actions were emitted")
        ref = view.routes[rid]
        if ref.n - depth < 1:
            continue
        cuts = sorted({c for c in view.junction_depths(rid) if depth < c < ref.n})
        # Within one route: the suffix that finishes its route comes first (it can complete a
        # composition on its own), then the earlier cut points.  Routes are ordered by their
        # own recorded makespan and id, which is a measured fact, not a combined route.
        for hi in [ref.n] + cuts:
            segs.append(SegmentRef(rid, depth, hi))
    cap = max(1, int(cap))
    pages = max(1, (len(segs) + cap - 1) // cap)
    p = max(0, min(int(page), pages - 1))
    return segs[p * cap:(p + 1) * cap], len(segs), pages


def expand_segments(refs: Sequence[SegmentRef], view: RouteView) -> List[int]:
    """Concatenate the segments, refusing any pair that does not meet at a state.

    The join is checked on the *timed state*, not on the step index.  Two routes can reach
    the same ``(marking, residual)`` at different depths -- on a flexible net a zero-time
    transition may be fired or skipped, so a job's route length varies between 96 and 112
    firings -- and the previous index check (``ref.lo == prev.hi``) rejected every such
    join even though the two pieces meet exactly.  The state is what makes the splice
    executable; the depth is bookkeeping, and the composed length is simply the last
    piece's end.
    """
    if not refs:
        raise CompositionError("no segments")
    out: List[int] = []
    prev: Optional[SegmentRef] = None
    prev_end: Optional[object] = None
    for i, ref in enumerate(refs):
        route = view.routes.get(ref.route_id)
        if route is None:
            raise CompositionError(f"unknown route {ref.route_id}")
        if ref.hi > route.n:
            raise CompositionError(f"{ref.render()} exceeds route length {route.n}")
        here = route.state_at(ref.lo)
        if prev is not None:
            if here != prev_end:
                raise CompositionError(
                    f"{prev.render()} ends at {prev_end}, but {ref.render()} starts at "
                    f"{here}; a marking match alone is not a join")
        else:
            if ref.lo != 0:
                raise CompositionError("the first segment must start at step 0")
        out.extend(int(t) for t in route.actions[ref.lo:ref.hi])
        prev = ref
        prev_end = route.state_at(ref.hi)
    return out


# ------------------------------------------------------------------------ replay
def replay_exact(pn, actions: Sequence[int], limit: Optional[int] = None) -> dict:
    """Run ``actions`` from the initial marking, one checked step at a time.

    This is deliberately *not* :func:`lab.full_schedule.decode`: the decoder may reorder or
    repair a plan, and a composition must execute exactly what the model asked for or be
    rejected.  The returned dict has the same per-firing facts ``decode`` records, so
    :func:`trace_of` can hand it to the production verifier.
    """
    acts = [int(t) for t in actions]
    m, r = pn.get_initial_state()
    J = 0.0
    deltas: List[float] = []
    markings: List[Tuple[int, ...]] = []
    rs: List[Tuple[float, ...]] = []
    g: List[float] = []
    steps: List[dict] = []
    problems: List[str] = []
    outcome = "completed"
    cap = len(acts) if limit is None else min(len(acts), int(limit))
    for i in range(cap):
        t = acts[i]
        enabled = [int(x) for x in np.nonzero(pn.get_enabled_transitions(m))[0]]
        if t not in enabled:
            problems.append(f"step {i}: T{t} is not enabled in the replayed state")
            outcome = "rejected"
            break
        M_before = [int(x) for x in np.asarray(m).ravel().tolist()]
        m_new, r_new, delta = pn.step(m, r, t)
        M_new = np.asarray(m_new).ravel().astype(np.int64)
        J += float(delta)
        deltas.append(float(delta))
        markings.append(tuple(int(x) for x in M_new))
        rs.append(tuple(np.asarray(r_new).ravel().tolist()))
        g.append(float(J))
        steps.append({"state": {"marking": M_before},
                      "feasible": [{"transition": x} for x in enabled],
                      "chosen": int(t), "delta": float(delta),
                      "state_after": {"marking": [int(x) for x in M_new]}})
        m, r = m_new, r_new
    else:
        if not bool(pn.is_goal(m, r)):
            outcome = "deadlock"
            problems.append("the replayed order did not finish at the goal")
    return {"actions": acts[:len(deltas)], "deltas": deltas, "markings": markings,
            "rs": rs, "g": g, "steps": steps, "problems": problems,
            "outcome": outcome, "J": (float(J) if outcome == "completed" else None),
            "n_fired": len(deltas)}


def trace_of(instance: str, replay: dict, work_total: float = 1.0):
    """Convert a strict replay into the production ``lab.exec.Trace``."""
    from rss.replay.exec import Trace

    return Trace(instance=str(instance),
                 actions=[int(t) for t in replay["actions"]],
                 deltas=[float(x) for x in replay["deltas"]],
                 feasible=[list(st.get("feasible") or []) for st in replay["steps"]],
                 states=[st["state"] for st in replay["steps"]],
                 state_after=[st["state_after"] for st in replay["steps"]],
                 outcome=str(replay["outcome"]),
                 makespan=(None if replay["J"] is None else float(replay["J"])),
                 steps=[dict(st) for st in replay["steps"]],
                 work_total=float(work_total))


def check_composition(view: RouteView, refs: Sequence[SegmentRef], pn, H: Optional[int],
                      instance: str) -> dict:
    """Expand, replay and refuse in one place.

    Returns ``{"ok": bool, "reason": str, "actions": [...], "replay": {...}, "parents": [...]}``.
    A composition is accepted only if it expands to exactly ``H`` firings and the strict
    replay reaches the goal; both are recomputed here rather than trusted from the model.
    """
    out = {"ok": False, "reason": "", "actions": [], "replay": None,
           "parents": [r.to_dict() for r in refs]}
    try:
        actions = expand_segments(refs, view)
    except CompositionError as exc:
        out["reason"] = str(exc)
        return out
    out["actions"] = actions
    if H is not None and len(actions) != int(H):
        out["reason"] = f"expanded to {len(actions)} firings, expected {H}"
        return out
    replay = replay_exact(pn, actions)
    out["replay"] = replay
    if replay["problems"]:
        out["reason"] = replay["problems"][0]
        return out
    if replay["J"] is None:
        out["reason"] = "the composed order did not complete"
        return out
    out["ok"] = True
    out["trace"] = trace_of(instance, replay)
    return out


# ------------------------------------------------------------------ retrieval v2
#: A menu screen never carries more cards than this, plus navigation labels.  The v1 menus
#: could put the only useful fragment on page 41 of 766, which is not a choice.
MAX_CARDS = 8


@dataclass(frozen=True)
class JunctionCard:
    """One internal state where two different recorded routes meet."""
    state_id: str
    depth: int
    routes: int
    arrival_lo: float
    arrival_hi: float
    remaining_lo: float
    remaining_hi: float
    next_actions: int
    latest_round: int

    def render(self) -> str:
        return (f"{self.state_id} step {self.depth}: {self.routes} routes, arrival "
                f"{self.arrival_lo:g}..{self.arrival_hi:g}, remaining "
                f"{self.remaining_lo:g}..{self.remaining_hi:g}, "
                f"{self.next_actions} distinct next actions, newest round "
                f"{self.latest_round}")

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class SideCard:
    """A real prefix (left) or suffix (right) of one recorded route at a junction."""
    route_id: str
    state_id: str            # the *other* end of this piece
    side: str                # left | right
    lo: int
    hi: int
    leg: float               # measured duration of exactly this piece
    boundary: Optional[int]  # action touching the junction
    round: int
    sources: Tuple[str, ...] = ()

    def render(self) -> str:
        return (f"{self.route_id}[{self.lo}:{self.hi}) {self.side} {self.leg:g} "
                f"boundary {'T%d' % self.boundary if self.boundary is not None else '-'} "
                f"-> {self.state_id} (round {self.round})")

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["sources"] = list(self.sources)
        return d


@dataclass(frozen=True)
class FragmentCard:
    """A real contiguous piece of one route that fills part of an open interval."""
    route_id: str
    left_state: str
    right_state: str
    lo: int
    hi: int
    leg: float
    round: int
    closes: bool = False     # does it finish against the other frontier?
    sources: Tuple[str, ...] = ()

    def render(self) -> str:
        return (f"{self.route_id}[{self.lo}:{self.hi}) {self.leg:g} "
                f"{self.left_state}->{self.right_state}"
                + (" [closes]" if self.closes else "") + f" (round {self.round})")

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["sources"] = list(d["sources"])
        return d


@dataclass
class MenuPage:
    """One screen of a layered menu, with the counters the report has to record."""
    kind: str
    items: List[object]
    total: int
    cursor: int
    size: int
    has_next: bool
    has_prev: bool

    def to_dict(self) -> dict:
        return {"kind": self.kind, "total": self.total, "cursor": self.cursor,
                "size": self.size, "has_next": self.has_next, "has_prev": self.has_prev,
                "shown": [getattr(x, "state_id", None) or getattr(x, "route_id", None)
                          for x in self.items]}


def _page(items: List, cursor: int, size: int, kind: str) -> MenuPage:
    size = max(1, int(size))
    n = len(items)
    cursor = max(0, min(int(cursor), max(0, (n - 1) // size)))
    return MenuPage(kind=kind, items=items[cursor * size:(cursor + 1) * size], total=n,
                    cursor=cursor, size=size,
                    has_next=(cursor + 1) * size < n, has_prev=cursor > 0)


def junctions(view: RouteView, query: str = "new", depth_band: Optional[Tuple[int, int]] = None,
              cursor: int = 0, size: int = MAX_CARDS, priority_state: str = "") -> MenuPage:
    """Internal meeting states, ordered by the question the model asked.

    ``new`` orders by newest material first, ``arrival`` by the spread of measured arrival
    clocks, ``remaining`` by the spread of measured remaining time.  Only states that two
    different route contents pass through are listed: the start and the goal are not
    junctions, and one route passing a state twice cannot happen (a state fixes its depth).
    """
    items: List[JunctionCard] = []
    for key, rows in view.at.items():
        depth = rows[0][1]
        if depth <= 0 or key in view.goal_keys:
            continue
        routes = {r for r, _ in rows}
        if len(routes) < 2:
            continue
        if depth_band and not (int(depth_band[0]) <= depth <= int(depth_band[1])):
            continue
        arrival = [view.routes[r].arrival(k) for r, k in rows]
        remain = [view.routes[r].remaining(k) for r, k in rows]
        nexts = {view.routes[r].actions[k] for r, k in rows if k < view.routes[r].n}
        items.append(JunctionCard(view.short_id(key), int(depth), len(routes),
                                  min(arrival), max(arrival), min(remain), max(remain),
                                  len(nexts), view.latest_round(key)))
    if query == "arrival":
        items.sort(key=lambda c: (-(c.arrival_hi - c.arrival_lo), -c.depth, c.state_id))
    elif query == "remaining":
        items.sort(key=lambda c: (-(c.remaining_hi - c.remaining_lo), -c.depth, c.state_id))
    else:                                   # "new" / "recent"
        items.sort(key=lambda c: (-c.latest_round, -c.depth, c.state_id))
    if priority_state:
        items.sort(key=lambda c: c.state_id != priority_state)
    return _page(items, cursor, size, f"junction/{query}")


def sides(view: RouteView, state_id: str, side: str, query: str = "leg",
          cursor: int = 0, size: int = MAX_CARDS, exclude_route: str = "",
          preferred_route: str = "") -> MenuPage:
    """Real prefixes (left) or suffixes (right) of the routes that pass ``state_id``.

    ``leg`` orders by this piece's own measured duration, ``boundary`` groups by the firing
    that touches the junction, ``recent`` prefers the newest material.  Identical content is
    merged but every source draw is kept.
    """
    key = view.key_of(state_id)
    cards: Dict[Tuple, SideCard] = {}
    named_alternatives = []
    for rid, k in view.routes_through(key):
        if rid == exclude_route:
            continue
        ref = view.routes[rid]
        if side == "left" and k > 0:
            lo, hi, boundary = 0, k, ref.actions[k - 1]
        elif side == "right" and k < ref.n:
            lo, hi, boundary = k, ref.n, ref.actions[k]
        else:
            continue
        sig = (lo, hi, tuple(ref.trace.actions[lo:hi]))
        card = SideCard(rid, state_id, side, lo, hi, ref.leg(lo, hi), int(boundary),
                        int(ref.round), tuple(sorted(set(ref.sources) | {ref.draw_id})))
        previous = cards.get(sig)
        if previous is not None:
            sources = tuple(sorted(set(previous.sources) | set(card.sources)))
            # The menu names the exact representative that will be executed.
            if rid == preferred_route:
                named_alternatives.append(previous)
            else:
                named_alternatives.append(card)
                card = previous
            card = replace(card, sources=sources)
        cards[sig] = card
    items = list(cards.values())
    if query == "boundary":
        items.sort(key=lambda c: (c.boundary if c.boundary is not None else -1, c.leg, c.route_id))
    elif query == "recent":
        items.sort(key=lambda c: (-c.round, c.leg, c.route_id))
    else:
        items.sort(key=lambda c: (c.leg, c.route_id))
    if preferred_route:
        items.sort(key=lambda c: c.route_id != preferred_route)
    # On the first side the named source changes the opposite-side mask. Keep alternate
    # references addressable after the distinct-content cards.
    if not exclude_route:
        items.extend(named_alternatives)
    return _page(items, cursor, size, f"side/{side}/{query}")


def paginate(items: Sequence, cursor: int, size: int, kind: str = "page") -> MenuPage:
    """Public wrapper: one page of an already-filtered list, same shape as the menus."""
    return _page(list(items), cursor, size, kind)


def closure_content(pieces: Sequence[SegmentRef], candidate: SegmentRef, view: RouteView,
                    H: int, instance: str) -> Optional[str]:
    """Full-route content id if ``pieces + candidate`` assembles contiguously to ``H``.

    ``None`` means the candidate does not close the route (or does not join at all), which is
    the case where the menu must keep it.  A non-``None`` answer means the assembled firing
    order is already a recorded execution and therefore must not be offered again.
    """
    try:
        actions = expand_segments(sorted(list(pieces) + [candidate],
                                         key=lambda r: (int(r.lo), int(r.hi))), view)
    except CompositionError:
        return None
    if len(actions) != int(H):
        return None
    return content_id(instance, actions)


def improved_prefix(view: RouteView, route: RouteRef) -> Optional[dict]:
    """Largest measured arrival improvement against completed, earlier rounds only."""
    best = None
    for k in range(1, route.n):
        key = route.state_at(k)
        prior = [(view.routes[r].arrival(i), r, i) for r, i in view.routes_through(key)
                 if view.routes[r].round < route.round]
        if not prior:
            continue
        old_g, old_id, old_k = min(prior)
        g = route.arrival(k)
        gain = old_g - g
        if gain <= 0 or (best is not None and (gain, k) <= (best["gain"], best["step"])):
            continue
        old_actions = view.routes[old_id].trace.actions[:old_k]
        new_actions = route.trace.actions[:k]
        difference = next((i for i, pair in enumerate(zip(old_actions, new_actions))
                           if pair[0] != pair[1]), None)
        best = {"round": route.round, "draw": route.draw_id, "route": route.route_id,
                "state": view.short_id(key), "step": k, "gain": gain, "arrival": g,
                "old_arrival": old_g, "old_route": old_id, "old_step": old_k,
                "remaining": route.remaining(k), "J": route.J,
                "actions": list(map(int, new_actions)), "first_change": None}
        if difference is not None:
            best["first_change"] = {"step": difference + 1,
                                    "old": list(map(int, old_actions[difference:difference + 4])),
                                    "new": list(map(int, new_actions[difference:difference + 4]))}
    return best


def fragments(view: RouteView, left_state: str, right_state: str, direction: str,
              query: str = "leg", cursor: int = 0, size: int = MAX_CARDS) -> MenuPage:
    """Real pieces that fill part of the open interval between the two frontiers.

    ``forward`` lists pieces that start exactly at ``left_state``; ``backward`` lists pieces
    that end exactly at ``right_state``.  A piece may stop at any recorded junction inside the
    interval, which is what leaves a smaller interval to fill next.  The program never
    concatenates anything the model did not pick.
    """
    lkey = view.key_of(left_state)
    # An open right interval has no far endpoint yet: pass "" and only junction cuts (plus
    # the route's own end) are offered, so nothing can close against a state that was never
    # chosen.
    rkey = view.key_of(right_state) if right_state else None
    ldepth = view.at[lkey][0][1] if lkey in view.at else 0
    rdepth = (view.at[rkey][0][1] if (rkey is not None and rkey in view.at) else None)
    cards: Dict[Tuple, FragmentCard] = {}
    if direction == "forward":
        for rid, k in view.routes_through(lkey):
            ref = view.routes[rid]
            if k != ldepth:
                continue
            cuts = {c for c in view.junction_depths(rid) if k < c < ref.n} | {ref.n}
            if rkey is not None:
                cuts |= {c for c in range(k + 1, ref.n + 1) if ref.state_at(c) == rkey}
            for c in sorted(cuts):
                if c <= k or (rdepth is not None and
                              (c > rdepth or (c == rdepth and ref.state_at(c) != rkey))):
                    continue
                cards[(rid, k, c)] = FragmentCard(
                    rid, left_state, view.short_id(ref.state_at(c)), k, c, ref.leg(k, c),
                    int(ref.round), (ref.state_at(c) == rkey if rkey is not None
                                     else ref.state_at(c) in view.goal_keys),
                    tuple(ref.sources))
    else:
        if rdepth is None:
            return _page([], cursor, size, "fragment/backward")
        for rid, k in view.routes_through(rkey):
            ref = view.routes[rid]
            if k != rdepth:
                continue
            cuts = {c for c in view.junction_depths(rid) if 0 < c < k} | {0}
            cuts |= {c for c in range(0, k) if ref.state_at(c) == lkey}
            for c in sorted(cuts):
                if c >= k or c < ldepth or (c == ldepth and ref.state_at(c) != lkey):
                    continue
                cards[(rid, c, k)] = FragmentCard(
                    rid, view.short_id(ref.state_at(c)), right_state, c, k, ref.leg(c, k),
                    int(ref.round), ref.state_at(c) == lkey, tuple(ref.sources))
    items = list(cards.values())
    if query == "recent":
        items.sort(key=lambda c: (-c.round, c.leg, c.route_id, c.lo))
    else:
        items.sort(key=lambda c: (c.leg, c.route_id, c.lo))
    return _page(items, cursor, size, f"fragment/{direction}/{query}")


def compose_exact(refs: Sequence[SegmentRef], view: RouteView, pn, H: Optional[int],
                  instance: str) -> dict:
    """Expand, replay and classify one composition the model actually specified.

    ``cross_route`` is true only when at least two different recorded route contents were used
    **and** the result is not simply an existing route under another name; a single route
    copied end to end, or a splice that lands exactly on an observed execution, is reported as
    a duplicate with its real makespan rather than counted as a new route.
    """
    out = {"ok": False, "reason": "", "J": None, "actions": [], "parents": [],
           "contents": 0, "cross_route": False, "duplicate_of": None, "trace": None,
           "replay": None}
    # The pieces are placed by interval, so the order the model named them in must not change
    # what is executed: sort by position, then require that the sorted list is contiguous.
    ordered = sorted(refs, key=lambda r: (int(r.lo), int(r.hi)))
    try:
        actions = expand_segments(ordered, view)
    except CompositionError as exc:
        out["reason"] = str(exc)
        return out
    out["actions"] = actions
    out["parents"] = [r.to_dict() for r in ordered]
    out["contents"] = len({r.route_id for r in ordered})
    if H is not None and len(actions) != int(H):
        out["reason"] = f"expanded to {len(actions)} firings, expected {H}"
        return out
    replay = replay_exact(pn, actions)
    out["replay"] = replay
    if replay["problems"]:
        out["reason"] = replay["problems"][0]
        return out
    if replay["J"] is None:
        out["reason"] = "the composed order did not finish at the goal"
        return out
    out["trace"] = trace_of(instance, replay)
    out["J"] = float(replay["J"])
    out["duplicate_of"] = view.by_content.get(content_id(instance, actions))
    out["cross_route"] = bool(out["contents"] >= 2 and out["duplicate_of"] is None)
    out["ok"] = True
    return out
