"""Model-driven dynamic replay over the verified-trajectory prefix tree.

The paper (Sec. 3.2) claims a specific division of labour, and this module is what
implements it:

* the **program** maintains the index and enforces budgets.  Every verified execution
  is inserted into a prefix tree whose nodes are action prefixes from the initial
  marking; each node stores the exact timed state, the elapsed clock, and the cheapest
  verified continuation that passes through it.  Every non-terminal prefix is
  addressable, and the directory is shown in bounded pages;
* the **model** decides what to look at.  It resolves an address, picks one of two
  retrieval modes (``branch``: different continuations under one prefix; ``state``:
  different prefixes that reach one timed state), sets an inspection budget, and then
  chooses which returned suffix, if any, to reuse;
* **the Petri net decides whether the reuse happened.**  A candidate order is executed
  from the initial marking and the execution is compared against the template: the
  prefix must be the template's prefix, the timed state after it must equal the
  anchor's state exactly, and the next actions must be the template's suffix.  The
  three levels -- shown, selected, actually continued -- are counted separately,
  because a template that was read but never executed is not reuse.

``PrefixTree`` (``lab/tree.py``) already holds the structure and the exact-state
index; this module adds the addressable directory, the request/response protocol, the
template algebra and the verification/accounting layer, and it never lets the model
address something that does not exist or inspect more records than it asked for.

Why this is a separate module rather than a patch of the shipped runner: the shipped
``agent_proposal/v2.2`` profile retrieves through a *round-range catalogue* and
composes *route segments*, which is a different mechanism from the tree described in
the paper.  Keeping both behind an explicit flag is what makes the difference between
them measurable instead of a rewrite that cannot be ablated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from rss.replay.exec import Trace, run_plan, state_key
from rss.replay.tree import PrefixTree

#: Retrieval modes the model may request.
BRANCH = "branch"
STATE = "state"
MODES = (BRANCH, STATE)

#: Which history the loop consults before proposing.  ``routes`` is the round-range
#: catalogue the shipped runner uses, ``tree`` is this module, ``none`` consults nothing.
ROUTES = "routes"
TREE = "tree"
NONE = "none"
BACKENDS = (ROUTES, TREE, NONE)


class ReplayError(ValueError):
    """A request the program refuses: bad address, bad mode, over-budget ask."""


def _state_after_keys(trace, rs=None) -> List[tuple]:
    """Exact keys of the states a trace reached, however the trace was recorded.

    ``lab.exec.run_plan`` records ``state_after`` as marking **and** remaining clocks.
    A trace converted from the decoder (``full_schedule.as_trace``) records only the
    marking, because the decoder keeps the clock vector separately in ``rs``.  Both are
    the flat ``R`` vector, so passing ``rs`` reconstructs the identical key instead of
    silently comparing a marking against a marking-plus-clock key.  If neither route is
    available the list ends short and the comparison fails closed: an unverifiable reuse
    is not a reuse.
    """
    after = list(getattr(trace, "state_after", None) or [])
    keys: List[tuple] = []
    for k, st in enumerate(after):
        if isinstance(st, dict) and st.get("remaining") is not None:
            keys.append(state_key(st))
            continue
        if rs is None or k >= len(rs) or not isinstance(st, dict):
            break
        marking = st.get("marking")
        if marking is None:
            break
        keys.append(state_key({"marking": marking, "remaining": rs[k]}))
    return keys


# --------------------------------------------------------------------- requests
@dataclass
class ReplayRequest:
    """What the model asks for: one address, one mode, one budget, chosen reuses."""
    address: str
    mode: str = BRANCH
    budget: int = 4
    reuse: List[str] = field(default_factory=list)     # template ids, empty = abstain

    def validate(self, controller: ReplayController) -> None:
        if self.mode not in MODES:
            raise ReplayError(f"mode must be one of {MODES}, got {self.mode!r}")
        if not isinstance(self.budget, int) or self.budget < 0:
            raise ReplayError("budget must be a non-negative integer")


@dataclass
class Record:
    """One candidate the program is willing to show for a query."""
    address: str
    kind: str                 # "branch" | "state" | "marking"
    action: Optional[int] = None
    delta: Optional[float] = None
    depth: int = 0
    g: float = 0.0
    steps_left: Optional[int] = None
    best_ms: Optional[float] = None
    exact_state: bool = False
    detail: str = ""


@dataclass
class Template:
    """A reuse candidate: an anchor prefix plus a recorded suffix."""
    tid: str
    anchor: int
    source: Optional[int]
    prefix_actions: List[int]
    suffix_actions: List[int]
    g: float
    d: float
    j_est: float
    cross_prefix: bool
    detail: str = ""


@dataclass
class ReuseOutcome:
    """What actually happened when the candidate order was executed."""
    tid: str
    verified: bool
    executed: bool
    prefix_matched: bool
    state_matched: bool
    suffix_matched: bool
    cross_prefix: bool
    makespan: Optional[float]
    actions: List[int]
    reason: str = ""
    #: who ran the candidate: the controller itself, or the caller's own pipeline
    #: (the loop already decodes and verifies every row, so re-running it here would
    #: double the simulation cost of the ablation without adding a check)
    executed_by: str = "controller"

    def to_dict(self) -> dict:
        return {"tid": self.tid, "verified": bool(self.verified),
                "executed": bool(self.executed),
                "prefix_matched": bool(self.prefix_matched),
                "state_matched": bool(self.state_matched),
                "suffix_matched": bool(self.suffix_matched),
                "cross_prefix": bool(self.cross_prefix),
                "makespan": self.makespan, "reason": self.reason,
                "executed_by": self.executed_by}


# ------------------------------------------------------------------- controller
class ReplayController:
    """Addressable view of the tree plus the query/template/verify protocol."""

    def __init__(self, tree: PrefixTree, instance: Optional[str] = None,
                 page_size: int = 8, budget_cap: int = 8):
        self.tree = tree
        self.instance = instance or tree.instance
        self.page_size = max(1, int(page_size))
        self.budget_cap = max(0, int(budget_cap))
        self.stats = {
            "queries": 0, "records_shown": 0, "records_inspected": 0,
            "requests_refused": 0, "budget_clipped": 0,
            "templates_offered": 0, "templates_selected": 0,
            "reuse_verified": 0, "reuse_failed": 0,
            "cross_prefix_verified": 0, "novel_splices": 0,
            "marking_only_refused": 0,
        }

    # ------------------------------------------------------------- addressing
    @staticmethod
    def address(nid: int) -> str:
        return f"n{int(nid)}"

    def resolve(self, address: str) -> int:
        """Turn ``n17`` into a node id, refusing anything the tree does not hold."""
        if not isinstance(address, str) or not address.startswith("n"):
            raise ReplayError(f"address must look like n<id>, got {address!r}")
        try:
            nid = int(address[1:])
        except ValueError as exc:
            raise ReplayError(f"address {address!r} has no integer id") from exc
        if nid not in self.tree.nodes:
            raise ReplayError(f"address {address!r} is not in the tree")
        return nid

    def non_terminal(self) -> List[int]:
        """Every prefix that still has at least one recorded continuation."""
        return sorted(nid for nid, n in self.tree.nodes.items() if n.children)

    # -------------------------------------------------------------- directory
    def directory(self, page: int = 1) -> dict:
        """Bounded page over every addressable prefix.

        The directory is the model's only way to learn which addresses exist, so it
        must be able to reach all of them: the union over pages equals
        ``non_terminal()``.  It shows bookkeeping quantities only -- depth, elapsed
        clock, steps still needed, cheapest finished makespan under the node, how many
        continuations and visits -- never a ranking of what to reuse.
        """
        ids = self.non_terminal()
        pages = max(1, (len(ids) + self.page_size - 1) // self.page_size)
        page = min(max(1, int(page)), pages)
        start = (page - 1) * self.page_size
        entries = []
        for nid in ids[start:start + self.page_size]:
            node = self.tree.nodes[nid]
            entries.append({
                "address": self.address(nid),
                "depth": node.depth,
                "g": round(float(node.g), 3),
                "steps_left": self.tree.remaining_budget(nid),
                "best_ms": self._subtree_best(nid),
                "children": len(node.children),
                "visits": node.visits,
            })
        return {"page": page, "pages": pages, "total": len(ids),
                "entries": entries}

    def _subtree_best(self, nid: int) -> Optional[float]:
        memo: Dict[int, Optional[float]] = {}

        def go(x: int) -> Optional[float]:
            if x in memo:
                return memo[x]
            node = self.tree.nodes[x]
            best = node.best_ms
            for c in node.children.values():
                v = go(c)
                if v is not None and (best is None or v < best):
                    best = v
            memo[x] = best
            return best

        return go(nid)

    # ----------------------------------------------------------------- queries
    def query(self, address: str, mode: str, budget: int) -> dict:
        """Return at most ``budget`` records for one address, and what was inspected.

        ``inspected`` counts every candidate examined, including ones the program
        refuses to offer (a marking-only state match, for instance).  That is the
        honest cost of the query: the model paid for the scan, not for the survivors.
        """
        self.stats["queries"] += 1
        if mode not in MODES:
            self.stats["requests_refused"] += 1
            raise ReplayError(f"mode must be one of {MODES}, got {mode!r}")
        if budget < 0:
            self.stats["requests_refused"] += 1
            raise ReplayError("budget must be non-negative")
        if budget > self.budget_cap:
            self.stats["budget_clipped"] += 1
            budget = self.budget_cap
        nid = self.resolve(address)
        node = self.tree.nodes[nid]
        if mode == BRANCH and not node.children:
            self.stats["requests_refused"] += 1
            raise ReplayError(f"{address} is terminal; it has no continuation to "
                              f"compare")

        records: List[Record] = []
        inspected = 0
        if mode == BRANCH:
            for action, child in sorted(node.children.items()):
                inspected += 1
                if len(records) >= budget:
                    continue
                cn = self.tree.nodes[child]
                records.append(Record(
                    address=self.address(child), kind=BRANCH, action=int(action),
                    delta=round(float(cn.delta), 3), depth=cn.depth,
                    g=round(float(cn.g), 3),
                    steps_left=self.tree.remaining_budget(child),
                    best_ms=self._subtree_best(child), exact_state=True,
                    detail="same prefix, different next firing"))
        else:
            key = node.state
            exact = self.tree.same_state(key) if key is not None else []
            marking = []
            if key is not None:
                mk = key[0] if isinstance(key, tuple) else None
                if mk is not None:
                    marking = [n for n in self.tree.mark_index.get(mk, [])
                               if n in self.tree.nodes]
            for other in sorted(set(exact)):
                inspected += 1
                if other == nid or len(records) >= budget:
                    continue
                on = self.tree.nodes[other]
                records.append(Record(
                    address=self.address(other), kind=STATE, depth=on.depth,
                    g=round(float(on.g), 3),
                    steps_left=self.tree.remaining_budget(other),
                    best_ms=self._subtree_best(other), exact_state=True,
                    detail="different prefix, identical marking and clocks"))
            for other in sorted(set(marking) - set(exact)):
                inspected += 1
                if len(records) >= budget:
                    continue
                on = self.tree.nodes[other]
                records.append(Record(
                    address=self.address(other), kind="marking", depth=on.depth,
                    g=round(float(on.g), 3),
                    steps_left=None, best_ms=self._subtree_best(other),
                    exact_state=False,
                    detail="same marking, different clocks: not reusable"))

        self.stats["records_shown"] += len(records)
        self.stats["records_inspected"] += inspected
        return {"address": self.address(nid), "mode": mode, "budget": budget,
                "inspected": inspected, "shown": len(records),
                "records": records}

    # --------------------------------------------------------------- templates
    def template(self, anchor_address: str, source_address: Optional[str] = None,
                 tid: Optional[str] = None) -> Template:
        """Build the reuse candidate the model asked for, or refuse it.

        With no ``source`` the anchor's own cheapest continuation is used (reuse of
        one's own history).  With a ``source`` the anchor and the source must stand in
        exactly the same timed state: equal marking with different clocks is refused,
        because appending a suffix recorded under other clocks does not execute.
        """
        anchor = self.resolve(anchor_address)
        if source_address is None:
            term = self.tree.best_terminal(anchor)
            if term is None:
                raise ReplayError(f"{anchor_address} has no verified continuation")
            prefix = self.tree.prefix_actions(anchor)
            full = self.tree.prefix_actions(term)
            suffix = full[len(prefix):]
            g = float(self.tree.nodes[anchor].g)
            d = float(self.tree.nodes[term].best_ms or 0.0) - g
            cross = False
            src = anchor
        else:
            src = self.resolve(source_address)
            a_state, s_state = self.tree.nodes[anchor].state, self.tree.nodes[src].state
            if a_state is None or s_state is None or a_state != s_state:
                self.stats["marking_only_refused"] += 1
                raise ReplayError(
                    f"{anchor_address} and {source_address} are not in the same "
                    f"timed state; a marking match is not enough")
            prefix = self.tree.prefix_actions(anchor)
            src_full = self.tree.prefix_actions(src)
            term = self.tree.best_terminal(src)
            if term is None:
                raise ReplayError(f"{source_address} has no verified continuation")
            src_path = self.tree.prefix_actions(term)
            suffix = src_path[len(src_full):]
            g = float(self.tree.nodes[anchor].g)
            d = float(self.tree.nodes[term].best_ms or 0.0) - float(self.tree.nodes[src].g)
            cross = prefix != src_full
        t = Template(tid=tid or f"t{self.stats['templates_offered'] + 1}",
                     anchor=anchor, source=src, prefix_actions=list(prefix),
                     suffix_actions=list(suffix), g=g, d=d, j_est=g + d,
                     cross_prefix=cross,
                     detail=("own continuation" if source_address is None
                             else "cross-prefix suffix"))
        self.stats["templates_offered"] += 1
        return t

    # ------------------------------------------------------------ verification
    def verify(self, tpl: Template, tag: str = "reuse",
               trace: Optional[Trace] = None,
               rs: Optional[Sequence[Sequence[float]]] = None) -> ReuseOutcome:
        """Execute the candidate and check that the reuse actually happened.

        The check is on the execution, not on the candidate: the prefix must be the
        template's prefix, the timed state after it must equal the anchor's state
        exactly, and the following actions must be the template's suffix.  A candidate
        that the mask forces to reorder fails here, which is the point -- a template
        that was read is not a template that was reused.

        ``trace`` lets the caller hand over an execution it has already run (the loop
        decodes and verifies every candidate anyway), so the check costs no extra
        simulation.  ``rs`` is the per-firing remaining-clock vector for traces that
        record the marking only -- without it the exact comparison fails closed.
        """
        self.stats["templates_selected"] += 1
        plan = list(tpl.prefix_actions) + list(tpl.suffix_actions)
        if trace is None:
            trace = run_plan(self.instance, plan, tag=tag)
            executed_by = "controller"
        else:
            executed_by = "caller"
        executed = trace.outcome == "completed"
        actions = [int(a) for a in trace.actions]
        p = len(tpl.prefix_actions)
        prefix_matched = actions[:p] == list(tpl.prefix_actions)
        node_state = self.tree.nodes[tpl.anchor].state
        if not prefix_matched:
            state_matched = False
        elif p == 0:
            state_matched = True                  # the root is the initial state
        else:
            keys = _state_after_keys(trace, rs)
            if p - 1 >= len(keys):
                state_matched = False             # nothing exact to compare against
            else:
                # a node stores the state *reached by* its prefix, i.e. the state after
                # its last action, so the comparison uses ``state_after[p-1]``
                state_matched = (node_state is not None and keys[p - 1] == node_state)
        suffix_matched = (prefix_matched and state_matched
                          and actions[p:p + len(tpl.suffix_actions)]
                          == list(tpl.suffix_actions))
        verified = bool(executed and prefix_matched and state_matched
                        and suffix_matched)
        reason = ""
        if not executed:
            reason = f"execution ended as {trace.outcome}"
        elif not prefix_matched:
            reason = "execution diverged inside the prefix"
        elif not state_matched:
            reason = "timed state after the prefix differs from the anchor"
        elif not suffix_matched:
            reason = "suffix was not executed as recorded"
        if verified:
            self.stats["reuse_verified"] += 1
            if tpl.cross_prefix:
                self.stats["cross_prefix_verified"] += 1
            if tpl.source is not None and tpl.prefix_actions:
                self.stats["novel_splices"] += 1
        else:
            self.stats["reuse_failed"] += 1
        return ReuseOutcome(tid=tpl.tid, verified=verified, executed=executed,
                            prefix_matched=prefix_matched,
                            state_matched=state_matched,
                            suffix_matched=suffix_matched,
                            cross_prefix=tpl.cross_prefix,
                            makespan=trace.makespan, actions=actions,
                            reason=reason, executed_by=executed_by)

    # -------------------------------------------------------------- describing
    def describe(self, tpl: Template) -> dict:
        """The template as the loop stores it: addresses plus the full plan."""
        return {"tid": tpl.tid,
                "anchor": self.address(tpl.anchor),
                "source": (None if tpl.source is None else self.address(tpl.source)),
                "prefix": [int(a) for a in tpl.prefix_actions],
                "suffix": [int(a) for a in tpl.suffix_actions],
                "g": float(tpl.g), "d": float(tpl.d), "j_est": float(tpl.j_est),
                "cross_prefix": bool(tpl.cross_prefix),
                "detail": tpl.detail}


# ------------------------------------------------------------------ prompting
def render_directory(page: dict) -> str:
    """The directory screen: bookkeeping only, no recommendation.

    Rows are lettered so the loop can offer the page as a menu: the letter in row ``i``
    is the label the model answers with, and navigation letters are appended after the
    last row by the caller.
    """
    lines = [f"# Recorded library: {page['total']} addressable prefixes "
             f"(page {page['page']}/{page['pages']})",
             "# columns: address, firings so far, clock, firings still needed, "
             "cheapest finish under it, continuations, visits"]
    for i, e in enumerate(page["entries"]):
        ms = "-" if e["best_ms"] is None else f"{e['best_ms']:.0f}"
        left = "-" if e["steps_left"] is None else str(e["steps_left"])
        lines.append(f"{chr(65 + i)}) {e['address']}  depth {e['depth']}  "
                     f"g {e['g']:.0f}  left {left}  best {ms}  "
                     f"children {e['children']}  visits {e['visits']}")
    lines.append("")
    lines.append("Choose one address, one mode (branch|state), an inspection budget, "
                 "and optionally the templates to reuse.")
    return "\n".join(lines)


def render_query(result: dict) -> str:
    """The query reply: what was inspected, and what the budget allowed to show."""
    head = (f"# {result['mode']} query at {result['address']}: inspected "
            f"{result['inspected']}, shown {result['shown']} of budget "
            f"{result['budget']}")
    lines = [head]
    for r in result["records"]:
        bits = [r.address, r.kind, f"depth {r.depth}", f"g {r.g:.0f}"]
        if r.steps_left is not None:
            bits.append(f"left {r.steps_left}")
        if r.best_ms is not None:
            bits.append(f"best {r.best_ms:.0f}")
        if r.action is not None:
            bits.append(f"next T{r.action}")
        bits.append("exact" if r.exact_state else "NOT reusable")
        lines.append("  " + "  ".join(bits))
    if not result["records"]:
        lines.append("  (empty)")
    return "\n".join(lines)


def parse_request(text: str) -> ReplayRequest:
    """Parse the model's reply.  Strict on purpose: an unreadable answer is refused.

    Accepted form, one field per line, order free::

        ADDRESS: n17
        MODE: branch
        BUDGET: 4
        REUSE: t1, t3        (or REUSE: none)
    """
    fields: Dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, _, value = line.partition(":")
        fields[key.strip().upper()] = value.strip()
    if "ADDRESS" not in fields:
        raise ReplayError("reply must name an ADDRESS")
    mode = fields.get("MODE", BRANCH).lower()
    try:
        budget = int(fields.get("BUDGET", "4"))
    except ValueError as exc:
        raise ReplayError("BUDGET must be an integer") from exc
    reuse_raw = fields.get("REUSE", "none").strip()
    reuse = [] if reuse_raw.lower() in ("none", "-", "") else [
        x.strip() for x in reuse_raw.split(",") if x.strip()]
    return ReplayRequest(address=fields["ADDRESS"], mode=mode, budget=budget,
                         reuse=reuse)
