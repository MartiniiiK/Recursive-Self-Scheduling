"""Evidence providers for the three round-level arms.

* ``None``   -- no evidence block: the model sees only the live state.
* ``frozen`` -- the fixed seed library, queried with the same state descriptor
  the old pipeline used.  The pool never changes between rounds, so this arm
  isolates "the model gets reusable schedules" from "the pool learns".
* ``tree``   -- the round-built prefix tree: the protected best continuation,
  the sibling outcomes at the current prefix, common-prefix divergences,
  same-state convergences, and deadlock counterexamples.

Every quantity rendered here comes from a replayed environment run; nothing is
the model's own claim.  The template string is versioned so a run's prompts can
be traced back to the format that produced them.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from rsi.library import FULL, TrajectoryLibrary
from rsi.rollout import Roller

from .exec import state_key
from .tree import PrefixTree

PROMPT_VERSION = "evidence-2026-11-28a"


class _Rollers:
    def __init__(self):
        self.d = {}

    def get(self, name: str) -> Roller:
        if name not in self.d:
            self.d[name] = Roller(name)
        return self.d[name]


_ROLLERS = _Rollers()


def _acts(a: Sequence[int]) -> str:
    return " ".join(f"T{int(x)}" for x in a) if a else "(none)"


def tree_evidence(tree: PrefixTree, prefix: Sequence[int], state: dict,
                  best_path: Optional[Sequence[int]], max_chars: int = 1500) -> str:
    if tree is None or not tree.nodes:
        return ""
    prefix = [int(a) for a in prefix]
    lines: List[str] = [f"# Verified evidence from this instance's replay tree "
                        f"(template {PROMPT_VERSION})",
                        "(all makespans below were produced by the simulator and "
                        "replayed from the initial marking; a field that has no "
                        "measurement is written as unknown instead of being "
                        "guessed)"]

    # 1. protected best continuation
    if best_path:
        best_path = [int(a) for a in best_path]
        k = 0
        while k < min(len(best_path), len(prefix)) and best_path[k] == prefix[k]:
            k += 1
        if k == len(prefix):
            tail = best_path[len(prefix):][:10]
            lines.append(f"- Best verified schedule so far: J={tree_best(tree)}. "
                         f"From the current state its next actions are: {_acts(tail)}")
        else:
            lines.append(f"- Best verified schedule so far: J={tree_best(tree)}. "
                         f"It agrees with this attempt for {k} steps, then chose "
                         f"T{best_path[k]} instead of T{prefix[k]}.")

    # 2. outcomes of the actions already tried from the current prefix.  Only an
    #    exact prefix may be described as "this prefix": the deepest reachable
    #    ancestor is a different state, and lending it the current state's name
    #    is how a new state inherits its sibling's evidence.
    exact = tree.match_exact(prefix)
    node = tree.nodes.get(exact) if exact is not None else None
    anc, matched = tree.match_with_depth(prefix)
    if node is not None and len(node.children) >= 1:
        memo_best, memo_dead = {}, {}
        rows = []
        for a, cid in sorted(node.children.items()):
            child = tree.nodes[cid]
            b = tree._subtree_best(cid, memo_best)
            d = tree._subtree_deadlocks(cid, memo_dead)
            tag = f"best J={b:g}" if b is not None else "no completion"
            if d:
                tag += f", {d} deadlock(s)"
            # per-enabled-action evidence, in the fields the reader needs to
            # compare two actions: how often it was taken, how often it finished,
            # and what the best verified suffix from it cost.  Unknown stays
            # unknown: a node nobody reached has no measurement, and inventing a
            # zero there would read as "tried and failed".
            rows.append(f"T{a} -> {tag}; n={child.visits}, "
                        f"completed={1 if b is not None else 0}, "
                        f"deadlocks={d}, "
                        f"suffix_cost={'unknown' if b is None else format(b - child.g, 'g')}")
        lines.append("- Actions already tried from this exact prefix: "
                     + "; ".join(rows))
    elif anc != 0 and matched < len(prefix):
        # state the divergence honestly and say nothing about what would happen
        # after this branch: the tree has no measurement for it
        lines.append(f"- This attempt is new from step {matched} onwards; the "
                     f"closest recorded prefix agrees for {matched} of "
                     f"{len(prefix)} actions, so no outcome is known for this "
                     f"branch yet.")

    # 3. common-prefix divergences
    for d in tree.divergences(top=2):
        pre = d["prefix"]
        if len(pre) > 8:
            pre = pre[:8]
        lines.append(
            f"- Same prefix [{_acts(pre)}] then a branch: choosing T"
            f"{d['better']['action']} reached J={d['better']['best_ms']}; "
            f"choosing T{d['worse']['action']} "
            + ("deadlocked"
               if d["worse"]["best_ms"] is None else
               f"reached J={d['worse']['best_ms']}")
            + f" ({d['worse']['deadlocks']} deadlock(s)).")

    # 4. the same physical state reached by a different prefix
    try:
        hits = tree.same_state(state_key(state))
    except Exception:
        hits = []
    if len(hits) >= 2:
        # A shared exact state makes the other branch's suffix legal here, so the
        # comparable quantity is what it still costs from that node, not its
        # absolute makespan: quoting J would compare two different clocks.
        memo = {}
        rows = []
        for h in hits:
            n = tree.nodes.get(h)
            if n is None:
                continue
            b = tree._subtree_best(h, memo)
            if b is None:
                continue
            rows.append((float(b) - float(n.g), int(h), float(b)))
        rows.sort()
        if rows:
            rest, _h, absolute = rows[0]
            tail = tree.remaining_budget(_h)
            lines.append(
                f"- This exact physical state (same marking and same remaining "
                f"times) was reached by {len(hits)} different action prefixes; "
                f"the cheapest verified continuation from it costs {rest:g} more "
                f"and ends at J={absolute:g}"
                + (f", {tail} actions left." if tail is not None else "."))

    # 5. deadlock counterexamples
    ces = tree.counterexamples(top=2)
    if ces:
        parts = [f"prefix [{_acts(c['prefix'][:6])}] -> "
                 f"{c['deadlocks']} deadlock(s)" for c in ces]
        lines.append("- Measured dead ends: " + "; ".join(parts))

    if len(lines) <= 2:
        lines.append("- No branch of this instance has been completed yet; the tree "
                     "holds only the current attempt.")
    out = "\n".join(lines)
    return out[:max_chars]


def tree_best(tree: PrefixTree) -> str:
    best = tree.nodes[0].best_ms
    return f"{best:g}" if best is not None else "none"


def tree_evidence_summary(tree: PrefixTree, best_path: Optional[Sequence[int]],
                          max_chars: int = 700) -> str:
    """State-free summary for the edit-proposal prompt.

    The edit prompt is written *before* execution, so there is no live state to
    condition on.  What can still be shown is what the tree learned about
    branching and dead ends; that is what should steer which positions to edit.
    """
    if tree is None:
        return ""
    lines = ["# Verified evidence from this instance's replay tree"]
    if best_path:
        lines.append(f"- Best verified schedule so far: J={tree_best(tree)}, "
                     f"{len(best_path)} decisions.")
    for d in tree.divergences(top=2):
        lines.append(f"- At depth {d['depth']}: choosing T{d['better']['action']} "
                     f"reached J={d['better']['best_ms']}, choosing "
                     f"T{d['worse']['action']} "
                     + ("deadlocked" if d["worse"]["best_ms"] is None else
                        f"reached J={d['worse']['best_ms']}") + ".")
    ces = tree.counterexamples(top=2)
    for c in ces:
        lines.append(f"- Measured dead end after {len(c['prefix'])} decisions "
                     f"({c['deadlocks']} deadlock(s)).")
    return "\n".join(lines)[:max_chars]


def frozen_summary(lib: TrajectoryLibrary, instance: str,
                   max_tokens: int = 350) -> str:
    """State-free excerpt of the frozen library, for the same prompt slot."""
    fam = lib.family(instance)
    rows = [e for e in lib.family_entries(fam, FULL)
            if e.instance == instance and e.makespan is not None]
    rows.sort(key=lambda e: e.makespan)
    if not rows:
        return ""
    return ("# Schedules in the fixed seed library (frozen, same every round)\n"
            + lib.render(rows[:3], max_tokens=max_tokens))


class FrozenEvidence:
    """Fast state-conditioned retrieval from the frozen seed library.

    ``TrajectoryLibrary.retrieve`` re-vectorises every pool entry on every call,
    which costs ~0.6 s of pure Python per decision -- minutes per evaluation and
    hours over an ablation.  The pool is frozen, so its vectors are computed
    once here and a query is a matrix subtraction.  The scoring is exactly the
    library's: Euclidean distance minus ``0.1 * quality``.
    """

    def __init__(self, lib: TrajectoryLibrary, instance: str):
        from rsi.library import ELITE
        cfg = lib.cfg
        fam = lib.family(instance)
        self.lib = lib
        self.instance = instance
        self.k = cfg.top_k_fragments
        self.elites = [e for e in lib.family_entries(fam, FULL) if e.tier == ELITE]
        self.elites.sort(key=lambda e: e.makespan or float("inf"))
        self.elites = self.elites[:cfg.max_elite_solutions]
        pool = [e for e in lib.family_entries(fam, cfg.retrieval_kind) if e.steps]
        if len(pool) < self.k:
            pool += [e for e in lib.entries
                     if e.kind == cfg.retrieval_kind and e.family != fam and e.steps]
        self.pool = pool
        self.mat = (np.stack([lib.state_vec(e.steps[0]) for e in pool])
                    if pool else None)
        self.quality = (np.array([e.quality for e in pool], dtype=np.float64)
                        if pool else None)

    def render(self, state: dict, prefix: Sequence[int] = (),
               max_tokens: int = 520) -> str:
        roller = _ROLLERS.get(self.instance)
        m = np.asarray(state["marking"], dtype=np.int64)
        r = np.asarray(state["remaining"], dtype=np.float32).reshape(
            roller._sim.R.shape)
        sim = roller.reset(m, r)
        mask = roller.enabled(sim)
        acts, raw = roller.pf.raw_candidates(sim.M, sim.R, mask, roller.ctx())
        if not acts:
            return ""
        feats = {k: v for k, v in raw.items() if len(v) == len(acts)}
        w = float(state.get("W", 0.0)) or 1.0
        rec = {"work_fraction": float(state.get("work", 0.0)) / w,
               "clock_fraction": float(state.get("clock", 0.0)) / w,
               "n_feasible": len(acts),
               "feasible": [{"transition": int(t),
                             "features": {k: float(v[i]) for k, v in feats.items()}}
                            for i, t in enumerate(acts)]}
        q = self.lib.state_vec(rec)
        idx = np.argsort(np.linalg.norm(self.mat - q, axis=1)
                         - 0.1 * self.quality)[:self.k]
        entries = list(self.elites) + [self.pool[i] for i in idx]
        if not entries:
            return ""
        return ("# Schedules retrieved from the fixed seed library\n"
                "(this library is frozen and identical in every round)\n"
                + self.lib.render(entries, max_tokens=max_tokens))


_FROZEN: dict = {}


def frozen_evidence(lib: TrajectoryLibrary, instance: str, state: dict,
                    prefix: Sequence[int] = (), max_tokens: int = 520) -> str:
    """State-conditioned retrieval from the frozen seed library (cached)."""
    if lib is None:
        return ""
    key = (id(lib), instance)
    if key not in _FROZEN:
        _FROZEN[key] = FrozenEvidence(lib, instance)
    return _FROZEN[key].render(state, prefix, max_tokens)


# --------------------------------------------------------------------- graph
def _approx_tokens(text: str) -> int:
    """Rough token count; the prompt budget only needs to stay conservative."""
    return max(1, len(text) // 4)


def trim_to_tokens(text: str, limit: int) -> str:
    """Trim text to an approximate token budget, never splitting a line."""
    if limit <= 0:
        return ""
    out, used = [], 0
    for line in text.splitlines():
        t = _approx_tokens(line) + 1
        if used + t > limit:
            break
        out.append(line)
        used += t
    if not out and text:
        return text[: max(1, limit * 4)]
    return "\n".join(out)


GLOBAL_TOKEN_LIMIT = 384
LOCAL_TOKEN_LIMIT = 160
GRAPH_TEMPLATE_VERSION = "graph-evidence-2026-11-29a"


class GraphEvidence:
    """Round-level context built from one graph snapshot, plus per-state evidence.

    The context is built **once per round** and every sampling group in that round
    sees the same text: a context that changed between groups would make the groups
    incomparable while looking identical.

    Model-driven path selection is optional.  When an ``llm`` is supplied it is
    asked which of the legal path ids to expand (at most two generations and four
    graph queries per round); every id it returns is validated against the
    overview, and any parse failure falls back to the deterministic overview.  The
    text is prose advice — the actual trajectory is produced by the categorical
    head, so a bad sentence cannot corrupt an execution.
    """

    def __init__(self, view, *, global_limit: int = GLOBAL_TOKEN_LIMIT,
                 local_limit: int = LOCAL_TOKEN_LIMIT, queries: int = 4,
                 generations: int = 2):
        self.view = view
        self.global_limit = int(global_limit)
        self.local_limit = int(local_limit)
        self.queries = int(queries)
        self.generations = int(generations)

    # ------------------------------------------------------------------ build
    def build_round_context(self, llm=None, *, snapshot_round: Optional[int] = None
                            ) -> dict:
        ov = self.view.overview(success_limit=3, failure_limit=2)
        legal = {p["path_id"] for p in ov.successes} | \
                {p["path_id"] for p in ov.failures}
        lines = [f"# Graph of verified schedules (snapshot round "
                 f"{self.view.snapshot_round if snapshot_round is None else snapshot_round})",
                 f"States {ov.n_states}, edges {ov.n_edges}, paths {ov.n_paths} "
                 f"({ov.n_completed} completed, {ov.n_deadlock} deadlocked)."]
        if ov.best_path:
            lines.append(f"Best verified schedule: path {ov.best_path['path_id']} "
                         f"J={ov.best_path['J']:g} in "
                         f"{ov.best_path['n_steps']} firings.")
        for p in ov.successes:
            lines.append(f"- success path {p['path_id']}: J={p['J']:g}, "
                         f"{p['n_steps']} firings, resource order "
                         f"{p['signature'] or 'unknown'}")
        for p in ov.failures:
            lines.append(f"- dead end path {p['path_id']}: "
                         f"{p['n_steps']} firings")
        used_q = 0
        used_g = 0
        picked: List[int] = []
        if llm is not None and legal and self.generations > 0:
            ask = ("These are the verified schedules of a scheduling search.\n"
                   + "\n".join(lines)
                   + "\n\nName at most three path ids whose differences matter most, "
                     "one per line as 'PATH: <id>'.")
            try:
                out = llm.generate([ask], temperature=0.3, max_new_tokens=48)[0]
                used_g += 1
                for line in out.splitlines():
                    for tok in line.replace(":", " ").split():
                        if tok.isdigit() and int(tok) in legal and \
                                int(tok) not in picked:
                            picked.append(int(tok))
                picked = picked[:3]
            except Exception:
                picked = []
            for pid in picked:
                if used_q >= self.queries:
                    break
                sl = self.view.read_path(pid)
                used_q += 1
                if sl is None:
                    continue
                steps = ", ".join(f"T{s['tid']}@{s['g']:g}"
                                  for s in sl.steps[:8])
                lines.append(f"- path {pid} ({sl.outcome}, J={sl.J}): {steps}")
            if picked and used_q < self.queries and len(picked) >= 2:
                try:
                    cmp = self.view.compare_paths(picked[0], picked[1])
                    used_q += 1
                    if cmp is not None:
                        lines.append(
                            f"- paths {picked[0]} and {picked[1]} share "
                            f"{cmp.shared_states} identical states; "
                            f"J {cmp.left_J} vs {cmp.right_J}")
                except Exception:
                    pass
        text = trim_to_tokens("\n".join(lines), self.global_limit)
        return {"text": text, "overview": ov.to_dict(), "picked_paths": picked,
                "queries": used_q, "generations": used_g,
                "template": GRAPH_TEMPLATE_VERSION,
                "snapshot_round": self.view.snapshot_round}

    # ------------------------------------------------------------------ local
    def state_evidence(self, state: dict, enabled: Sequence[int]) -> str:
        """Per-decision evidence: what each enabled transition has done before."""
        from .reachability import key_from_state
        try:
            ev = self.view.state(key_from_state(state))
        except Exception:
            ev = None
        if ev is None:
            return trim_to_tokens(
                "# This state is new to the graph: none of the transitions below "
                "has been tried from here.", self.local_limit)
        rows = []
        seen = {e.tid: e for e in ev.edges}
        for a in enabled:
            e = seen.get(int(a))
            if e is None:
                rows.append(f"T{a}: unobserved from this state")
            else:
                rows.append(f"T{a}: tried {e.visits}x, delta {e.delta:g}")
        head = (f"# This exact state was reached by {ev.prefix_count} prefix(es); "
                f"cheapest verified suffix "
                + ("unknown" if ev.suffix_cost is None
                   else f"{ev.suffix_cost:g} in {ev.suffix_hops} firings"))
        return trim_to_tokens("\n".join([head, "- " + "; ".join(rows)]),
                              self.local_limit)


# ---------------------------------------------------------------------------
# Round-level evidence for the whole-schedule loop (record_search profile).
#
# The functions above serve the per-decision pipeline: they render a prefix tree's
# sibling outcomes and same-state hits for the *next single decision*.  A whole-schedule
# proposal needs something different -- a statement about two complete routes that a reader
# can check against the next batch of 16.  That is what follows.
# ---------------------------------------------------------------------------

@dataclass
class EvidencePacket:
    """What is actually handed to the model, with everything needed to audit it.

    ``text`` is the exact block that goes into the guided prompt; ``fields`` keeps the
    structured form so the report can state what was claimed without re-parsing prose.
    """
    snapshot_id: str = ""
    evidence_id: str = ""
    kind: str = "unknown"
    trace_ids: List[str] = field(default_factory=list)
    prefix_or_state_ref: dict = field(default_factory=dict)
    alternatives: List[dict] = field(default_factory=list)
    outcomes: List[dict] = field(default_factory=list)
    claim_scope: dict = field(default_factory=dict)
    previous_feedback: dict = field(default_factory=dict)
    interval: dict = field(default_factory=dict)
    critical: List[dict] = field(default_factory=list)
    domain: dict = field(default_factory=dict)
    text: str = ""
    exact: bool = False
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"snapshot_id": self.snapshot_id, "evidence_id": self.evidence_id,
                "kind": self.kind, "trace_ids": list(self.trace_ids),
                "prefix_or_state_ref": self.prefix_or_state_ref,
                "alternatives": self.alternatives, "outcomes": self.outcomes,
                "claim_scope": self.claim_scope,
                "previous_feedback": self.previous_feedback,
                "interval": self.interval, "critical": self.critical,
                "exact": self.exact, "warnings": list(self.warnings),
                "text_sha": hashlib.sha256(self.text.encode()).hexdigest()[:16]}


def _seq(acts: Sequence[int], lo: int = 0, hi: Optional[int] = None) -> str:
    seq = list(acts)[lo:hi]
    return " ".join(f"T{int(t)}" for t in seq) if seq else "(empty)"


def claim_domain(net) -> dict:
    """The legal resource/event domain, so an 'unknown' packet can still be actionable."""
    from .hypothesis import contended_resources

    cons = contended_resources(net)
    return {"resources": [r for r, ts in cons.items() if len(ts) >= 2],
            "transitions_by_resource": {int(r): [int(t) for t in ts]
                                        for r, ts in cons.items()},
            "n_transitions": int(net.n_t), "H": int(net.H)}


def critical_note(trace, roller, max_steps: int = 2) -> List[dict]:
    """Up to ``max_steps`` critical-chain steps, as plain facts.

    Only called for a new record, a selected contrast or a counterexample: the chain walk is
    the most expensive analysis in the loop and its answer does not change for a trace that
    has not been re-analysed.
    """
    try:
        from .critical import analyse
        rep = analyse(trace, roller)
    except Exception as exc:                       # analysis must never stop a round
        return [{"error": str(exc)[:120]}]
    out: List[dict] = []
    for st in rep.steps[:max_steps]:
        out.append({"step": int(st.step), "transition": int(st.transition),
                    "start": round(float(st.start), 3), "delta": round(float(st.delta), 3),
                    "cause": st.cause, "waited": round(float(st.gap), 3),
                    "blocking_place": (None if st.blocking_place is None
                                       else int(st.blocking_place))})
    return out


def build_round_evidence(view, incumbent: Optional[str], last_feedback: Optional[dict],
                         claim=None, snapshot_id: str = "", evidence_id: str = "",
                         net=None, roller=None, want_critical: bool = False,
                         limit: int = 1) -> EvidencePacket:
    """Assemble this round's packet under the fixed priority rule (see ``lookup_witness_pair``).

    Priority is: settle the previous judgement, then a comparable witness about the
    incumbent's critical wait, then any structurally different route.  Only if all three fail
    is the packet ``unknown`` -- and then it carries the legal domain instead of a story.
    """
    from .witness import lookup_witness_pair

    packet = EvidencePacket(snapshot_id=str(snapshot_id), evidence_id=str(evidence_id),
                            previous_feedback=dict(last_feedback or {}))
    if net is not None:
        packet.domain = claim_domain(net)
    if claim is not None:
        packet.claim_scope = {"resource": getattr(claim, "resource_id", None),
                              "events": {"left": list(getattr(claim, "event_left", ()) or ()),
                                         "right": list(getattr(claim, "event_right", ()) or ())},
                              "predicted": "before",
                              "text": (claim.render() if hasattr(claim, "render") else "")}
    exclude = set() if not last_feedback else set(last_feedback.get("used_trace_ids") or ())
    pairs = lookup_witness_pair(view, {"claim": claim, "incumbent": incumbent,
                                       "exclude": exclude}, limit=limit)
    if not pairs:
        packet.kind = "unknown"
        packet.text = _render_unknown(packet, incumbent)
        return packet

    pair = pairs[0]
    packet.kind = pair.kind
    packet.trace_ids = list(pair.trace_ids)
    packet.prefix_or_state_ref = dict(pair.prefix_or_state_ref)
    packet.alternatives = list(pair.alternatives)
    packet.outcomes = list(pair.outcomes)
    packet.interval = dict(pair.interval)
    packet.exact = bool(pair.exact)
    if want_critical and roller is not None and incumbent in pair.trace_ids:
        wt = view.traces.get(incumbent)
        if wt is not None:
            packet.critical = critical_note(wt, roller)
    packet.text = _render_pair(packet, pair, view, incumbent)
    return packet


def _render_pair(packet: EvidencePacket, pair, view, incumbent) -> str:
    lines: List[str] = []
    lines.append(f"# Evidence {packet.evidence_id} (snapshot {packet.snapshot_id}, "
                 f"kind {pair.kind})")
    ids = pair.trace_ids
    if pair.kind == "state_pair":
        ref = pair.prefix_or_state_ref
        lines.append("Two completed routes reach exactly the same state "
                     "(same marking AND same remaining operation clocks). The comparison "
                     "below is therefore exact, not approximate.")
        for alt, oc in zip(pair.alternatives, pair.outcomes):
            tid = alt["trace_id"]
            lines.append(f"- route {tid}: reached it after {alt['prefix_len']} firings at "
                         f"clock {ref['arrival_clock'][tid]:g}; remaining cost "
                         f"{oc['suffix_cost']:g}; total J={oc['J']:g}")
            lo = max(0, int(alt["prefix_len"]) - 6)
            lines.append(f"  prefix tail (steps {lo}..{alt['prefix_len']}): "
                         f"{_seq(alt['prefix'], lo, None)}")
        lines.append(f"Exact difference of remaining cost: {pair.magnitude:+g} "
                     f"(first minus second). Arriving earlier only helps if the remaining "
                     f"work is not longer; this pair shows how much of the head start "
                     f"survived.")
    elif pair.kind == "claim_contrast":
        lines.append(f"Last round's claim: {packet.claim_scope.get('text') or 'n/a'}")
        for alt, oc in zip(pair.alternatives, pair.outcomes):
            steps = [int(v) for v in (alt.get("steps") or {}).values() if v is not None]
            lo = max(0, (min(steps) if steps else 0) - 3)
            hi = (max(steps) if steps else 0) + 3
            shown = view_window(view, alt["trace_id"], lo, hi)
            lines.append(f"- route {alt['trace_id']}: the claimed order "
                         f"{'holds' if alt['relation'] == 'before' else 'fails'}; the two "
                         f"events fire at steps {alt['steps']}, J={oc['J']:g}")
            lines.append(f"  steps {lo}..{lo + len(shown)}: {_seq(shown)}")
        lines.append(f"Observed difference between the route that obeyed and the route that "
                     f"violated: {pair.magnitude:+g} (obeying minus violating). One pair is "
                     f"not a measurement; it is what the claim has to predict.")
    else:                                   # divergence
        ref = pair.prefix_or_state_ref
        lines.append(f"Two completed routes are identical for the first {ref['prefix_len']} "
                     f"firings (clock {ref['clock_at_split']:g}) and then fire differently.")
        for alt, oc in zip(pair.alternatives, pair.outcomes):
            lines.append(f"- route {alt['trace_id']}: next firing T{alt['chose']}, then "
                         f"{_seq(alt['then'])}, J={oc['J']:g}")
        lines.append(f"Makespan gap {pair.magnitude:+g}. Both routes continued differently "
                     f"after the split, so this is a candidate mechanism, not proof that "
                     f"the single decision caused the gap.")
    if incumbent:
        lines.append(f"Current deliverable: {incumbent}.")
    if packet.critical:
        bits = [f"step {c.get('step')} (T{c.get('transition')}) started at "
                f"{c.get('start')} and waited {c.get('waited')} ({c.get('cause')})"
                for c in packet.critical if "error" not in c]
        if bits:
            lines.append("Critical waits on the deliverable: " + "; ".join(bits) + ".")
    if packet.previous_feedback:
        fb = packet.previous_feedback
        lines.append(f"Previous round feedback: {fb.get('summary', 'none')}")
    return "\n".join(lines)


def view_window(view, trace_id: str, lo: int, hi: int) -> List[int]:
    """Executed firings of one route in ``[lo, hi)`` -- the interval that differs."""
    wt = getattr(view, "traces", {}).get(trace_id)
    if wt is None:
        return []
    return [int(t) for t in wt.actions[max(0, lo):max(0, hi)]]


def _render_unknown(packet: EvidencePacket, incumbent) -> str:
    lines = [f"# Evidence {packet.evidence_id} (snapshot {packet.snapshot_id}, kind unknown)",
             "No two completed routes are comparable yet: either too few routes finished, or "
             "none share a state or a prefix that can be compared."]
    dom = packet.domain or {}
    if dom.get("resources"):
        lines.append(f"Legal resources that at least two operations compete for: "
                     f"{dom['resources']}.")
        sample = list(dom.get("transitions_by_resource", {}).items())[:6]
        lines.append("Transitions consuming each: " +
                     "; ".join(f"p{int(r)}: {ts}" for r, ts in sample) + ".")
    lines.append("You may propose any legal order; do not assume a time difference that has "
                 "not been measured.")
    if incumbent:
        lines.append(f"Current deliverable: {incumbent}.")
    return "\n".join(lines)
