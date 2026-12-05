"""The prefix tree: a capacity-bounded replay buffer with exact state identity.

Node identity is the action prefix from the initial marking, so two executions
that share history share nodes.  An edge stores the increment that actually
happened; a node stores the exact physical state (marking + raw ``R`` bytes) and
the cumulative clock ``g``.  Termination outcomes are attached to the node where
the execution stopped, separately for completed / deadlock / truncated / rejected.

The tree is also the evidence generator.  ``divergences`` finds "same prefix,
different action, different outcome" pairs, ``same_state`` finds different
prefixes that reached one physical state, and ``counterexamples`` ranks deadlock
branches.  Those three are what the next round's prompt is built from.

Capacity: when the node or byte budget is exceeded, leaves are pruned in
increasing utility order.  The protected best path, the root, and nodes flagged
as active counterexamples are never pruned.  Current-tree statistics and
all-time cumulative counters are maintained separately, so pruning cannot erase
the cost history of a run.
"""

from __future__ import annotations

import math

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from rss.replay.exec import Trace, state_key


@dataclass
class Node:
    nid: int
    parent: Optional[int]
    action: Optional[int]
    delta: float
    g: float
    depth: int
    state: Optional[tuple] = None          # exact pre-action state key
    state_payload: Optional[dict] = None   # marking + remaining, for branch seeds
    children: Dict[int, int] = field(default_factory=dict)
    enabled: Optional[tuple] = None        # transitions fireable at this state
    visits: int = 0
    terminal: Dict[str, int] = field(default_factory=dict)
    best_ms: Optional[float] = None
    last_round: int = 0
    protected: bool = False


class PrefixTree:
    def __init__(self, instance: str, node_budget: int = 4000,
                 byte_budget: int = 8 * 1024 * 1024):
        self.instance = instance
        self.node_budget = int(node_budget)
        self.byte_budget = int(byte_budget)
        self.nodes: Dict[int, Node] = {
            0: Node(nid=0, parent=None, action=None, delta=0.0, g=0.0, depth=0)
        }
        self.next_id = 1
        self.state_index: Dict[tuple, List[int]] = {}
        # second index, by marking only: the exact index almost never answers
        # after a perturbation, because any change to the order shifts the
        # float32 clock.  This index plus the dominance rule in rejoin_suffix is
        # what makes a verified suffix reachable again.
        self.mark_index: Dict[tuple, List[int]] = {}
        # counters for the rejoin lookup: how many states shared a marking, how
        # many of them dominated this one, and how many were fast enough
        self.rejoin_dbg = {"lookups": 0, "mark_cands": 0, "not_dominated": 0,
                           "dominated": 0, "too_long": 0, "accepted": 0}
        # branch-level proposal evidence: (kind, continuation, predecessor
        # state, forced action) -> successes / attempts
        self.pstat_branch: Dict[tuple, int] = {}
        self.pstat_branch_n: Dict[tuple, int] = {}
        self.n_bytes = 0
        self.protected_path: List[int] = []
        self.stats_current = {"traces": 0, "nodes": 1, "pruned_nodes": 0,
                              "pruned_deadlock_terminals": 0, "conflicts": 0}
        self.stats_total = {"traces": 0, "sim_steps": 0, "completed": 0,
                            "deadlock": 0, "truncated": 0, "rejected": 0,
                            "created_nodes": 0, "pruned_nodes": 0,
                            "pruned_deadlock_terminals": 0, "conflicts": 0}
        self._conflicts: List[dict] = []
        # proposal records: what was tried from which state, with which edit and
        # which continuation, and what actually happened.  This is what lets the next
        # round reason about "this perturbation, finished this way" instead of only
        # "this prefix was visited".
        self.pstat: Dict[tuple, dict] = {}          # (kind, continuation) -> counters
        self.pstat_node: Dict[tuple, dict] = {}     # (kind, node) -> counters

    # ------------------------------------------------------------------ writing
    def insert(self, trace: Trace, round_idx: int = 0,
               protect: bool = False) -> dict:
        """Insert one execution, reusing the longest common prefix.

        Returns a small report: how much history was shared, how many nodes were
        created, and the terminal node that received the outcome.
        """
        cur = 0
        created = 0
        matched = 0
        self._note_enabled(0, trace, 0)
        for k, action in enumerate(trace.actions):
            action = int(action)
            node = self.nodes[cur]
            if action in node.children:
                nxt = self.nodes[node.children[action]]
                if abs(nxt.delta - float(trace.deltas[k])) > 1e-6:
                    # Determinism violated: same prefix + same action gave a
                    # different clock increment.  Isolate instead of overwriting.
                    self.stats_current["conflicts"] += 1
                    self.stats_total["conflicts"] += 1
                    self._conflicts.append({"round": round_idx, "step": k,
                                            "action": action,
                                            "recorded": nxt.delta,
                                            "observed": float(trace.deltas[k])})
                nxt.visits += 1
                nxt.last_round = round_idx
                cur = nxt.nid
                matched += 1
                continue
            payload = trace.state_after[k]
            key = state_key(payload)
            nd = Node(nid=self.next_id, parent=cur, action=action,
                      delta=float(trace.deltas[k]),
                      g=node.g + float(trace.deltas[k]),
                      depth=node.depth + 1, state=key,
                      state_payload={"marking": [int(x) for x in payload["marking"]],
                                     "remaining": [float(x) for x in payload["remaining"]]},
                      visits=1, last_round=round_idx)
            self.nodes[nd.nid] = nd
            self._note_enabled(nd.nid, trace, k + 1)
            node.children[action] = nd.nid
            self.state_index.setdefault(key, []).append(nd.nid)
            self.mark_index.setdefault(key[0], []).append(nd.nid)
            self.n_bytes += 8 * (len(key[0]) + len(key[2]) // 8)
            self.next_id += 1
            cur = nd.nid
            created += 1

        term = self.nodes[cur]
        term.terminal[trace.outcome] = term.terminal.get(trace.outcome, 0) + 1
        if trace.makespan is not None:
            term.best_ms = (trace.makespan if term.best_ms is None
                            else min(term.best_ms, trace.makespan))
        # propagate the improved terminal makespan to every ancestor
        if trace.makespan is not None:
            a: Optional[int] = cur
            while a is not None:
                n = self.nodes[a]
                n.best_ms = (trace.makespan if n.best_ms is None
                             else min(n.best_ms, trace.makespan))
                a = n.parent
        if protect and trace.outcome == "completed":
            self.protect(trace.actions)

        self.stats_current["traces"] += 1
        self.stats_current["nodes"] = len(self.nodes)
        self.stats_total["traces"] += 1
        self.stats_total["sim_steps"] += int(trace.sim_steps)
        self.stats_total[trace.outcome] = self.stats_total.get(trace.outcome, 0) + 1
        self.stats_total["created_nodes"] += created
        self.stats_current["created_nodes"] = self.stats_total["created_nodes"]
        self._prune(round_idx)
        return {"matched": matched, "created": created, "terminal": cur}

    def _note_enabled(self, nid: int, trace: Trace, k: int) -> None:
        """Store which transitions are fireable at this node's own state.

        Node identity is the prefix, so a node at depth ``d`` holds the state
        reached after ``d`` actions and the enabled set of *that* state: the
        fireable list of step ``d``.  A state the trace never left (the last one)
        has nothing fireable, so it stores an empty tuple.  Without this the loop
        cannot tell an *untried* branch from an exhausted one, and a "restart"
        would keep replaying the same forced action.
        """
        node = self.nodes.get(nid)
        if node is None or node.enabled is not None:
            return
        steps = getattr(trace, "steps", None) or []
        if k >= len(steps):
            node.enabled = ()
            return
        feas = steps[k].get("feasible") or []
        node.enabled = tuple(int(c["transition"]) for c in feas)

    def protect(self, actions: Sequence[int]) -> None:
        """Mark the current best path; pruning will never remove it."""
        for n in self.nodes.values():
            n.protected = False
        cur = 0
        path = []
        for a in actions:
            nxt = self.nodes[cur].children.get(int(a))
            if nxt is None:
                break
            self.nodes[nxt].protected = True
            path.append(nxt)
            cur = nxt
        self.protected_path = path

    # ------------------------------------------------------------------ reading
    def match(self, actions: Sequence[int]) -> int:
        cur = 0
        for a in actions:
            nxt = self.nodes[cur].children.get(int(a))
            if nxt is None:
                break
            cur = nxt
        return cur

    def match_exact(self, actions: Sequence[int]) -> Optional[int]:
        """The node reached by *exactly* this action prefix, or ``None``.

        ``match`` stops at the deepest ancestor it can reach, which is the right
        answer for "where does this attempt diverge" and the wrong answer for
        "what happened after this exact prefix".  Rendering ancestor statistics
        as if they belonged to the current state is how a new state inherits a
        sibling's evidence, so the two queries are now separate and every caller
        that claims exactness uses this one.
        """
        cur = 0
        for a in actions:
            nxt = self.nodes[cur].children.get(int(a))
            if nxt is None:
                return None
            cur = nxt
        return cur

    def match_with_depth(self, actions: Sequence[int]) -> Tuple[int, int]:
        """``(deepest node, how many actions matched)`` — the divergence point."""
        cur = 0
        k = 0
        for a in actions:
            nxt = self.nodes[cur].children.get(int(a))
            if nxt is None:
                break
            cur = nxt
            k += 1
        return cur, k

    def remaining_budget(self, nid: int) -> Optional[int]:
        """How many actions a verified continuation from this node still needs."""
        term = self.best_terminal(nid)
        if term is None:
            return None
        return len(self.prefix_actions(term)[self.nodes[nid].depth:])

    def prefix_actions(self, nid: int) -> List[int]:
        out = []
        while nid != 0:
            n = self.nodes[nid]
            out.append(int(n.action))
            nid = n.parent
        return out[::-1]

    def same_state(self, key: tuple) -> List[int]:
        return [n for n in self.state_index.get(key, []) if n in self.nodes]

    def siblings(self, nid: int) -> List[Node]:
        p = self.nodes[nid].parent
        if p is None:
            return []
        return [self.nodes[c] for c in self.nodes[p].children.values()]

    # ----------------------------------------------------------------- evidence
    def _subtree_best(self, nid: int, memo: Dict[int, Optional[float]]) -> Optional[float]:
        if nid in memo:
            return memo[nid]
        n = self.nodes[nid]
        best = n.best_ms
        for c in n.children.values():
            v = self._subtree_best(c, memo)
            if v is not None and (best is None or v < best):
                best = v
        memo[nid] = best
        return best

    def _subtree_deadlocks(self, nid: int, memo: Dict[int, int]) -> int:
        if nid in memo:
            return memo[nid]
        n = self.nodes[nid]
        d = n.terminal.get("deadlock", 0)
        for c in n.children.values():
            d += self._subtree_deadlocks(c, memo)
        memo[nid] = d
        return d

    def divergences(self, top: int = 2, min_visits: int = 1) -> List[dict]:
        """Branches that share a prefix and differ in action, with their outcomes.

        A branch is worth showing when one child completes and a sibling does not,
        or when the makespans differ; the gap is what localises the consequence of
        one decision.
        """
        memo_best: Dict[int, Optional[float]] = {}
        memo_dead: Dict[int, int] = {}
        out = []
        for nid, node in self.nodes.items():
            if len(node.children) < 2:
                continue
            rows = []
            for a, cid in node.children.items():
                child = self.nodes[cid]
                if child.visits < min_visits:
                    continue
                rows.append({"action": int(a),
                             "best_ms": self._subtree_best(cid, memo_best),
                             "deadlocks": self._subtree_deadlocks(cid, memo_dead),
                             "visits": child.visits})
            if len(rows) < 2:
                continue
            done = [r for r in rows if r["best_ms"] is not None]
            bad = [r for r in rows if r["best_ms"] is None and r["deadlocks"]]
            if done and bad:
                gap = math.inf
                best = min(done, key=lambda r: r["best_ms"])
                other = max(bad, key=lambda r: r["deadlocks"])
            elif len(done) >= 2:
                done.sort(key=lambda r: r["best_ms"])
                best, other = done[0], done[-1]
                gap = other["best_ms"] - best["best_ms"]
                if gap <= 0:
                    continue
            else:
                continue
            out.append({"node": nid, "depth": node.depth,
                        "prefix": self.prefix_actions(nid),
                        "better": best, "worse": other, "gap": gap})
        out.sort(key=lambda d: (d["gap"] if d["gap"] != math.inf else 1e9),
                 reverse=True)
        return out[:top]

    def counterexamples(self, top: int = 2, min_deadlocks: int = 1) -> List[dict]:
        memo: Dict[int, int] = {}
        rows = []
        for nid, node in self.nodes.items():
            d = self._subtree_deadlocks(nid, memo)
            if d >= min_deadlocks and node.depth > 0:
                rows.append({"node": nid, "prefix": self.prefix_actions(nid),
                             "deadlocks": d, "visits": node.visits,
                             "last_round": node.last_round})
        rows.sort(key=lambda r: (r["deadlocks"], r["last_round"]), reverse=True)
        return rows[:top]

    def untried_actions(self, nid: int) -> List[int]:
        """Fireable transitions at this state that no execution has taken yet."""
        n = self.nodes.get(nid)
        if n is None or not n.enabled:
            return []
        return [int(a) for a in n.enabled if int(a) not in n.children]

    def failure_fork(self, prefix: Sequence[int]) -> Optional[dict]:
        """Deepest state on a failed path that still has an untried action.

        Restarting at the last step of a dead end is a trap.  A deadlocked state
        has no enabled transition at all, and its parent very often has exactly
        one, in which case the executor is forced to take the same action and the
        "new" candidate is a deterministic copy of the failure.  So the fork is
        the deepest state that (a) offered a real choice and (b) still has an
        action nobody has taken.  Actions whose child is already a deadlock
        terminal live in ``children``, so an action verified to deadlock
        immediately can never come back as untried.
        """
        cur = 0
        best: Optional[dict] = None
        for k in range(len(prefix) + 1):
            n = self.nodes.get(cur)
            if n is None:
                break
            untried = self.untried_actions(cur)
            if untried and len(n.enabled or ()) >= 2:
                best = {"node": cur, "depth": n.depth,
                        "prefix": [int(a) for a in prefix[:k]],
                        "untried": untried, "n_enabled": len(n.enabled)}
            if k == len(prefix):
                break
            nxt = n.children.get(int(prefix[k]))
            if nxt is None:
                break
            cur = nxt
        return best

    def best_terminal(self, nid: int) -> Optional[int]:
        """Terminal node with the smallest makespan in this subtree."""
        best, best_ms = None, None
        stack = [nid]
        while stack:
            cur = stack.pop()
            n = self.nodes[cur]
            if n.terminal.get("completed") and n.best_ms is not None:
                if best_ms is None or n.best_ms < best_ms:
                    best, best_ms = cur, n.best_ms
            stack.extend(n.children.values())
        return best

    def splice_candidates(self, top: int = 2) -> List[dict]:
        """Different prefixes reaching the same exact state, with verified suffixes.

        Two executions that land on the same $(M,R)$ can exchange what remains:
        the suffix of the one that finished earlier is a legal continuation for
        the other prefix.  Comparing the remaining time $J-g$ of each verified
        suffix says which swap is worth trying, and the swapped plan is then
        replayed from the initial marking, so a bad swap costs simulation only.
        """
        out: List[dict] = []
        for _key, nids in self.state_index.items():
            if len(nids) < 2:
                continue
            rows = []
            for nid in nids:
                n = self.nodes.get(nid)
                if n is None or n.best_ms is None:
                    continue
                term = self.best_terminal(nid)
                if term is None:
                    continue
                rows.append({"node": nid, "g": n.g, "best_ms": n.best_ms,
                             "remaining": n.best_ms - n.g, "terminal": term,
                             "prefix": self.prefix_actions(nid)})
            if len(rows) < 2:
                continue
            rows.sort(key=lambda r: r["remaining"])
            donor = rows[0]
            dpref = self.prefix_actions(donor["node"])
            suffix = self.prefix_actions(donor["terminal"])[len(dpref):]
            if not suffix:
                continue
            for recv in rows[1:]:
                if recv["prefix"] == donor["prefix"]:
                    continue
                plan = [int(a) for a in recv["prefix"]] + [int(a) for a in suffix]
                out.append({"plan": plan, "from_prefix": recv["prefix"],
                            "recv_g": float(recv["g"]),
                            "donor_prefix": donor["prefix"],
                            "remaining_donor": donor["remaining"],
                            "remaining_recv": recv["remaining"],
                            "gain_estimate": recv["remaining"] - donor["remaining"],
                            # what the swap would finish at if the donor suffix keeps
                            # its verified pace: this is what orders the rows
                            "predicted_J": float(recv["g"] + donor["remaining"])})
        out.sort(key=lambda r: r.get("predicted_J", 1e18))
        return out[:top]

    def completed_paths(self, top: int = 2,
                        exclude: Optional[Sequence[int]] = None) -> List[dict]:
        """Verified complete schedules held by the tree, best first.

        The delivery rule only ever looks at the protected best, but the search
        side benefits from having more than one anchor: another verified path can
        order the same operations differently and still be a better place to
        perturb.
        """
        skip = tuple(int(a) for a in (exclude or ()))
        rows = []
        for nid, n in self.nodes.items():
            if not n.terminal.get("completed") or n.best_ms is None:
                continue
            acts = self.prefix_actions(nid)
            if skip and tuple(acts) == skip:
                continue
            rows.append({"actions": acts, "makespan": n.best_ms,
                         "depth": n.depth})
        rows.sort(key=lambda r: (r["makespan"], r["depth"]))
        return rows[:top]

    def edit_prior(self, actions: Sequence[int]) -> Dict[int, float]:
        """Per-position evidence score for a path: where this path chose badly.

        For every step the anchor took, look at the tree node of that state.  If
        another tried action there reached a better completion, the anchor's own
        choice is measurably worse and is the place to edit; if the state still
        has untried actions, editing there opens an unvisited branch.  Both are
        facts about replayed executions, so this score does not depend on the
        model's confidence — which is exactly the failure mode of ranking edit
        positions by $p(a^{*})-p(a_{\\mathrm{anchor}})$ alone.
        """
        out: Dict[int, float] = {}
        cur: Optional[int] = 0
        for k, a in enumerate(actions):
            node = self.nodes.get(cur) if cur is not None else None
            if node is None:
                break
            chosen = node.children.get(int(a))
            if len(node.enabled or ()) >= 2:
                chosen_best = (self.nodes[chosen].best_ms
                               if chosen is not None else None)
                others = [self.nodes[c].best_ms for aa, c in node.children.items()
                          if aa != int(a) and self.nodes[c].best_ms is not None]
                score = 0.0
                if chosen_best is None:
                    score += 0.5          # this action never completed from here
                elif others and min(others) < chosen_best:
                    score += (chosen_best - min(others)) / max(1.0, chosen_best)
                score += 0.2 * min(3, len(self.untried_actions(cur)))
                if score > 0:
                    out[int(k)] = score
            cur = chosen
        return out

    def dead_end_prefixes(self, top: int = 2, min_depth: int = 2) -> List[dict]:
        """Deepest prefixes whose last action ended in a deadlock.

        A failure is usable experience, not a discarded sample: the prefix
        before the deadlock is a state the simulator confirmed is reachable, so
        replaying it and letting the model decide there is a *re-start* proposal,
        not a blind guess.  Prefixes nested inside an already-selected one are
        dropped so the proposals stay diverse, and the deepest are taken first
        because they carry the most context.
        """
        rows = []
        for nid, node in self.nodes.items():
            if node.terminal.get("deadlock", 0) <= 0 or node.depth < min_depth:
                continue
            rows.append({"node": nid, "prefix": self.prefix_actions(nid),
                         "depth": node.depth,
                         "deadlocks": node.terminal.get("deadlock", 0)})
        rows.sort(key=lambda r: (r["depth"], r["deadlocks"]), reverse=True)
        picked: List[dict] = []
        for r in rows:
            p = r["prefix"]
            if any(len(q["prefix"]) <= len(p) and p[:len(q["prefix"])] == q["prefix"]
                   for q in picked):
                continue
            picked.append(r)
            if len(picked) >= top:
                break
        return picked

    # ----------------------------------------------------------------- capacity
    def _utility(self, nid: int, memo_dead: Dict[int, int]) -> float:
        n = self.nodes[nid]
        kinds = len(n.terminal)
        dead = self._subtree_deadlocks(nid, memo_dead)
        u = math.log1p(n.visits) + 2.0 * kinds + math.log1p(max(0, len(n.children)))
        if dead:
            u += 3.0
        return u

    # ------------------------------------------------- proposal records
    def attach_proposal(self, trace, kind: str = "", continuation: str = "",
                        start_node: Optional[int] = None, landed: Optional[int] = None,
                        policy_version: int = 0, round_idx: int = 0,
                        rejoined: int = 0, start_state: Optional[tuple] = None,
                        forced: Optional[int] = None) -> dict:
        """Record one proposal together with the trajectory it actually produced.

        The tree already stores prefixes and outcomes.  What it could not answer was
        "when this kind of perturbation is finished this way, does it work", which is
        exactly what the next round's table needs.  The key is the pair (kind of
        proposal, how it was continued), plus a per-start-node counter so that a fork
        which keeps failing in the same way becomes visible as such.
        """
        ok = trace.J is not None
        edits = (trace.proposal or {}).get("edits") or {}
        n_edits = len(edits)
        landed = int(landed if landed is not None
                     else (trace.proposal or {}).get("edits_landed", 0) or 0)
        rec = {"n": 1, "ok": int(ok), "best_J": (float(trace.J) if ok else None),
               "edits": n_edits, "landed": landed,
               "partial": int(bool(n_edits) and landed < n_edits),
               "spliced": int(rejoined), "last_round": int(round_idx),
               "version": int(policy_version),
               # the evidence key is the *branch*, not the operator class: the
               # same kind of change from a different predecessor state is a
               # different experiment
               "start_state": start_state, "forced": forced}
        # A rejoin row that spliced nothing never used the mechanism, so its
        # outcome is evidence about the free continuation, not about rejoin.
        # Crediting it to rejoin would advertise a mode that never ran.
        keyed = continuation
        if continuation == "rejoin" and int(rejoined) <= 0:
            keyed = "free"
        branch = (kind, keyed, start_state, forced)
        self.pstat_branch[branch] = self.pstat_branch.get(branch, 0) + int(ok)
        self.pstat_branch_n[branch] = self.pstat_branch_n.get(branch, 0) + 1
        for d, key in ((self.pstat, (kind, keyed)),
                       (self.pstat_node, (kind, start_node))):
            cur = d.get(key)
            if cur is None:
                d[key] = dict(rec)
                continue
            cur["n"] += 1
            cur["ok"] += rec["ok"]
            cur["landed"] += rec["landed"]
            cur["edits"] += rec["edits"]
            cur["partial"] += rec["partial"]
            cur["spliced"] = cur.get("spliced", 0) + rec["spliced"]
            cur["last_round"] = max(cur["last_round"], rec["last_round"])
            cur["version"] = rec["version"]
            if ok and (cur["best_J"] is None or float(trace.J) < cur["best_J"]):
                cur["best_J"] = float(trace.J)
        return rec

    def proposal_evidence(self, kind: str, continuation: str,
                          node: Optional[int] = None) -> dict:
        """What the tree already knows about this (kind, continuation) pair."""
        d = self.pstat.get((kind, continuation))
        nd = self.pstat_node.get((kind, node)) if node is not None else None
        out = {"n": 0, "ok_rate": 0.0, "best_J": None, "land_rate": 0.0,
               "partial_rate": 0.0, "last_round": -1, "node_n": 0, "node_ok": 0.0}
        if d:
            n = max(1, d["n"])
            out.update(n=d["n"], ok_rate=d["ok"] / n, best_J=d["best_J"],
                       land_rate=d["landed"] / max(1, d["edits"]),
                       partial_rate=d["partial"] / n, last_round=d["last_round"])
        if nd:
            out["node_n"] = nd["n"]
            out["node_ok"] = nd["ok"] / max(1, nd["n"])
        return out

    def rejoin_suffix(self, state: tuple, want_shorter_than: Optional[float] = None,
                      clock_now: Optional[float] = None) -> Optional[dict]:
        """A verified suffix that is legal from this state and no slower.

        An exact state match is too strict to ever happen: a perturbation
        changes the order of the operations and the clock is stored as raw
        float32, so a perturbed run almost never lands on a state the tree
        recorded.  The dominance rule is the relaxation that stays sound.

        If two states share the marking and one has every remaining time no
        larger than the other, then every action sequence legal from the slower
        state is legal from the faster one and finishes no later: enabled
        transitions depend only on the marking, and each step's clock advance is
        a monotone nondecreasing function of the remaining times.  So the
        verified suffix of the slower state can be replayed from the faster one,
        and its recorded makespan is an upper bound on what it will achieve
        here.
        """
        if not state:
            return None
        marking, shape, raw = state[0], state[1], state[2]
        try:
            here = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        except Exception:
            here = None
        exact = set(self.state_index.get(state, []))
        cands = list(exact)
        if here is not None:
            for nid in self.mark_index.get(marking, []):
                if nid not in cands:
                    cands.append(nid)
        dbg = self.rejoin_dbg
        dbg["lookups"] += 1
        dbg["mark_cands"] += len(cands)
        best = None
        for nid in cands:
            n = self.nodes.get(nid)
            if n is None or n.best_ms is None:
                continue
            dominated = nid in exact
            slack = 0.0
            if not dominated and here is not None:
                pay = getattr(n, "state_payload", None) or {}
                rem = pay.get("remaining")
                if rem is None:
                    continue
                try:
                    old = np.asarray(rem, dtype=np.float32).reshape(here.shape)
                except Exception:
                    continue
                if np.all(old <= here):
                    dominated = True
                    slack = float((here - old).max()) if here.size else 0.0
            if not dominated:
                dbg["not_dominated"] += 1
                continue
            dbg["dominated"] += 1
            term = self.best_terminal(nid)
            if term is None:
                continue
            suffix = [int(a) for a in self.prefix_actions(term)[n.depth:]]
            if not suffix:
                continue
            # pred must be an upper bound on the finish of *this* run, not the
            # node's own makespan: the run is already at its own clock, and the
            # suffix costs at most what it cost there.  Comparing the node's
            # absolute makespan instead would reject every suffix, because that
            # number is by construction no better than the incumbent.
            pred = float(n.best_ms)
            if clock_now is not None:
                pred = float(clock_now) + (float(n.best_ms) - float(n.g))
            if want_shorter_than is not None and pred >= want_shorter_than:
                dbg["too_long"] += 1
                continue
            dbg["accepted"] += 1
            if best is None or pred < best["predicted_J"]:
                best = {"suffix": suffix, "predicted_J": pred, "node": nid,
                        "remaining": float(n.best_ms - n.g),
                        "exact": bool(nid in exact), "slack": slack}
        return best

    def _prune(self, round_idx: int) -> None:
        """Evict low-utility leaves once the budget is exceeded.

        Pruning is hysteretic and batched: it only runs when the tree is over
        budget, and then removes down to 90% of it.  Pruning on every insertion
        would cost O(nodes) per candidate, which at a 4 000-node budget is the
        dominant cost of a round.  The deadlock memo is shared by all victims,
        because visit counts do not change while pruning.
        """
        if len(self.nodes) <= self.node_budget and self.n_bytes <= self.byte_budget:
            return
        target = max(2, int(self.node_budget * 0.9))
        memo_dead: Dict[int, int] = {}
        while len(self.nodes) > target or self.n_bytes > self.byte_budget:
            leaves = [nid for nid, n in self.nodes.items()
                      if not n.children and not n.protected]
            if not leaves:
                return                      # nothing evictable: keep the protected core
            victim = min(leaves, key=lambda nid: self._utility(nid, memo_dead))
            node = self.nodes.pop(victim)
            d = node.terminal.get("deadlock", 0)
            self.stats_current["pruned_nodes"] += 1
            self.stats_total["pruned_nodes"] += 1
            self.stats_current["pruned_deadlock_terminals"] += d
            self.stats_total["pruned_deadlock_terminals"] += d
            if node.state is not None:
                self.n_bytes -= 8 * (len(node.state[0]) + len(node.state[2]) // 8)
            for d in (self.state_index, self.mark_index):
                for key, lst in list(d.items()):
                    if victim in lst:
                        lst = [x for x in lst if x != victim]
                        if lst:
                            d[key] = lst
                        else:
                            d.pop(key, None)
            p = node.parent
            if p is not None and node.action in self.nodes[p].children:
                del self.nodes[p].children[node.action]
        self.stats_current["nodes"] = len(self.nodes)

    # ------------------------------------------------------------------- output
    def stats(self) -> dict:
        return {"instance": self.instance, "nodes_current": len(self.nodes),
                "bytes": self.n_bytes, "protected_path": len(self.protected_path),
                "arcs": sum(len(n.children) for n in self.nodes.values()),
                "rejoin_lookup": dict(self.rejoin_dbg),
                **self.stats_current, **{f"total_{k}": v
                                         for k, v in self.stats_total.items()}}
