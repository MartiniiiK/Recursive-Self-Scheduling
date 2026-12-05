"""Critical waiting chain of one verified schedule.

The Edit operator knows where a decision had alternatives.  It does not know which of
those decisions actually moved the completion time.  This module answers that, from the
only object the loop trusts: a replay of the recorded action sequence.

Two facts from the simulator define everything here and both are re-derived, not
assumed.  A transition's clock increment is the remaining time of the *oldest tracked*
token among its timed pre-places, ``R[p, M[p] - 1]``, clamped to the token capacity; and
a new token is written to index 0 with the existing ones shifted right.  So a token's
identity can be followed: it is born at the step that wrote it and consumed at the step
that takes it, and the increment of that consuming step is exactly the time it had left.

That gives a dependency graph with three edge kinds -- process (the token a step
consumed), resource (a consumed token of a shared place), and time (the clamped
increment).  The completion event is the last step; walking back along the binding token
of each step yields one or more *critical chains*.  Every step on such a chain is where
the makespan was actually decided.

For a chain step the useful quantity is the gap: the binding token was born at time
``g[j+1]`` and consumed at ``g[k]``, so it waited ``g[k] - g[j+1]``.  Why it waited is
what tells the search where to push:

``policy_delay``
    the transition was already fireable at some earlier step ``m`` and the run chose
    something else there.  Firing it at ``m`` is a legal single edit.
``resource_wait``
    the transition was not fireable earlier; the token it needed arrived late because
    another consumer took it first.  Reordering that resource is the edit.
``idle_possible``
    the step advanced the clock although some enabled transition had increment zero.
    Firing the free one first never costs time.
``chain_adjacent``
    the binding token was produced by the immediately preceding step: no waiting, the
    chain is tight there.

Everything is reported with step indices of the trace; the edit generator turns those
into ``{position: action}`` maps that the existing anchor-edit executor replays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ChainStep:
    """One step of a critical chain, with the reason it started when it did."""
    step: int
    transition: int
    delta: float
    start: float                     # cumulative clock before this step
    producer: Optional[int]          # step that produced the binding token; None=initial
    gap: float                       # how long the binding token waited
    cause: str                       # policy_delay | resource_wait | idle_possible | chain_adjacent
    delay_step: Optional[int] = None  # first earlier step where this transition was fireable
    free_alternative: Optional[int] = None   # an enabled transition with zero increment
    blocking_place: Optional[int] = None     # pre-place whose token arrived late
    edit_pos: Optional[int] = None
    edit_action: Optional[int] = None


@dataclass
class ChainReport:
    steps: List[ChainStep] = field(default_factory=list)
    chains: List[List[int]] = field(default_factory=list)   # step indices, last step first
    makespan: float = 0.0

    def causes(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for s in self.steps:
            out[s.cause] = out.get(s.cause, 0) + 1
        return out

    def summary(self) -> str:
        c = self.causes()
        return (f"chain={len(self.steps)} " +
                " ".join(f"{k}:{v}" for k, v in sorted(c.items())))


class PNClock:
    """The bits of the net the analysis needs, read once per instance."""

    def __init__(self, roller) -> None:
        pn = roller._sim.pn
        self.lminus = np.asarray(pn.LMINUS)
        self.lplus = np.asarray(pn.LPLUS)
        self.optime = np.asarray(pn.operationTimes, dtype=float)
        self.cap = int(pn.MAX_TOK_PA)
        self.n_places = self.lminus.shape[0]
        self.M0 = np.array(roller.M0, copy=True)
        self.R0 = np.array(roller.R0, copy=True)


def _binding_place(M: np.ndarray, R: np.ndarray, t: int, pn: PNClock
                   ) -> Tuple[float, Optional[int], Optional[int]]:
    """The increment of firing ``t`` at state ``(M, R)`` and the token that sets it.

    Identical to ``PN.step``: the maximum over timed pre-places of the oldest tracked
    token, skipping a pre-place whose ``M[p] - 1`` falls outside the tracked window.
    """
    best, arg_p, arg_i = 0.0, None, None
    for p in range(pn.n_places):
        if pn.lminus[p, t] > 0 and pn.optime[p] > 0:
            i = int(M[p]) - 1
            if 0 <= i < pn.cap and best < R[p, i]:
                best, arg_p, arg_i = float(R[p, i]), p, i
    return best, arg_p, arg_i


def analyse(trace, roller, max_chains: int = 4) -> ChainReport:
    """Walk the binding-token dependencies of ``trace`` from its completion event.

    A token stack is kept per place with the newest token at index 0, mirroring the
    simulator; the token at index ``M[p] - 1`` is the one the increment uses, and it is
    the one consumed.  Nothing about the trace's own claims is trusted: the marking and
    clock are recomputed by replaying the recorded actions.
    """
    if trace.outcome != "completed" or not trace.actions:
        return ChainReport()
    pn = PNClock(roller)
    M = np.array(pn.M0, copy=True)
    R = np.array(pn.R0, copy=True)
    # newest first; an entry is the step that produced the token, -1 for the initial one
    born: List[List[int]] = [[-1] * int(M[p]) for p in range(pn.n_places)]
    start_of: List[float] = []
    parent: List[List[int]] = []
    clock = 0.0
    for k, a in enumerate(trace.actions):
        delta, arg_p, arg_i = _binding_place(M, R, int(a), pn)
        start_of.append(clock)
        got, _done, _succ, M2, R2 = roller.step_at(M, R, int(a))
        if abs(float(got) - delta) > 1e-6:
            delta = float(got)           # trust the simulator if the re-derivation drifts
        # dependencies: every consumed token's producer, plus the timed binding one
        preds: List[int] = []
        for p in range(pn.n_places):
            for _ in range(int(pn.lminus[p, int(a)])):
                if born[p]:
                    step_id = born[p].pop()
                    if step_id >= 0 and step_id not in preds:
                        preds.append(step_id)
        if arg_p is not None and born[arg_p]:
            j = int(M[arg_p]) - arg_i - 1          # index within the stack, newest first
            if 0 <= j < len(born[arg_p]):
                b = born[arg_p][j]
                if b >= 0 and b not in preds:
                    preds.append(b)
        for p in range(pn.n_places):
            for _ in range(int(pn.lplus[p, int(a)])):
                born[p].insert(0, k)
        parent.append(preds)
        M, R = np.array(M2, copy=True), np.array(R2, copy=True)
        clock += delta
    return _chains_from_parents(trace, roller, pn, parent, start_of, clock, max_chains)


def _chains_from_parents(trace, roller, pn: PNClock, parent: List[List[int]],
                         start_of: List[float], total: float, max_chains: int
                         ) -> ChainReport:
    """Turn the dependency graph into chains and label every member."""
    last = len(trace.actions) - 1
    chains: List[List[int]] = []
    seen: set = set()

    def walk(k: int, acc: List[int]) -> None:
        if len(chains) >= max_chains:
            return
        acc = [k] + acc
        if not parent[k]:
            chains.append(acc)
            return
        for j in parent[k][:2]:              # ties give several chains
            if j in acc:
                continue
            walk(j, acc)

    walk(last, [])
    if not chains:
        chains = [[last]]

    # enabled sets and increments are needed to label a step; recompute them once
    M = np.array(pn.M0, copy=True)
    R = np.array(pn.R0, copy=True)
    enabled: List[List[int]] = []
    increments: List[Dict[int, float]] = []
    for a in trace.actions:
        acts = [t for t in range(pn.lminus.shape[1]) if all(
            M[p] >= pn.lminus[p, t] for p in range(pn.n_places))]
        enabled.append(acts)
        increments.append({t: _binding_place(M, R, t, pn)[0] for t in acts})
        _d, _done, _succ, M2, R2 = roller.step_at(M, R, int(a))
        M, R = np.array(M2, copy=True), np.array(R2, copy=True)

    prod_of: Dict[Tuple[int, int], int] = {}
    report = ChainReport(makespan=total, chains=[c[::-1] for c in chains])
    for chain in chains:
        for k in chain:
            a = int(trace.actions[k])
            delta = float(trace.deltas[k]) if k < len(trace.deltas) else 0.0
            # the binding producer: the parent whose token this step's increment needed
            prod = parent[k][0] if parent[k] else None
            gap = 0.0
            cause = "chain_adjacent"
            delay_step = None
            free_alt = None
            blocking = None
            if prod is not None:
                avail = start_of[prod] + (float(trace.deltas[prod])
                                          if prod < len(trace.deltas) else 0.0)
                gap = max(0.0, start_of[k] - avail)
            for m in range(0, k):
                if a in enabled[m]:
                    delay_step = m
                    break
            zeros = [t for t in enabled[k]
                     if increments[k].get(t, 0.0) <= 1e-9 and t != a]
            if zeros:
                free_alt = min(zeros)
            if gap > 1e-9:
                if delay_step is not None and delay_step > (prod or -1):
                    cause = "policy_delay"
                else:
                    cause = "resource_wait"
                    # the pre-place of a whose token was not there yet
                    for p in range(pn.n_places):
                        if pn.lminus[p, a] > 0 and pn.optime[p] > 0:
                            blocking = p
                            break
            elif zeros:
                cause = "idle_possible"
            edit_pos, edit_action = _edit_for(cause, k, a, delay_step, free_alt,
                                              prod, enabled)
            key = (k, cause)
            if key in seen:          # the same chain step reached from several chains
                continue
            seen.add(key)
            report.steps.append(ChainStep(
                step=k, transition=a, delta=delta, start=start_of[k],
                producer=prod, gap=gap, cause=cause, delay_step=delay_step,
                free_alternative=free_alt, blocking_place=blocking,
                edit_pos=edit_pos, edit_action=edit_action))
    report.steps.sort(key=lambda s: (-s.gap, s.step))
    return report


def _edit_for(cause: str, k: int, a: int, delay_step: Optional[int],
              free_alt: Optional[int], prod: Optional[int],
              enabled: Sequence[Sequence[int]]) -> Tuple[Optional[int], Optional[int]]:
    """The single ``{position: action}`` edit that removing this wait implies."""
    if cause == "policy_delay" and delay_step is not None and delay_step < k:
        return delay_step, a
    if cause == "resource_wait":
        # first step from which the same transition is fireable at all
        first = next((m for m in range(prod + 1 if prod is not None else 0, k)
                      if a in enabled[m]), None)
        if first is not None and first < k:
            return first, a
        return None, None
    if cause == "idle_possible" and free_alt is not None:
        return k, int(free_alt)
    return None, None


def critical_edits(trace, roller, max_single: int = 8, max_linked: int = 4,
                   max_chains: int = 4) -> List[dict]:
    """Edits anchored on the critical chain: single moves first, then linked pairs.

    A linked edit joins two chain positions, because the payoff of a resource decision
    is often only realised by the next decision that competes for the same resource.
    The pair is expressed by position as usual; the executor re-checks enablement at
    every action, and a candidate whose second position is no longer reachable is
    recorded as a partial execution rather than as a plain failure.
    """
    rep = analyse(trace, roller, max_chains=max_chains)
    out: List[dict] = []
    seen: set = set()
    for s in rep.steps:
        if s.edit_pos is None or s.edit_action is None:
            continue
        key = (s.edit_pos, s.edit_action)
        if key in seen:
            continue
        seen.add(key)
        out.append({"kind": "critical_single", "edits": {int(s.edit_pos): int(s.edit_action)},
                    "why": (f"{s.cause} at step {s.step}: token waited {s.gap:g}, "
                            f"fire T{s.edit_action} at step {s.edit_pos}"),
                    "cause": s.cause, "gap": float(s.gap), "anchor_step": int(s.step)})
        if len(out) >= max_single:
            break
    singles = list(out)
    linked = 0
    for i in range(len(singles)):
        for j in range(len(singles)):
            if linked >= max_linked:
                break
            p1 = int(singles[i]["anchor_step"])
            p2 = int(singles[j]["anchor_step"])
            if p1 >= p2:
                continue
            e = dict(singles[i]["edits"])
            e.update(singles[j]["edits"])
            if len(e) != 2:
                continue
            out.append({"kind": "critical_linked",
                        "edits": e,
                        "why": (f"{singles[i]['cause']}@{p1} then {singles[j]['cause']}@{p2}"),
                        "cause": f"{singles[i]['cause']}+{singles[j]['cause']}",
                        "gap": float(singles[i]["gap"] + singles[j]["gap"]),
                        "anchor_step": p2})
            linked += 1
    return out
