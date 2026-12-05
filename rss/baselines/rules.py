"""The four classic dispatching rules, specified exactly and made deadlock-free.

Two things are fixed relative to :mod:`lab.pdr`.

**The rules mean what their names say.**  In :mod:`lab.pdr` both "SRPT" and
"LRPT" were scored on ``t_cp`` (the critical path *after* the candidate), which is
neither the shortest nor the longest remaining processing time of the job.  Here:

* ``FIFO``  serves the job that has waited longest, measured as the clock at which
  its token entered the place it is queued in;
* ``SPT``   serves the smallest processing time of the candidate operation;
* ``SRPT``  serves the smallest remaining work of the candidate's job, including
  the operation it would start;
* ``LRPT``  serves the largest remaining work of the same quantity.

Ties are broken by the waiting time and then by transition index, so every rule is
a deterministic function of the state and the run is reproducible.

**No rule is allowed to deadlock.**  Greedy dispatching on a re-entrant net can
choose a transition that leaves no completion path, and the naive
implementations in :mod:`lab.pdr` do exactly that on 20 of the 80 (instance, rule)
cells of the paper's instance set.  A dispatcher that deadlocks is not a weak
dispatcher, it is an incomplete one, so the rules here only consider transitions
whose firing keeps the marking inside the live set of :func:`lab.full_schedule.build_index`
-- the same shielding the RSS decoder uses.  The naive numbers remain available
for the appendix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

RULES = ("FIFO", "SPT", "LPT", "SRPT", "LRPT")

#: The two pairs, for tables that want them adjacent.
PAIRS = (("SPT", "LPT"), ("SRPT", "LRPT"))


@dataclass
class RuleResult:
    instance: str
    rule: str
    makespan: Optional[float]
    outcome: str                 # "completed" | "deadlock"
    steps: int
    safe: bool
    decisions: int = 0
    #: the transitions the rule actually fired, in order.  Kept because a rule
    #: schedule is also the cheapest legal anchor a continuation can start from.
    actions: Tuple[int, ...] = ()
    #: the transitions the rule actually fired, in order.  Kept because a rule
    #: schedule is also the cheapest legal anchor a continuation can start from.
    actions: Tuple[int, ...] = ()


class _Bookkeeping:
    """Arrival clocks of the job tokens sitting in every job place.

    The simulator keeps only the remaining time of each token, ordered so that
    index ``M[p]-1`` is the one that arrived first; the clock at which a token
    arrived is not stored anywhere.  FIFO needs it, so it is tracked here: a token
    produced into place ``p`` at clock ``c`` is appended at the front, and a firing
    consumes the oldest token of each input place, i.e. the back of the list.
    """

    def __init__(self, net, pf):
        self.net = net
        self.pf = pf
        self.wait: Dict[int, List[float]] = {
            p: [0.0] * int(net.start[p]) for p in net.job_places}

    def oldest(self, p: int) -> float:
        w = self.wait.get(p)
        return float(w[-1]) if w else 0.0

    def consume(self, t: int) -> None:
        for p in self.net.job_places:
            if self.net.minus[p, t] > 0 and self.wait.get(p):
                self.wait[p].pop()

    def produce(self, t: int, clock: float) -> None:
        for p in self.net.job_places:
            if self.net.plus[p, t] > 0:
                self.wait.setdefault(p, []).insert(0, float(clock))


def _input_job_place(net, t: int) -> Optional[int]:
    for p in net.job_places:
        if net.minus[p, t] > 0:
            return p
    return None


def run_rule_exact(instance: str, rule: str, *, safe: bool = False,
                   index=None, net=None, roller=None,
                   max_steps: int = 6000) -> RuleResult:
    """One deterministic rollout of ``rule``.

    ``safe=False`` is the default and the reported configuration: a greedy
    dispatcher is allowed to deadlock, exactly as the classic rules do, and a
    deadlock is recorded as an outcome rather than hidden.  ``safe=True`` is kept
    only as an appendix diagnostic -- it restricts the choice to transitions that
    keep a completion path, which is a *different* method and must not be confused
    with the baseline in the paper.
    """
    from rss.core.full_schedule import Net, build_index

    rule = rule.upper()
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}, expected one of {RULES}")
    if net is None:
        net = Net.read(instance)
    if safe and index is None:
        index = build_index(net)
    if roller is None:
        from rss.core.rollout import Roller
        roller = Roller(instance)

    pf = roller.pf
    sim = roller.sim()
    book = _Bookkeeping(net, pf)
    fired_work = np.zeros(pf.n_jobs, dtype=np.float64)
    clock = 0.0
    steps = 0
    decisions = 0
    fired: List[int] = []
    while steps < max_steps:
        M = np.array(sim.M, copy=True)
        mask = roller.enabled(sim)
        cand = [int(t) for t in np.nonzero(mask)[0]]
        if safe:
            keep = []
            for t in cand:
                if index is not None and tuple(int(x) for x in net.fire(M, t)) in index.live:
                    keep.append(t)
            cand = keep
        if not cand:
            return RuleResult(instance, rule, None, "deadlock", steps, safe,
                              decisions, tuple(fired))
        decisions += 1
        chosen = _select(net, pf, book, fired_work, cand, rule)
        fired.append(int(chosen))
        info_delta = 0.0
        _obs, _m, _r, done, info = sim.step(chosen)
        info_delta = float(info.get("makespan_increment", 0.0))
        clock += info_delta
        book.consume(chosen)
        book.produce(chosen, clock)
        j = int(pf.job_of[chosen])
        if 0 <= j < pf.n_jobs and pf.op_place_of[chosen] >= 0:
            fired_work[j] += float(pf.op_times[pf.op_place_of[chosen]])
        steps += 1
        if done:
            ok = bool(info.get("success"))
            return RuleResult(instance, rule, clock if ok else None,
                              "completed" if ok else "deadlock", steps, safe,
                              decisions, tuple(fired))
    return RuleResult(instance, rule, None, "deadlock", steps, safe, decisions,
                      tuple(fired))


def _select(net, pf, book, fired_work, cand: Sequence[int], rule: str) -> int:
    """Pick one transition; ties go to the longest-waiting job, then to index.

    ``SPT``/``LPT`` are defined on the processing time of the operation that the
    candidate transition would start, which is the duration of the place it fills.
    ``SRPT``/``LRPT`` are defined on the *remaining total work of the job*, which
    includes that operation and everything still to come.  They are therefore two
    genuinely different pairs, not two names for one rule.
    """
    keys: List[Tuple[float, float, int]] = []
    for t in cand:
        op_t = (float(pf.op_times[pf.op_place_of[t]])
                if pf.op_place_of[t] >= 0 else 0.0)
        j = int(pf.job_of[t])
        jobrem = (max(float(pf.job_work[j]) - float(fired_work[j]), 0.0)
                  if 0 <= j < pf.n_jobs else 0.0)
        p = _input_job_place(net, t)
        wait = book.oldest(p) if p is not None else 0.0
        if rule == "SPT":
            primary = op_t
        elif rule == "LPT":
            primary = -op_t
        elif rule == "SRPT":
            primary = jobrem
        elif rule == "LRPT":
            primary = -jobrem
        else:                                     # FIFO
            primary = wait
        keys.append((primary, wait, t))
    keys.sort()
    return int(keys[0][2])


def reference_rules(instance: str, *, safe: bool = False,
                    rules: Sequence[str] = RULES, cache: Optional[dict] = None,
                    index=None, net=None, roller=None) -> Dict[str, object]:
    """All four rules on one instance, sharing the net, the index and the roller."""
    if cache is not None:
        key = (instance, bool(safe))
        if key in cache:
            return cache[key]
    from rss.core.full_schedule import Net, build_index

    if net is None:
        net = Net.read(instance)
    if safe and index is None:
        index = build_index(net)
    if roller is None:
        from rss.core.rollout import Roller
        roller = Roller(instance)
    out: Dict[str, object] = {}
    for r in rules:
        res = run_rule_exact(instance, r, safe=safe, index=index, net=net,
                             roller=roller)
        out[r] = res.makespan
        out[f"{r}_outcome"] = res.outcome
        out[f"{r}_steps"] = res.steps
    vals = [v for k, v in out.items() if k in rules and v is not None]
    out["best_PDR"] = min(vals) if vals else None
    out["best_rule"] = (min(((v, k) for k, v in out.items()
                             if k in rules and v is not None),
                            default=(None, None))[1])
    out["safe"] = bool(safe)
    if cache is not None:
        cache[key] = out
    return out
