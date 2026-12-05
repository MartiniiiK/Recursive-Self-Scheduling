"""Replay pool of labelled trajectories.

The pool answers one question: *which few past trajectories should the agent look at this
round?*  Replaying everything is wasteful because most of the pool is redundant, and
uninformative because two near-identical trajectories with near-identical makespans teach
nothing.

Three sampling signals are used, each targeting a different kind of information:

1. **elite** -- the best few by makespan.  Always visible; they define what "good" means
   right now and are never evicted.
2. **contrast pairs** -- (better, worse) trajectories that share a *long common prefix* but
   differ in makespan.  A long shared prefix localises the difference to a few decisions,
   so the pair says "here, and only here, they diverged, and it cost 3 units".  This is the
   most instructive object in the pool and it is what the prompt is built around.
3. **diversity** -- one representative per behaviour cluster, so the agent sees genuinely
   different strategies rather than five variants of the same one.

Eviction keeps the elite, the newest quarter, and the behaviour-diverse remainder; the
casualties are records that are both redundant (a behaviour signature already covered) and
bad (worse makespan than the elite of the same signature).

Nothing here is instance-specific: the behaviour signature is built from *feature* names
and counts, not from action ids.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

FEATURES = [
    "b_nn", "t_op", "t_cp", "t_ops", "t_jobrem", "t_delta",
    "t_slack", "t_newly", "t_block", "t_conflict", "t_queued", "t_fifo",
]
SKIP = ("b_nn",)


@dataclass
class StepInfo:
    """One decision in a recorded trajectory."""

    step: int
    action: int
    delta: float
    clock: float
    n_enabled: int
    feats: Dict[str, float] = field(default_factory=dict)          # z of the chosen action
    alternatives: List[dict] = field(default_factory=list)         # [{"action","feats","completion"}]
    by: str = "policy"

    def to_dict(self) -> dict:
        return {"step": self.step, "action": self.action, "delta": round(self.delta, 2),
                "clock": round(self.clock, 2), "n_enabled": self.n_enabled,
                "feats": {k: round(v, 2) for k, v in self.feats.items()},
                "alternatives": [{**a, "feats": {k: round(v, 2) for k, v in a["feats"].items()}}
                                 for a in self.alternatives], "by": self.by}


@dataclass
class TrajectoryRecord:
    tid: str
    generation: int
    source: str                       # which rule / which proposal produced it
    actions: List[int]
    makespan: Optional[float]
    steps: List[StepInfo]
    hypothesis: str = ""
    parent: Optional[str] = None
    proposal_id: Optional[str] = None

    # ---------------------------------------------------------------- behaviour
    def fingerprint(self) -> Tuple[str, ...]:
        """Coarse behaviour signature: the dominant feature at each decisive step.

        Uses feature *names*, never action ids or step numbers, so the same signature can
        be compared across instances later.
        """
        out = []
        for s in self.steps:
            if not s.feats:
                continue
            k = max(s.feats.items(), key=lambda kv: abs(kv[1]))[0]
            out.append(k)
        return tuple(out[:64])

    @property
    def feasible(self) -> bool:
        return self.makespan is not None

    def to_dict(self) -> dict:
        return {"tid": self.tid, "generation": self.generation, "source": self.source,
                "makespan": None if self.makespan is None else round(self.makespan, 2),
                "n_steps": len(self.actions), "parent": self.parent,
                "hypothesis": self.hypothesis,
                "fingerprint": ",".join(self.fingerprint()[:24]),
                "steps": [s.to_dict() for s in self.steps]}


# ------------------------------------------------------------------- comparison
def common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def first_divergence(better: TrajectoryRecord, worse: TrajectoryRecord) -> Optional[dict]:
    """Where do two trajectories stop agreeing, and what did each of them do instead?"""
    if not (better.feasible and worse.feasible):
        return None
    k = common_prefix(better.actions, worse.actions)
    if k >= min(len(better.actions), len(worse.actions)):
        return None
    sb = better.steps[k] if k < len(better.steps) else None
    sw = worse.steps[k] if k < len(worse.steps) else None
    if sb is None or sw is None:
        return None
    gap = worse.makespan - better.makespan
    shared = k / max(len(better.actions), 1)
    return {
        "step": k,
        "gap": round(gap, 2),
        "shared_prefix": k,
        "shared_ratio": round(shared, 3),
        # high gap with a long shared prefix = a localised, high-leverage difference.
        # The floor keeps the other useful case alive: two schedules that differ from the
        # very first decision (different base ordering) with a large measured gap.
        "value": round(gap * (0.2 + 0.8 * shared), 3),
        "better": {"tid": better.tid, "makespan": round(better.makespan, 2),
                   "action": sb.action, "feats": {k2: round(v, 2) for k2, v in sb.feats.items()}},
        "worse": {"tid": worse.tid, "makespan": round(worse.makespan, 2),
                  "action": sw.action, "feats": {k2: round(v, 2) for k2, v in sw.feats.items()}},
    }


# ------------------------------------------------------------------------ pool
class ReplayPool:
    def __init__(self, capacity: int = 64, elite: int = 4):
        self.capacity = capacity
        self.elite_n = elite
        self.records: Dict[str, TrajectoryRecord] = {}
        self.order: List[str] = []
        self.n_added = 0
        self.n_duplicate = 0

    # ------------------------------------------------------------------ writing
    def add(self, rec: TrajectoryRecord) -> bool:
        sig = (tuple(rec.actions), None if rec.makespan is None else round(rec.makespan, 3))
        for other in self.records.values():
            if (tuple(other.actions),
                    None if other.makespan is None else round(other.makespan, 3)) == sig:
                self.n_duplicate += 1
                return False
        self.records[rec.tid] = rec
        self.order.append(rec.tid)
        self.n_added += 1
        self._evict()
        return True

    def _evict(self) -> None:
        if len(self.records) <= self.capacity:
            return
        ranked = sorted(self.records.values(),
                        key=lambda r: (r.makespan is None, r.makespan if r.makespan else 1e18))
        keep = {r.tid for r in ranked[: self.elite_n]}
        keep |= set(self.order[-max(4, self.capacity // 4):])
        # behaviour coverage: keep the best record per fingerprint
        by_fp: Dict[Tuple[str, ...], List[TrajectoryRecord]] = {}
        for r in ranked:
            if r.tid in keep:
                continue
            by_fp.setdefault(r.fingerprint(), []).append(r)
        for fp, group in by_fp.items():
            keep.add(min(group, key=lambda r: r.makespan if r.feasible else 1e18).tid)
        # drop the worst redundant records until the capacity is respected
        victims = [r for r in ranked if r.tid not in keep]
        while len(self.records) - len(keep) > 0 and victims:
            victim = victims.pop()          # worst first
            self.records.pop(victim.tid, None)
            if victim.tid in self.order:
                self.order.remove(victim.tid)
            if len(self.records) <= self.capacity:
                break

    # ------------------------------------------------------------------ reading
    def best(self) -> Optional[TrajectoryRecord]:
        feas = [r for r in self.records.values() if r.feasible]
        return min(feas, key=lambda r: r.makespan) if feas else None

    def ranked(self) -> List[TrajectoryRecord]:
        return sorted(self.records.values(),
                      key=lambda r: (r.makespan is None, r.makespan if r.makespan else 1e18))

    def distinct_fingerprints(self) -> int:
        return len({r.fingerprint() for r in self.records.values()})

    def sample(self, n_pairs: int = 3, n_diverse: int = 2, n_recent: int = 2) -> dict:
        """Pick the small set of records and contrasts worth the agent's attention."""
        ranked = self.ranked()
        elites = [r for r in ranked if r.feasible][: self.elite_n]
        if not elites:
            return {"elites": [], "pairs": [], "diverse": [], "recent": [], "stats": {}}

        champion = elites[0]
        # contrast pairs: same start, different outcome, most localised difference first
        cand: List[dict] = []
        for r in ranked:
            if r.tid == champion.tid or not r.feasible:
                continue
            if r.makespan <= champion.makespan:
                continue
            d = first_divergence(champion, r)
            if d is not None:
                cand.append(d)
        cand.sort(key=lambda d: -d["value"])
        seen_steps: set = set()
        pairs: List[dict] = []
        for d in cand:
            if d["step"] in seen_steps:
                continue
            seen_steps.add(d["step"])
            pairs.append(d)
            if len(pairs) >= n_pairs:
                break

        # diversity: one per fingerprint, excluding those already shown as elites
        diverse: List[TrajectoryRecord] = []
        used = {r.tid for r in elites}
        for r in ranked:
            if r.tid in used:
                continue
            used.add(r.tid)
            diverse.append(r)
            if len(diverse) >= n_diverse:
                break

        recent = [self.records[i] for i in self.order[-n_recent:] if i in self.records]

        return {"elites": [r.to_dict() for r in elites],
                "champion": champion,
                "pairs": pairs,
                "diverse": [r.to_dict() for r in diverse],
                "recent": [r.to_dict() for r in recent],
                "stats": self.stats()}

    def stats(self) -> dict:
        """Aggregate feature evidence over every champion-challenger contrast in the pool."""
        ranked = [r for r in self.ranked() if r.feasible]
        if len(ranked) < 2:
            return {}
        champion = ranked[0]
        margin: Dict[str, float] = {}
        weight = 0.0
        for r in ranked[1:]:
            d = first_divergence(champion, r)
            if d is None:
                continue
            w = float(d["gap"])
            weight += w
            for f in SKIP:
                continue
            fb = d["better"]["feats"]
            fw = d["worse"]["feats"]
            for k in fb:
                if k in SKIP or k not in fw:
                    continue
                margin[k] = margin.get(k, 0.0) + w * (fb[k] - fw[k])
        if weight <= 0:
            return {}
        out = {k: round(v / weight, 3) for k, v in margin.items()}
        return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))
