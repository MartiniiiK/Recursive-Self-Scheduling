"""Trajectory library: the substrate the two proposal operators read and write.

Three levels of organisation
---------------------------
``L0``  an instance bucket (every entry records the instance it came from);
``L1``  a family cluster, assigned from structural statistics only, never from the
        instance name, so routing cannot leak identity;
``L2``  a global fragment pool, the cross-family fallback when a family is thin.

Three kinds of entry
--------------------
``full_solution``   a complete trajectory.  Only this kind can be the incumbent,
                    and the incumbent only moves down, so "best ever" is monotone.
``fragment``        a suffix of a complete trajectory together with the state it
                    starts from.  This is the retrieval unit: the Agent is shown
                    what was done from a similar state and continues from there.
``failure_record``  a prefix that ended in deadlock, with the deadlock point, the
                    work fraction reached, and the full feasible set at every
                    step.  It never enters the solution set; it exists so the
                    Agent can see which prefix was terminal and why.

Quality tiers
-------------
Within a family, completed solutions are ordered by makespan and cut into elite
(top ``elite_frac``), qualified (next ``qualified_frac``) and low.  Elite entries
are never evicted.  Everything else is pruned against a capacity using a
quality-plus-diversity score, so a family cannot fill up with near-duplicates of
the same schedule.

De-duplication is two-level: exact on ``(instance, action-sequence fingerprint)``
and approximate on ``(family, Jaccard of state hashes)`` above a threshold.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .families import Signature, kmeans
from .ppo import Standardizer
from .traj import fingerprint as _fingerprint, state_keys as _state_keys, to_json

ELITE = "elite"
QUALIFIED = "qualified"
LOW = "low"

FULL = "full_solution"
FRAGMENT = "fragment"
FAILURE = "failure_record"


# --------------------------------------------------------------------- families
def family_map(step_meta: Dict[str, Signature], k: int = 5, seed: int = 0) -> Dict[str, str]:
    """Assign every instance to a structural cluster.

    The assignment is computed once and cached to JSON, so every arm of the
    comparison sees exactly the same partition.
    """
    names = sorted(step_meta)
    pts = [step_meta[n].vector() for n in names]
    labels = kmeans(pts, k=k, iters=60)
    return {n: f"F{lab}" for n, lab in zip(names, labels)}


# ------------------------------------------------------------------------ entry
@dataclass
class Entry:
    eid: str
    kind: str
    family: str
    instance: str
    outcome: str
    makespan: Optional[float]
    action_seq: List[int]
    start_index: int
    steps: List[dict]
    fingerprint: str
    state_keys: List[int]
    quality: float = 0.0
    tier: str = LOW
    created_round: int = 0
    hits: int = 0
    source: str = "ppo_sample"
    note: str = ""

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    def to_json(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_json(cls, d: dict) -> "Entry":
        return cls(**d)


def _clean(steps: Sequence[dict]) -> List[dict]:
    """Drop the in-memory tensors (``_feat``) so entries are JSON-safe."""
    return [{k: v for k, v in rec.items() if not k.startswith("_")} for rec in steps]


def make_entries(ep, family: str, round_idx: int, source: str,
                 max_fragments: int = 8) -> List[Entry]:
    """Turn one recorded episode into the entries it is allowed to contribute."""
    steps = _clean(ep.steps)
    if not steps:
        return []
    fp = _fingerprint(ep)
    keys = _state_keys(ep)
    out: List[Entry] = []
    if ep.outcome == "completed":
        out.append(Entry(
            eid="", kind=FULL, family=family, instance=ep.instance,
            outcome=ep.outcome, makespan=ep.makespan,
            action_seq=[r["chosen"] for r in steps], start_index=0, steps=steps,
            fingerprint=fp, state_keys=keys, created_round=round_idx, source=source))

        # Fragments are suffixes.  Suffix starts are spread over the trajectory so
        # the pool covers early, middle and late decision contexts rather than
        # only the last few steps.
        n = len(steps)
        cuts = sorted({int(round(q * n)) for q in (0.2, 0.35, 0.5, 0.65, 0.8)}
                      | {n - 3, n - 2, n - 1})
        for k in cuts:
            if k <= 0 or k >= n:
                continue
            out.append(Entry(
                eid="", kind=FRAGMENT, family=family, instance=ep.instance,
                outcome=ep.outcome, makespan=ep.makespan,
                action_seq=[r["chosen"] for r in steps[k:]], start_index=k,
                steps=steps[k:], fingerprint=fp, state_keys=keys[k:],
                created_round=round_idx, source=source,
                note=f"suffix_of_{fp}"))
            if len(out) - 1 >= max_fragments:
                break
    else:
        out.append(Entry(
            eid="", kind=FAILURE, family=family, instance=ep.instance,
            outcome=ep.outcome, makespan=None,
            action_seq=[r["chosen"] for r in steps], start_index=0, steps=steps,
            fingerprint=fp, state_keys=keys, created_round=round_idx, source=source,
            note=f"deadlock_at_step_{len(steps) - 1}"))
    return out


# ---------------------------------------------------------------------- library
@dataclass
class LibraryConfig:
    capacity_per_family: int = 160
    elite_frac: float = 0.20
    qualified_frac: float = 0.40
    # per-family, per-round admission allowances, one per kind, so no kind can
    # starve the others out of the round budget
    max_new_full: int = 3
    max_new_fragment: int = 6
    max_new_failure: int = 4
    jaccard_threshold: float = 0.90
    max_fragments_per_episode: int = 8
    top_k_fragments: int = 6
    max_elite_solutions: int = 3
    max_tokens: int = 2000
    # ablation switches: a success-only library never stores failure records, and
    # a raw-retrieval arm hands back whole trajectories instead of reusable suffixes
    admit_failures: bool = True
    retrieval_kind: str = FRAGMENT


def jaccard(a: Iterable[int], b: Iterable[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


class TrajectoryLibrary:
    """One library instance per experimental arm; arms start from a shared seed."""

    def __init__(self, cfg: Optional[LibraryConfig] = None,
                 family_of: Optional[Dict[str, str]] = None,
                 state_scaler: Optional[Standardizer] = None):
        self.cfg = cfg or LibraryConfig()
        self.family_of = dict(family_of or {})
        self.scaler = state_scaler
        self.entries: List[Entry] = []
        self._next_id = 0
        self.round = 0
        self.log: List[dict] = []

    # ------------------------------------------------------------------ helpers
    def family(self, instance: str) -> str:
        return self.family_of.get(instance, "F?")

    def _new_id(self) -> str:
        self._next_id += 1
        return f"e{self._next_id:05d}"

    def by_kind(self, kind: str) -> List[Entry]:
        return [e for e in self.entries if e.kind == kind]

    def family_entries(self, fam: str, kind: Optional[str] = None) -> List[Entry]:
        return [e for e in self.entries
                if e.family == fam and (kind is None or e.kind == kind)]

    # ------------------------------------------------------------- admission
    def is_duplicate(self, cand: Entry) -> bool:
        for e in self.entries:
            if e.kind != cand.kind:
                continue
            if e.family != cand.family:
                continue
            if e.instance == cand.instance and e.fingerprint == cand.fingerprint \
                    and e.start_index == cand.start_index:
                return True
            if jaccard(e.state_keys, cand.state_keys) > self.cfg.jaccard_threshold:
                return True
        return False

    def add_episode(self, ep, round_idx: int, source: str,
                    budget: Optional[Dict[str, int]] = None,
                    allow_heldout: bool = True) -> List[Entry]:
        """Admit one episode.  Returns the entries that survived de-duplication.

        ``budget`` maps an entry kind to how many more of it this family may add
        this round.  The round loop owns it, so the library grows at the intended
        rate rather than at the rate episodes happen to be produced.
        """
        fam = self.family(ep.instance)
        cands = make_entries(ep, fam, round_idx, source, self.cfg.max_fragments_per_episode)

        # Rank candidates so the cap keeps the most useful ones: a full solution
        # first, then fragments that start early (they cover more of the
        # remaining decision sequence), then the failure record.
        prio = {FULL: 0, FRAGMENT: 1, FAILURE: 2}
        cands.sort(key=lambda e: (prio[e.kind], e.start_index))

        left = dict(budget) if budget is not None else {
            FULL: self.cfg.max_new_full, FRAGMENT: self.cfg.max_new_fragment,
            FAILURE: self.cfg.max_new_failure}
        admitted: List[Entry] = []
        for c in cands:
            if c.kind == FAILURE and not self.cfg.admit_failures:
                continue
            if left.get(c.kind, 0) <= 0:
                continue
            if self.is_duplicate(c):
                continue
            c.eid = self._new_id()
            c.outcome = ep.outcome
            self.entries.append(c)
            admitted.append(c)
            left[c.kind] -= 1
        self._recompute_tiers(fam)
        self._enforce_capacity(fam)
        return admitted

    # ---------------------------------------------------------------- tiering
    def _recompute_tiers(self, fam: str) -> None:
        sols = [e for e in self.family_entries(fam) if e.kind == FULL and e.makespan is not None]
        sols.sort(key=lambda e: e.makespan)
        n = len(sols)
        if not n:
            return
        ne = max(1, int(round(self.cfg.elite_frac * n)))
        nq = max(0, int(round(self.cfg.qualified_frac * n)))
        for i, e in enumerate(sols):
            e.tier = ELITE if i < ne else (QUALIFIED if i < ne + nq else LOW)

        # Fragments and failures inherit the standing of the trajectory they came
        # from, so a fragment of an elite schedule outranks a fragment of a weak one.
        lo, hi, span = 0.0, 1.0, 1.0
        rank = {e.fingerprint: e.makespan for e in sols}
        if rank:
            lo, hi = min(rank.values()), max(rank.values())
            span = max(hi - lo, 1e-9)
        for e in self.family_entries(fam):
            if e.kind == FULL:
                # quality: 1 for the family best, 0 for the family worst
                e.quality = (1.0 - (e.makespan - lo) / span) if rank else 0.0
            elif e.kind == FRAGMENT:
                ms = rank.get(e.fingerprint)
                e.quality = (1.0 - (ms - lo) / span) if (rank and ms is not None) else 0.0
                # ``elite`` is reserved for complete solutions: the incumbent rule
                # is defined on solutions, and labelling fragments elite would
                # make them permanently un-evictable too.
                e.tier = QUALIFIED if e.quality >= 0.5 else LOW
            else:
                # a failure is useful in proportion to how far it got before dying
                e.quality = 0.5 * float(e.steps[-1]["work_fraction"]) if e.steps else 0.0
                e.tier = QUALIFIED if e.quality >= 0.5 else LOW

    # --------------------------------------------------------------- capacity
    # Each kind gets a reserved share, because their ``quality`` numbers are not
    # on a common scale: a solution's quality measures makespan relative to the
    # family best, while a failure's measures how far it got before dying.  Left
    # to a single global ranking the failures win on raw value and evict good
    # solutions, which is exactly backwards -- a solution is irreplaceable, a
    # failure record is cheap to re-observe.
    _KIND_SHARE = ((FULL, 0.50), (FRAGMENT, 0.35), (FAILURE, 0.15))
    _EVICTION_ORDER = {FAILURE: 0, FRAGMENT: 1, FULL: 2}

    def _share(self, kind: str) -> int:
        return max(1, int(round(self.cfg.capacity_per_family * dict(self._KIND_SHARE)[kind])))

    def _enforce_capacity(self, fam: str) -> None:
        # 1. per-kind share
        for kind, _ in self._KIND_SHARE:
            ents = self.family_entries(fam, kind)
            share = self._share(kind)
            if len(ents) <= share:
                continue
            evictable = [e for e in ents if e.tier != ELITE]
            evictable.sort(key=lambda e: e.quality)
            excess = min(len(ents) - share, len(evictable))
            drop = {e.eid for e in evictable[:excess]}
            if drop:
                self.entries = [e for e in self.entries if e.eid not in drop]

        # 2. global cap, dropping the cheapest kind first
        ents = self.family_entries(fam)
        if len(ents) <= self.cfg.capacity_per_family:
            return
        evictable = [e for e in ents if e.tier != ELITE]
        evictable.sort(key=lambda e: (self._EVICTION_ORDER[e.kind], e.quality))
        excess = len(ents) - self.cfg.capacity_per_family
        drop = {e.eid for e in evictable[:excess]}
        if drop:
            self.entries = [e for e in self.entries if e.eid not in drop]

    # -------------------------------------------------------------- retrieval
    def state_vec(self, rec: dict) -> np.ndarray:
        feats = [f["features"] for f in rec["feasible"]]
        if not feats:
            return np.zeros(3)
        names = sorted(feats[0])
        mat = np.array([[f.get(n, 0.0) for n in names] for f in feats], dtype=np.float64)
        mean, std = mat.mean(0), mat.std(0)
        head = np.array([float(rec["work_fraction"]),
                         float(rec.get("clock_fraction", 0.0)),
                         float(rec["n_feasible"]) / 10.0])
        v = np.concatenate([head, mean, std])
        if self.scaler is not None and self.scaler.fitted and self.scaler.std.size == v.size:
            v = self.scaler(v)
        return v

    # Backwards-compatible alias used by callers that precompute scalers.
    def _state_vec_dim(self) -> int:
        return 3 + 2 * 11

    def retrieve(self, instance: str, state_rec: dict,
                 top_k: Optional[int] = None) -> List[Entry]:
        """Family elite solutions plus the most similar fragments."""
        cfg = self.cfg
        k = top_k or cfg.top_k_fragments
        fam = self.family(instance)

        elite_sols = [e for e in self.family_entries(fam, FULL) if e.tier == ELITE]
        elite_sols.sort(key=lambda e: e.makespan or math.inf)
        out = elite_sols[:cfg.max_elite_solutions]

        pool = [e for e in self.family_entries(fam, self.cfg.retrieval_kind)]
        if len(pool) < k:                       # L2 fallback: global pool
            pool += [e for e in self.entries
                     if e.kind == self.cfg.retrieval_kind and e.family != fam]
        if pool:
            q = self.state_vec(state_rec)
            scored = []
            for e in pool:
                if not e.steps:
                    continue
                d = float(np.linalg.norm(self.state_vec(e.steps[0]) - q))
                scored.append((d - 0.1 * e.quality, e))
            scored.sort(key=lambda t: t[0])
            out += [e for _, e in scored[:k]]
        return out

    # --------------------------------------------------------------- rendering
    def render(self, entries: Sequence[Entry], max_tokens: Optional[int] = None) -> str:
        """Compact textual form for the Agent, truncated to a token budget."""
        budget = max_tokens or self.cfg.max_tokens
        lines: List[str] = []
        used = 0
        for e in entries:
            head = (f"[{e.kind} {e.tier} instance={e.instance} "
                    f"makespan={e.makespan if e.makespan is not None else 'DEADLOCK'} "
                    f"from_step={e.start_index} outcome={e.outcome}]")
            body = " -> ".join(str(r["chosen"]) for r in e.steps)
            block = head + "\n  actions: " + body
            cost = max(1, len(block) // 4)      # ~4 chars per token
            if used + cost > budget:
                break
            lines.append(block)
            used += cost
        return "\n".join(lines)

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        fams = sorted({e.family for e in self.entries})
        out = {}
        for f in fams:
            ents = self.family_entries(f)
            sols = [e for e in ents if e.kind == FULL and e.makespan is not None]
            fails = [e for e in ents if e.kind == FAILURE]
            out[f] = {
                "n_full": len(sols),
                "n_fragment": len([e for e in ents if e.kind == FRAGMENT]),
                "n_failure": len(fails),
                "best": min((e.makespan for e in sols), default=None),
                "best_ever": self.best_ever(f),
                "elite": len([e for e in ents if e.tier == ELITE]),
            }
        return {"round": self.round, "total": len(self.entries), "families": out}

    def best_ever(self, fam: str) -> Optional[float]:
        ms = [e.makespan for e in self.family_entries(fam, FULL) if e.makespan is not None]
        return min(ms) if ms else None

    def deadlock_rate(self) -> float:
        f = self.by_kind(FAILURE)
        s = self.by_kind(FULL)
        tot = len(f) + len(s)
        return len(f) / tot if tot else 0.0

    # -------------------------------------------------------------- persistence
    def snapshot(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        blob = {"round": self.round, "cfg": asdict(self.cfg),
                "family_of": self.family_of,
                "stats": self.stats(),
                "entries": [e.to_json() for e in self.entries]}
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(blob, fh)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "TrajectoryLibrary":
        with open(path) as fh:
            blob = json.load(fh)
        cfg = LibraryConfig(**blob["cfg"])
        lib = cls(cfg=cfg, family_of=blob["family_of"])
        lib.round = blob["round"]
        lib.entries = [Entry.from_json(d) for d in blob["entries"]]
        lib._next_id = max((int(e.eid[1:]) for e in lib.entries), default=0)
        return lib

    def clone(self) -> "TrajectoryLibrary":
        """Deep copy used to fork identical starting libraries across arms."""
        new = TrajectoryLibrary(cfg=LibraryConfig(**asdict(self.cfg)),
                                family_of=dict(self.family_of), state_scaler=self.scaler)
        new.round = self.round
        new._next_id = self._next_id
        new.entries = [Entry.from_json(e.to_json()) for e in self.entries]
        return new
