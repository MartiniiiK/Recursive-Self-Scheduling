"""The self-modifiable artifact: a dispatch program, plus the archive that evolves it."""
from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from rss.core.features import FEATURE_NAMES


@dataclass
class DispatchProgram:
    """A dispatch rule: score(t) = sum_k w_k * z_k(t), pick argmax.

    ``w = {b_nn: 1, everything else 0}`` reproduces the frozen policy *exactly*
    (z-scoring is a monotone affine map, so argmax is preserved).  That member is the
    guaranteed-floor seed of every archive.
    """

    weights: Dict[str, float]
    name: str = "prog"
    note: str = ""
    parent: Optional[str] = None
    generation: int = 0
    operator: str = "seed"
    # step index -> transition id.  This is the mechanism the original reflector used;
    # keeping it makes the new artifact space a strict superset of the old one.
    overrides: Dict[int, int] = field(default_factory=dict)

    # ------------------------------------------------------------------ runtime
    def scores(self, feats: Dict[str, List[float]]) -> List[float]:
        k = len(next(iter(feats.values()))) if feats else 0
        out = [0.0] * k
        for fname, w in self.weights.items():
            if abs(w) < 1e-12:
                continue
            col = feats.get(fname)
            if col is None:
                continue
            for i in range(k):
                out[i] += w * col[i]
        return out

    def select(self, acts: List[int], feats: Dict[str, List[float]]) -> int:
        s = self.scores(feats)
        best, best_v = acts[0], s[0]
        for i in range(1, len(acts)):
            if s[i] > best_v + 1e-12:
                best, best_v = acts[i], s[i]
        return int(best)

    # ------------------------------------------------------------------ genetics
    def clone(self, **kw) -> "DispatchProgram":
        p = DispatchProgram(weights=dict(self.weights), name=self.name, note=self.note,
                            parent=self.parent, generation=self.generation, operator=self.operator,
                            overrides=dict(self.overrides))
        for k, v in kw.items():
            setattr(p, k, v)
        return p

    def signature(self) -> str:
        quant = {k: round(float(v), 3) for k, v in sorted(self.weights.items()) if abs(v) > 1e-9}
        ov = {int(k): int(v) for k, v in sorted(self.overrides.items())}
        return hashlib.sha1(json.dumps([quant, ov], sort_keys=True).encode()).hexdigest()[:16]

    def l2(self) -> float:
        return sum(v * v for v in self.weights.values()) ** 0.5

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "weights": {k: round(float(v), 6) for k, v in self.weights.items() if abs(v) > 1e-12},
            "overrides": {int(k): int(v) for k, v in sorted(self.overrides.items())},
            "note": self.note,
            "parent": self.parent,
            "generation": self.generation,
            "operator": self.operator,
        }

    @staticmethod
    def from_dict(d: dict) -> "DispatchProgram":
        return DispatchProgram(
            weights={str(k): float(v) for k, v in d.get("weights", {}).items()},
            name=str(d.get("name", "prog")),
            note=str(d.get("note", "")),
            parent=d.get("parent"),
            generation=int(d.get("generation", 0)),
            operator=str(d.get("operator", "llm")),
            overrides={int(k): int(v) for k, v in (d.get("overrides") or {}).items()},
        )

    def project(self) -> "DispatchProgram":
        """Keep the program inside a numerically sane region (LLMs like round numbers)."""
        w = {}
        for k, v in self.weights.items():
            if k not in FEATURE_NAMES:
                continue
            w[k] = max(-5.0, min(5.0, float(v)))
        if "b_nn" not in w:
            w["b_nn"] = 1.0
        self.weights = w
        return self


# ---------------------------------------------------------------------- seeds
def seed_programs() -> List[DispatchProgram]:
    """Baseline-equivalent policy plus the four classic dispatching rules.

    Every classic rule is a special case of the linear score, so the RSI loop can
    recombine them instead of rediscovering them.
    """
    seeds = [
        DispatchProgram(weights={"b_nn": 1.0}, name="nn_only", operator="seed",
                        note="frozen policy prior; identical to baseline rollout"),
        DispatchProgram(weights={"t_op": -1.0}, name="SPT", operator="seed",
                        note="shortest processing time, no neural prior"),
        DispatchProgram(weights={"t_cp": -1.0}, name="SRPT", operator="seed",
                        note="least remaining work first"),
        DispatchProgram(weights={"t_cp": 1.0}, name="LRPT", operator="seed",
                        note="most remaining work first"),
        DispatchProgram(weights={"t_fifo": 1.0}, name="FIFO", operator="seed",
                        note="first enabled, first served"),
        DispatchProgram(weights={"b_nn": 1.0, "t_cp": 0.5}, name="nn_cp", operator="seed",
                        note="policy prior tilted towards remaining work"),
        DispatchProgram(weights={"b_nn": 1.0, "t_delta": -0.5}, name="nn_ready", operator="seed",
                        note="policy prior tilted towards ready tokens"),
        DispatchProgram(weights={"b_nn": 1.0, "t_block": 0.5, "t_conflict": -0.5},
                        name="nn_flexible", operator="seed",
                        note="policy prior tilted towards preserving parallelism"),
    ]
    return seeds


# ---------------------------------------------------------------------- archive
@dataclass
class ArchiveEntry:
    program: DispatchProgram
    train_score: float                     # mean normalised gap vs baseline on TRAIN
    per_instance: Dict[str, float]         # raw makespan (or penalty) per train instance
    val_score: Optional[float] = None
    insights: List[str] = field(default_factory=list)
    behaviour: str = ""                    # behavioural signature (action sequences)


class Archive:
    """DGM/ADAS-style archive: keeps stepping stones and their lineage."""

    def __init__(self, tol: float = 1e-9):
        self.entries: List[ArchiveEntry] = []
        self.tol = tol

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, e: ArchiveEntry) -> bool:
        sig = e.program.signature()
        if any(x.program.signature() == sig for x in self.entries):
            return False
        self.entries.append(e)
        return True

    def best(self) -> ArchiveEntry:
        return min(self.entries, key=lambda x: x.train_score)

    def top(self, n: int = 5) -> List[ArchiveEntry]:
        return sorted(self.entries, key=lambda x: x.train_score)[:n]

    def parents(self, rng: random.Random, temperature: float = 0.25) -> ArchiveEntry:
        """Score-proportional parent selection with a novelty-friendly floor."""
        best = min(e.train_score for e in self.entries)
        ws = [pow(2.718281828, -(e.train_score - best) / max(temperature, 1e-6)) for e in self.entries]
        tot = sum(ws)
        r = rng.random() * tot
        acc = 0.0
        for w, e in zip(ws, self.entries):
            acc += w
            if r <= acc:
                return e
        return self.entries[-1]

    def summary(self, k: int = 8) -> List[dict]:
        out = []
        for e in sorted(self.entries, key=lambda x: x.train_score)[:k]:
            out.append({
                "name": e.program.name,
                "train_score": round(e.train_score, 4),
                "weights": e.program.to_dict()["weights"],
                "generation": e.program.generation,
                "operator": e.program.operator,
            })
        return out

    def diversity(self) -> float:
        sigs = {e.program.signature() for e in self.entries}
        return float(len(sigs))
