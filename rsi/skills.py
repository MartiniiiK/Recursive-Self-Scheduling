"""Conditional prescriptions: the artifact a single instance can actually improve with.

The earlier linear-rule experiments failed for a structural reason (see RESULTS_FORGE.md):
one weight vector applies the same ranking at every state, so it cannot express "here,
prefer this, elsewhere keep what you were doing".  Measured consequence: distilling the
searched best path back into a linear rule returned the seed rule exactly.

A prescription is conditional instead:

    WHEN   the candidate set is differentiated on feature ``gate``  (spread > theta)
    THEN   take the action with the largest ``sign * z[feat]``

The gate is a statistic of the *state* (all features are z-scored within the state, so
spread is scale-free and instance-free), and the consequence is a statistic of the
*action*.  A list of prescriptions is applied in priority order, first gate that fires
wins; anything not covered falls through to the base rule.

This is what makes "self-improvement" measurable at instance level: the simulator replays
the whole trajectory under the layered policy, so a prescription is kept only if it lowers
the makespan it actually achieves.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .program import DispatchProgram

SKIP = ("b_nn",)


@dataclass
class Prescription:
    gate: str          # state-level condition: spread of this feature among candidates
    theta: float       # threshold on that spread
    feat: str          # action-level feature used to choose inside the gate
    sign: int          # +1 -> prefer large z[feat], -1 -> prefer small
    score: float = 0.0     # evidence score that proposed it
    rounds: int = 0        # times this rule was in force
    wins: int = 0          # times it was part of an accepted improvement

    def to_dict(self) -> dict:
        return {"gate": self.gate, "theta": round(self.theta, 2), "feat": self.feat,
                "sign": int(self.sign), "score": round(self.score, 3),
                "rounds": self.rounds, "wins": self.wins}

    def text(self) -> str:
        way = "high" if self.sign > 0 else "low"
        return (f"WHEN spread({self.gate}) > {self.theta:.1f} "
                f"THEN pick {way} {self.feat}")

    def fires(self, feats: Dict[str, np.ndarray]) -> bool:
        col = feats.get(self.gate)
        if col is None or len(col) == 0:
            return False
        return float(col.max() - col.min()) > self.theta


class LayeredPolicy:
    """A base dispatch rule plus an ordered list of conditional prescriptions.

    Implements the same small interface the simulator calls (``scores`` / ``select``), so
    it can be used as a rollout policy, as an MCTS default policy, and as the artifact that
    gets archived -- without touching the simulator at all.
    """

    def __init__(self, base: DispatchProgram, skills: Optional[Sequence[Prescription]] = None,
                 boost: float = 10.0, margin_frac: float = 0.25):
        self.base = base
        self.skills = list(skills or [])
        self.boost = boost
        # a prescription may only *break a near-tie*; it must not overrule a decisive rule,
        # otherwise it wipes out the base policy wherever its gate happens to fire
        self.margin_frac = margin_frac

    # ------------------------------------------------------------------ internals
    def _uncertain(self, base: np.ndarray) -> bool:
        if base.size < 2:
            return True
        top2 = np.sort(base)[-2:]
        return bool((top2[1] - top2[0]) <= self.margin_frac * (abs(top2[1]) + 1e-9))

    def _fired(self, feats: Dict[str, np.ndarray],
               base: Optional[np.ndarray] = None) -> Optional[Prescription]:
        if base is not None and not self._uncertain(base):
            return None
        for s in self.skills:
            if s.fires(feats):
                return s
        return None

    def scores(self, feats: Dict[str, List[float]]) -> List[float]:
        base = np.asarray(self.base.scores(feats), dtype=float)
        s = self._fired(feats, base)
        if s is None:
            return list(base)
        col = np.asarray(feats[s.feat], dtype=float)
        scale = self.boost * (float(np.abs(base).max()) + 1.0)
        return list(base + scale * s.sign * col)

    def select(self, acts: List[int], feats: Dict[str, List[float]]) -> int:
        base = np.asarray(self.base.scores(feats), dtype=float)
        s = self._fired(feats, base)
        if s is not None:
            col = np.asarray(feats[s.feat], dtype=float)
            return int(acts[int(np.argmax(s.sign * col))])
        return self.base.select(acts, feats)

    # ------------------------------------------------------------------ reporting
    def describe(self) -> List[str]:
        return [s.text() for s in self.skills]

    def copy(self, add: Optional[Sequence[Prescription]] = None) -> "LayeredPolicy":
        return LayeredPolicy(self.base.clone(), self.skills + list(add or []),
                             self.boost, self.margin_frac)


# ----------------------------------------------------------------------- mining
def pairs_from_nodes(nodes: Sequence[dict]) -> List[dict]:
    """Flatten harvested divergence nodes into (winner, loser) rows with the state view."""
    out: List[dict] = []
    for d in nodes:
        chosen = d.get("chosen") or {}
        cf = chosen.get("features") or {}
        spread = d.get("spread") or {}
        if not cf or not spread:
            continue
        alts = [a for a in d["alternatives"]
                if "features" in a and a["action"] != chosen.get("action")]
        if not alts:
            continue
        win = alts[0]["features"]
        out.append({"win": win, "lose": cf, "w": float(max(d["information_gain"], 1e-6)),
                    "spread": spread, "n_acts": int(d.get("n_candidates", 0))})
    return out


def mine_prescriptions(pairs: Sequence[dict], top_k: int = 8,
                       thetas: Sequence[float] = (0.5, 1.0, 1.5, 2.0),
                       min_nodes: int = 2) -> List[Prescription]:
    """Rank conditional prescriptions by precision weighted by coverage.

    Nothing here is fitted to an instance: the score only uses feature margins that are
    already z-scored inside each state, so the same rule can fire on another net.
    """
    if not pairs:
        return []
    total_w = float(sum(p["w"] for p in pairs))
    feats = [f for f in pairs[0]["win"] if f not in SKIP]
    best: List[Prescription] = []
    for gate in feats:
        for theta in thetas:
            active = [p for p in pairs if p["spread"].get(gate, 0.0) > theta]
            if len(active) < min_nodes:
                continue
            cov = float(sum(p["w"] for p in active)) / max(total_w, 1e-9)
            for feat in feats:
                margins = np.array([p["win"][feat] - p["lose"][feat] for p in active])
                wts = np.array([p["w"] for p in active])
                net = float((wts * margins).sum())
                if abs(net) < 1e-9:
                    continue
                sign = 1 if net > 0 else -1
                hit = float(wts[sign * margins > 0].sum()) / max(float(wts.sum()), 1e-9)
                if hit < 0.7:
                    continue
                best.append(Prescription(gate, float(theta), feat, sign,
                                         score=hit * cov))
    best.sort(key=lambda s: -s.score)
    # keep the best rule per (gate, feat) pair so a round proposes genuinely different ideas
    seen: set = set()
    out: List[Prescription] = []
    for s in best:
        key = (s.gate, s.feat, s.sign)
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= top_k:
            break
    return out
