"""Where to spend a round's edit budget.

The proposal operator is a suffix rewrite: keep the incumbent's first ``i`` firings,
regenerate the rest from the timed state they reach.  Everything therefore depends on
choosing ``i``, and the old loop chose it by ``slot // 2 % len(pool)`` -- a round-robin
over anchors with a fixed 0.5 cut (``sampling.py::anchor_spec``).  Most of the budget
went to positions where nothing could be saved.

Three scores are computed for every internal position of the incumbent, each a *bound*
rather than a guess:

``gap``
    ``delta(a_i) - min_e delta(e)`` over the transitions enabled at that state.  Firing
    the chosen transition advanced the clock by this much more than the cheapest enabled
    alternative could have, so this is the time the decision forced the schedule to spend.
    A position with a large gap is one where the incumbent is locally not the cheapest
    move.

``contention``
    The number of enabled transition pairs that need the same resource place.  Contention
    measures direct resource conflicts. An ordering can also matter without a direct conflict.

``slack``
    ``J - (clock_i + LB(state_i))`` where ``LB`` is :func:`remaining_time_bound`.  This is
    the most the rest of the schedule could possibly still save from this state, so it is
    an upper bound on what an edit here can buy.  It is what stops the scorer from spending
    budget on positions that are already tight.

The three are deliberately kept as separate arms.  A bandit over them (``meta.py``) is the
part of the loop that learns *where* to look, while the model learns *what* to write.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rss.core.full_schedule import (feasible_deltas, remaining_time_bound, tail_time)

#: The arms the position bandit allocates the round's positions to.
HEURISTICS = ("gap", "contention", "slack")


@dataclass
class PositionScore:
    """One editable position of the incumbent, with the three component scores."""

    index: int
    gap: float
    contention: float
    slack: float
    clock: float
    remaining: float
    n_enabled: int
    chosen: int

    def to_dict(self) -> dict:
        return {"index": int(self.index), "gap": float(self.gap),
                "contention": float(self.contention), "slack": float(self.slack),
                "clock": float(self.clock), "remaining": float(self.remaining),
                "n_enabled": int(self.n_enabled), "chosen": int(self.chosen)}


def resource_inputs(net) -> Dict[int, Tuple[int, ...]]:
    """Resource places every transition consumes, precomputed once per call."""
    out: Dict[int, Tuple[int, ...]] = {}
    for t in range(int(net.n_t)):
        out[int(t)] = tuple(int(p) for p in net.resource_places
                            if int(net.minus[p, t]) > 0)
    return out


def score_positions(net, actions: Sequence[int], roller, J: float, *,
                    tail: Optional[np.ndarray] = None,
                    sigma: float = 1.0) -> List[PositionScore]:
    """Score every internal position of a verified action sequence.

    ``actions`` must be a legal firing sequence (it comes from the ledger's incumbent, so
    it has already been replayed by the verifier).  The state is advanced once, in order,
    so the cost is one enable/step evaluation per firing instead of one replay per
    position.
    """
    tail = tail_time(net) if tail is None else tail
    shape = tuple(np.asarray(roller.R0).shape)
    acts = [int(a) for a in actions]
    if len(acts) < 3:
        return []
    res = resource_inputs(net)
    M = np.asarray(net.start, dtype=np.int64)
    R = np.array(roller.R0, copy=True)
    clock = 0.0
    out: List[PositionScore] = []
    for i, t in enumerate(acts):
        internal = 0 < i < len(acts) - 1
        if internal:
            deltas = feasible_deltas(net, M, R, roller)
            chosen = next((d for (tt, d) in deltas if tt == int(t)), None)
            if chosen is not None and len(deltas) > 1:
                gap = max(0.0, float(chosen) - min(d for _tt, d in deltas))
                count = 0
                for a in range(len(deltas)):
                    for b in range(a + 1, len(deltas)):
                        if set(res[deltas[a][0]]) & set(res[deltas[b][0]]):
                            count += 1
                lb = remaining_time_bound(net, M, R, tail=tail, shape=shape)
                slack = max(0.0, float(J) - (clock + lb))
                out.append(PositionScore(index=int(i), gap=gap,
                                         contention=float(count), slack=float(slack),
                                         clock=float(clock), remaining=float(lb),
                                         n_enabled=len(deltas), chosen=int(t)))
        delta, _done, _ok, M_new, R_new = roller.step_at(M, R, int(t))
        clock += float(delta)
        M = np.asarray(M_new).ravel().astype(np.int64)
        R = np.array(R_new, copy=True)
    return out


def _components(score: PositionScore, J: float, sigma: float) -> Dict[str, float]:
    return {"gap": score.gap / max(1e-9, float(sigma)),
            "contention": score.contention / max(1.0, float(score.n_enabled)),
            "slack": score.slack / max(1e-9, float(J))}


def choose_positions(scores: Sequence[PositionScore], k: int, rng, *,
                     heuristic: Optional[str] = None, min_gap: int = 1,
                     temperature: float = 0.5, J: float = 1.0,
                     sigma: float = 1.0) -> List[PositionScore]:
    """Sample ``k`` positions without replacement, keeping them at least ``min_gap`` apart.

    With ``heuristic`` set, only that arm's component drives the distribution -- that is
    what makes the bandit's reward attributable.  ``None`` uses the equal-weight mixture.
    Sampling instead of taking the top-k keeps the position choice exploratory: the scorer
    is an estimate, and a deterministic top-k would re-test the same positions forever
    once the incumbent stops moving.
    """
    if not scores or int(k) <= 0:
        return []
    comps = [_components(s, J, sigma) for s in scores]
    if heuristic in HEURISTICS:
        z = np.asarray([c[heuristic] for c in comps], dtype=np.float64)
    else:
        z = np.asarray([c["gap"] + 0.5 * c["contention"] + c["slack"] for c in comps],
                       dtype=np.float64)
    z = z - float(z.max())
    z = z / max(1e-6, float(temperature))
    avail = np.ones(len(scores), dtype=bool)
    picked: List[int] = []
    for _ in range(int(k)):
        w = np.where(avail, np.exp(z), 0.0)
        total = float(w.sum())
        if total <= 0.0:
            break
        j = int(rng.choice(len(scores), p=w / total))
        picked.append(j)
        avail[j] = False
        for m, s in enumerate(scores):
            if abs(int(s.index) - int(scores[j].index)) < max(1, int(min_gap)):
                avail[m] = False
    return [scores[j] for j in picked]
