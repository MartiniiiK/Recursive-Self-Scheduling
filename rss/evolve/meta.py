"""The improver improving itself.

Two things in this loop are not the model's weights:

``PositionBandit``
    Which of the three position scores (``positions.HEURISTICS``) gets the round's
    positions.  Thompson sampling over Beta counts of "the edit beat its parent".  This
    is the only place where the loop learns *where* to spend budget, and it is measured
    directly: a posterior that stays at ``Beta(1, 1)`` means the three scores carry no
    distinguishable information on this instance, which is a result, not a bug to hide.

``EditMemory``
    Every exact edit that shortened the incumbent is written to the store and rendered
    back into the next round's suffix prompt as a fixed-height demonstration.  The prompt
    is therefore a function of what this run has already discovered -- the harness changes
    without a gradient step.  Only improving edits are kept, and the position being edited
    is excluded from its own demonstration list so the model cannot copy an answer.

``BudgetAdapter``
    Reservation is not a constant.  If a channel has produced nothing for ``window``
    rounds, one of its slots moves to the anchored channel.  This is why keeping the
    replay and compose arms does not have to mean burning a third of the budget.
"""

from __future__ import annotations

import json
import time
from typing import Dict, List, Mapping, Optional, Sequence

from rss.evolve.positions import HEURISTICS

EDIT_TABLE = """
create table if not exists edit(
    seq integer primary key autoincrement,
    round_id integer,
    parent_draw text,
    position integer,
    heuristic text,
    lcp integer,
    old_J real,
    new_J real,
    delta real,
    exact integer,
    created real);
"""


class PositionBandit:
    """Beta-Bernoulli Thompson sampling over the position heuristics."""

    def __init__(self, arms: Sequence[str] = HEURISTICS, prior: float = 1.0) -> None:
        self.arms = tuple(str(a) for a in arms)
        self.prior = float(prior)
        self.counts: Dict[str, List[float]] = {
            a: [float(prior), float(prior)] for a in self.arms}
        self.history: List[dict] = []

    def choose(self, rng) -> str:
        """One Thompson draw per arm from the caller's generator."""
        draws = [(float(rng.beta(a, b)), arm) for arm, (a, b) in self.counts.items()]
        if len({d for d, _ in draws}) == 1:
            # Beta draws are continuous, so a tie means a degenerate posterior; break it
            # uniformly rather than silently always returning the first arm.
            return self.arms[int(rng.integers(len(self.arms)))]
        return max(draws)[1]

    def update(self, arm: str, better: int, total: int, *, round_idx: int = 0) -> dict:
        if arm not in self.counts or int(total) <= 0:
            return {"updated": 0}
        a, b = self.counts[arm]
        a += float(max(0, int(better)))
        b += float(max(0, int(total) - int(better)))
        self.counts[arm] = [a, b]
        rec = {"round": int(round_idx), "arm": str(arm), "better": int(better),
               "total": int(total), "alpha": a, "beta": b}
        self.history.append(rec)
        return {"updated": 1, **rec}

    def score(self, arm: str) -> float:
        a, b = self.counts[arm]
        return float(a) / float(a + b)

    def state(self) -> dict:
        return {"arms": list(self.arms), "prior": self.prior,
                "counts": {k: list(v) for k, v in self.counts.items()},
                "mean": {k: self.score(k) for k in self.arms},
                "history": self.history[-96:]}

    def load_state(self, d: Mapping) -> "PositionBandit":
        self.prior = float(d.get("prior") or self.prior)
        arms = [str(x) for x in (d.get("arms") or self.arms)]
        self.arms = tuple(arms)
        self.counts = {a: [float(self.prior), float(self.prior)] for a in self.arms}
        for k, v in (d.get("counts") or {}).items():
            if str(k) in self.counts and isinstance(v, (list, tuple)) and len(v) == 2:
                self.counts[str(k)] = [float(v[0]), float(v[1])]
        return self


class EditMemory:
    """Successful exact edits, fed back into the next suffix prompt."""

    def __init__(self, store, height: int = 3) -> None:
        self.store = store
        self.height = max(1, int(height))
        self.store.con.executescript(EDIT_TABLE)
        self.store.con.commit()

    def add(self, *, round_idx: int, parent_draw: str, position: int, heuristic: str,
            lcp: int, old_J: float, new_J: float, exact: bool) -> Optional[int]:
        delta = float(old_J) - float(new_J)
        if not exact or delta <= 0.0:
            return None
        cur = self.store.con.execute(
            "insert into edit(round_id, parent_draw, position, heuristic, lcp, old_J, "
            "new_J, delta, exact, created) values (?,?,?,?,?,?,?,?,?,?)",
            (int(round_idx), str(parent_draw), int(position), str(heuristic), int(lcp),
             float(old_J), float(new_J), float(delta), 1 if exact else 0, time.time()))
        self.store.con.commit()
        return int(cur.lastrowid)

    def top(self, limit: Optional[int] = None,
            exclude_position: Optional[int] = None) -> List[dict]:
        n = int(limit or self.height)
        q = ("select round_id, parent_draw, position, heuristic, old_J, new_J, delta "
             "from edit where exact=1 and delta>0")
        args: tuple = ()
        if exclude_position is not None:
            q += " and position != ?"
            args = (int(exclude_position),)
        q += " order by delta desc, seq desc limit ?"
        rows = [{"round": r[0], "parent_draw": r[1], "position": int(r[2]),
                 "heuristic": r[3], "old_J": r[4], "new_J": r[5], "delta": r[6]}
                for r in self.store.con.execute(q, args + (n,))]
        return rows

    def render(self, limit: Optional[int] = None,
               exclude_position: Optional[int] = None) -> str:
        """Fixed-height text, so the prompt length does not drift with the memory size."""
        rows = self.top(limit, exclude_position)
        lines = ["# Edits that worked earlier in this run"]
        for row in rows:
            lines.append(f"- step {row['position']} ({row['heuristic']}): rewriting the tail "
                         f"shortened J from {row['old_J']:.0f} to {row['new_J']:.0f} "
                         f"(-{row['delta']:.0f})")
        want = int(limit or self.height)
        for _ in range(want - len(rows)):
            lines.append("- (none yet)")
        return "\n".join(lines)

    def state(self) -> dict:
        row = self.store.con.execute("select count(*), coalesce(sum(delta), 0) "
                                     "from edit where exact=1").fetchone()
        return {"entries": int(row[0] or 0), "total_gain": float(row[1] or 0.0),
                "top": self.top()}


class BudgetAdapter:
    """Move a slot away from a channel that has produced nothing for ``window`` rounds."""

    def __init__(self, window: int = 8, floor: int = 0) -> None:
        self.window = max(1, int(window))
        self.floor = max(0, int(floor))
        self.hist: Dict[str, List[dict]] = {}

    def observe(self, arm: str, *, gain: float, n: int, round_idx: int) -> None:
        self.hist.setdefault(str(arm), []).append(
            {"round": int(round_idx), "gain": float(gain), "n": int(n)})
        self.hist[str(arm)] = self.hist[str(arm)][-self.window:]

    def idle(self, arm: str) -> bool:
        rows = self.hist.get(str(arm)) or []
        if len(rows) < self.window:
            return False
        return all(r["gain"] <= 0.0 for r in rows) and sum(r["n"] for r in rows) > 0

    def recommend(self, slots: Dict[str, int], donor: Optional[str] = None) -> dict:
        """One slot at a time: choose the first idle channel that still has budget."""
        if donor is not None and int(slots.get(donor, 0)) > self.floor:
            return {"from": donor, "to": "anchor", "slots": 1,
                    "reason": f"{donor} produced nothing in the last {self.window} rounds"}
        for arm in ("compose", "replay"):
            if int(slots.get(arm, 0)) > self.floor and self.idle(arm):
                return {"from": arm, "to": "anchor", "slots": 1,
                        "reason": f"{arm} produced nothing in the last {self.window} rounds"}
        return {}

    def state(self) -> dict:
        return {"window": self.window, "floor": self.floor,
                "idle": {a: self.idle(a) for a in self.hist},
                "hist": {a: v[-self.window:] for a, v in self.hist.items()}}
