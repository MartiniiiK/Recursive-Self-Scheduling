"""Channel saturation: a channel whose reachable set is exhausted must stop getting slots.

Measured on Huang 4444 (``runs/aepo_4444_mcr``): the recombination channel produced 144
exact proposals in 48 rounds and not one of them beat the incumbent, while the splice
ceiling computed over the final archive was *exactly* the incumbent.  No assignment of
menu choices could have helped, so every slot it received after that point was spent
re-deriving a fixed point.  Training cannot fix that; the operator has to change.

The detector therefore watches the only thing that matters -- did the channel's best
proposal beat the parent it was asked to improve -- and reports "saturated" once a full
window of rounds says no.  Two guards keep it from firing on noise:

* a round only counts when the channel actually produced at least ``min_proposals``
  exact proposals (an empty channel is not evidence of saturation, it is evidence of a
  broken input);
* the window must be complete, so a run that cannot fill 10 rounds never declares one.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

DEFAULT_ARMS = ("anchor", "compose", "recombine", "replay")


class ChannelSaturation:
    """Per-channel window of "did the best proposal beat its parent" verdicts."""

    def __init__(self, arms: Iterable[str] = DEFAULT_ARMS, rounds: int = 10,
                 min_proposals: int = 2) -> None:
        self.arms: List[str] = [str(a) for a in arms]
        self.window = max(2, int(rounds))
        self.min_proposals = max(1, int(min_proposals))
        self.history: Dict[str, List[dict]] = {a: [] for a in self.arms}

    # ------------------------------------------------------------------ observe
    def observe(self, arm: str, *, best: Optional[float], parent: Optional[float],
                exact: int, n: int, round_idx: int) -> dict:
        """Record one round for one channel.

        ``best`` is the channel's own best makespan this round and ``parent`` the
        makespan it was trying to beat.  A round with fewer than ``min_proposals``
        exact proposals is recorded but marked ``usable=False``, so it neither counts
        toward saturation nor resets it.
        """
        arm = str(arm)
        self.history.setdefault(arm, [])
        beat = None
        if best is not None and parent is not None:
            beat = bool(float(best) < float(parent) - 1e-9)
        row = {"round": int(round_idx), "best": best, "parent": parent, "beat": beat,
               "exact": int(exact), "n": int(n),
               "usable": bool(int(exact) >= self.min_proposals and beat is not None)}
        self.history[arm].append(row)
        self.history[arm] = self.history[arm][-self.window:]
        return row

    # ------------------------------------------------------------------- query
    def saturated(self, arm: str) -> bool:
        rows = self.history.get(str(arm)) or []
        if len(rows) < self.window:
            return False
        usable = [r for r in rows if r["usable"]]
        if len(usable) < self.window:
            return False
        return not any(r["beat"] for r in usable)

    def age(self, arm: str) -> int:
        """Rounds since this channel last beat its parent (``window`` if never)."""
        rows = self.history.get(str(arm)) or []
        for k, row in enumerate(reversed(rows)):
            if row["beat"]:
                return k
        return len(rows)

    def report(self) -> dict:
        out = {}
        for arm in self.history:
            rows = self.history[arm]
            out[arm] = {"rounds": len(rows),
                        "usable": sum(1 for r in rows if r["usable"]),
                        "beats": sum(1 for r in rows if r["beat"]),
                        "since_beat": self.age(arm),
                        "saturated": self.saturated(arm),
                        "last": (rows[-1] if rows else None)}
        return out

    # ------------------------------------------------------------------ release
    def release(self, budget: Dict[str, int], *, recipient: str = "anchor") -> dict:
        """Zero the saturated channels' slots and hand them to ``recipient``.

        The recipient is the channel with the best measured yield in the current
        round, not a fixed choice, so the slots go somewhere they have recently
        produced something.  Returned for the round's metrics; the caller applies it.
        """
        moved: List[dict] = []
        for arm in list(budget):
            if arm == recipient:
                continue
            if int(budget.get(arm, 0)) > 0 and self.saturated(arm):
                slots = int(budget[arm])
                budget[arm] = 0
                budget[recipient] = int(budget.get(recipient, 0)) + slots
                moved.append({"from": arm, "slots": slots, "to": recipient,
                              "reason": f"best never beat the parent in the last "
                                        f"{self.window} rounds"})
        return {"moved": moved, "budget": dict(budget),
                "saturated": [a for a in budget if self.saturated(a)]}

    # ------------------------------------------------------------ persistence
    def state(self) -> dict:
        return {"window": self.window, "min_proposals": self.min_proposals,
                "history": {a: list(v) for a, v in self.history.items()},
                "report": self.report()}

    def load_state(self, d: Optional[dict]) -> "ChannelSaturation":
        if not d:
            return self
        self.window = max(2, int(d.get("window") or self.window))
        self.min_proposals = max(1, int(d.get("min_proposals") or self.min_proposals))
        for arm, rows in (d.get("history") or {}).items():
            if isinstance(rows, list):
                self.history[str(arm)] = [dict(r) for r in rows][-self.window:]
        return self
