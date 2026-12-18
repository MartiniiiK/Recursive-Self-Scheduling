"""Observed arrivals and continuations at an exact marking and residual clocks."""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import NamedTuple


class Observation(NamedTuple):
    draw: str
    cut: int
    arrival: float
    remaining: float | None

    @property
    def source(self):
        return f"{self.draw}@{self.cut}"

    @property
    def times(self):
        tail = "?" if self.remaining is None else f"{self.remaining:g}"
        return f"{self.arrival:g}/{tail}"


def timed_observations(con, keys, rr, costs, initial_key):
    """One actual visit per extreme, independent of the next action.

    system_state_witness retains only a shortest continuation per action.
    system_visit also contains the earlier arrivals that finished slowly.
    Restrict both waves to verified completions published before this round.
    """
    observations = {}

    def add(key, visit):
        early, short = observations.get(key, (visit, visit))
        if (visit.arrival, visit.draw, visit.cut) < (early.arrival, early.draw, early.cut):
            early = visit
        if (visit.remaining, visit.draw, visit.cut) < (short.remaining, short.draw, short.cut):
            short = visit
        observations[key] = early, short

    if not keys:
        return observations
    # system_visit deliberately stores only interior cuts.
    if initial_key in keys:
        for draw, cost in costs.items():
            if cost is not None:
                add(initial_key, Observation(draw, 0, 0., cost))
    for key, draw, cut, clock, tail in con.execute("""
            select state_key, draw_id, cut, arrival, remaining from system_visit
            where state_key in (select value from json_each(?)) and round_id < ?
            """, (json.dumps(sorted(keys)), rr)):
        if costs.get(draw) is not None:
            add(key, Observation(draw, cut, clock, tail))
    return observations


LEGEND = (" Same marking and timers. Each draw@cut shows arrival/remaining. "
          "Among completions E = earliest arrival, S = shortest remaining (one witness each). "
          "own = this cut, ? = incomplete, - = none. Judge each separately.")


@dataclass(frozen=True)
class CutTimes:
    own: Observation
    earliest: Observation | None
    shortest: Observation | None

    def audit(self):
        return dict(**self.own._asdict(),
                    earliest=self.earliest._asdict() if self.earliest else None,
                    shortest=self.shortest._asdict() if self.shortest else None)

    def text(self):
        def witness(visit):
            if visit is None:
                return "-"
            if visit == self.own:
                return "own"
            return f"{visit.source} {visit.times}"

        return (f"{self.own.source} clock {self.own.times} "
                f"E={witness(self.earliest)} S={witness(self.shortest)}")
