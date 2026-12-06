"""Segments join on the timed state, not on the step index.

On a flexible net the same route length varies (96..112 on Huang 4444) because zero-time
transitions may be fired or skipped, so two recorded routes can reach the *same*
``(marking, residual)`` at different depths.  The old check required
``ref.lo == prev.hi`` and therefore rejected every such join, which silently shrank the
recombination operator's reachable set to same-depth splices.

Run: ``python tools/check_state_join.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss  # noqa: E402,F401

from rss.replay.composition import (CompositionError, SegmentRef,  # noqa: E402
                                    expand_segments)


class StubRoute:
    """Minimal stand-in: the joiner only needs ``n``, ``actions`` and ``state_at``."""

    def __init__(self, actions, states_by_step):
        self.actions = list(actions)
        self.n = len(self.actions)
        self._states = dict(states_by_step)

    def state_at(self, k: int):
        return self._states[int(k)]


class StubView:
    def __init__(self, routes):
        self.routes = dict(routes)


def main() -> int:
    # Two routes that meet at the same timed state after 3 firings and after 4 firings:
    # the piece lengths differ, the state does not.
    meet = ("M", (1.0,))
    a = StubRoute([0, 1, 2, 3, 4], {0: ("S", ()), 3: meet, 5: ("G", ())})
    b = StubRoute([5, 6, 7, 8, 9, 10], {0: ("S", ()), 3: meet, 6: ("G", ())})
    d = StubRoute([20, 21, 22, 23, 24, 25], {0: ("S", ()), 4: meet, 6: ("G", ())})
    view = StubView({"A": a, "B": b, "D": d})

    # Same depth: always legal, before and after the change.
    same = expand_segments([SegmentRef("A", 0, 3), SegmentRef("B", 3, 6)], view)
    assert same == [0, 1, 2, 8, 9, 10], same

    # Cross-depth: legal because the states match, even though 3 != 4.
    cross = expand_segments([SegmentRef("A", 0, 3), SegmentRef("D", 4, 6)], view)
    assert cross == [0, 1, 2, 24, 25], cross

    # Different states must still be refused: this is the check that keeps a wrong join out.
    c = StubRoute([11, 12], {0: ("S", ()), 1: ("OTHER", (2.0,)), 2: ("G", ())})
    view.routes["C"] = c
    try:
        expand_segments([SegmentRef("A", 0, 3), SegmentRef("C", 1, 2)], view)
    except CompositionError:
        pass
    else:
        raise AssertionError("a join between different timed states was accepted")

    print("check_state_join OK: same-depth and cross-depth joins accepted, "
          "mismatched states refused")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
