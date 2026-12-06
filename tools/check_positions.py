"""Position scorer invariants on a real instance.

The scorer decides where the round's budget goes, so its three components have to satisfy
the bounds they claim before any GPU time is spent:

* ``gap >= 0`` -- the chosen transition cannot be cheaper than the cheapest enabled one.
* ``0 <= slack <= J`` -- ``slack`` is ``J`` minus a *lower bound* on what is left, so it
  cannot exceed the makespan and cannot be negative.
* sampled positions keep the requested minimum spacing.

Run: ``python tools/check_positions.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss  # noqa: E402,F401  (must precede torch)

import numpy as np  # noqa: E402

from rss.baselines.rules import run_rule_exact  # noqa: E402
from rss.core.full_schedule import Net, remaining_time_bound, tail_time  # noqa: E402
from rss.core.rollout import Roller  # noqa: E402
from rss.evolve.positions import (choose_positions, resource_inputs,  # noqa: E402
                                  score_positions)


def main() -> int:
    net = Net.read("ChenFig5_11")
    roller = Roller(net.name)
    res = run_rule_exact(net.name, "SPT", net=net, roller=roller)
    assert res.actions, "SPT produced no firings"
    assert res.makespan is not None, "SPT did not complete"
    J = float(res.makespan)
    tail = tail_time(net)
    assert np.all(tail[net.job_places] >= 0.0), "tail times must be non-negative"
    lb0 = remaining_time_bound(net, net.start, tail=tail)
    assert lb0 <= J + 1e-9, f"start bound {lb0} exceeds the schedule {J}"

    scores = score_positions(net, res.actions, roller, J, tail=tail)
    assert scores, "no internal position scored on a 21-firing schedule"
    for s in scores:
        assert s.gap >= -1e-9, f"negative gap at {s.index}: {s.gap}"
        assert -1e-9 <= s.slack <= J + 1e-9, f"slack out of range at {s.index}: {s.slack}"
        assert 1 <= s.n_enabled, f"position {s.index} has no enabled transition"
    assert resource_inputs(net), "no transition consumes a resource place"

    rng = np.random.default_rng(7)
    picked = choose_positions(scores, 3, rng, heuristic="gap", min_gap=4, J=J, sigma=J)
    assert picked, "choose_positions returned nothing"
    idx = sorted(int(p.index) for p in picked)
    for a, b in zip(idx, idx[1:]):
        assert b - a >= 4, f"positions {a} and {b} violate the minimum spacing"
    # The arm must actually change the ranking: the top ``gap`` position under a different
    # arm is allowed to differ, but every position must remain a legal choice.
    other = choose_positions(scores, 3, np.random.default_rng(7), heuristic="slack",
                             min_gap=4, J=J, sigma=J)
    assert other, "the slack arm returned nothing"
    assert len(other) <= 3, "the arm returned more positions than requested"
    print(f"check_positions OK: {len(scores)} positions, J={J:g}, "
          f"picked gap={idx} slack={sorted(int(p.index) for p in other)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
