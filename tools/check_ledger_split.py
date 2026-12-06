"""Ledger split: a seeded rule is a search start, never this run's result.

Before the split, ``_seed_rules`` wrote ``best_J``/``best_source`` directly, so every report
printed a one-line dispatching rule as the method's makespan, and resume (which rebuilt the
ledger from ``rss_proposed`` draws only) silently dropped the seed and restarted from the
model's 3382 instead of 1325.

Run: ``python tools/check_ledger_split.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss  # noqa: E402,F401

from rss.replay.ledger import InstanceLedger  # noqa: E402
from rss.replay.witness import WitnessTrace  # noqa: E402


def trace_of(J: float, tag: str) -> WitnessTrace:
    return WitnessTrace(trace_id=tag, round_idx=0, lane="x", actions=[0, 1], plan=[0, 1],
                        deltas=[0.0, 0.0], g=[0.0, 0.0], states=[(), ()], rs=[(), ()],
                        J=float(J), outcome="completed", source=tag)


def main() -> int:
    led = InstanceLedger("synthetic")
    led.assign_seed(trace_of(1325.0, "rule-LPT"), "rule:LPT", round_idx=0)
    assert led.seed_best_J == 1325.0 and led.seed_best_source == "rule:LPT"
    assert led.rss_best_J is None, "a seeded rule must not count as the model's best"
    assert led.best_J == 1325.0, "the seed is still the schedule edits start from"

    # A model candidate slower than the record is not a record, but it IS the model's best.
    led.submit(trace_of(1400.0, "r01-open"), "r01-open", round_idx=1)
    assert led.best_J == 1325.0, "a slower candidate must not become the incumbent"
    assert led.rss_best_J == 1400.0

    led.submit(trace_of(1315.0, "r19-open"), "r19-open", round_idx=19)
    assert led.best_J == 1315.0 and led.best_source == "r19-open"
    assert led.rss_best_J == 1315.0 and led.rss_best_round == 19
    assert led.seed_best_J == 1325.0, "the seed record must survive a model record"

    # A model record slower than the seed still updates the model ledger, never the seed.
    led.submit(trace_of(1600.0, "r30-open"), "r30-open", round_idx=30)
    assert led.seed_best_J == 1325.0
    assert led.rss_best_J == 1315.0
    led.submit(trace_of(1150.0, "prefix_rollout"), "prefix_rollout",
               round_idx=31, kind="search")
    assert led.best_J == 1150.0 and led.best_source == "prefix_rollout"
    assert led.rss_best_J == 1315.0 and led.seed_best_J == 1325.0
    led.submit(trace_of(1270.0, "r32-open"), "r32-open", round_idx=32)
    assert led.rss_best_J == 1270.0 and led.best_J == 1150.0
    print(f"check_ledger_split OK: seed {led.seed_best_J:g} ({led.seed_best_source}), "
          f"model {led.rss_best_J:g} (round {led.rss_best_round}), "
          f"incumbent {led.best_J:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
