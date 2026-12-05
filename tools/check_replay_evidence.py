#!/usr/bin/env python3
"""Check that I2E reads exact continuations from the selected replay answer."""

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rss.intention.intention import Relation  # noqa: E402
from rss.intention.replay_evidence import build_anchored_evidence  # noqa: E402
from rss.replay.composition import content_id  # noqa: E402
from rss.replay.dynamic_replay import BRANCH, STATE, ReplayController  # noqa: E402
from rss.replay.exec import Trace, state_key  # noqa: E402
from rss.replay.tree import PrefixTree  # noqa: E402


def main() -> None:
    net = SimpleNamespace(name="exact-evidence-fixture", resource_places=[0, 1],
                          minus=[[1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0]])
    tree = PrefixTree(net.name)
    anchor_state = {"marking": [1, 1], "remaining": [0.35123456, 1.0]}
    marking_match = {"marking": [1, 1], "remaining": [0.35123460, 1.0]}
    intermediate = {"marking": [0, 1], "remaining": [1.0, 0.0]}
    goal = {"marking": [0, 0], "remaining": [0.0, 0.0]}

    def add(prefix_action, suffix, deltas, cut_state=anchor_state):
        actions = [prefix_action, *suffix]
        tree.insert(Trace(net.name, actions, deltas, [], [],
                          [cut_state, intermediate, goal], "completed", sum(deltas)))
        return f"{content_id(net.name, actions)}[1:3)"

    anchor_clock = 8.123456789
    branch_fast = add(2, [0, 1], [anchor_clock, 0.5, 0.25])
    branch_slow = add(2, [1, 0], [anchor_clock, 0.75, 1.0])
    state_fast = add(3, [0, 1], [18.5, 0.5, 0.25])
    state_slow = add(4, [1, 0], [0.25, 0.75, 1.0])
    add(5, [0, 1], [1.0, 0.25, 0.25], marking_match)
    state_duplicate = add(6, [0, 1], [18.5, 0.5, 0.25])
    ctrl = ReplayController(tree)
    address = ctrl.address(tree.match_exact([2]))
    expected_orders = {(0, 1), (1, 0)}
    expected_relations = {Relation(place, (0, 0), (1, 0)) for place in (0, 1)}

    result = ctrl.query(address, BRANCH, 2)
    counters = dict(ctrl.stats)
    evidence = build_anchored_evidence(ctrl, result, address, net)
    assert ctrl.stats == counters
    assert evidence.prefix == (2,) and evidence.start.clock == anchor_clock
    assert evidence.state_key == state_key(anchor_state)
    assert {suffix for _, _, suffix in evidence.completions} == expected_orders
    assert [cost for _, cost, _ in evidence.completions] == [0.75, 1.75]
    assert {row["relation"] for row in evidence.pool} == expected_relations
    assert all(row["evidence"] == [(branch_fast, branch_slow)] for row in evidence.pool)
    limited = build_anchored_evidence(ctrl, ctrl.query(address, BRANCH, 1), address, net)
    assert len(limited.completions) == 1 and not limited.pool

    result = ctrl.query(address, STATE, 8)
    counters = dict(ctrl.stats)
    evidence = build_anchored_evidence(ctrl, result, address, net)
    assert ctrl.stats == counters
    assert len(evidence.completions) == 2
    assert {suffix for _, _, suffix in evidence.completions} == expected_orders
    assert [cost for _, cost, _ in evidence.completions] == [0.75, 1.75]
    assert {row["relation"] for row in evidence.pool} == expected_relations
    state_pair = (min(state_fast, state_duplicate), state_slow)
    assert all(row["support"] == 1 and row["evidence"] == [state_pair]
               for row in evidence.pool)
    marking = next(record for record in result["records"] if record.kind == "marking")
    false_match = replace(marking, kind=STATE, exact_state=True)
    assert build_anchored_evidence(ctrl, dict(result, records=[marking]), address, net) is None
    assert build_anchored_evidence(ctrl, dict(result, records=[false_match]), address, net) is None
    assert build_anchored_evidence(ctrl, result, "n0", net) is None
    print("Replay evidence checks passed.")


if __name__ == "__main__":
    main()
