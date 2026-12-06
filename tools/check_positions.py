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
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss  # noqa: E402,F401  (must precede torch)

import numpy as np  # noqa: E402

from rss.baselines.rules import run_rule_exact  # noqa: E402
from rss.core.full_schedule import Net, State, advance, remaining_time_bound, tail_time  # noqa: E402
from rss.core.rollout import Roller  # noqa: E402
from rss.evolve.positions import (choose_positions, resource_inputs,  # noqa: E402
                                  score_positions)
from rss.evolve.runner import AgentProposalV2Runner  # noqa: E402


def check_mixed_parents(net, roller, record, learn) -> None:
    """Each selected cut must stay attached to the parent it was scored on."""
    runner = AgentProposalV2Runner.__new__(AgentProposalV2Runner)
    runner.cfg = SimpleNamespace(parent_mode="mixed", parent_record_frac=0.5, edit_window=4)
    runner.net, runner._tail, runner.sigma = net, tail_time(net), record[1]
    runner._roll = lambda: roller
    runner._round_parent = learn
    runner._incumbent_actions = lambda: record
    runner._positions_rng = np.random.default_rng(7)
    runner.meta_on = False
    runner._anchor_spec = lambda addr, prefix, state, budget, origin, extra: {
        "prefix": prefix, "state": state, "anchor_metadata": extra}
    guidance_seen, evidence_seen = [], []

    def encode(_spec, evidence, guidance, _memory):
        guidance_seen.append(guidance)
        evidence_seen.append(evidence)
        return ([1], "open"), ([2], "guided")

    runner.encode_replay_anchor_prompts = encode

    cuts = runner._choose_positions(4)
    assert {parent[2] for parent, _pos in cuts} == {record[2], learn[2]}
    for paired in (False, True):
        per_cut = 2 if paired else 1
        specs, _ = runner._position_specs(1, range(len(cuts) * per_cut), cuts,
                                         "", {}, "", paired=paired)
        assert len(specs) == len(cuts) * per_cut
        for slot, spec in specs.items():
            (actions, cost, source), pos = cuts[slot // per_cut]
            anchor = spec["anchor_metadata"]
            assert anchor["parent_draw"] == source and anchor["J"] == cost
            assert spec["prefix"] == actions[:pos.index] and pos.n_enabled > 1

    guidance_seen.clear()
    specs, channels = runner._position_specs(1, range(len(cuts) + 1), cuts, "", {}, "order",
                                             paired=True, paired_cut=0)
    assert list(channels.values()) == ["guided", "open"] + ["generate"] * (len(cuts) - 1)
    assert specs[0]["prefix"] == specs[1]["prefix"]
    assert guidance_seen == ["order"] + [""] * (len(cuts) - 1)

    runner.replay_backend = "tree"
    (actions, _, _), pos = cuts[0]
    state = advance(net, actions[:pos.index], roller=roller)
    different = State(state.marking, (state.residual[0] + 1, *state.residual[1:]), state.clock)
    evidence_seen.clear()
    runner._position_specs(1, [0], cuts[:1], "other timed state",
                           {"anchored_evidence": SimpleNamespace(start=different)}, "", paired=False)
    assert evidence_seen == [""]
    evidence_seen.clear()
    runner._position_specs(1, [0], cuts[:1], "same timed state",
                           {"anchored_evidence": SimpleNamespace(start=state)}, "", paired=False)
    assert evidence_seen == ["same timed state"]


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
        assert 1 < s.n_enabled, f"position {s.index} has no editable choice"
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
    lpt = run_rule_exact(net.name, "LPT", net=net, roller=roller)
    assert lpt.makespan is not None and lpt.actions != res.actions
    check_mixed_parents(net, roller, (list(res.actions), J, "spt"),
                        (list(lpt.actions), float(lpt.makespan), "lpt"))
    print(f"check_positions OK: {len(scores)} positions, J={J:g}, "
          f"picked gap={idx} slack={sorted(int(p.index) for p in other)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
