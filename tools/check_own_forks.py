"""Check that branch evidence uses only strictly comparable model history."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rss.replay.composition import RouteRef, RouteView  # noqa: E402
from rss.evolve.fork_search import _opportunity, finish_fork_metrics  # noqa: E402
from rss.evolve.runner import AgentProposalV2Config, AgentProposalV2Runner  # noqa: E402
from rss.evolve.saturation import ChannelSaturation  # noqa: E402
from rss.replay.own_forks import find_own_forks  # noqa: E402


def route(name, actions, markings, residuals, clocks, origin="generate", round_id=2):
    trace = SimpleNamespace(actions=actions, states=markings, rs=residuals,
                            g=clocks, outcome="completed")
    return RouteRef(name, name, round_id, origin, clocks[-1], trace)


def main():
    view = RouteView("branch")
    fast = route("fast", (1, 5, 6), ((8,), (9,), (10,)), ((2.0,), (0.0,), (0.0,)),
                 (90.0, 95.0, 100.0))
    slow = route("slow", (2, 3, 7, 8), ((12,), (8,), (11,), (10,)),
                 ((0.0,), (2.0,), (0.0,), (0.0,)), (1.0, 25.0, 50.0, 55.0))
    root_only = route("root", (4, 9), ((8,), (10,)), ((1.0,), (0.0,)), (1.0, 2.0))
    cpu = route("cpu", (10, 11), ((8,), (10,)), ((2.0,), (0.0,)), (1.0, 2.0),
                origin="prefix_rollout")
    current = route("current", (12, 13), ((8,), (10,)), ((2.0,), (0.0,)), (1.0, 2.0),
                    round_id=3)
    for path in (fast, root_only, cpu, current):
        view.add(path)
    assert not find_own_forks(view, before_round=3)
    view.add(slow)
    forks = find_own_forks(view, before_round=3, limit=1)
    assert len(forks) == 1
    fork = forks[0]
    assert fork.faster == fast and fork.slower == slow
    assert (fork.fast_cut, fork.slow_cut, fork.gain) == (1, 2, 20.0)
    assert fork.projected_J == 35.0 and fork.fast_action == 5 and fork.slow_action == 7
    assert not find_own_forks(view, before_round=3, exclude_keys={fork.key})
    assert not find_own_forks(view, before_round=3, decision_ranges={"fast": (0, 1),
                                                                    "slow": (2, 3)})
    assert find_own_forks(view, before_round=3, decision_ranges={"fast": (1, 2),
                                                               "slow": (2, 3)}) == forks
    assert not find_own_forks(view, before_round=3, route_ids={"fast", "cpu"})
    # The fork witnesses provide different first actions, while the full archive
    # supplies the fastest known continuation even if it came from another arm.
    net = SimpleNamespace(job_places=(0,), op_time=(5.0,))
    runner = SimpleNamespace(net=net, view=view, _tail=(5.0,))
    opportunity = _opportunity(runner, fork, 3, (1, 1))
    assert opportunity.prefix == (cpu, 1) and opportunity.suffix == (cpu, 1)
    assert opportunity.finish == 2.0
    assert opportunity.remaining_lower_bound is None  # contradicted by the stored completion
    tied = route("aaa", (16, 7, 17), ((8,), (14,), (10,)), ((2.0,), (0.0,), (0.0,)),
                 (80.0, 82.0, 90.0))
    view.add(tied)
    # The equally fast route that starts with the slow route's own action
    # cannot witness an immediate fork. Its tie must leave the real contrast.
    assert find_own_forks(view, before_round=3, limit=1) == forks
    stats = {"arrival": 20.0, "best_historical_remaining": 15.0}
    first = {"lane": "fork_guided", "J": 34.0, "exact": True, "own_fork_novel": True,
             "own_fork_reproduced": False, "fork_suffix": (1, 2, 3), "is_record": False}
    copy = {"lane": "fork_open", "J": 35.0, "exact": True, "own_fork_novel": False,
            "own_fork_reproduced": True, "fork_suffix": (4, 3)}
    finish_fork_metrics(stats, [first, dict(first), copy], incumbent_before=33.0)
    guided, opened = (stats["arms"][lane] for lane in ("fork_guided", "fork_open"))
    assert guided["attempts"] == 2 and guided["novel_unique"] == 1
    assert guided["novel_beats_history"] == 1 and guided["novel_beats_incumbent"] == 0
    assert opened["reproduced"] == 1 and opened["novel_beats_history"] == 0
    assert stats["selection_outcome"] == {"distinct_new_suffixes": 1, "best_J": 34.0,
                                           "gain_over_history": 1.0, "gain_over_incumbent": -1.0}
    runner = SimpleNamespace(cfg=AgentProposalV2Config(instance="branch", anchor_slots=0,
                                                      own_fork_slots=4))
    assert runner.cfg.anchor_mode == "both"
    assert not AgentProposalV2Runner._ordinary_anchor_enabled(runner)
    assert runner.cfg.own_fork_slots == 4
    budget = SimpleNamespace(saturation=ChannelSaturation(), _slot_budget={"anchor": 2, "compose": 1},
                             policy=SimpleNamespace(version="test"))
    rows = [dict(exact=True, replay_ok=True, mode="generate", training_protocol="anchor_suffix",
                 J=60.0, parent_J=50.0),
            dict(exact=True, replay_ok=True, mode="generate", training_protocol="anchor_suffix",
                 J=70.0, parent_J=100.0),
            dict(exact=True, replay_ok=True, mode="recombine", J=80.0, parent_J=100.0)]
    report = AgentProposalV2Runner._observe_saturation(budget, 1, rows)
    assert report["anchor"]["last"]["beat"] and report["anchor"]["last"]["parent"] == 100.0
    assert report["compose"]["last"]["beat"]
    modes = ["generate", "recombine", "replay", "replay"]
    info = {"choices": [0, 1, 2, 2], "modes": list(modes)}
    draws = [{"slot": 2}, {"slot": 3}]
    budget._run_generate = lambda _r, _anchor, free, *_args, **_kwargs: [{"slot": s} for s in free]
    AgentProposalV2Runner._reclaim_slots(budget, 1, draws, modes, info, "", {})
    assert sorted(row["slot"] for row in draws) == [0, 1, 2, 3]
    assert info["choices"] == [0, 0, 2, 2] and budget._slot_note["reclaimed"] == 2
    print("check_own_forks OK: timed evidence, full-history thresholds and proposal accounting")


if __name__ == "__main__":
    main()
