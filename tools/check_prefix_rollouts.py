"""Check the CPU suffix search on a fixed- or flexible-route instance."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rss  # noqa: E402,F401
import numpy as np  # noqa: E402

from rss.baselines.rules import RULES, run_rule_exact  # noqa: E402
from rss.core.full_schedule import Net  # noqa: E402
from rss.core.rollout import Roller  # noqa: E402
from rss.evolve.local_search import PrefixRollouts  # noqa: E402
from rss.replay.composition import replay_exact  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", default="ChenFig5_11")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    net = Net.read(args.instance)
    roller = Roller(net.name)
    rules = [run_rule_exact(net.name, rule, net=net, roller=roller) for rule in RULES]
    parents = [(rule.actions, rule.makespan) for rule in rules if rule.makespan is not None]
    actions, best = min(parents, key=lambda x: x[1])
    path = [best]
    search = PrefixRollouts(net, roller)
    probes = firings = 0

    for r in range(1, args.rounds + 1):
        result = search.improve(actions, best, budget=args.budget, parents=parents,
                                rng=np.random.default_rng([args.seed, r]))
        assert result.probes == args.budget
        probes += result.probes
        firings += result.firings
        if result.actions is not None:
            replay = replay_exact(roller.pn, result.actions)
            assert replay["outcome"] == "completed" and replay["J"] == result.J < best
            assert (result.actions[:result.source_cut]
                    == result.source_actions[:result.source_cut])
            actions, best = result.actions, result.J
            path.append(best)

    # Persistence discards cached timed states. Their reconstruction must give
    # identical candidates and selected parents under the same next-round seed.
    checkpoint = json.loads(json.dumps(search.snapshot()))
    restored = PrefixRollouts(net, roller)
    restored.restore(checkpoint)
    scalar = PrefixRollouts(net, roller)
    scalar.restore(dict(checkpoint, batch=False))
    assert checkpoint["batch"], "the bundled simulator should use the batch backend"
    for backend in (search, restored, scalar):
        result = backend.improve(actions, best, budget=args.budget, parents=parents,
                                 rng=np.random.default_rng([args.seed, args.rounds + 1]))
        if backend is search:
            expected = (result.actions, result.J, result.source_actions, result.source_cut)
        else:
            assert (result.actions, result.J, result.source_actions, result.source_cut) == expected
    assert restored.snapshot() == search.snapshot()
    assert scalar.snapshot()["pool"] == search.snapshot()["pool"]
    print(f"{net.name}: {path}; {probes} probes, {firings} CPU firings; replay, restore and scalar parity OK")


if __name__ == "__main__":
    main()
