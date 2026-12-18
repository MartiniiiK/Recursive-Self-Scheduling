"""Check that an executed dispatch choice and its suffix train as one proposal."""

from __future__ import annotations

import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rss  # noqa: E402,F401  (must precede torch)
from rss.distill.schedule_grpo import plan_block_step  # noqa: E402
from rss.evolve.runner import AgentProposalV2Runner  # noqa: E402
from rss.evolve.sampling import Store  # noqa: E402
from rss.policy.scripted import ScriptedPolicy  # noqa: E402


def add_dispatch(runner, slot, plan, *, repaired=False, wrong_choice=False, stale=False):
    draw_id = f"r01-dispatch-{slot}"
    prefix = plan[:2]
    choice_ids, suffix_ids = [21], [22]
    choice_sha = runner.store.put_prompt("dispatch", "menu", len(choice_ids), choice_ids)
    suffix_sha = runner.store.put_prompt("suffix", "new state", len(suffix_ids), suffix_ids)
    label = 0 if wrong_choice else 1
    def score(prompt, labels, mask):
        return float(runner.policy.score_schedule_tokens(
            [prompt], [labels], mask, runner.net.n_t, temperature=runner.store.cfg_temperature,
            requires_grad=False, label_ids=runner.labels)[0])

    logq = score(choice_ids, [label], lambda _: [0, 1])
    runner.store.put_choice_step(draw_id, 0, choice_sha, label, 2, logq)
    runner._commit_draw({
        "slot": slot, "draw_id": draw_id, "lane": "dispatch",
        "policy_id": "stale" if stale else runner.policy.version,
        "context_sha": suffix_sha, "label_ids": plan[2:],
        "anchor": {"prefix": prefix, "marking": [1], "dispatch": {
            "cut": 1, "action": 2, "actions": [3, 2], "state_key": f"state-{slot}"}},
        "logq": score(suffix_ids, plan[2:], runner._grammar([1])) if plan[2:] else None,
        "training_protocol": "anchor_suffix",
        "parent_J": 100.0, "J": 90.0, "plan": plan, "actual": plan,
        "outcome": "completed", "exact": True, "replay_ok": True,
        "rss_proposed": True, "moved": int(repaired),
        # The already changed dispatch decision makes this old LCP irrelevant.
        "lcp": len(plan[2:]),
    }, 1)


def main():
    runner = object.__new__(AgentProposalV2Runner)
    runner._system = None
    runner.policy = ScriptedPolicy()
    runner.store = Store(":memory:", cfg_temperature=0.7)
    runner.net = SimpleNamespace(n_t=4)
    runner.labels = runner.policy.schedule_labels(5)
    runner.allowed = lambda _prefix: [0, 1, 2, 3]
    runner._grammar = lambda _marking: lambda _prefix: [2, 3]
    runner.cfg = SimpleNamespace(update_every=1, rounds=2, fail_scale=0.25,
                                 update_mode="pg", kl_coef=0.0, kl_mode="on_policy",
                                 micro_batch=4, clip=0.2, lr=0.02, seed=1,
                                 denom_mode="behaviour", target_kl_per_token=0.5,
                                 max_shrinks=0)
    runner.sigma = 100.0
    runner.block_log = []
    runner.claim = None
    with closing(runner.store.con):
        add_dispatch(runner, 0, [0, 2, 3])
        add_dispatch(runner, 1, [0, 2])
        add_dispatch(runner, 2, [0, 2, 3], repaired=True)
        add_dispatch(runner, 3, [0, 2, 3], wrong_choice=True)
        add_dispatch(runner, 4, [0, 2, 3], stale=True)
        runner.store.con.commit()
        blocks = []

        def observe(policy, block, *args, **kwargs):
            blocks.append(block)
            return plan_block_step(policy, block, *args, **kwargs)

        with patch("rss.evolve.runner.plan_block_step", observe):
            stats = runner._update_block(1)
        assert stats["updated"] and stats["positives"] == stats["dispatch_proposals"] == 2, stats
        assert stats["samples"] == 3 and stats["units"] == 2, stats
        by_id = {r.draw_id: r for r in blocks[0].rows}
        suffix = by_id["r01-dispatch-0"]
        choice = by_id["r01-dispatch-0#dispatch"]
        assert suffix.unit == choice.unit == "r01-dispatch-0"
        assert suffix.parent_J == choice.parent_J == 100.0
        assert suffix.advantage == choice.advantage > 0 and suffix.token_mask is None
        assert suffix.prompt_ids == [22] and suffix.allowed([]) == [2, 3]
        assert choice.prompt_ids == [21] and choice.allowed([]) == [0, 1]
        assert by_id["r01-dispatch-1#dispatch"].unit == "r01-dispatch-1"
        assert len(stats["skipped"]) == 3
        # Offered menu [3,2] selected index 1. The suffix then selected T3.
        bias = runner.policy.bias.detach()
        assert bias[1] > 0 > bias[0] and bias[3] > 0 > bias[2]
    print("check_dispatch_training OK: exact menu and suffix share one unit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
