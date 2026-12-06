"""Check strict replay, behaviour masks, and schedule-level credit for chunked rollouts."""

from __future__ import annotations

import json
import sys
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rss  # noqa: E402,F401  (must precede torch)
from rss.distill.schedule_grpo import build_plan_block, plan_block_step  # noqa: E402
from rss.evolve.sampling import Store  # noqa: E402
from rss.evolve.system_training import SYSTEM_TOKENS, system_samples  # noqa: E402
from rss.policy.scripted import ScriptedPolicy  # noqa: E402


def fixture(runner, draw_id, plan, cost, *, parent_id=None, reference=None):
    prefix = plan[:1] if parent_id else []
    segments = []
    starts_and_stops = [(len(prefix), 4), (4, len(plan))]
    for k, (start, stop) in enumerate(starts_and_stops):
        prompt = [3 + k]
        sha = runner.store.put_prompt("system", f"{draw_id}-{k}", len(prompt), prompt)
        segments.append({
            "prompt_sha": sha, "label_ids": plan[start:stop], "logq": 0.0,
            "start": start, "stop": stop, "marking": [start],
            "first_actions": [0, 2] if start == 0 else None,
        })
    return {
        "lane": "system", "training_protocol": SYSTEM_TOKENS,
        "round": 2, "draw_id": draw_id, "policy_id": runner.policy.version,
        "parent_J": reference, "J": cost, "plan": plan, "actual": plan,
        "terminal": "completed", "replay_ok": True, "exact": True, "rss_proposed": True,
        "witness": {"actions": plan, "states": [[i + 1] for i in range(len(plan))],
                    "g": list(range(1, len(plan) + 1)), "rs": [[0.0] for _ in plan]},
        "anchor": {"prefix": prefix, "parent_draw": parent_id,
                   "system": {"temperature": 0.9, "segments": segments}},
    }


def main():
    policy = ScriptedPolicy()
    runner = SimpleNamespace(policy=policy, net=SimpleNamespace(n_t=4, start=[0]),
                             labels=policy.schedule_labels(5),
                             store=Store(":memory:", cfg_temperature=0.9),
                             _grammar=lambda _marking, **_: lambda _prefix: [0, 1, 2, 3])
    with closing(runner.store.con) as db:
        a = fixture(runner, "root-a", [0, 2, 1, 3, 1], 90.0)
        b = fixture(runner, "root-b", [2, 3, 0, 1, 1], 110.0)
        c = fixture(runner, "changed", [0, 2, 3, 1, 1], 70.0,
                    parent_id="self-parent", reference=90.0)
        plan = json.dumps(a["actual"])
        db.execute(
            "insert into draw (round_id, slot, draw_id, lane, training_protocol, exact, "
            "replay_ok, rss_proposed, terminal, moved, inserted, J, plan_json, actual_json) "
            "values (1,0,'self-parent','system',?,1,1,1,'completed',0,0,90,?,?)",
            (SYSTEM_TOKENS, plan, plan),
        )
        masks = {}
        opening_a, opening_b, anchored = [
            system_samples(runner, d, policy.version, masks) for d in (a, b, c)
        ]
        assert len(opening_a) == len(opening_b) == len(anchored) == 2
        assert opening_a[0]["update_key"] == opening_b[0]["update_key"]
        assert opening_a[0]["allowed"] is opening_b[0]["allowed"]
        assert tuple(opening_a[0]["allowed"]([])) == (0, 2)
        assert opening_a[0]["allowed"]([0]) == [0, 1, 2, 3]
        assert anchored[0]["token_mask"] == [0.0, 1.0, 1.0]
        block = build_plan_block(opening_a + opening_b + anchored, 100.0,
                                 group_key=lambda s: s["update_key"], variant="v2")
        assert block.info["units"] == 3
        assert block.rows[4].advantage == block.rows[5].advantage > 0
        stats = plan_block_step(policy, block, {}, 4, kl_coef=0, update_mode="pg")
        assert stats["updated"] and stats["units"] == 3, stats

        tampered = deepcopy(a)
        tampered["anchor"]["system"]["segments"][1]["start"] = 3
        assert system_samples(runner, tampered, policy.version) == []
        c["anchor"]["parent_draw"] = "external"
        assert system_samples(runner, c, policy.version) == []
        assert system_samples(runner, a, "stale-version") == []
    print("check_system_training OK: exact chunks share one schedule-level reward")


if __name__ == "__main__":
    main()
