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
from rss.distill.schedule_grpo import build_plan_block, plan_block_step, system_pg_weights  # noqa: E402
from rss.evolve.sampling import Store  # noqa: E402
from rss.evolve.plan_experience import advance_handoff, read_judgement  # noqa: E402
from rss.evolve.system_training import (SYSTEM_TOKENS, add_system_decision_credit,  # noqa: E402
                                        system_samples)
from rss.policy.scripted import ScriptedPolicy  # noqa: E402


def fixture(runner, draw_id, plan, cost, *, parent_id=None, reference=None):
    prefix = plan[:1] if parent_id else []
    segments = []
    starts_and_stops = [(len(prefix), 4), (4, len(plan))]
    for k, (start, stop) in enumerate(starts_and_stops):
        prompt = [3 + k]
        sha = runner.store.put_prompt("system", f"{draw_id}-{k}", len(prompt), prompt)
        labels = plan[start:stop]
        logq = float(runner.policy.score_schedule_tokens([prompt], [labels], requires_grad=False)[0])
        segments.append({
            "prompt_sha": sha, "label_ids": labels, "logq": logq,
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
    # Measure only the first continuous opportunity. Re-enabling an operation
    # later must not turn a missed handoff into a successful earlier prediction.
    pair = (0, 1)
    closed, ready = [True, False], [True, True]
    event = advance_handoff(None, pair, 0, closed, ready, 2, 12, 7)
    assert event["elapsed"] == 5 and event["outcome"] == "enabled"
    lost = advance_handoff(dict(event), pair, 2, ready, closed, 3, 13, 7)
    advance_handoff(lost, pair, 0, closed, ready, 4, 17, 7)
    advance_handoff(lost, pair, 1, ready, closed, 5, 18, 7)
    assert lost["outcome"] == "displaced" and "lag" not in lost
    started = advance_handoff(event, pair, 1, ready, closed, 3, 14.5, 7)
    assert started["lag"] == 2.5 and started["start_step"] == 3
    assert read_judgement("ATLEAST 2.5 | Wait for the upstream release.") == ("atleast", 2.5)
    assert read_judgement("PASS | Keep the other resource free.") == ("pass", None)
    assert read_judgement("WITHIN -1 | invalid delay") == ("unparsed", None)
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
            "replay_ok, rss_proposed, terminal, moved, inserted, J, "
            "plan_json, actual_json, witness_json) "
            "values (1,0,'self-parent','system',?,1,1,1,'completed',0,0,90,?,?,?)",
            (SYSTEM_TOKENS, plan, plan, json.dumps(a["witness"])),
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

        # Both suffixes lose to the same-state reference, but one is a new online record.
        gain = (1745 - 1650) / 1745
        current = fixture(runner, "new-record", [0, 2, 3, 1, 1], 1650.0,
                          parent_id="self-parent", reference=90.0)
        on_policy = system_samples(runner, current, policy.version)
        winner = [dict(s, parent_J=1620, record_advantage=gain) for s in on_policy]
        sibling = [dict(s, J=1800, parent_J=1620, unit="losing-sibling") for s in on_policy]
        global_only = build_plan_block(winner + sibling, 100, group_key=lambda s: s["update_key"])
        weights = system_pg_weights(global_only.rows)
        assert weights[0][0] == 0 and abs(sum(w.sum() for w in weights[:2]) - gain) < 1e-12
        assert all(w.sum() == 0 for w in weights[2:])
        assert all(r.decision_advantage is None for r in global_only.rows)
        stats = plan_block_step(policy, global_only, {}, 4, kl_coef=0, update_mode="pg")
        assert stats["updated"], stats

        c = fixture(runner, "changed", [0, 2, 3, 1, 1], 70.0,
                    parent_id="self-parent", reference=90.0)
        rival = fixture(runner, "rival", [0, 2, 0, 1, 1], 108.0,
                        parent_id="self-parent", reference=90.0)
        for draw in (c, rival):
            draw["anchor"]["system"].update(
                branch_group="same-exact-decision", branch_length=3,
                branch_actions=draw["actual"][1:4], reference_draw="self-parent", reference_cut=1)
        rival["anchor"]["system"]["segments"][0]["branch_blocks"] = [
            {"prefix": [2], "actions": [3]}]
        equal_endpoint = [row for d in (c, rival) for row in system_samples(runner, d, policy.version)]
        assert add_system_decision_credit(equal_endpoint)["decision_credit"]["paired_states"] == 0

        rival["witness"]["g"][3] = 5
        anchored, alternative = [system_samples(runner, d, policy.version, masks) for d in (c, rival)]
        assert alternative[0]["allowed"]([]) == [0, 1, 2, 3]
        assert alternative[0]["allowed"]([2]) == [0, 1, 2]
        assert alternative[0]["allowed"]([0]) == [0, 1, 2, 3]
        phase = anchored + alternative
        credit = add_system_decision_credit(phase)["decision_credit"]
        assert credit["paired_states"] == 1 and credit["credited_proposals"] == 2
        assert credit["credited_tokens"] == 4
        assert phase[0]["decision_mask"] == [0.0, 1.0, 1.0]
        assert phase[0]["decision_advantage"] == 20.0 / 89.0
        assert phase[2]["decision_advantage"] == -18.0 / 89.0
        winning_credit = next(row for row in credit["comparisons"] if row["draw"] == c["draw_id"])
        assert winning_credit["sibling_gap"] == 38.0 and winning_credit["historical_delta"] == 20.0
        paired = build_plan_block(phase, 100.0, group_key=lambda s: s["update_key"], variant="v2")
        weights = system_pg_weights(paired.rows)
        assert weights[0][0] == 0.0 and weights[2][0] == 0.0
        expected = 0.5 * (paired.rows[0].advantage + phase[0]["decision_advantage"])
        assert abs(weights[0].sum() + weights[1].sum() - expected) < 1e-12
        assert weights[0][1] > weights[1][0] > 0
        stats = plan_block_step(policy, paired, {}, 4, kl_coef=0, update_mode="pg")
        assert stats["updated"] and stats["units"] == 2, stats

        slow = deepcopy(rival)
        slow["J"] = 10_000.0
        test_rows = [row for d in (c, slow) for row in system_samples(runner, d, policy.version)]
        slow_credit = add_system_decision_credit(test_rows)["decision_credit"]["comparisons"]
        winner = next(row for row in slow_credit if row["draw"] == c["draw_id"])
        loser = next(row for row in slow_credit if row["draw"] == slow["draw_id"])
        assert winner["sibling_gap"] == 9930.0 and winner["historical_delta"] == 20.0
        assert winner["advantage"] == winning_credit["advantage"]
        assert loser["advantage"] == -winner["advantage"]

        mediocre = fixture(runner, "slower-than-history", [0, 2, 3, 2, 1], 100.0,
                           parent_id="self-parent", reference=90.0)
        mediocre["anchor"]["system"].update(
            branch_group="same-exact-decision", branch_length=3,
            branch_actions=mediocre["actual"][1:4], reference_draw="self-parent", reference_cut=1)
        # This branch shares the winner's timed endpoint and beats its only distinct rival
        # 100 to 108. It has not beaten the historical completion at 90.
        test_rows = [row for d in (c, rival, mediocre)
                     for row in system_samples(runner, d, policy.version)]
        credit = add_system_decision_credit(test_rows)["decision_credit"]
        assert credit["paired_states"] == 1 and credit["credited_proposals"] == 2
        assert all("decision_advantage" not in row for row in test_rows if row["unit"] == mediocre["draw_id"])

        inherited = fixture(runner, "sampled-parent-window", [0, 2, 1, 3, 2], 108.0,
                            parent_id="self-parent", reference=90.0)
        inherited["anchor"]["system"].update(
            branch_group="same-exact-decision", branch_length=3,
            branch_actions=inherited["actual"][1:4], reference_draw="self-parent", reference_cut=1)
        inherited["witness"]["g"][3] = 5
        comparator = system_samples(runner, inherited, policy.version, masks)
        assert len(comparator) == 1 and comparator[0]["draw_id"].endswith("#system-1")
        test_rows = system_samples(runner, c, policy.version, masks) + comparator
        only_winner = add_system_decision_credit(test_rows)["decision_credit"]
        assert only_winner["paired_states"] == 1 and only_winner["credited_proposals"] == 1
        assert "decision_advantage" not in comparator[0]

        forced = deepcopy(rival)
        forced["anchor"]["system"]["segments"][0]["branch_blocks"][0]["actions"] = [1, 2, 3]
        forced_rows = system_samples(runner, forced, policy.version, masks)
        assert forced_rows[0]["allowed"]([2]) == [0]
        test_rows = system_samples(runner, c, policy.version, masks) + forced_rows
        assert add_system_decision_credit(test_rows)["decision_credit"]["credited_tokens"] == 3
        assert forced_rows[0]["decision_mask"] == [0.0, 0.0, 1.0]

        invalid_reference = deepcopy(rival)
        invalid_reference["parent_J"] = 91.0
        assert system_samples(runner, invalid_reference, policy.version) == []

        tampered = deepcopy(a)
        tampered["anchor"]["system"]["segments"][1]["start"] = 3
        assert system_samples(runner, tampered, policy.version) == []
        c["anchor"]["parent_draw"] = "external"
        assert system_samples(runner, c, policy.version) == []
        assert system_samples(runner, a, "stale-version") == []
    print("check_system_training OK: exact branch masks, verified references, and paired credit")


if __name__ == "__main__":
    main()
