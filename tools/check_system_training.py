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
from rss.evolve.fresh_resources import measurements, role
from rss.evolve.runner import AgentProposalV2Runner
from rss.evolve.sampling import Store  # noqa: E402
from rss.evolve.plan_experience import initialize, validate  # noqa: E402
from rss.evolve.system_training import SYSTEM_TOKENS, system_samples
from rss.policy.scripted import ScriptedPolicy  # noqa: E402
from rss.intention.feasibility import FeasibilityMemory
from rss.intention.system_experience import _SCHEMA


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


def check_start_audit(runner, parent):
    """Reproducing a strong draft alongside failed peers cannot train a menu."""
    version = runner.policy.version
    labels = runner.policy.policy_choice_labels(2)
    sha = runner.store.put_prompt("archive_choice", "choose start", 1, [4])
    choices = []
    for i in range(5):
        replay = i < 2
        draw = fixture(runner, f"choice-{i}", parent["actual"], parent["J"],
                       parent_id="self-parent" if replay else None,
                       reference=parent["J"] if replay else None)
        idx = int(replay)
        menu = dict(kind="start", options=["root", "self-parent@1"], choice=idx,
                    version=version, logq=-0.7, label=labels[idx], prompt_sha=sha)
        system = draw["anchor"]["system"]
        system.update(wave=1 if i < 4 else 2, start_group=i-i%2,
                      parent_draw=draw["anchor"]["parent_draw"],
                      archive_choices=[menu] if i < 4 else [])
        if not replay:
            draw.update(terminal="rejected", exact=False, replay_ok=False, J=None)
            system.update(physical_deadlock=True, failure="physical deadlock")
        choices.append(draw)
    context = SimpleNamespace(
        policy=runner.policy, cfg=SimpleNamespace(update_every=1), block_log=[],
        store=SimpleNamespace(con=runner.store.con, draws=lambda **kw: choices),
        _recombine_samples=lambda draws: [], net=runner.net, labels=runner.labels,
        _system=SimpleNamespace(feasibility=SimpleNamespace(training_choices=lambda lo, hi: {})))
    result = AgentProposalV2Runner._update_block(context, 2)
    assert not result["updated"] and result["samples"] == 0
    replay, failed, forced = result["start_audit"]
    assert replay["start"] == "self-parent@1" and replay["outcomes"] == [90., 90.]
    assert failed["outcomes"] == [None, None] and failed["failures"] == ["physical deadlock"] * 2
    assert failed["prompt_sha"] == sha and failed["logq"] == -0.7
    assert forced["draw_ids"] == ["choice-4"] and forced["logq"] is None
    assert all("advantage" not in row for row in result["start_audit"])


def main():
    binding = dict(guard="READY_WAITER", effect=3., lost_ready_start=False, conditions=["WORK_IN_PROGRESS"])
    card = dict(source=1,state="s",facts=dict(effects=[binding],route=False,lead=2.,terminal=False))
    clause = "WHEN READY_WAITER AIM ENABLE_START ABORT READY_START_LOST"
    assert validate(clause,card,"agent")[0] == "supported"
    assert validate(clause.replace(" AIM"," AND WORK_IN_PROGRESS AIM"),card,"agent")[0]=="supported"
    assert validate(clause.replace(" AIM"," AND LAST_REQUIRED_SLOT AIM"),card,"agent")[1] is None
    binding["lost_ready_start"] = True
    assert validate(clause,card,"agent")[1] is None
    assert validate(clause.replace("ENABLE_START","START_IN_PARALLEL"),card,"agent")[1] is None
    assert validate("PASS",card,"agent")[0] == "pass"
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
        check_start_audit(runner, a)
        # A witnessed failed prefix can train a later completion. Missing prior
        # makespan stays unknown and a mismatched cut clock cannot earn credit.
        step = dict(action=1, marking=[1], residual=[0.], clock=1.)
        failed_anchor = dict(prefix=[0], system=dict(failed_steps=[step]))
        db.execute("""insert into draw(round_id,slot,draw_id,lane,training_protocol,actual_json,anchor_json)
                      values(1,1,'failed-parent','system',?,'[0,1]',?)""",
                   (SYSTEM_TOKENS, json.dumps(failed_anchor)))
        child = fixture(runner, "rescued", [0, 2, 3, 1, 1], 70.,
                        parent_id="failed-parent", reference=None)
        child["anchor"]["system"]["replay_kind"] = "agent_selected"
        recovered = system_samples(runner, child, policy.version)
        assert recovered and recovered[0]["start"] == 1 and recovered[0]["parent_J"] is None
        child["parent_J"] = 90.
        assert not system_samples(runner, child, policy.version)
        child["parent_J"] = None
        step["clock"] = 2.
        db.execute("update draw set anchor_json=? where draw_id='failed-parent'", (json.dumps(failed_anchor),))
        assert not system_samples(runner, child, policy.version)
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
        # The first fresh segment may contain only forced firings. Its successor
        # still belongs to the same proposal and receives the whole return.
        forced = deepcopy(a)
        forced["anchor"]["system"].update(root=True, proposal_mode="executable_fresh")
        for seg in forced["anchor"]["system"]["segments"]:
            seg["step_logps"] = [seg["logq"] / len(seg["label_ids"])] * len(seg["label_ids"])
        forced["anchor"]["system"]["segments"][0]["first_actions"] = None
        def grammar(marking, **kwargs):
            if marking == (0,):
                return lambda prefix: [forced["actual"][len(prefix)]]
            return lambda prefix: [0, 1, 2, 3]
        discretionary = system_samples(SimpleNamespace(**{**vars(runner), "_grammar": grammar}),
                                       forced, policy.version)
        assert [p["start"] for p in discretionary] == [4]
        assert discretionary[0]["unit"] == forced["draw_id"]
        forced["anchor"]["system"]["segments"][0]["step_logps"][0] -= 1
        assert not system_samples(runner, forced, policy.version)
        block = build_plan_block(opening_a + opening_b + anchored, 100.0,
                                 group_key=lambda s: s["update_key"], variant="v2")
        assert block.info["units"] == 3
        stale = [dict(s, fresh_reference=66, J=j) for group,j in ((opening_a,83),(opening_b,87))
                 for s in group]
        first_round = build_plan_block([dict(s, fresh_reference=None) for s in stale],
                                       100., group_key=lambda s:s["update_key"])
        assert first_round.rows[0].advantage > 0 > first_round.rows[-1].advantage
        bad_batch = build_plan_block(stale,100.,group_key=lambda s:s["update_key"])
        assert all(row.advantage < 0 for row in bad_batch.rows)
        # Several segments per draw still yield one comparator and one terminal weight.
        pair = [dict(s, fresh_reference=100., J=105.) for s in opening_a]
        pair += [dict(s, fresh_reference=100., J=150.) for s in opening_b]
        compared = build_plan_block(pair,100.,group_key=lambda s:s["update_key"])
        better, worse = compared.fresh_credit
        assert better["peers"] == [dict(draw=worse["draw"], J=150.)]
        assert worse["peers"] == [dict(draw=better["draw"], J=105.)]
        assert abs(better["advantage"] - (-5/105 + 25/150)) < 1e-12
        assert abs(worse["advantage"] - (-50/150 + 2.5/105)) < 1e-12
        assert all(r.advantage == compared.fresh_credit[k//2]["advantage"]
                   for k,r in enumerate(compared.rows))
        override = build_plan_block([dict(s, record_advantage=0.2) for s in pair[:2]] + pair[2:],
                                    100.,group_key=lambda s:s["update_key"])
        audited = override.fresh_credit[0]
        assert audited["record_override"] and audited["fresh_advantage"] == better["advantage"]
        assert audited["advantage"] == override.rows[0].advantage == 0.2
        for score,sign in ((63,1),(66,0),(83,-1)):
            single = build_plan_block([dict(stale[0], J=score)],100.,group_key=lambda s:s["update_key"])
            value = single.rows[0].advantage
            assert (value>0)-(value<0) == sign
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
        assert all(w.sum() < 0 for w in weights[2:])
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
        initialize(db)
        # A single offered action and a menu that omitted the disputed
        # alternative supply no evidence of voluntary avoidance.
        db.executescript(_SCHEMA)
        memory = FeasibilityMemory(db, [0])
        def report_free(i, action, menu):
            db.execute("insert into system_free_choice values (?,?,?,?,?,?,?)",
                       (f"free-{i}",0,i,0,"mark",action,json.dumps(menu)))
            memory._recent.clear()
        for i in range(4):
            report_free(i, 1, [1] if i%2 else [1,2])
        assert memory.recent("mark",0,1) == (0,0,False)
        for i in range(4,8):
            report_free(i, 1, [0,1])
        assert memory.recent("mark",0,1) == (0,4,True)
        report_free(8, 0, [0,1])
        assert memory.recent("mark",0,1) == (1,5,False)
        anchored, alternative = [system_samples(runner,d,policy.version) for d in (c,rival)]
        assert alternative[0]["allowed"]([2]) == [0,1,2]
        phase = anchored + alternative
        paired = build_plan_block(phase,100.,group_key=lambda s:s["update_key"],variant="v2")
        weights = system_pg_weights(paired.rows)
        assert abs(weights[0].sum()+weights[1].sum()-paired.rows[0].advantage)<1e-12
        # A deadlocked token gets its own gradient without changing the makespan
        # gradient per completed proposal or putting a synthetic cost into its group.
        failed = dict(phase[0], unit="failed-draw", J=None, parent_J=None, update_key=("failed",),
                      feasibility_credit=(1,-0.4,-0.7))
        mixed = build_plan_block([*phase,failed],100.,group_key=lambda s:s["update_key"],variant="v2")
        combined = system_pg_weights(mixed.rows)
        assert mixed.rows[-1].advantage==0 and mixed.rows[-1].J is None
        assert abs(sum(combined[-1])/3 + 0.4)<1e-12
        assert abs(sum(combined[0])/3 - sum(weights[0])/2)<1e-12
        stats = plan_block_step(policy,paired,{},4,kl_coef=0,update_mode="pg")
        assert stats["updated"] and stats["units"]==2
        invalid_reference = deepcopy(rival)
        invalid_reference["parent_J"] = 91.0
        assert system_samples(runner, invalid_reference, policy.version) == []

        # The two edits surround a kept span. The slow full schedule has one
        # faster interval. Both sampled choices still share the terminal outcome.
        revised = fixture(runner, "revision", [0,0,1,3,2], 103.,
                          parent_id="self-parent", reference=90.)
        info = revised["anchor"]["system"]
        info["revision"] = dict(draft="self-parent", copied=[dict(start=2,stop=4,source_cut=2)])
        first = info["segments"][0]
        first.update(stop=2,label_ids=first["label_ids"][:1])
        for seg in info["segments"]:
            ids = runner.store.prompt_ids(seg["prompt_sha"])
            score = float(policy.score_schedule_tokens([ids],[seg["label_ids"]],requires_grad=False)[0])
            seg.update(logq=score,step_logps=[score])
        editable = system_samples(runner,revised,policy.version)
        assert [p["start"] for p in editable] == [1,4]
        db.execute("insert into system_revision_interval values "
                   "(2,'revision',1,2,'self-parent',1,2,'origin','end',4,5,0.2)")
        sample_block = build_plan_block(editable,100.,group_key=lambda s:s["update_key"])
        gains = system_pg_weights(sample_block.rows)
        assert all(w[0] < 0 for w in gains)
        assert abs(sum(w.sum() for w in gains)-sample_block.rows[0].advantage)<1e-12
        for mode in ("pg","ppo"):
            result = plan_block_step(deepcopy(policy),sample_block,{},4,kl_coef=0,update_mode=mode)
            assert result["updated"], result
        contender = dict(guard="CONTENDED_START",first=1,waiter=2,place=7,
                         conditions=["shorter"],lost_ready_start=True)
        assert role(contender)==role(dict(contender,first=9,waiter=10,place=12))
        assert role(contender)!=role(dict(contender,conditions=["longer"]))
        comparison = dict(route=False,join_state="end",lead=2.,finish=-3.,effects=[],
                          competing_starts=[contender],arm=dict(overlap=5.),other=dict(overlap=2.))
        assert list(measurements(comparison))==[(contender,3.,2.,-3.)]
        assert not list(measurements(dict(comparison,route=True)))
        assert not list(measurements(dict(comparison,join_state=None)))
        info["revision"]["copied"][0]["source_cut"] = 1
        assert not system_samples(runner,revised,policy.version)

        tampered = deepcopy(a)
        tampered["anchor"]["system"]["segments"][1]["start"] = 3
        assert system_samples(runner, tampered, policy.version) == []
        c["anchor"]["parent_draw"] = "external"
        assert system_samples(runner, c, policy.version) == []
        assert system_samples(runner, a, "stale-version") == []
    print("check_system_training OK: exact branch masks, verified references, and terminal proposal credit")


if __name__ == "__main__":
    main()
