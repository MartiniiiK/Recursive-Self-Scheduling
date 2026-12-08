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
from rss.evolve.fresh_opportunity import opportunity_credit
from rss.evolve.fresh_resources import measurements, role
from rss.evolve.sampling import Store  # noqa: E402
from rss.evolve.plan_experience import initialize, validate  # noqa: E402
from rss.evolve.system_training import (SYSTEM_TOKENS, add_system_decision_credit,  # noqa: E402
                                        system_samples)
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
        block = build_plan_block(opening_a + opening_b + anchored, 100.0,
                                 group_key=lambda s: s["update_key"], variant="v2")
        assert block.info["units"] == 3
        stale = [dict(s, fresh_reference=66, J=j) for group,j in ((opening_a,83),(opening_b,87))
                 for s in group]
        bad_batch = build_plan_block(stale,100.,group_key=lambda s:s["update_key"])
        assert all(row.advantage < 0 for row in bad_batch.rows)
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
        assert add_system_decision_credit(phase,db)["decision_credit"]["credited_tokens"] == 0
        loss = dict(arm=dict(cut=2,stop=4), other=dict(draw="self-parent",action=3),
                    state="s",join_state="j",history=89.,lead=-7.,finish=-12.,
                    retained=-6.,source="replay_loss",baseline=90.,reference_cut=1,terminal=False)
        db.execute("insert into system_replay_loss values ('rival',2,6,?)", (json.dumps(loss),))
        # The history action T3 was blocked for this sibling at this divergence.
        assert not add_system_decision_credit(phase,db)["decision_credit"]["comparisons"]
        loss["other"]["action"] = 1
        loss["terminal"] = True
        db.execute("update system_replay_loss set facts=?", (json.dumps(loss),))
        assert not add_system_decision_credit(phase,db)["decision_credit"]["comparisons"]
        loss["terminal"] = False
        db.execute("update system_replay_loss set facts=?", (json.dumps(loss),))
        penalty = add_system_decision_credit([dict(p) for p in phase],db)["decision_credit"]["comparisons"]
        assert len(penalty)==1 and penalty[0]["advantage"] == -6./89.
        assert penalty[0]["credited_cuts"] == [2,3]
        db.execute("delete from system_replay_loss")
        facts = dict(arm=dict(cut=2,stop=4),other=dict(draw="prior"),state="s",join_state="j",
                     history=89.,lead=7.,finish=20.)
        db.execute("insert into system_coordination values (2,'changed',2,'prior',2,'s',7,20,7,?)",
                   (json.dumps(facts),))
        credit = add_system_decision_credit(phase,db)["decision_credit"]
        assert credit["credited_proposals"] == 1 and credit["credited_tokens"] == 2
        assert phase[0]["decision_mask"] == [0.,1.,1.]
        assert phase[0]["decision_advantage"] == 7./89.
        assert all("decision_advantage" not in p for p in phase[1:])
        paired = build_plan_block(phase,100.,group_key=lambda s:s["update_key"],variant="v2")
        weights = system_pg_weights(paired.rows)
        expected = paired.rows[0].advantage + 0.5*phase[0]["decision_advantage"]
        assert abs(weights[0].sum()+weights[1].sum()-expected)<1e-12
        # A deadlocked token gets its own gradient without changing the makespan
        # gradient per completed proposal or putting a synthetic cost into its group.
        failed = dict(phase[0], unit="failed-draw", J=None, parent_J=None, update_key=("failed",),
                      decision_advantage=None, decision_mask=None, feasibility_credit=(1,-0.4,-0.7))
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
        # faster interval; only the sampled choice inside it gets local credit.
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
        local = add_system_decision_credit(editable,db)["revision_credit"]
        assert len(local)==1 and local[0]["sampled_choices"]==1
        sample_block = build_plan_block([dict(p,fresh_reference=90.) for p in editable],
                                        100.,group_key=lambda s:s["update_key"])
        assert all(r.advantage<0 for r in sample_block.rows)
        gains = system_pg_weights(sample_block.rows)
        assert gains[0][0]>0 and gains[1][0]<0
        for mode in ("pg","ppo"):
            result = plan_block_step(deepcopy(policy),sample_block,{},4,kl_coef=0,update_mode=mode)
            assert result["updated"], result
        # Whole-schedule regression can coexist with a verified fast opportunity.
        fresh_part = dict(editable[0], unit="fresh", fresh_reference=90., step_logps=editable[0]["step_logps"])
        fresh_part.pop("revision_weights")
        action = fresh_part["plan"][0]
        fact = dict(offset=0, clock=10., target=90., shown=True, state="same",
                    seen=[[action, 80., "fast", 1], [action+1, 92., "slow", 7]])
        fresh_part["opportunities"] = [fact]
        audit = opportunity_credit([fresh_part])
        assert len(audit)==1 and audit[0]["advantage"]>0 and audit[0]["shown"]
        fresh_block = build_plan_block([fresh_part],100.,group_key=lambda s:s["update_key"])
        assert fresh_block.rows[0].advantage < 0 < system_pg_weights(fresh_block.rows)[0][0]
        for mode in ("pg","ppo"):
            assert plan_block_step(deepcopy(policy),fresh_block,{},4,kl_coef=0,update_mode=mode)["updated"]
        uncredited = dict(fresh_part)
        uncredited.pop("opportunity_weights")
        assert not opportunity_credit([dict(uncredited,plan=[action+2])])
        assert not opportunity_credit([dict(uncredited,plan=[action+1],J=89.)])
        assert opportunity_credit([dict(uncredited,plan=[action+1])])[0]["advantage"]<0
        contender = dict(guard="CONTENDED_START",first=1,waiter=2,place=7,
                         conditions=["shorter"],lost_ready_start=True)
        assert role(contender)==role(dict(contender,first=9,waiter=10,place=12))
        assert role(contender)!=role(dict(contender,conditions=["longer"]))
        comparison = dict(route=False,join_state="end",lead=2.,finish=-3.,effects=[],
                          competing_starts=[contender],arm=dict(overlap=5.),other=dict(overlap=2.))
        assert list(measurements(comparison))==[(contender,3.,2.,-3.)]
        assert not list(measurements(dict(comparison,route=True)))
        assert not list(measurements(dict(comparison,join_state=None)))
        db.execute("insert into draw(round_id,slot,draw_id) values(2,1,'revision')")
        db.execute("insert into system_revision_interval values "
                   "(2,'older-local-winner',7,8,'revision',4,5,'s','t',3,5,0)")
        historical = add_system_decision_credit(editable,db)["revision_credit"]
        assert any(c["rival"]=="older-local-winner" and c["advantage"]<0 for c in historical)
        assert editable[-1]["revision_weights"][0]<0
        info["revision"]["copied"][0]["source_cut"] = 1
        assert not system_samples(runner,revised,policy.version)

        tampered = deepcopy(a)
        tampered["anchor"]["system"]["segments"][1]["start"] = 3
        assert system_samples(runner, tampered, policy.version) == []
        c["anchor"]["parent_draw"] = "external"
        assert system_samples(runner, c, policy.version) == []
        assert system_samples(runner, a, "stale-version") == []
    print("check_system_training OK: exact branch masks, verified references, and paired credit")


if __name__ == "__main__":
    main()
