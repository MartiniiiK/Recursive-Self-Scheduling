"""Check the real agenda menus against a tiny in-memory ledger, without rollouts."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rss.evolve import agent_archive as archive
import sqlite3


def choose(prompts, masks, steps, size, *, label_ids, **kwargs):
    rows = []
    for prompt in prompts:
        # Read a representative directly but deliberately start fresh.
        options = prompt.splitlines()[1:-1]
        preference = ("Start at the initial", "Read rep", "No additional", "@0 clock")
        i = next(i for fragment in preference for i, line in enumerate(options) if fragment in line)
        rows.append(dict(plan=[i], label_ids=[label_ids[i]], choice_logq=-1.))
    return rows


def check(con):
    con.executescript("""
      create table draw(draw_id, round_id, slot, actual_json, witness_json, J, anchor_json,
                        lane, training_protocol, replay_ok, rss_proposed, moved, inserted);
      create table system_opening(draw_id, round_id, J, family);
      create table system_outcome(draw_id, J, exact, parent_draw, cut);
      create table system_resource_contrast(round_id, state_key, facts);
      create table system_visit(draw_id,cut,round_id,state_key,action,arrival,remaining);
    """)
    def add(draw, first, cost, rr=1, parent=None, last=9):
        witness = dict(g=[0, cost], states=[[1], [1]], rs=[[0], [0]])
        history = {} if cost is not None else dict(system=dict(failed_steps=[]))
        con.execute("insert into draw values (?,?,?,?,?,?,?,'system','system_tokens',1,1,0,0)",
                    (draw, rr, first, json.dumps([first, last]), json.dumps(witness), cost, json.dumps(history)))
        con.execute("insert into system_outcome values (?,?,?,?,0)", (draw, cost, int(cost is not None), parent))
        if cost is not None:
            con.execute("insert into system_opening values (?,?,?,?)", (draw, rr, cost, draw))

    add("best", 0, 10)
    add("duplicate", 0, 10, 2, "best", last=10)
    add("failed", 0, None, 2, "best")
    add("future", 8, 8, 4)
    for i in range(1, 7):
        add(f"rep{i}", i, 10+i)
    cfg = NS(seed=1, slots=4, token_budget=2600, temperature=1., sample_batch=4)
    net = NS(start=[1], enabled=lambda m: [True]*11, op_time=[1], resource_places=[], job_places=[0])
    exp = NS(job_output={i: [0] for i in range(7)}, takes={i: [1] for i in range(7)},
             tail=[11], shape=(1, 1), _witnesses=lambda keys: {keys[0]: {0: (10, "best", 0)}})
    policy = NS(encode_intent_prompt=lambda messages: messages[-1]["content"],
                sample_schedule_batch=choose, policy_choice_labels=range)
    store = NS(con=con, put_prompt=lambda kind, text, n, ids: ids)
    runner = NS(cfg=cfg, policy=policy, store=store, net=net, _system=exp, cost=Counter(),
                _instance_line=lambda: "Fixture", _roll=lambda: NS(R0=np.zeros(1)))
    pairs = {f"kind{i}": [None] for i in range(4)}
    with patch.object(archive, "_measured_pairs", return_value=pairs):
        targets, agendas = archive.choose_agendas(runner, 4, [0,1,2,3], 1, "", "v")
    assert not targets
    shown = set()
    for agenda in (agendas[0], agendas[2]):
        memory, start = agenda.audit[0], agenda.audit[-1]
        screen = memory["prompt_sha"]
        assert memory["kind"] == "memory" and memory["incumbent_draw"] == "best"
        assert "2 attempts, 1 incomplete" in screen and "1 with identical processing starts" in screen
        assert "Browse all archived" in screen and "No additional" in screen
        assert len(memory["representative_draws"]) == 3
        assert memory["selected_representative"] == agenda.cases[0].draw
        selected, = agenda.references
        assert selected["kind"] == "representative" and selected["draw"] == agenda.cases[0].draw
        assert selected["selection_prompt_sha"] == screen and selected["opening_difference"] in screen
        assert selected["incumbent"] == "best" and selected["opening_difference"] in selected["text"]
        assert agenda.draft is None  # reading a case never grants copy rights
        assert all(draw in screen for draw in memory["representative_draws"])
        shown.update(memory["representative_draws"])
        assert "cannot beat the run best" in start["prompt_sha"] and "No room to beat this tail" in start["prompt_sha"]
        assert start["options"][start["choice"]] == "root" and len(start["options"]) == 2
    assert shown == {f"rep{i}" for i in range(1, 7)}
    _, compact = archive._encode_screen(runner, "Question", [f"rep{i} " + "x " * 500 for i in range(10)])
    assert len(compact) <= cfg.token_budget and all(f"rep{i}" in compact for i in range(10))
    count = archive._Revisions()
    for child in (134, 136, None):
        count.record(child, 138, 118)
    summary = count.describe(138)
    assert "2 beat draft" in summary and "0/2 beat frozen reference" in summary
    long_row = ("D@6 clock 17, optimistic finish bound 108, legal " + "1," * 500 +
                ". Same-state best tail 101 at R@6 (arrived 17), finish here 118. Starts here: " + summary)
    shortened = archive._compact(long_row, 160)
    assert "tail 101 finish 118" in shortened and "0/2 beat frozen reference" in shortened
    assert "2 beat draft" in shortened and "D@6" in shortened
    # Frozen evidence is shared across waves, then grows only at round boundaries.
    with patch.object(archive, "_measured_pairs", return_value=pairs):
        a = runner._agent_archive
        n = len(a.rows)
        a.refresh(4)
        assert len(a.rows) == n and all(row[1] != "future" for row in a.rows)
        a.refresh(5)
        assert len(a.rows) == n + 1 and a.rows[-1][1] == "future"
    with patch.object(archive, "_measured_pairs", return_value={}):
        _, empty = archive.choose_agendas(runner, 1, [0,1], 1, "", "v")
        assert not empty[0].cases and empty[0].references == ()
        targets, fresh = archive.choose_agendas(runner, 4, [0,1], 1, "", "v")
        assert not targets and fresh[0].draft is None
        assert fresh[0].references[0]["draw"] == fresh[0].cases[0].draw
    check_cut_times(runner)


def check_cut_times(runner):
    """One exact state, different arrivals and tails, including the same next action."""
    con = runner.store.con
    state, other = (archive.dispatch_state_key([1], [clock]) for clock in (1, 2))
    visits = [
        ("slow", 3, 1, state, 5, 3, 25), ("fast", 6, 2, state, 5, 9, 4),
        ("different-timer", 3, 1, other, 5, 1, 1),
        ("same-round", 1, 3, state, 5, 2, 1), ("later", 1, 4, state, 5, 1, 1),
    ]
    con.executemany("insert into system_visit values (?,?,?,?,?,?,?)", visits)
    costs = {draw: a+r for draw, _, _, _, _, a, r in visits}
    # Supply future costs deliberately. The round cutoff must also be in the lookup.
    prior = archive._timed_observations(con, {state}, 3, costs, None)
    early, short = prior[state]
    assert early == ("slow", 3, 3, 25) and short == ("fast", 6, 9, 4)
    assert archive._timed_observations(con, {state}, 4, costs, None)[state][0].draw == "same-round"
    own = archive.Observation("failed", 1, 5., None)
    orphan = archive.CutTimes(own, None, None)
    assert orphan.text() == "failed@1 clock 5/? E=- S=-"
    # Exercise both page ends under the actual menu shrinking path. No model obtains
    # the unobserved sum of the two measurements as a finish or a suggestion.
    labels = [archive._CutLabel(archive.CutTimes(own._replace(cut=i), early, short), " detail"*400)
              for i in range(37)]
    menu = [(label, i) for i, label in enumerate(labels)]
    audits = [[]]
    policy = runner.policy
    start = runner.cost["model_calls"]
    with patch.object(policy, "sample_schedule_batch", return_value=[dict(plan=[0])]):
        chosen, = archive._browse(runner, [menu], ["Pick"], audits)
    assert len(audits[0]) == runner.cost["model_calls"]-start == 2
    assert any(r["cut"] == chosen and r["option"] == 0 for r in audits[0][-1]["timing_rows"])
    assert len(audits[0][0]["timing_rows"]) == 19
    for decision in audits[0]:
        prompt = decision["prompt_sha"]
        assert decision["partial_menu"] and "arrival/remaining" in prompt
        assert "finish here" not in prompt and "same-round" not in prompt
        for row in decision["timing_rows"]:
            line = prompt.splitlines()[row["option"]+1]
            assert labels[row["cut"]].times.text() in line
            assert row["remaining"] is None and row["earliest"] == early._asdict()
            assert row["shortest"] == short._asdict()


def check_real_menus(r):
    """Drive existing menus over the 96-round 444 archive. No policy sampling.

    Sentinels choose an option by its *rendered label*. The production encoder
    and code under test do all the retrieval, grouping and provenance tracking.
    """
    from rss.core.full_schedule import tail_time
    from rss.intention.system_experience import SystemExperience
    net, db = r.net, r.store.con
    sysmem = object.__new__(SystemExperience)
    sysmem.net, sysmem.con, sysmem.shape = net, db, r.roller.R0.shape
    sysmem.takes, sysmem.tail = r._system.takes, tail_time(net)
    sysmem.job_output = {t: tuple(p for p in net.job_places if net.plus[p,t]) for t in range(net.n_t)}
    seen = {}

    def put(kind, text, n, ids):
        assert n == len(ids) <= r.cfg.token_budget
        assert kind == "archive_choice" and ids == r.policy.encode_intent_prompt_full(json.loads(text))
        seen[tuple(ids)] = json.loads(text)[-1]["content"]
        return hashlib.sha256(text.encode()).hexdigest()

    def pick(prompts, masks, steps, size, *, label_ids, **kwargs):
        result = []
        for ids in prompts:
            prompt = seen[tuple(ids)]
            lines = prompt.splitlines()[1:-1]
            prefer = (f"measured {wanted} comparisons", "Read incumbent", "Compared edit",
                      "Nominated cut", "Generate the entire remaining suffix freely")
            idx = next((i for term in prefer for i, line in enumerate(lines) if term in line), None)
            if idx is None:
                idx = next((i for i, line in enumerate(lines) if "Skip" not in line), 0)
            result.append(dict(plan=[idx], label_ids=[label_ids[idx]], choice_logq=-1.))
        return result

    runner = NS(net=net, _system=sysmem, _roll=lambda:r.roller, _instance_line=lambda:"Fixture",
                store=NS(con=db, put_prompt=put), cost=Counter(),
                cfg=NS(seed=1, slots=16, token_budget=r.cfg.token_budget, temperature=1., sample_batch=4),
                policy=NS(encode_intent_prompt_full=r.policy.encode_intent_prompt_full,
                          policy_choice_labels=range, sample_schedule_batch=pick))
    steps_before = r.roller.steps_simulated
    for wanted in ("retained time", "resource coordination", "locally faster edits",
                   "completion/deadlock", "incumbent"):
        _, agendas = archive.choose_agendas(runner, 97, [0,1], 1, "", "fixture")
        agenda = agendas[0]
        assert agenda.references == agendas[1].references
        refs = json.loads(json.dumps(agenda.references, allow_nan=False))
        assert refs[0]["kind"] == wanted and refs[0]["id"]
        assert all(ref["selection_prompt_sha"] in {a["prompt_sha"] for a in agenda.audit} for ref in refs)
        if wanted == "incumbent":
            assert any(x.get("elapsed") == 12 and x["previous"] == 16 and x["terminal"] for x in refs)
            continue
        a, b = agenda.cases
        ref = refs[0]
        assert (ref["draw"], ref["rival"]) == (a.draw, b.draw)
        x, y = a.steps[ref["cut"]], b.steps[ref["rival_cut"]]
        assert np.array_equal(x[0], y[0])
        if wanted != "completion/deadlock":
            assert ref["stop"] > ref["cut"] and ref["rival_stop"] > ref["rival_cut"]
            assert ref["origin"] == archive.dispatch_state_key(*x[:2]) == archive.dispatch_state_key(*y[:2])
        else:
            assert a.cost is None and b.cost is not None and "elapsed" not in ref

    load = lru_cache(maxsize=32)(lambda d: archive._read_case(runner, d))
    rows, done = Counter(), archive._Revisions()
    for _, draw, cost, _, failure, parent, start, baseline in runner._agent_archive.rows:
        if not parent:
            continue
        a, b = load(draw), load(parent)
        revision = dict(start=start, failure=failure, reference_J=baseline)
        ref = archive.pair_reference(a,b,None,revision=revision,system=sysmem)
        json.dumps(ref, allow_nan=False)
        rows["all"] += 1
        if cost is None:
            assert "draft_gain" not in ref and "reference_gain" not in ref
            rows["failed"] += 1
        elif b.cost is not None and start > 0:
            done.record(cost, b.cost, baseline)
            assert ref["draft_gain"] == b.cost - cost and ref["reference_gain"] == baseline - cost
            if cost < b.cost and cost < baseline:
                rows["both"] += 1
    assert (rows["all"], rows["failed"], done.attempts, done.improved, rows["both"]) == (748,189,529,253,121)
    assert r.roller.steps_simulated == steps_before
    print("All four comparison menus and incumbent verified. 748 revisions, 189 failed, "
          "253/529 beat draft and 121 beat both draft and frozen reference.")


if __name__ == "__main__":
    with closing(sqlite3.connect(":memory:")) as connection:
        check(connection)
    print("Archive memory checks passed")
