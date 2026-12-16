"""Check the real agenda menus against a tiny in-memory ledger, without rollouts."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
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
        assert all(draw in screen for draw in memory["representative_draws"])
        shown.update(memory["representative_draws"])
        assert "cannot beat the run best" in start["prompt_sha"] and "No room to beat this tail" in start["prompt_sha"]
        assert start["options"][start["choice"]] == "root" and len(start["options"]) == 2
    assert shown == {f"rep{i}" for i in range(1, 7)}
    _, compact = archive._encode_screen(runner, "Question", [f"rep{i} " + "x " * 500 for i in range(10)])
    assert len(compact) <= cfg.token_budget and all(f"rep{i}" in compact for i in range(10))


if __name__ == "__main__":
    with closing(sqlite3.connect(":memory:")) as connection:
        check(connection)
    print("Archive memory checks passed")
