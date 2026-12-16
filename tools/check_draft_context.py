"""CPU regression checks for replay evidence and actual resource changes."""
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rss.core.full_schedule import State
from rss.evolve.agent_archive import Case
from rss.evolve.briefing import draft_comparison
from rss.evolve.system_rollout import _Episode, _messages, _revision_result


def main():
    # Two transitions can take p2, and the third transition is unrelated.
    net = NS(n_p=4, n_t=3, start=(1, 0, 1, 1), op_time=[0, 5, 0, 0],
             resource_places=(2,), job_places=(0, 1, 3),
             minus=np.array([[1, 0, 0], [0, 0, 0], [1, 1, 0], [0, 1, 1]]),
             plus=np.array([[0, 0, 0], [1, 1, 0], [0, 0, 0], [0, 0, 0]]))
    net.enabled = lambda m: (m[:, None] >= net.minus).all(axis=0)
    topology = NS(resources=(2,), moves={0: (0, 1), 1: (3, 1)},
                  holds={0: (0,), 1: (1,), 3: (0,)}, tail=np.zeros(4))
    old = State((1, 1, 1, 0), (0., 3., 0., 0.), 10.)
    draft = Case("prior", 15., [2, 0], {0: (net.start, (0.,)*4, 0., 10.),
                                         1: (old.marking, old.residual, 10., 0.)})

    def compare(state, legal):
        return draft_comparison(net, topology, state, legal, draft, (1,), 0, [])

    assert compare(old, {0: 0.})["relation"] == "timed_state"
    shifted = State(old.marking, (0., 1., 0., 0.), 14.)
    assert compare(shifted, {0: 0.})["relation"] == "marking"
    live = State((0, 0, 1, 1), (0.,)*4, 11.)
    comparison = compare(live, {1: 0., 2: 0.})
    assert comparison["relation"] == "resource" and comparison["live_wait"] is None
    assert "unavailable" in comparison["text"] and "still active" in comparison["text"]
    assert compare(live, {2: 0.}) is None

    roller = NS(R0=np.zeros((4, 1)), step_at=lambda m, r, t: (0., False, False, m, r))
    policy = NS(encode_schedule_prompt=lambda msgs: msgs[-1]["content"])
    runner = NS(net=net, policy=policy, stop_label=3, _roll=lambda: roller, _instance_line=lambda: "demo",
                cfg=NS(seed=1, token_budget=3000), ledger=NS(best_J=15.), cost=Counter(),
                _system=NS(_wait=lambda *a: 0., failures=NS(prompt=lambda *a: "")))
    ep = _Episode(0, (), live, {}, NS(parent_draw=draft.draw), portfolio="replay",
                  cases=[draft], draft=draft, edit_cuts=(1,))

    def prompt():
        with patch("rss.evolve.system_rollout.system_status_block", return_value="Live state"):
            return _messages(runner, ep, 2, 4, None, ("p2", ""), topology, "", None)[-1]["content"]

    text = prompt()
    assert ep.draft_context and ep.draft_context["text"] in text
    assert ep.rejoin is None and ep.draft_cursor == 0 and ep.actions == []
    runner.cfg.token_budget = len(text) - len(ep.draft_context["text"])
    short = prompt()
    assert ep.draft_context is None and "Draft prior@" not in short
    assert "Live state" in short and "T1" in short and "T2" in short
    assert len(short) <= runner.cfg.token_budget

    resources = NS(takes={0: (2,), 1: (2,)})
    draft = Case("parent", 4., [0, 1], {0: ((), (), 0., 1.), 1: ((), (), 1., 0.)})
    simultaneous = _revision_result(resources, draft, NS(actions=[1, 0], g=[1., 1.]))
    assert simultaneous == dict(first_difference=0, changed_orders=[], timing_only=[])
    assert _revision_result(resources, draft, NS(actions=[1, 0], g=[1., 2.]))["changed_orders"] == [2]
    assert _revision_result(resources, draft, NS(actions=[0, 1], g=[2., 2.]))["timing_only"] == [2]
    print("check_draft_context OK")


if __name__ == "__main__":
    main()
