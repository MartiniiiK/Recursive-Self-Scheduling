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
from rss.evolve.system_training import _verified_prompt
from rss.evolve.system_rollout import _Episode, _messages, _revision_result


def main():
    # Two transitions can take p2, and the third transition is unrelated.
    net = NS(n_p=4, n_t=3, start=(1, 0, 1, 1), goal=(0, 2, 1, 0), op_time=[0, 5, 0, 0],
             resource_places=(2,), job_places=(0, 1, 3),
             minus=np.array([[1, 0, 0], [0, 0, 0], [1, 1, 0], [0, 1, 1]]),
             plus=np.array([[0, 0, 0], [1, 1, 0], [0, 0, 0], [0, 0, 0]]))
    net.enabled = lambda m: (m[:, None] >= net.minus).all(axis=0)
    topology = NS(resources=(2,), families=((0,1,3),), moves={0: (0, 1), 1: (3, 1)},
                  holds={0: (0,), 1: (1,), 3: (0,)}, tail=np.zeros(4))
    old = State((1, 1, 1, 0), (0., 3., 0., 0.), 10.)
    draft = Case("prior", 15., [2, 0], {0: (net.start, (0.,)*4, 0., 10.),
                                         1: (old.marking, old.residual, 10., 0.)})

    live = State((0, 0, 1, 1), (0.,)*4, 11.)
    roller = NS(R0=np.zeros((4, 1)), step_at=lambda m, r, t: (0., False, False, m, r))
    policy = NS(encode_schedule_prompt=lambda msgs: list(msgs[-1]["content"].encode()))
    runner = NS(net=net, policy=policy, stop_label=3, _roll=lambda: roller, _instance_line=lambda: "demo",
                cfg=NS(seed=1, token_budget=10000), ledger=NS(best_J=15.), cost=Counter(),
                _system=NS(failures=NS(prompt=lambda *a: "")))
    ep = _Episode(0, (2,), live, {}, NS(parent_draw=draft.draw), portfolio="replay",
                  cases=[draft], draft=draft, edit_cuts=(1,), actions=[2],
                  references=(dict(id="example", draw="prior", cut=1, text="Selected history."),))

    def prompt():
        with patch("rss.evolve.system_rollout.system_status_block", return_value="Live state"):
            return _messages(runner, ep, 2, 4, None, ("p2", ""), topology, "", None)[-1]["content"]

    text = prompt()
    event, = ep.reference_manifest["events"]
    assert event["relation"] == "different" and event["live_wait"] is None
    assert "unavailable" in text and "missing inputs p0" in text and "D@1 T0" in text
    assert ep.reference_manifest["legal"] == [1,2]
    assert ep.rejoin is None and ep.draft_cursor == 0 and ep.actions == [2]
    # Same-size replacement of IDs must not pass the training check.
    delivered = list(text.encode())
    runner.store = NS(prompt_ids=lambda sha: delivered)
    segment = dict(prompt_sha="x", reference_manifest=dict(ep.reference_manifest,prompt_sha="x"))
    assert _verified_prompt(runner,segment) == delivered
    delivered[0] += 1
    try:
        _verified_prompt(runner,segment)
    except ValueError:
        pass
    else:
        raise AssertionError("tampered tokens accepted")
    ep.state = old
    prompt()
    assert ep.reference_manifest["events"][0]["relation"] == "timed_state"
    ep.state = State(old.marking, (0., 1., 0., 0.), 14.)
    prompt()
    assert ep.reference_manifest["events"][0]["relation"] == "marking"
    assert ep.rejoin is None
    # Freely resampled continuations keep reading their source but lack copy permission.
    ep.draft, ep.edit_cuts, ep.state = None, (), live
    assert "D@1 T0" in prompt() and ep.draft is None
    runner.cfg.token_budget = len(prompt().encode()) + 500
    ep.references = tuple(dict(id=str(i),draw="prior",cut=1,text="test "*1500) for i in range(3))
    short = prompt()
    assert ep.reference_manifest["level"] == "partial"
    assert not ep.reference_manifest["shown_ids"] and len(ep.reference_manifest["events"]) == 1
    assert "3 source descriptions omitted" in short
    assert "T1" in short and "T2" in short and len(short.encode()) <= runner.cfg.token_budget

    resources = NS(takes={0: (2,), 1: (2,)})
    draft = Case("parent", 4., [0, 1], {0: ((), (), 0., 1.), 1: ((), (), 1., 0.)})
    simultaneous = _revision_result(resources, draft, NS(actions=[1, 0], g=[1., 1.]))
    assert simultaneous == dict(first_difference=0, changed_orders=[], timing_only=[])
    assert _revision_result(resources, draft, NS(actions=[1, 0], g=[1., 2.]))["changed_orders"] == [2]
    assert _revision_result(resources, draft, NS(actions=[0, 1], g=[2., 2.]))["timing_only"] == [2]
    print("check_draft_context OK")


if __name__ == "__main__":
    main()
