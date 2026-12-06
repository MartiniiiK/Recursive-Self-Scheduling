"""Every prompt block a scheduler needs, and no prompt that pretends to have one.

The loop used to give the model a state dump: the executed prefix, the marking, the residual
clocks and a label table -- with no objective, no record, no consequence of a choice and no
history of failures.  These are pure functions, so the check is about content: the numbers
must be present, they must be the ones the search uses, and an empty input must degrade to a
usable message instead of a crash.

Run: ``python tools/check_briefing.py``
"""

from __future__ import annotations

import sys
import tempfile
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss  # noqa: E402,F401

from rss.core.full_schedule import Net, advance, remaining_time_bound  # noqa: E402
from rss.core.rollout import Roller  # noqa: E402
from rss.evolve import briefing  # noqa: E402
from rss.evolve.sampling import Store  # noqa: E402


def main() -> int:
    net = Net.read("ChenFig5_11")
    roller = Roller(net.name)
    from rss.evolve.runner import AgentProposalV2Config, AgentProposalV2Runner
    from rss.policy.scripted import ScriptedPolicy

    with tempfile.TemporaryDirectory(prefix="rss_briefing_") as tmp:
        cfg = AgentProposalV2Config(instance=net.name, rounds=1, slots=4, plans_per_round=4,
                                   seed=1, out_dir=tmp, seed_rules=True,
                                   register_seed_library="")
        runner = AgentProposalV2Runner(ScriptedPolicy(seed=1), net, None, cfg)
        runner._seed_rules()
        actions, J, source = runner._incumbent_actions()
        state = advance(net, actions[:3], roller=roller)
        res = np.asarray(state.residual, dtype=float)
        bound = remaining_time_bound(net, state.marking, res,
                                     shape=(int(net.n_p), int(res.size // int(net.n_p))))

        obj = briefing.objective_block(instance=net.name, record_J=J, parent_J=J + 40.0,
                                       budget=5, window=5, lane="edit")
        assert "Objective" in obj and "minimise" in obj, obj
        assert f"{J:g}" in obj, f"the record is not in the objective block:\n{obj}"
        assert f"{J + 40.0:g}" in obj, "the parent's makespan is not in the objective block"
        assert "below" in obj, "the target is not stated"

        mach = briefing.resource_block(net, state, bound=bound)
        assert "machine" in mach and "bound" in mach, mach

        cand = briefing.candidate_block(net, state, roller, k=4)
        assert cand.count("advances clock") <= 4, f"more than k options rendered:\n{cand}"
        assert "finish no earlier than" in cand, cand

        # The failure ledger must distinguish "never edited here" from "edited and lost".
        store = Store(os.path.join(tmp, "briefing.sqlite"))
        empty = briefing.failure_ledger(store, position=3)
        assert "has not been edited" in empty, empty
        # Insert through the runner's own column list: the draw table is wide and its
        # column order is an implementation detail this check must not duplicate.
        row = {"slot": 0, "draw_id": "r02-anchored-0", "lane": "anchored",
               "plan": [0, 1], "actual": [0, 1], "J": 1400.0, "parent_J": 1350.0,
               "exact": True, "position": 3, "training_protocol": "anchor_suffix",
               "label_ids": [1], "logq": -1.0, "replay_ok": True}
        runner._commit_draw(row, 2)
        runner.store.con.commit()
        led = briefing.failure_ledger(runner.store, position=3)
        assert "1400" in led and "slower" in led, led

        for text in (obj, mach, cand, led):
            assert len(text.splitlines()) <= 14, f"a block grew unbounded:\n{text[:200]}"
        joined = briefing.fill([obj, mach, cand, led], limit=4000)
        assert joined, "fill() dropped every block"
        print(f"check_briefing OK: objective {len(obj)} chars, machines {len(mach)}, "
              f"candidates {len(cand)}, history {len(led)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
