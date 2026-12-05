"""Regression test for the cross-round evidence path with real PN execution on CPU."""
import json
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rss  # noqa: E402  (libstdc++ preload before torch)
import torch  # noqa: E402
from rss.core.full_schedule import Net, build_index  # noqa: E402
from rss.evolve.sampling import RecordConfig, RecordSearchRunner  # noqa: E402


class TestPolicy:
    version = "cpu-test"

    def __init__(self):
        self.rng = np.random.default_rng(15)

    def schedule_labels(self, n):
        return list(range(n))

    def encode_schedule_prompt(self, messages):
        return list(json.dumps(messages).encode())

    def score_schedule_tokens(self, prompts, labels, *args, **kwargs):
        # the real policy returns tensors; a numpy stub would silently bypass the
        # detach() in the caller and hide a real dtype mismatch
        return [torch.zeros(len(row)) for row in labels]

    def sample_schedule_batch(self, prompts, allowed, n_steps, n_trans, **kwargs):
        rows = []
        for ids in prompts:
            plan = []
            for _ in range(n_steps):
                options = allowed(plan)
                plan.append(int(options[0] if n_steps == 1 else self.rng.choice(options)))
            rows.append(dict(prompt_ids=ids, label_ids=plan, plan=plan))
        return rows


def main():
    net = Net.read("ChenFig5_77")
    index = build_index(net)
    with tempfile.TemporaryDirectory() as folder, ExitStack() as cleanup:
        cfg = RecordConfig(instance=net.name, rounds=2, plans_per_round=4, guided_plans=2,
                           update_every=8, seed=7, register_seed_library="", out_dir=folder)
        runner = RecordSearchRunner(TestPolicy(), net, index, cfg)
        cleanup.callback(runner.store.con.close)
        runner.run()
        rounds = runner.store.rounds()
        q = rounds[1]["metrics"]["graph_query"]
        assert rounds[0]["metrics"]["graph_query"]["choice"] is None
        assert q["through"] == 1 and q["result"] and q["prompt_sha"]
        draws = runner.store.draws()
        for draw in (d for d in draws if d["round"] == 2):
            prompt = runner.store.prompt_text(draw["context_sha"])
            assert (q["result"]["text"] in prompt) == (draw["lane"] == "guided")
            assert len(draw["plan"]) == net.H and draw["replay_ok"]
        assert len(draws) == 8
        assert Path(folder, "report.md").exists()
        saved = json.loads(Path(folder, "best_graph_trace.json").read_text())
        assert saved["J"] == runner.graph.best and len(saved["edge_sources"]) == net.H
        before = runner.published_graph["best_J"], runner.graph_menu
        runner.store.con.close()
        cfg.resume = True
        restored = RecordSearchRunner(TestPolicy(), net, index, cfg)
        cleanup.callback(restored.store.con.close)
        restored.run()
        assert (restored.published_graph["best_J"], restored.graph_menu) == before
        restored.store.con.close()
    print("PASS: next-round selection, guided/open isolation, full plans, source IDs, "
          "report and committed graph reconstruction")


if __name__ == "__main__":
    main()
