"""Real-model probe: a menu token must be sampled and scored by the same mask.

The CPU checks cannot catch a label-index / label-token mix-up, because the scripted
policy ignores token ids.  This runs one menu decision on the actual weights: it samples a
label under the menu mask, scores the token that was sampled, and requires

* the sampled transition id to index an offered option,
* the scored token to be that option's label token,
* the log-probability to be finite and <= 0.

Run: ``python tools/probe_menu_tokens.py [--model PATH] [--ckpt PATH]``
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss  # noqa: E402,F401  (must precede torch)

from rss.core.full_schedule import Net  # noqa: E402
from rss.evolve.runner import (AgentProposalV2Config, AgentProposalV2Runner,
                               _MenuMask)  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/kyle/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--ckpt", default="/home/kyle/RSS/runs/huang_sft/huang_base_4444.pt")
    ap.add_argument("--instance", default="ChenFig5_11")
    ap.add_argument("--menu", type=int, default=4)
    args = ap.parse_args()

    from rss.policy.llm import LoRAConfig, StepLoRAPolicy  # noqa: E402

    net = Net.read(args.instance)
    with tempfile.TemporaryDirectory(prefix="rss_menu_probe_") as tmp:
        cfg = AgentProposalV2Config(instance=net.name, rounds=1, slots=4, plans_per_round=4,
                                    seed=1, out_dir=tmp, seed_rules=True,
                                    register_seed_library="", recombine="llm")
        policy = StepLoRAPolicy(args.model, LoRAConfig(r=16, lr=1e-5,
                                                       max_prompt_tokens=3072))
        assert os.path.exists(args.ckpt), f"missing adapter: {args.ckpt}"
        policy.load(args.ckpt)
        policy.snapshot_reference()
        runner = AgentProposalV2Runner(policy, net, None, cfg)
        n = min(int(args.menu), len(runner.labels), int(net.n_t))
        idx, info = runner._choose_menu(1, "A) alpha\nB) beta\nC) gamma\nD) delta",
                                        "Pick one.", n, "probe/menu")
        assert idx is not None and info is not None, "the menu produced no decision"
        assert 0 <= idx < n, f"index {idx} outside a {n}-option menu"
        tok = int(info["label"])
        assert tok == int(runner.labels[idx]), \
            f"recorded label {tok} is not the token of option {idx}"
        assert float(info["logq"]) <= 1e-6, f"logq is positive: {info['logq']}"
        # The same token, scored through the same mask, must reproduce the stored value.
        again = policy.score_schedule_tokens([info["prompt_ids"]], [[tok]], _MenuMask(n),
                                             net.n_t, label_ids=runner.labels)
        diff = abs(float(again[0].sum()) - float(info["logq"]))
        assert diff < 1e-3, f"re-scoring disagrees with the recorded logq by {diff:.4f}"
        print(f"probe_menu_tokens OK: option {idx}/{n} of {net.name}, label token {tok}, "
              f"logq {float(info['logq']):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
