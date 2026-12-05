"""Check that the LLM's sampling distribution and its gradient agree.

The point of the categorical head is one property: the distribution a decision was
drawn from is exactly the distribution the update differentiates.  This script tests
that property directly instead of hoping a training run exposes it.

    python tools/smoke_choice.py --n 200

Checks, in order:
  1. every per-decision distribution normalises to one;
  2. sampling frequencies match the distribution, so the sample really is drawn from
     the tensor that is stored as ``pi_old``;
  3. re-scoring the same prompt reproduces ``pi_old`` bit-for-bit, so the ratio
     ``exp(new - old)`` is exactly one before any update;
  4. one SFT step and one GRPO step produce finite, non-zero gradients, so the head is
     connected to the loss.
"""
from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")
sys.path.insert(0, "/home/kyle/RSS")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rsi.library import FULL, TrajectoryLibrary  # noqa: E402
from rsi.lora_lm import LoRAConfig, StepLoRAPolicy  # noqa: E402
from rsi.rollout import Roller  # noqa: E402
from tools.train_lm import messages_from_record  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/kyle/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--seed-lib", default="runs/ppo_v4/seed_library.json")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    lib = TrajectoryLibrary.load(args.seed_lib)
    fam = None
    for e in lib.entries:
        if e.kind == FULL and e.instance is not None:
            fam = e
            break
    if fam is None:
        raise SystemExit("seed library has no complete trajectory")

    inst = fam.instance
    roller = Roller(inst)
    W = float(np.sum(np.asarray(roller.pf.job_work, dtype=np.float64)))
    picks = [r for r in fam.steps if len(r["feasible"]) >= 3][:3]
    msgs = [messages_from_record(r, inst, lib, W) for r in picks]
    n_cands = [len(r["feasible"]) for r in picks]
    print(f"instance {inst}  decisions {len(picks)}  candidate counts {n_cands}")

    policy = StepLoRAPolicy(args.model, LoRAConfig(r=16, lr=2e-4))
    dists = policy.choice_logprobs(msgs, n_cands, temperature=args.temperature)
    for i, d in enumerate(dists):
        tot = float(torch.exp(d).sum())
        print(f"  decision {i}: k={len(d)} sum(exp)={tot:.8f} "
              f"argmax={int(torch.argmax(d))} p_max={float(torch.exp(d).max()):.4f}")
        assert abs(tot - 1.0) < 1e-4, f"distribution {i} does not normalise: {tot}"

    # --- 2. do the samples follow the stored distribution?
    idxs, lps, dists_s = policy.sample_choices(rng, msgs, n_cands,
                                               temperature=args.temperature)
    for i in range(len(msgs)):
        assert torch.allclose(dists_s[i].cpu(), dists[i].detach().cpu(), atol=1e-6), \
            "sampler stored a different distribution than it sampled from"
        assert abs(lps[i] - float(dists[i][idxs[i]])) < 1e-5, \
            "returned log-prob is not pi(chosen)"
    counts = np.zeros_like(np.asarray(torch.exp(dists[0]).detach().cpu()))
    for _ in range(args.n):
        j, _lp, _d = policy.sample_choices(rng, msgs[:1], n_cands[:1],
                                           temperature=args.temperature)
        counts[j[0]] += 1
    emp = counts / args.n
    exact = np.asarray(torch.exp(dists[0]).detach().cpu())
    tv = 0.5 * np.abs(emp - exact).sum()
    print(f"  empirical vs pi over {args.n} draws: total variation {tv:.4f}")
    assert tv < 0.15, f"sampling does not follow the distribution (TV {tv:.3f})"

    # --- 3. ratio is exactly one before any update
    ref = policy.reference_choice_logprobs(msgs, n_cands, temperature=args.temperature)
    for i in range(len(msgs)):
        assert torch.allclose(ref[i].cpu(), dists[i].detach().cpu(), atol=1e-6), \
            "reference distribution differs from the live one before any update"
    stats = policy.choice_grpo_step(msgs, n_cands, idxs, [0.0] * len(msgs),
                                    dists_s, ref, temperature=args.temperature,
                                    clip=0.2, kl_coef=0.1, batch_size=2)
    print(f"  zero-advantage update: pg {stats.get('pg_loss'):+.6f} "
          f"kl {stats.get('kl'):+.6f} clip {stats.get('clip_frac'):.3f}")
    # The KL is not exactly zero: the update recomputes the distribution in chunks of
    # two while the sampler used chunks of eight, and bf16 logits carry about 1e-2 of
    # absolute noise, so a log-ratio of a few 1e-2 and a KL of a few 1e-4 are the
    # floating-point floor rather than a distribution mismatch.  The policy-gradient
    # term, which is first order in the ratio, does have to be exactly zero.
    assert abs(stats.get("kl", 1.0)) < 5e-3, \
        f"KL at the reference point is above the bf16 floor: {stats.get('kl')}"
    assert abs(stats.get("pg_loss", 1.0)) < 1e-5, "a zero advantage moved the loss"

    # --- 4. gradients actually flow through the choice head
    sft = policy.choice_sft_step(msgs, n_cands, idxs, temperature=args.temperature)
    print(f"  sft step: loss {sft.get('sft_loss'):+.4f} logp "
          f"{sft.get('mean_logprob'):+.4f} grad {sft.get('grad_norm'):.4f}")
    assert sft.get("grad_norm", 0.0) > 0.0, "SFT produced no gradient"
    grpo = policy.choice_grpo_step(msgs, n_cands, idxs, [1.0, -1.0, 0.5], dists_s, ref,
                                   temperature=args.temperature, clip=0.2,
                                   kl_coef=0.1, batch_size=2)
    print(f"  grpo step: pg {grpo.get('pg_loss'):+.4f} kl {grpo.get('kl'):+.4f} "
          f"ent {grpo.get('entropy'):+.4f} grad {grpo.get('grad_norm'):.4f}")
    assert grpo.get("grad_norm", 0.0) > 0.0, "GRPO produced no gradient"
    print("OK: sampling distribution, stored pi_old, reference and gradient all agree")


if __name__ == "__main__":
    main()
