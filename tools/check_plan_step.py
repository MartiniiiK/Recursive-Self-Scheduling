"""Regression test for the PPO ratio denominator, and for what the clip actually clips.

The archived step took the denominator from the same forward pass that produced the
gradient, so ``ratio = exp(lp - lp)`` was identically one: the clip window could never be
entered, ``clip_frac`` was structurally zero, and the "clipped GRPO" objective collapsed to
a REINFORCE step with a group-relative baseline.  Nothing in the logs could show it, because
a zero clip fraction looks exactly like a well-behaved update.

This test pins the two behaviours apart with a deterministic CPU policy:

1. ``denom_mode="live"`` must give ``pg_loss == -mean(advantage)`` exactly and
   ``clip_frac == 0`` for any advantage whatsoever -- that is the signature of ratio == 1.
2. ``denom_mode="behaviour"`` with a behaviour log-probability that is off by a fixed,
   *audit-passing* amount must give ``clip_frac == 1`` and a different ``pg_loss``.  The
   offset is chosen below the block's own law-mismatch tolerance, so the test also proves
   the audit gate and the ratio use the same quantity.

    python tools/check_plan_step.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rss # noqa: E402  (must precede torch: it loads the conda libstdc++ globally)
import torch  # noqa: E402

from rss.distill.schedule_grpo import build_plan_block, on_policy_kl, plan_block_step  # noqa: E402
from rss.distill.schedule_sft import Example, train_examples
from rss.policy.batching import bounded_forward  # noqa: E402

FAILURES: list = []


def check(name: str, claim: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {claim}"
          + (f"  -- {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


class _Inner(torch.nn.Module):
    """Pretends to be the transformer the step expects, without recursing into itself."""

    def __init__(self, outer) -> None:
        super().__init__()
        self.outer = outer

    def state_dict(self, *args, **kwargs):
        return {"lora_bias": self.outer.bias}

    def parameters(self, recurse: bool = True):
        return [self.outer.bias]


class FixedPolicy(torch.nn.Module):
    """Scores every plan with the same differentiable value, so the ratio is pure maths.

    ``score_schedule_tokens`` returns ``bias[0] * n_tokens`` per plan: one number that the
    optimiser can move, and no dependence on the prompt.  That makes ``ratio`` a closed-form
    function of the bias and the recorded behaviour log-probability, which is exactly what
    the test needs to check.
    """

    def __init__(self, tokens: int = 36, value: float = 0.0) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor([float(value)]))
        self.opt = torch.optim.SGD([self.bias], lr=0.0)   # lr 0: weights must not move
        self.tokens = int(tokens)
        self.model = _Inner(self)                     # the step clips policy.model's grads

    def score_schedule_tokens(self, prompts, labels, allowed=None, n_trans=None, *,
                              temperature=0.9, requires_grad=False, batch_size=8,
                              label_ids=None, return_tokens=False):
        out = []
        for lab_ids in labels:
            v = self.bias[0] * torch.ones(len(lab_ids), dtype=self.bias.dtype)
            v = v if requires_grad else v.detach()
            out.append(v if return_tokens else v.sum())
        return out

    def masked_distributions(self, prompts, labels, allowed=None, n_trans=None, *,
                             temperature=0.9, batch_size=8, label_ids=None):
        """A tiny distribution that depends on the parameter, so a step moves its KL."""
        import torch as _t

        out = []
        for lab in labels:
            keep = [0, 1, 2, 3]
            v = _t.zeros(len(keep))
            v[0] = self.bias[0].detach()
            lp = _t.log_softmax(v.float(), dim=-1)
            out.append([(keep, lp) for _ in lab])
        return out


class MixedGrammarPolicy(FixedPolicy):
    """Fail if any scorer uses the wrong starting grammar or temperature."""

    def __init__(self):
        super().__init__()
        self.calls = {"gradient": [], "kl": []}

    def _check(self, kind, prompts, labels, allowed, temperature):
        for prompt, lab in zip(prompts, labels):
            expected = ([0, 3], 0.9) if prompt == [101] else ([1, 2], 0.5)
            assert (list(allowed([])), temperature) == expected
            assert set(lab) <= set(expected[0])
            self.calls[kind].append(prompt[0])

    def score_schedule_tokens(self, prompts, labels, allowed, n_trans, *,
                              temperature=0.9, requires_grad=False, **kwargs):
        self._check("gradient", prompts, labels, allowed, temperature)
        return super().score_schedule_tokens(
            prompts, labels, allowed, n_trans, temperature=temperature,
            requires_grad=requires_grad, **kwargs)

    def masked_distributions(self, prompts, labels, allowed, n_trans, *,
                             temperature=0.9, **kwargs):
        self._check("kl", prompts, labels, allowed, temperature)
        logits = torch.stack((self.bias[0].detach(), torch.zeros(()))) / temperature
        lp = torch.log_softmax(logits, dim=0)
        return [[(list(allowed([])), lp) for _ in lab] for lab in labels]


def make_block(tokens: int = 36, logq_shift_per_token: float = 0.0,
               utilities=(-40.0, -50.0, -60.0, -70.0)):
    rows = []
    for i, u in enumerate(utilities):
        rows.append({"draw_id": f"d{i}", "prompt_ids": [1, 2, 3],
                     "label_ids": [int(i)] * tokens, "plan": [int(i)] * tokens,
                     "temperature": 0.9, "logq_old": 0.0, "J": -u, "outcome": "completed",
                     "repairs": 0, "round": 1, "group_id": "g", "policy_id": "p",
                     "logq": 0.0})
    blk = build_plan_block(rows, sigma=100.0, group_key=lambda s: (s["round"], s["group_id"]),
                           variant="v2")
    for r in blk.rows:
        r.logq_old = 0.0 + float(logq_shift_per_token) * len(r.label_ids)
    return blk


def run(block, mode: str) -> dict:
    policy = FixedPolicy(value=0.0)
    return plan_block_step(policy, block, lambda prefix: list(range(4)), 4,
                           clip=0.2, kl_coef=0.0, batch_size=8, lr=0.0,
                           grad_clip=1.0, label_ids=list(range(4)),
                           kl_mode="sample_corrected", ref_logq=[0.0] * len(block.rows),
                           denom_mode=mode, update_mode="ppo")


def run_pg(block, target_kl, lr=0.5, record_backtracks=0):
    policy = FixedPolicy(value=0.0)
    stats = plan_block_step(policy, block, lambda prefix: list(range(4)), 4,
                            clip=0.2, kl_coef=0.0, batch_size=8, lr=lr,
                            grad_clip=1.0, label_ids=list(range(4)),
                            kl_mode="sample_corrected", ref_logq=[0.0] * len(block.rows),
                            denom_mode="behaviour", update_mode="pg",
                            target_kl_per_token=target_kl, max_shrinks=1, record_backtracks=record_backtracks)
    return policy, stats


def main() -> int:
    policy = FixedPolicy(value=-2.)
    examples = [Example([1], [0] * n, [0] * n, 12., "self") for n in (2, 7)]
    fit = train_examples(policy, examples, lambda prefix: [0, 1], 2, epochs=1, lr=0.)
    check("self-distillation", "each plan contributes its mean token loss",
          fit["history"][0]["nll"] == 2.)
    print("PPO ratio denominator: CPU regression")

    # --- 1. the archived behaviour: ratio is identically one, so the clip never engages
    blk = make_block(utilities=(-40.0, -50.0, -60.0, -70.0))
    stats = run(blk, "live")
    want = -sum(r.advantage for r in blk.rows) / len(blk.rows)
    check("live-updated", "the block still updates in live mode", stats.get("updated") is True,
          str(stats.get("reason")))
    check("live-ratio-one", "live mode gives pg_loss == -mean(advantage) exactly",
          abs(float(stats.get("pg_loss", 0.0)) - want) < 1e-6,
          f"{stats.get('pg_loss')} vs {want}")
    check("live-clip-zero", "live mode never enters the clip window",
          float(stats.get("clip_frac", 1.0)) == 0.0, str(stats.get("clip_frac")))
    check("live-audit", "live mode reads the ratio denominator as itself, so the audit is 0",
          float(stats["audit"]["max_abs_delta"]) == 0.0, str(stats["audit"]))

    # --- 2. the behaviour denominator: a small, audit-passing offset must engage the clip
    # 0.01 nats/token over 36 tokens is 0.36 nats per plan -> ratio 1.43, outside [0.8, 1.2],
    # while the block's median tolerance is 0.02 nats/token.
    blk2 = make_block(logq_shift_per_token=-0.01)
    stats2 = run(blk2, "behaviour")
    check("behaviour-updated", "an audit-passing offset is not rejected",
          stats2.get("updated") is True, str(stats2.get("reason")))
    check("behaviour-clip", "the clip engages once the denominator is the sampling law",
          float(stats2.get("clip_frac", 0.0)) == 1.0, str(stats2.get("clip_frac")))
    check("behaviour-ratio", "pg_loss differs from -mean(advantage) because ratio != 1",
          abs(float(stats2.get("pg_loss", 0.0)) - want) > 1e-3,
          f"{stats2.get('pg_loss')} vs {want}")
    exp_ratio = 0.36
    check("behaviour-audit", "the audit still sees the planted offset, not the denominator",
          abs(float(stats2["audit"]["median_abs_delta"]) - 0.01) < 1e-6,
          str(stats2["audit"]["median_abs_delta"]))

    # --- 3. an offset beyond tolerance must stop the block before any step
    blk3 = make_block(logq_shift_per_token=-0.2)
    stats3 = run(blk3, "behaviour")
    check("gate", "a law mismatch above tolerance refuses to step",
          stats3.get("updated") is False and "plan law mismatch" in str(stats3.get("reason")),
          str(stats3.get("reason"))[:80])

    # --- 4. the main path: one on-policy gradient, then accept or roll back on KL
    blk4 = make_block()
    policy, st = run_pg(blk4, target_kl=10.0)
    check("pg-accepted", "a step inside the KL budget is published",
          st.get("updated") is True, str(st.get("reason"))[:80])
    check("pg-moved", "the published step really moved the weights",
          abs(float(policy.bias[0].detach())) > 0.0, str(float(policy.bias[0])))
    check("pg-kl-recorded", "the post-step KL is recorded",
          st.get("post_kl_per_token") is not None and float(st["post_kl_per_token"]) > 0.0,
          str(st.get("post_kl_per_token")))

    policy2, st2 = run_pg(blk4, target_kl=0.0)
    check("pg-rejected", "a step over the budget is refused",
          st2.get("updated") is False, str(st2.get("reason"))[:80])
    check("pg-rolled-back", "the refused step leaves the weights untouched",
          abs(float(policy2.bias[0].detach())) == 0.0, str(float(policy2.bias[0])))
    check("pg-shrinks", "the refusal records every shrink it tried",
          len(st2.get("attempts") or []) == 2, str(st2.get("attempts")))

    _, rec = run_pg(blk4, target_kl=1e-5, record_backtracks=2)
    check("record-backtrack", "a record can pass a further measured step under the original KL cap",
          rec["updated"] and len(rec["attempts"]) > 2 and rec["post_kl_per_token"] <= 1e-5)
    # Conditioned and initial-state rows may share an optimizer step, using the
    # original mask and temperature in both gradient and pre/post-step KL.
    initial = lambda prefix: [0, 3]
    anchor = lambda prefix: [1, 2]
    mixed_samples = [
        {"draw_id": f"mixed{i}", "prompt_ids": [202 if suffix else 101],
         "label_ids": [token] * 3, "plan": [token] * 3,
         "temperature": 0.5 if suffix else 0.9,
         "allowed": anchor if suffix else None, "logq_old": 0.0,
         "J": J, "outcome": "completed", "suffix": suffix}
        for i, (suffix, token, J) in enumerate(
            [(False, 0, 40), (True, 1, 40), (False, 3, 60), (True, 2, 60)])
    ]
    mixed = build_plan_block(mixed_samples, sigma=100.0,
                             group_key=lambda s: s["suffix"], variant="v2")
    policy3 = MixedGrammarPolicy()
    st3 = plan_block_step(policy3, mixed, initial, 4,
                          kl_coef=0.0, batch_size=8, lr=0.5,
                          target_kl_per_token=10.0, max_shrinks=0)
    expected = [101, 202, 101, 202]
    check("pg-mixed-grammar", "whole plans and suffixes share a guarded update",
          st3["updated"] and st3["samples"] == 4
          and policy3.calls == {"gradient": expected, "kl": expected * 2})

    logits = torch.tensor([0.2, -0.7, 0.1], requires_grad=True, dtype=torch.float64)
    logp = logits.log_softmax(dim=0)
    ref = torch.tensor([-0.1, 0.6, -0.3], dtype=logp.dtype).log_softmax(dim=0)
    exact = (logp.exp() * (logp - ref)).sum()
    per_action = torch.stack([on_policy_kl(logp[i:i + 1], ref[i:i + 1], torch.ones(1))
                              for i in range(len(logp))])
    estimate = (logp.detach().exp() * per_action).sum()
    exact_grad, = torch.autograd.grad(exact, logits, retain_graph=True)
    sampled_grad, = torch.autograd.grad(estimate, logits)
    check("kl-score-function", "expected sampled value and gradient match categorical KL",
          torch.allclose(exact, estimate) and torch.allclose(exact_grad, sampled_grad))

    weighted = make_block(tokens=1, utilities=(-40.0, -40.0, -40.0, -60.0))
    for row in weighted.rows[:3]:
        row.unit = "first-proposal"
        row.advantage = 0.2
    weighted.rows[-1].advantage = -0.2
    toy = FixedPolicy(value=1.0)
    weighted_stats = plan_block_step(toy, weighted, None, 4, lr=0.0, kl_coef=0.0,
                                     update_mode="pg", tol=2.0, median_tol=2.0)
    check("proposal-weight", "three menu choices still count as one proposal",
          weighted_stats["updated"] and weighted_stats["units"] == 2
          and abs(weighted_stats["pg_loss"]) < 1e-9)

    attempts = []

    def small_forward(items):
        attempts.append(tuple(items))
        if items[0] == 3 and len(items) > 2:
            raise torch.OutOfMemoryError("synthetic CUDA batch limit")
        return [10 * item for item in items]

    bounded = bounded_forward(list(range(7)), 3, small_forward)
    check("inference-oom", "failed chunk halves without losing or duplicating prior outputs",
          bounded == list(range(0, 70, 10))
          and attempts == [(0, 1, 2), (3, 4, 5)] + [(i,) for i in range(3, 7)])

    print("\n" + ("all checks passed" if not FAILURES
                  else f"{len(FAILURES)} failed: {', '.join(FAILURES)}"))
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    raise SystemExit(main())
