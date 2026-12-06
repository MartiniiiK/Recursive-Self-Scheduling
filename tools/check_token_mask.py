"""The two credit-assignment invariants the AEPO v3 update relies on.

1. **Token mask.** A suffix that reproduces its parent's continuation decides nothing in
   the reproduced prefix, so those tokens must carry zero weight.  The check inspects the
   gradient directly: after one ``pg`` step, the parameters that only the masked tokens
   touch must not have moved.
2. **Parent-relative advantage.** Positive credit requires a strictly faster plan.
   Siblings may adjust the size of an advantage without reversing its direction.

Run: ``python tools/check_token_mask.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss  # noqa: E402,F401  (must precede torch)

import torch  # noqa: E402

from rss.distill.schedule_grpo import (build_plan_block, improvement_advantages,  # noqa: E402
                                       plan_block_step, plan_advantages, token_weights)


class FakePolicy(torch.nn.Module):
    """One logit per token position, so a masked position has an exactly zero gradient."""

    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(width, dtype=torch.float64))
        self.opt = torch.optim.SGD([self.w], lr=0.5)

    @property
    def model(self):
        return self

    def score_schedule_tokens(self, prompts, labels, allowed, n_trans, *,
                              temperature: float = 0.9, requires_grad: bool = False,
                              batch_size: int = 8, label_ids=None,
                              return_tokens: bool = False):
        out = []
        for _prompt, label in zip(prompts, labels):
            x = self.w[:len(label)] * 0.1
            x = x if requires_grad else x.detach()
            out.append(x if return_tokens else x.sum())
        return out

    def reference_schedule_tokens(self, prompts, labels, *args,
                                  return_tokens: bool = False, **kwargs):
        # A deliberately non-zero reference, so a KL that is structurally skipped shows up
        # as zero instead of passing because both sides happen to start at zero.
        if return_tokens:
            return [torch.full((len(lab),), -0.5, dtype=torch.float64) for lab in labels]
        return [-0.5 * len(lab) for lab in labels]


def _row(draw_id: str, J: float, parent: float, mask):
    return {"draw_id": draw_id, "prompt_ids": [1, 2, 3], "label_ids": [10, 11, 12, 13],
            "plan": [10, 11, 12, 13], "temperature": 0.9, "logq_old": 0.0, "J": J,
            "outcome": "completed", "repairs": 0, "allowed": None,
            "parent_J": parent, "token_mask": mask}


def main() -> int:
    # ---- 1. advantage ---------------------------------------------------------
    # Record 40: 39 is an improvement, 41/45 are regressions.  The improvement must be the
    # only positive member, and a bigger improvement must earn more.
    u = [-39.0 / 100.0, -41.0 / 100.0, -45.0 / 100.0]
    adv = improvement_advantages(u, -40.0 / 100.0)
    assert adv[0] > 0.0, f"the only faster plan got {adv[0]:+.3f}"
    assert adv[1] < 0.0 and adv[2] < 0.0, f"regressions got positive advantage: {adv}"
    assert adv[0] > abs(adv[1]), "the improvement is not stronger than the regression"

    # A weak regression and a tie are easy to reward by comparison to a very slow sibling.
    mixed = improvement_advantages([0.1, -0.01, -1.0, 0.0], 0.0, variant="v2")
    assert mixed[0] > 0.0 and mixed[1] < 0.0 and mixed[2] < 0.0 and mixed[3] == 0.0, mixed
    faster = improvement_advantages([0.9, 0.01], 0.0, variant="v2")
    assert faster[0] > faster[1] > 0.0, faster

    # A group with no improvement contributes no gradient.
    slower = [-41.0 / 100.0, -45.0 / 100.0, -60.0 / 100.0]
    a_slow = improvement_advantages(slower, -40.0 / 100.0)
    assert a_slow == [0.0] * len(slower), a_slow
    assert improvement_advantages([0.01], 0.0, variant="v2") == [0.01]

    # Improvement size must survive: +10 units must outweigh +1 unit.
    small = improvement_advantages([-39.0 / 100.0, -40.5 / 100.0], -40.0 / 100.0)[0]
    big = improvement_advantages([-30.0 / 100.0, -40.5 / 100.0], -40.0 / 100.0)[0]
    assert big > small, f"span normalisation came back: {small:+.3f} vs {big:+.3f}"

    # Whole-plan rows (no parent) keep the group form.
    assert improvement_advantages(u, None) == plan_advantages(u)

    # ---- 2. token mask --------------------------------------------------------
    masked = _row("a", 38.0, 40.0, [0.0, 0.0, 1.0, 1.0])
    other = _row("b", 42.0, 40.0, [0.0, 0.0, 1.0, 1.0])
    w = token_weights(type("R", (), {"draw_id": "a", "label_ids": [1, 2, 3, 4],
                                     "token_mask": [0.0, 0.0, 1.0, 1.0]})())
    assert abs(float(w.sum()) - 1.0) < 1e-9, "token weights are not normalised"
    assert float(w[0]) == 0.0 and float(w[1]) == 0.0, "the reproduced prefix kept weight"
    assert float(w[2]) > 0.0 and float(w[3]) > 0.0, "the changed suffix lost its weight"

    block = build_plan_block([masked, other], sigma=100.0,
                             group_key=lambda s: (0, "guided", "p", "v", 0.9, "anchor_suffix"),
                             variant="v2")
    assert len(block.rows) == 2
    assert all(r.parent_J is not None for r in block.rows), "parent_J was dropped"

    policy = FakePolicy()
    ref = [-0.5, -0.5]          # per-plan mean log-probability under the frozen reference
    stats = plan_block_step(policy, block, None, 8, kl_coef=0.1, batch_size=2, lr=0.5,
                            kl_mode="on_policy", ref_logq=ref, update_mode="pg",
                            target_kl_per_token=None)
    assert stats.get("updated"), f"update was rejected: {stats.get('reason')}"
    assert stats.get("kl"), "the KL term is structurally zero in pg mode"
    w_after = policy.w.detach()
    assert float(w_after[0]) == 0.0 and float(w_after[1]) == 0.0, \
        f"masked positions moved: {w_after[:2].tolist()}"
    assert float(w_after[2]) != 0.0 or float(w_after[3]) != 0.0, \
        "the active suffix received no gradient"
    print(f"check_token_mask OK: adv={['%+.3f' % x for x in adv]}, "
          f"kl={stats['kl']:+.4f}, w={w_after.tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
