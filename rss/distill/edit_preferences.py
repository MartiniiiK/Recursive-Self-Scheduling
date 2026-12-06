"""Teacher-forced preference updates on verified scheduling continuations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from rss.distill.schedule_grpo import _cpu_restore, _cpu_snapshot, forward_kl_per_token


@dataclass(frozen=True)
class PreferenceExample:
    prompt_ids: Sequence[int]
    positive: Sequence[int]
    negative: Sequence[int]
    allowed: Callable[[Sequence[int]], Sequence[int]]
    gain: Optional[float] = None


def preference_step(policy, examples: Sequence[PreferenceExample], n_trans: int, *,
                    label_ids: Optional[Sequence[int]] = None, lr: float = 1e-5,
                    temperature: float = 0.9,
                    target_kl_per_token: Optional[float] = 0.03) -> dict:
    """Prefer a verified faster continuation over a slower one at the same state.

    Mean log-probability over decision tokens accommodates routes of different
    lengths without rewarding runs with more forced firings. The chosen NLL
    term also gives the faster sequence direct supervision. The optional KL
    bound is measured at teacher-forced decision prefixes.
    """
    import torch
    from torch.nn.functional import softplus

    stats = {"updated": False, "pairs": len(examples), "reason": ""}
    if not examples:
        stats["reason"] = "no verified preference pairs"
        return stats
    opt = getattr(policy, "opt", None)
    if opt is None:
        stats["reason"] = "policy has no optimizer"
        return stats
    probe = getattr(policy, "masked_distributions", None)
    if target_kl_per_token is not None and not callable(probe):
        stats["reason"] = "policy cannot measure teacher-forced KL"
        return stats

    labels = list(label_ids) if label_ids is not None else policy.schedule_labels(n_trans)
    rows = []
    for ex in examples:
        positive, negative = tuple(ex.positive), tuple(ex.negative)
        if (not len(ex.prompt_ids) or not positive or not negative or positive == negative
                or any(not 0 <= t < n_trans for t in positive + negative)):
            raise ValueError("preference requires distinct, nonempty continuations and a prompt")
        if ex.gain is not None and (not math.isfinite(ex.gain) or ex.gain <= 0):
            raise ValueError("preference gain must be finite and positive")
        actions = (positive, negative)
        tokens = [[labels[t] for t in seq] for seq in actions]
        divergence = next((i for i, (left, right) in enumerate(zip(positive, negative))
                           if left != right), min(len(positive), len(negative)))
        decisions = []
        for seq in actions:
            active = []
            for i, t in enumerate(seq):
                allowed = ex.allowed(seq[:i])
                if t not in allowed:
                    raise ValueError("preference continuation is outside its grammar")
                if i >= divergence and len(allowed) > 1:
                    active.append(i)
            if not active:
                raise ValueError("preference continuation has no decision tokens")
            decisions.append(active)
        rows.append((ex, actions, tokens, decisions))

    score_args = {"temperature": float(temperature), "batch_size": 2, "label_ids": labels}

    def measure():
        distributions, scores, first = [], [], []
        for ex, actions, tokens, decisions in rows:
            if callable(probe):
                pair = probe([ex.prompt_ids] * 2, tokens, ex.allowed, n_trans, **score_args)
                chosen_steps = [[steps[i] for i in active]
                                for steps, active in zip(pair, decisions)]
                distributions.extend(chosen_steps)
                seq_scores = [[float(lp[support.index(seq[i])])
                               for i, (support, lp) in zip(active, steps)]
                              for seq, active, steps in zip(actions, decisions, chosen_steps)]
            else:
                pair = policy.score_schedule_tokens([ex.prompt_ids] * 2, tokens, ex.allowed,
                                                    n_trans, return_tokens=True, **score_args)
                seq_scores = [lp[active].tolist() for lp, active in zip(pair, decisions)]
            scores.append(tuple(sum(lp) / len(lp) for lp in seq_scores))
            first.append(tuple(math.exp(lp[0]) for lp in seq_scores))
        positive, negative = (sum(col) / len(rows) for col in zip(*scores))
        p_pos, p_neg = (sum(col) / len(rows) for col in zip(*first))
        return distributions, {"positive_logp": positive, "negative_logp": negative,
                               "margin": positive - negative,
                               "positive_first_p": p_pos, "negative_first_p": p_neg}

    old_lrs = [group["lr"] for group in opt.param_groups]
    prev_mode = policy.model.training
    opt.zero_grad(set_to_none=True)
    try:
        before, stats["pre"] = measure()
        if not all(math.isfinite(x) for x in stats["pre"].values()):
            stats["reason"] = "non-finite scores before preference step"
            return stats
        loss_value = 0.0
        for ex, _, tokens, decisions in rows:
            chosen, rejected = policy.score_schedule_tokens(
                [ex.prompt_ids] * 2, tokens, ex.allowed, n_trans,
                requires_grad=True, return_tokens=True, **score_args)
            chosen_lp = chosen[decisions[0]].float().mean()
            rejected_lp = rejected[decisions[1]].float().mean()
            loss = (-chosen_lp + softplus(rejected_lp - chosen_lp)) / len(rows)
            if not torch.isfinite(loss):
                stats["reason"] = "non-finite preference loss"
                return stats
            loss.backward()
            loss_value += float(loss.detach())
        stats["loss"] = loss_value
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in policy.model.parameters() if p.requires_grad], 1.0)
        stats["grad_norm"] = float(grad_norm)
        if not math.isfinite(stats["grad_norm"]):
            stats["reason"] = "non-finite preference gradient"
            return stats

        snap = _cpu_snapshot(policy)
        try:
            for group in opt.param_groups:
                group["lr"] = float(lr)
            opt.step()
            after, stats["post"] = measure()
            accepted = all(math.isfinite(x) for x in stats["post"].values())
            if not accepted:
                stats["reason"] = "non-finite scores after preference step"
            if accepted and target_kl_per_token is not None:
                measured = forward_kl_per_token(before, after)
                if math.isfinite(measured):
                    measured = max(0.0, measured)
                stats["post_kl_per_token"] = measured if math.isfinite(measured) else None
                accepted = math.isfinite(measured) and measured <= float(target_kl_per_token)
                if not accepted:
                    stats["reason"] = "teacher-forced KL exceeded budget"
        except BaseException:
            _cpu_restore(policy, snap)
            raise
        if not accepted:
            _cpu_restore(policy, snap)
        stats["updated"] = accepted
        return stats
    finally:
        opt.zero_grad(set_to_none=True)
        for group, old_lr in zip(opt.param_groups, old_lrs):
            group["lr"] = old_lr
        policy.model.train(prev_mode)
