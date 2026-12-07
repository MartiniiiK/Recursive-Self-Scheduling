"""One definition of the proposal behaviour distribution.

The behaviour distribution of a proposal slot is not the model's softmax.  It is

    p_all = normalize(model_logits) * prior            (evidence weighting)
    p_all = (1 - eps) * p_all + eps / m                (exploration floor)
    p_slot = normalize(p_all[mask])                    (no replacement)

If sampling applies that chain and the update does not, then the importance
ratio ``pi_new / pi_old`` is not one even when the weights are identical: the
old side carries a prior and a uniform mixture and the new side does not.  That
is not a small numerical offset, it is a bias in the direction of whatever the
prior happens to favour, and it is invisible because both sides are "a
distribution over the table".

So the chain lives here, once, in two forms: numpy for the sampler and torch for
the gradient step.  Both take log-probabilities already at the sampling
temperature, so temperature is applied exactly once, by ``choice_logprobs``.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def mixture_all(logp: np.ndarray, prior: Optional[Sequence[float]],
                eps: float) -> np.ndarray:
    """Behaviour probabilities over the whole table, before any slot mask."""
    p = np.clip(np.exp(np.asarray(logp, dtype=np.float64)), 0.0, None)
    p = p / max(p.sum(), 1e-12)
    if prior is not None:
        w = np.clip(np.asarray(prior, dtype=np.float64), 1e-6, None)
        p = p * w
        p = p / max(p.sum(), 1e-12)
    m = p.size
    if 0.0 < eps < 1.0 and m > 1:
        p = (1.0 - eps) * p + eps * np.full(m, 1.0 / m)
    return p


def slot_probs(p_all: np.ndarray, mask: Optional[Sequence[int]] = None) -> np.ndarray:
    """The conditional law of one slot: the table law restricted to ``mask``."""
    p = np.asarray(p_all, dtype=np.float64)
    if mask is not None:
        p = p[np.asarray(list(mask), dtype=np.int64)]
    return p / max(p.sum(), 1e-12)


def mixture_all_t(logp, prior=None, eps: float = 0.0):
    """Torch version of :func:`mixture_all`, differentiable in ``logp``."""
    import torch

    p = torch.exp(logp)
    p = p / torch.clamp(p.sum(), min=1e-12)
    if prior is not None:
        w = torch.as_tensor(list(prior), dtype=p.dtype, device=p.device)
        p = p * torch.clamp(w, min=1e-6)
        p = p / torch.clamp(p.sum(), min=1e-12)
    m = int(p.numel())
    if 0.0 < eps < 1.0 and m > 1:
        p = (1.0 - eps) * p + eps / m
    return p


def behaviour_logp_t(logp, prior=None, eps: float = 0.0):
    """``log`` of the behaviour distribution, for the new and reference sides."""
    import torch

    return torch.log(torch.clamp(mixture_all_t(logp, prior, eps), min=1e-12))


def explore_mix_np(logp, weights: Optional[Sequence[float]], eps: float):
    """``q = (1-eps) * softmax(logp) + eps * normalize(weights)``.

    This is the sampling law of the free-rollout loop: the model's own
    distribution mixed with a distribution that puts extra mass on transitions
    whose edge has never been observed in the graph.  Both components are genuine
    distributions over the same enabled set, so the mixture is one too, and the
    recorded ``log q`` of the chosen action is an exact behaviour probability.
    """
    lp = np.asarray(logp, dtype=np.float64)
    p = np.clip(np.exp(lp), 0.0, None)
    p = p / max(p.sum(), 1e-12)
    m = p.size
    if weights is None or not (0.0 < eps < 1.0) or m <= 1:
        return p
    w = np.clip(np.asarray(weights, dtype=np.float64), 0.0, None)
    w = w / max(w.sum(), 1e-12)
    q = (1.0 - eps) * p + eps * w
    return q / max(q.sum(), 1e-12)


def explore_logp_t(logp, weights, eps: float):
    """Torch form of :func:`explore_mix_np`, differentiable in ``logp``.

    Sampling, the update and the KL all rebuild the law through this function so
    the ratio ``q_new / q_old`` is one when the weights have not moved.
    """
    import torch

    p = torch.softmax(logp, dim=-1)
    if weights is None or not (0.0 < eps < 1.0) or int(p.numel()) <= 1:
        return torch.log(torch.clamp(p, min=1e-12))
    w = torch.as_tensor(list(weights), dtype=p.dtype, device=p.device)
    w = torch.clamp(w, min=0.0)
    w = w / torch.clamp(w.sum(), min=1e-12)
    q = (1.0 - eps) * p + eps * w
    return torch.log(torch.clamp(q, min=1e-12))
