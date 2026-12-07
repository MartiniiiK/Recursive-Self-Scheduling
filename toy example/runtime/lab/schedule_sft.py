"""Rank the model's own plans by independently verified simulated executions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass
class Example:
    prompt_ids: List[int]
    label_ids: List[int]
    plan: List[int]
    J: float
    source: str
    executed: tuple[int, ...] = ()


def bootstrap_pool(policy, net, index, prompt_ids: Sequence[int], n: int, allowed,
                   temperature: float = 0.9, batch_size: int = 32) -> List[dict]:
    """Collect original proposals and the outcome of each deterministic rollout."""
    from rsi.rollout import Roller
    from .exec import verify_trace
    from .full_schedule import as_trace, decode

    draws = policy.sample_schedule_batch([prompt_ids] * int(n), allowed, net.H, net.n_t,
                                        temperature=temperature, batch_size=batch_size)
    roller = Roller(net.name)
    out = []
    for d in draws:
        plan = [int(t) for t in d["plan"]]
        if len(plan) != net.H or any(t < 0 or t >= net.n_t for t in plan):
            out.append({**d, "plan": plan, "J": None, "outcome": "rejected", "repairs": 0,
                        "dec": None, "trace": None, "replay_ok": False,
                        "replay_errors": ["proposal does not contain a full transition order"]})
            continue
        dec = decode(net, plan, index, roller=roller)
        trace = as_trace(dec, net.name)
        errors = (verify_trace(trace, roller, timed_states=dec.rs)
                  if dec.outcome == "completed" else [])
        replay_ok = dec.outcome == "completed" and dec.J is not None and not errors
        out.append({**d, "plan": plan, "J": dec.J if replay_ok else None,
                    "outcome": dec.outcome, "repairs": dec.repairs, "dec": dec,
                    "trace": trace, "replay_ok": replay_ok, "replay_errors": errors})
    return out


def build_schedule_sft_examples(pool: Sequence[dict], net, index, *,
                                keep_best: int = 48,
                                max_repairs: int = 0) -> List[Example]:
    """Rank verified draws by makespan for the archived fixed-count protocol."""
    if keep_best < 0:
        raise ValueError("keep_best must be nonnegative")
    good = _verified_examples(pool, net, index, max_repairs=max_repairs)
    good.sort(key=lambda example: example.J)
    return good[:int(keep_best)]


def select_unique_sft_examples(pool: Sequence[dict], net, index, *,
                               keep_best: Optional[int] = None) -> tuple[List[Example], dict]:
    """Keep the faster half of distinct eligible executions for one instance."""
    if keep_best is not None and keep_best < 0:
        raise ValueError("keep_best must be nonnegative")
    eligible = _verified_examples(pool, net, index)
    distinct = {}
    for example in sorted(eligible, key=_representative_key):
        distinct.setdefault(example.executed, example)
    ranked = sorted(distinct.values(), key=lambda example: (example.J, example.executed))
    count = (len(ranked) + 1) // 2
    if keep_best is not None:
        count = min(count, keep_best)
    return ranked[:count], {"sft_eligible_draws": len(eligible),
                            "distinct_sft_eligible": len(ranked), "kept_for_sft": count}


def _representative_key(example: Example) -> tuple:
    moved = sum(proposed != actual for proposed, actual in zip(example.plan, example.executed))
    return example.J, moved, tuple(example.plan)


def _verified_examples(pool: Sequence[dict], net, index, *, max_repairs: int = 0) -> List[Example]:
    """Keep each original plan with its tokens and its verified executed order.

    Reordering is allowed by the deterministic decoder. An inserted transition changes
    the proposal's contents and makes it ineligible for self-distillation.
    """
    from rsi.rollout import Roller
    from .exec import verify_trace
    from .full_schedule import as_trace, decode

    if int(max_repairs) != 0:
        raise ValueError("self-distillation requires zero inserted transitions")
    good = []
    roller = None
    for s in pool:
        if s.get("outcome") != "completed" or s.get("J") is None:
            continue
        if int(s.get("repairs", 0)) or s.get("replay_ok") is False:
            continue
        if len(s["plan"]) != net.H or len(s["label_ids"]) != net.H:
            continue
        dec = s.get("dec")
        if not s.get("replay_ok") or dec is None:
            # Older callers can supply decoded summary rows without replay metadata.
            roller = roller or Roller(net.name)
            dec = decode(net, s["plan"], index, roller=roller)
            if verify_trace(as_trace(dec, net.name), roller, timed_states=dec.rs):
                continue
        if (dec.outcome != "completed" or dec.repairs or dec.J != s["J"]
                or len(dec.actions) != net.H):
            continue
        good.append(Example(prompt_ids=list(s["prompt_ids"]),
                            label_ids=list(s["label_ids"]),
                            plan=list(s["plan"]), J=float(s["J"]),
                            source=str(s.get("source", "self")),
                            executed=tuple(dec.actions)))
    return good


def train_examples(policy, examples: Sequence[Example], allowed, n_trans: int, *,
                   epochs: int = 3, lr: float = 1e-4, batch_size: int = 8,
                   label_ids: Optional[Sequence[int]] = None) -> dict:
    """Teacher-forced negative log-likelihood over the plan tokens."""
    import torch

    if not examples:
        return {"epochs": 0, "examples": 0, "reason": "no verified example"}
    opt = getattr(policy, "opt", None)
    if opt is None:
        return {"epochs": 0, "examples": 0, "reason": "policy has no optimizer"}
    for g in opt.param_groups:
        g["lr"] = float(lr)
    hist = []
    for _ep in range(int(epochs)):
        total, seen, steps = 0.0, 0, 0
        for s0 in range(0, len(examples), batch_size):
            chunk = list(examples[s0:s0 + batch_size])
            opt.zero_grad(set_to_none=True)
            lp = policy.score_schedule_tokens(
                [e.prompt_ids for e in chunk], [e.label_ids for e in chunk],
                allowed, n_trans, temperature=1.0, requires_grad=True,
                batch_size=len(chunk), label_ids=label_ids)
            loss = -torch.stack([x.sum() / len(e.label_ids)
                                 for e, x in zip(chunk, lp)]).mean()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(
                [p for p in policy.model.parameters() if p.requires_grad], 1.0)
            opt.step()
            steps += 1
            total += float(loss.detach()) * len(chunk)
            seen += len(chunk)
        hist.append({"epoch": len(hist) + 1, "nll": total / max(1, seen),
                     "grad_norm": float(gn), "steps": steps})
    # ``nll`` is the loss that drove the step, i.e. measured before it.  The number of
    # optimizer steps per epoch is reported because accumulating an epoch into one step
    # (the previous behaviour) made ``epochs`` a very misleading knob.
    return {"epochs": int(epochs), "examples": len(examples),
            "lr": float(lr), "batch": int(batch_size), "history": hist}
