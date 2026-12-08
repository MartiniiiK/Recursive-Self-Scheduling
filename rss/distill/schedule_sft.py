"""Whole-plan self-distillation from proposals verified by timed Petri net execution."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class Example:
    prompt_ids: List[int]
    label_ids: List[int]
    plan: List[int]
    J: float
    source: str


def bootstrap_pool(policy, net, index, prompt_ids: Sequence[int], n: int, allowed,
                   temperature: float = 0.9, batch_size: int = 32,
                   label_ids: Optional[Sequence[int]] = None,
                   stop_label: Optional[int] = None) -> List[dict]:
    """Draw and execute plans, retaining both the proposal and its firing order."""
    from rss.core.full_schedule import decode
    from rss.policy.batching import bounded_forward

    cap = int(net.H_bound) + int(stop_label is not None)
    stop = {} if stop_label is None else {"stop_label": int(stop_label)}
    def generate(chunk):
        return policy.sample_schedule_batch(chunk, allowed, cap, net.n_t,
                                            temperature=temperature, batch_size=len(chunk),
                                            label_ids=label_ids, **stop)

    draws = bounded_forward([prompt_ids] * int(n), batch_size, generate)
    out = []
    for d in draws:
        if any(int(t) < 0 for t in d["plan"]):
            continue
        dec = decode(net, d["plan"], index)
        out.append({"prompt_ids": d["prompt_ids"], "label_ids": d["label_ids"],
                    "plan": list(d["plan"]), "actual": dec.actions, "J": dec.J,
                    "outcome": dec.outcome,
                    "repairs": dec.repairs})
    return out


def build_schedule_sft_examples(pool: Sequence[dict], net, index, *,
                                keep_best: int = 48,
                                max_repairs: int = 0) -> List[Example]:
    """Turn verified draws into SFT targets.

    Keep the emitted label IDs for teacher forcing and the verified firing order
    for replay. A legal reordering may give these two sequences different orders.
    With max_repairs=0, an execution containing an inserted firing is ineligible.
    """
    from rss.core.full_schedule import decode

    good = []
    for s in pool:
        if s.get("outcome") != "completed" or s.get("J") is None:
            continue
        if int(s.get("repairs", 0)) > int(max_repairs):
            continue
        dec = decode(net, s["plan"], index)
        if dec.outcome != "completed" or dec.J != s["J"]:
            continue                      # round trip failed; never train on it
        good.append(Example(prompt_ids=list(s["prompt_ids"]),
                            label_ids=list(s["label_ids"]),
                            plan=list(dec.actions), J=float(s["J"]),
                            source=str(s.get("source", "self"))))
    good.sort(key=lambda e: e.J)
    return good[:int(keep_best)]


def select_sft_examples(pool: Sequence[dict], net, index, *, max_repairs: int = 0,
                        fraction: float = 0.5, cap: Optional[int] = None):
    """Deduplicate on the realised firing order, then keep the faster half.

    ``build_schedule_sft_examples`` truncates to ``keep_best`` *before* looking at
    duplicates, so on a pool where many samples decode to the same schedule it fills the
    quota with repeats and drops genuinely different ones.  This helper does the order the
    plan requires: filter to complete and repair-free, key on the realised order
    (``dec.actions``), prefer the representative that needed fewer repairs, sort by
    makespan, and keep ``ceil(fraction * unique)``.

    The training target stays the model's original tokens -- the realised order is only the
    de-duplication key and the selection order.
    """
    from rss.core.full_schedule import decode

    best: Dict[tuple, tuple] = {}
    for s in pool:
        if s.get("outcome") != "completed" or s.get("J") is None:
            continue
        if int(s.get("repairs", 0)) > int(max_repairs):
            continue
        dec = decode(net, s["plan"], index)
        if dec.outcome != "completed" or dec.J != s["J"]:
            continue
        key = tuple(int(t) for t in dec.actions)
        rank = (int(s.get("repairs", 0)), float(s["J"]))
        prev = best.get(key)
        if prev is None or rank < prev[0]:
            best[key] = (rank, s, dec)
    unique = sorted(best.values(), key=lambda item: (item[0][1], item[0][0]))
    keep = int(math.ceil(len(unique) * float(fraction))) if unique else 0
    out = [Example(prompt_ids=list(s["prompt_ids"]), label_ids=list(s["label_ids"]),
                   plan=list(dec.actions), J=float(s["J"]),
                   source=str(s.get("source", "self")))
           for _rank, s, dec in unique[:max(0, keep)]]
    if cap is not None:
        out = out[:int(cap)]
    info = {"pool": len(pool),
            "eligible": sum(1 for s in pool if s.get("outcome") == "completed"
                            and s.get("J") is not None
                            and int(s.get("repairs", 0)) <= int(max_repairs)),
            "unique_orders": len(unique), "kept": len(out),
            "fraction": float(fraction),
            "J_best": (float(unique[0][0][1]) if unique else None),
            "J_kept_worst": (out[-1].J if out else None)}
    return out, info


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
                batch_size=len(chunk), label_ids=label_ids, return_tokens=True)
            loss = -torch.stack([x.mean() for x in lp]).sum() / len(chunk)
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
