"""Recover on-policy training samples from a strictly verified system rollout."""

from __future__ import annotations

import json
import math
from numbers import Real
from typing import Optional

from rss.evolve.system_rollout import OpeningGrammar


SYSTEM_TOKENS = "system_tokens"


def _own_parent(runner, draw: dict, prefix: list[int]) -> Optional[list[int]]:
    parent_id = (draw.get("anchor") or {}).get("parent_draw")
    if not parent_id:
        return None
    row = runner.store.con.execute(
        "select round_id, actual_json from draw "
        "where draw_id=? and lane='system' and training_protocol=? "
        "and exact=1 and replay_ok=1 and rss_proposed=1 and terminal='completed' "
        "and inserted=0 and moved=0 and J is not null and plan_json=actual_json",
        (parent_id, SYSTEM_TOKENS),
    ).fetchone()
    if row is None or not 0 < int(row[0]) < int(draw["round"]):
        return None
    actions = json.loads(row[1])
    return actions if actions[:len(prefix)] == prefix else None


def _same_actions(left, right, start: int) -> int:
    for i in range(start, min(len(left), len(right))):
        if left[i] != right[i]:
            return i
    return min(len(left), len(right))


def _finite(value) -> bool:
    return isinstance(value, Real) and math.isfinite(value)


def system_samples(runner, draw: dict, policy_version: str, mask_cache=None) -> list[dict]:
    """Reconstruct the actual conditional distributions sampled in each chunk.

    The segments share a unit, so the verified makespan is counted once even
    when several timed-state prompts were needed. A preserved parent prefix
    never enters the loss. If a policy-sampled prefix merely replayed the
    parent's decisions, only the actions at and after the change get task
    credit. Behaviour probabilities still describe the complete sampled chunk.
    """
    actual, score = draw.get("actual") or [], draw.get("J")
    if (
        draw.get("lane") != "system" or draw.get("training_protocol") != SYSTEM_TOKENS
        or draw.get("policy_id") != policy_version or draw.get("terminal") != "completed"
        or not draw.get("exact") or not draw.get("replay_ok") or not draw.get("rss_proposed")
        or draw.get("inserted") or draw.get("moved") or not _finite(score)
        or not actual or actual != draw.get("plan")
    ):
        return []

    anchor = draw.get("anchor") or {}
    prefix = list(anchor.get("prefix") or [])
    start = len(prefix)
    witness = draw.get("witness") or {}
    states = witness.get("states") or []
    if (actual[:start] != prefix or len(states) != len(actual)
            or witness.get("actions") != actual):
        return []
    if any(not isinstance(action, int) or not 0 <= action < runner.net.n_t for action in actual):
        return []

    system = anchor.get("system") or {}
    temp = system.get("temperature", draw.get("temperature"))
    baseline = draw.get("parent_J")
    if not _finite(temp) or temp <= 0:
        return []
    if start or anchor.get("parent_draw"):
        parent = _own_parent(runner, draw, prefix)
        if parent is None or not _finite(baseline):
            return []
        changed_at = _same_actions(actual, parent, start)
        # An exact copy supplies no new decision even if it ties the record.
        if actual == parent:
            return []
        if start:
            mark = tuple(states[start - 1])
            residual = tuple(witness["rs"][start - 1])
            elapsed = float(witness["g"][start - 1])
        else:
            mark, residual, elapsed = (), (), 0.0
        context = ("anchor", mark, residual, elapsed, float(baseline))
    else:
        if baseline is not None:
            return []
        changed_at = 0
        context = ("opening",)

    group = (int(draw["round"]), policy_version, float(temp), context)
    samples = []
    masks = {} if mask_cache is None else mask_cache
    for i, segment in enumerate(system.get("segments") or []):
        stop = segment.get("stop")
        logq = segment.get("logq")
        if segment.get("start") != start or not isinstance(stop, int) or not start < stop <= len(actual):
            return []
        if not _finite(logq):
            return []
        marking = tuple(segment.get("marking") or [])
        expected_marking = states[start - 1] if start else runner.net.start
        if marking != tuple(expected_marking):
            return []
        plan = actual[start:stop]
        labels = [int(runner.labels[t]) for t in plan]
        if labels != segment.get("label_ids"):
            return []
        prompt_sha = segment.get("prompt_sha")
        ids = runner.store.prompt_ids(prompt_sha) if prompt_sha else None
        if not ids:
            return []

        first = segment.get("first_actions")
        if first is not None:
            first = tuple(first)
            if len(first) < 2 or len(set(first)) != len(first) or plan[0] not in first:
                return []
        key = (marking, first)
        if key not in masks:
            grammar = runner._grammar(marking, physical=True)
            if first is not None:
                if any(action not in grammar([]) for action in first):
                    return []
                grammar = OpeningGrammar(grammar, first)
            masks[key] = grammar

        if stop > changed_at:
            copied = max(0, changed_at - start)
            samples.append({
                "draw_id": f"{draw['draw_id']}#system-{i}",
                "unit": draw["draw_id"],
                "prompt_ids": ids,
                "label_ids": labels,
                "plan": plan,
                "temperature": float(temp),
                "logq_old": float(logq),
                "J": float(score),
                "parent_J": baseline,
                "outcome": "completed",
                "repairs": 0,
                "allowed": masks[key],
                "token_mask": [0.0] * copied + [1.0] * (len(plan) - copied) if copied else None,
                "training_protocol": SYSTEM_TOKENS,
                "update_key": group,
            })
        start = stop
    return samples if start == len(actual) else []
