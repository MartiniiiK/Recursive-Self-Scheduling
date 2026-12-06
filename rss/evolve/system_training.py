"""Recover on-policy training samples from a strictly verified system rollout."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from numbers import Real

from rss.evolve.system_rollout import OpeningGrammar


SYSTEM_TOKENS = "system_tokens"


def _own_history(runner, draw_id, before):
    if not draw_id:
        return None
    row = runner.store.con.execute(
        "select round_id, actual_json, J, witness_json from draw "
        "where draw_id=? and lane='system' and training_protocol=? "
        "and exact=1 and replay_ok=1 and rss_proposed=1 and terminal='completed' "
        "and inserted=0 and moved=0 and J is not null and plan_json=actual_json",
        (draw_id, SYSTEM_TOKENS),
    ).fetchone()
    if row is None or not 0 < int(row[0]) < before:
        return None
    return json.loads(row[1]), float(row[2]), json.loads(row[3] or "{}")


def _same_actions(left, right, start: int) -> int:
    for i in range(start, min(len(left), len(right))):
        if left[i] != right[i]:
            return i
    return min(len(left), len(right))


def _finite(value) -> bool:
    return isinstance(value, Real) and math.isfinite(value)


def _timed_state(runner, witness, cut):
    if cut == 0:
        return tuple(runner.net.start), tuple(runner._roll().R0.ravel()), 0.0
    return (tuple(witness["states"][cut - 1]), tuple(witness["rs"][cut - 1]),
            float(witness["g"][cut - 1]))


def _reference_ok(runner, system, round_id, parent_score, baseline, timed_state):
    reference = system.get("reference_draw")
    cut = system.get("reference_cut")
    if reference is None and cut is None:
        return True  # Older rollouts did not store the original comparison witness.
    source = _own_history(runner, reference, round_id)
    if (source is None or not isinstance(cut, int) or not 0 <= cut < len(source[0])
            or baseline > parent_score + 1e-6):
        return False
    try:
        mark, residual, origin_clock = _timed_state(runner, source[2], cut)
    except (IndexError, KeyError, TypeError, ValueError):
        return False
    expected = timed_state[2] + source[1] - origin_clock
    return ((mark, residual) == timed_state[:2]
            and math.isclose(baseline, expected, abs_tol=1e-6, rel_tol=0.0))


def _branch_blocks(segment, n_trans):
    blocks = []
    for item in segment.get("branch_blocks") or []:
        prefix, actions = tuple(item["prefix"]), tuple(item["actions"])
        if (not actions or len(set(actions)) != len(actions)
                or any(not isinstance(t, int) or not 0 <= t < n_trans for t in prefix)
                or any(not isinstance(t, int) or not 0 <= t <= n_trans for t in actions)):
            raise ValueError("invalid branch grammar restriction")
        blocks.append((prefix, actions))
    return tuple(blocks)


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
    round_id = int(draw["round"])
    branch_group = system.get("branch_group")
    branch = None
    if not _finite(temp) or temp <= 0:
        return []
    if start or anchor.get("parent_draw"):
        parent = _own_history(runner, anchor.get("parent_draw"), round_id)
        if parent is None or parent[0][:start] != prefix or not _finite(baseline):
            return []
        changed_at = _same_actions(actual, parent[0], start)
        # An exact copy supplies no new decision even if it ties the record.
        if actual == parent[0]:
            return []
        try:
            timed_state = _timed_state(runner, witness, start)
        except (IndexError, KeyError, TypeError, ValueError):
            return []
        if not _reference_ok(runner, system, round_id, parent[1], baseline, timed_state):
            return []
        context = ("anchor", *timed_state, float(baseline))
        if branch_group:
            size = system.get("branch_length")
            if (not isinstance(branch_group, str) or not isinstance(size, int) or size <= 0
                    or start + size > len(actual)
                    or actual[start:start + size] != system.get("branch_actions")):
                return []
            try:
                end_state = _timed_state(runner, witness, start + size)
            except (IndexError, KeyError, TypeError, ValueError):
                return []
            branch = {"key": (round_id, policy_version, float(temp), branch_group, timed_state, size),
                      "actions": tuple(actual[start:start + size]), "start": start,
                      "changed": changed_at, "clock": timed_state[2],
                      "end": end_state, "state_key": system.get("state_key")}
    else:
        if baseline is not None or branch_group:
            return []
        changed_at = 0
        context = ("opening",)

    group = (round_id, policy_version, float(temp), context)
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
        try:
            blocks = _branch_blocks(segment, runner.net.n_t)
        except (KeyError, TypeError, ValueError):
            return []
        if branch and i == 0 and len(branch["actions"]) != len(plan):
            return []
        key = (marking, first, blocks)
        if key not in masks:
            grammar = runner._grammar(marking, physical=True)
            if first is not None:
                if any(action not in grammar([]) for action in first):
                    return []
            if blocks:
                grammar = OpeningGrammar(grammar, first, branch_blocks=[
                    {"prefix": list(p), "actions": list(a)} for p, a in blocks])
            elif first is not None:
                grammar = OpeningGrammar(grammar, first)
            masks[key] = grammar
        if blocks and any(t not in masks[key](plan[:j]) for j, t in enumerate(plan)):
            return []
        if branch and i == 0:
            branch["trainable"] = tuple(len(masks[key](plan[:j])) > 1 for j in range(len(plan)))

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
                "length_weighted": True,
                "system_branch": branch if not samples else None,
                "update_key": group,
            })
        start = stop
    return samples if start == len(actual) else []


def add_system_decision_credit(samples):
    """Credit the sampled part of a short decision using exact sibling completions.

    Compare sequences only if they arrive at different timed states. The credit for
    an improvement is measured against the historical completion from the same state.
    A regressing arm can receive negative contrast bounded by a rival's verified gain.
    The ordinary makespan objective stays on the entire newly generated continuation.
    """
    cohorts = defaultdict(list)
    by_proposal = defaultdict(list)
    for sample in samples:
        by_proposal[sample["unit"]].append(sample)
        branch = sample.get("system_branch")
        if branch:
            cohorts[branch["key"]].append(sample)

    details = []
    compared = 0
    credited_tokens = 0
    for contenders in cohorts.values():
        distinct = {}
        for row in sorted(contenders, key=lambda s: (s["J"], s["unit"])):
            distinct.setdefault(row["system_branch"]["actions"], row)
        arms = list(distinct.values())
        rivals = [(row, next((other for other in arms
                              if row["system_branch"]["end"] != other["system_branch"]["end"]), None))
                  for row in arms]
        if not any(other is not None for _, other in rivals):
            continue
        compared += 1
        for row, rival in rivals:
            if rival is None:
                continue
            branch = row["system_branch"]
            arrival = branch["clock"]
            delta = row["parent_J"] - row["J"]
            rival_delta = rival["parent_J"] - rival["J"]
            advantage = delta / max(1.0, row["parent_J"] - arrival)
            if delta < -1e-9:
                if rival_delta <= 1e-9:
                    continue
                rival_gain = rival_delta / max(1.0, rival["parent_J"] - arrival)
                advantage = max(advantage, -rival_gain)
            if abs(delta) <= 1e-9 or abs(advantage) <= 1e-12:
                continue
            first_difference = _same_actions(branch["actions"], rival["system_branch"]["actions"], 0)
            cut = max(first_difference, branch["changed"] - branch["start"])
            active = [float(j >= cut and available) for j, available in enumerate(branch["trainable"])]
            n_active = sum(active)
            if not n_active:
                continue
            advantage = max(-1.0, min(1.0, advantage))
            for part in by_proposal[row["unit"]]:
                part["decision_advantage"] = advantage
            row["decision_mask"] = active
            credited_tokens += int(n_active)
            details.append({"draw": row["unit"], "rival": rival["unit"], "J": row["J"],
                            "rival_J": rival["J"], "reference_J": row["parent_J"],
                            "sibling_gap": rival["J"] - row["J"],
                            "historical_delta": delta, "rival_historical_delta": rival_delta,
                            "state": branch["state_key"], "branch": list(branch["actions"]),
                            "credit_from": branch["start"] + active.index(1.0),
                            "credited_tokens": int(n_active), "advantage": advantage})
    return {"decision_credit": {"candidate_states": len(cohorts), "paired_states": compared,
                                "credited_proposals": len(details),
                                "credited_tokens": credited_tokens, "comparisons": details}}
