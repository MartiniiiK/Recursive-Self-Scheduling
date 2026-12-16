"""Recover on-policy training samples from a strictly verified system rollout."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from numbers import Real

from rss.evolve.system_rollout import OpeningGrammar, token_digest


SYSTEM_TOKENS = "system_tokens"


def _own_history(runner, draw_id, before):
    if not draw_id:
        return None
    row = runner.store.con.execute(
        "select round_id, actual_json, J, witness_json from draw "
        "where draw_id=? and ((round_id>0 and lane='system' and training_protocol=? and rss_proposed=1) "
        "or (round_id=0 and lane='bootstrap' and training_protocol='self_distillation')) "
        "and exact=1 and replay_ok=1 and terminal='completed' "
        "and inserted=0 and moved=0 and J is not null and plan_json=actual_json",
        (draw_id, SYSTEM_TOKENS),
    ).fetchone()
    if row is None or not 0 <= int(row[0]) < before:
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


def _verified_prompt(runner, segment):
    sha = segment.get("prompt_sha")
    ids = runner.store.prompt_ids(sha) if sha else None
    manifest = segment.get("reference_manifest")
    if manifest and (manifest.get("prompt_sha") != sha or manifest.get("n_tokens") != len(ids or ())
                     or manifest.get("token_digest") != token_digest(ids or ())):
        raise ValueError("execution and training prompt metadata disagree")
    return ids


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
    parent = None
    if start or anchor.get("parent_draw"):
        parent = _own_history(runner, anchor.get("parent_draw"), round_id)
        try:
            timed_state = _timed_state(runner, witness, start)
        except (IndexError, KeyError, TypeError, ValueError):
            return []
        if parent is None:
            if system.get("replay_kind") != "agent_selected":
                return []
            # Only an actually executed failed suffix can witness this replay cut.
            failed = runner.store.con.execute(
                """select actual_json,json_array_length(anchor_json,'$.prefix'),
                   json_extract(anchor_json,'$.system.failed_steps') from draw where draw_id=?
                   and round_id>0 and round_id<? and lane='system' and training_protocol=?
                   and json_type(anchor_json,'$.system.failed_steps')='array'""",
                (anchor.get("parent_draw"), round_id, SYSTEM_TOKENS)).fetchone()
            if not failed:
                return []
            parent_actions = json.loads(failed[0])
            steps = json.loads(failed[2])
            offset = start - (failed[1] or 0)
            if not 0 <= offset < len(steps) or start >= len(parent_actions):
                return []
            step = steps[offset]
            if (step["action"] != parent_actions[start] or tuple(step["marking"]) != timed_state[0]
                    or tuple(step["residual"]) != timed_state[1]
                    or not math.isclose(step["clock"], timed_state[2], abs_tol=1e-6, rel_tol=0.)):
                return []
            parent_score = math.inf
        else:
            parent_actions, parent_score, _ = parent
        if parent_actions[:start] != prefix or actual == parent_actions:
            return []
        if baseline is None:
            if parent is not None or system.get("reference_draw") or system.get("reference_cut") is not None:
                return []
        else:
            if system.get("replay_kind") == "agent_selected" and not system.get("reference_draw"):
                return []
            if not _finite(baseline) or not _reference_ok(
                    runner, system, round_id, parent_score, baseline, timed_state):
                return []
        changed_at = _same_actions(actual, parent_actions, start)
        context = ("anchor", *timed_state, baseline)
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
    revision = system.get("revision")
    copies = iter((revision or {}).get("copied", ()))
    copy = next(copies, None)
    if revision and (not parent or revision["draft"] != anchor.get("parent_draw")):
        return []
    def consume_copy(cursor):
        nonlocal copy
        while copy is not None and copy["start"] == cursor:
            stop, k = copy["stop"], copy["source_cut"]
            n = stop-cursor
            if (n <= 0 or k < 0 or stop > len(actual) or k+n > len(parent_actions)
                    or actual[cursor:stop] != parent_actions[k:k+n]
                    or _timed_state(runner, witness, cursor)[:2] != _timed_state(runner, parent[2], k)[:2]
                    or _timed_state(runner, witness, stop)[:2] != _timed_state(runner, parent[2], k+n)[:2]):
                return -1
            cursor = stop
            copy = next(copies, None)
        return cursor

    for i, segment in enumerate(system.get("segments") or []):
        start = consume_copy(start)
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
        ids = _verified_prompt(runner, segment)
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

        logps = segment.get("step_logps")
        if logps is not None and (len(logps) != len(plan) or not all(map(_finite, logps))
                                  or not math.isclose(sum(logps), logq, rel_tol=1e-6, abs_tol=1e-6)):
            return []
        if system.get("proposal_mode") == "executable_fresh" and logps is None:
            return []
        active = [float(start+k >= changed_at and len(masks[key](plan[:k])) > 1)
                  for k in range(len(plan))]
        if any(active):
            samples.append({
                "draw_id": f"{draw['draw_id']}#system-{i}",
                "unit": draw["draw_id"],
                "start": start,
                "prompt_ids": ids,
                "label_ids": labels,
                "plan": plan,
                "temperature": float(temp),
                "logq_old": float(logq),
                "step_logps": segment.get("step_logps"),
                "J": float(score),
                "parent_J": baseline,
                "outcome": "completed",
                "repairs": 0,
                "allowed": masks[key],
                "token_mask": active if not all(active) else None,
                "training_protocol": SYSTEM_TOKENS,
                "length_weighted": True,
                "system_branch": branch if not samples else None,
                "update_key": group,
            })
        start = stop
    return samples if consume_copy(start) == len(actual) and copy is None else []


def _completion_sample(runner, draw, parts, contrast):
    """Recover the sampled conditional law at the observed comparison, including sibling exclusions."""
    from rss.intention.feasibility import marking_key

    cut, action, alternate, weight, source, mark = contrast
    actual, anchor = draw["actual"], draw["anchor"]
    info, prefix = anchor["system"], anchor.get("prefix") or []
    if (not len(prefix) <= cut < len(actual) or actual[cut] != action or actual != draw.get("plan")
            or actual[:len(prefix)] != prefix or draw.get("inserted") or draw.get("moved")):
        return None
    if weight < 0:
        if not info.get("physical_deadlock") or draw.get("J") is not None:
            return None
        fired = info["failed_steps"][cut-len(prefix)]
        if fired["action"] != action or marking_key(fired["marking"]) != mark:
            return None
    else:
        if not draw.get("exact") or not draw.get("replay_ok") or draw.get("terminal") != "completed":
            return None
        if marking_key(draw["witness"]["states"][cut-1] if cut else runner.net.start) != mark:
            return None
    seg = next((s for s in info["segments"] if s["start"] <= cut < s["stop"]), None)
    if seg is None or "step_logps" not in seg:
        return None
    start, stop = seg["start"], seg["stop"]
    plan = actual[start:stop]
    labels = [int(runner.labels[t]) for t in plan]
    temp = info["temperature"]
    if (labels != seg["label_ids"] or not _finite(temp) or temp <= 0 or
            len(seg["step_logps"]) != len(plan) or not all(map(_finite,seg["step_logps"]))):
        return None
    part = next((p for p in parts if p["start"] == start), None)
    k = cut - start
    if part is not None:
        if part["token_mask"] is not None and not part["token_mask"][k]:
            return None
        allowed = part["allowed"]
    else:
        allowed = OpeningGrammar(runner._grammar(tuple(seg["marking"]), physical=True),
                                 seg.get("first_actions"), seg.get("branch_blocks"))
    menu = allowed(plan[:k])
    if action not in menu or alternate not in menu:
        return None
    new = part is None
    if new:
        ids = _verified_prompt(runner, seg)
        if not ids:
            return None
        # This row carries completion preference only. Its missing J never ranks against a schedule.
        unit = draw["draw_id"]
        part = dict(unit=unit, draw_id=f"{unit}#completion-{cut}", start=start,
                    prompt_ids=ids, label_ids=labels, plan=plan, temperature=temp,
                    logq_old=sum(seg["step_logps"]), step_logps=seg["step_logps"], J=None, parent_J=None, outcome="completion_contrast",
                    repairs=0, allowed=allowed, token_mask=[float(j==k) for j in range(len(plan))],
                    training_protocol=SYSTEM_TOKENS, length_weighted=True, update_key=("completion",unit))
    part["feasibility_credit"] = (k, weight, seg["step_logps"][k])
    detail = dict(draw=draw["draw_id"], cut=cut, action=action, alternate=alternate,
                  weight=weight, marking=mark, source=source)
    return part, new, detail


def apply_feasibility_credit(runner, draws, samples, policy_version, lo, hi):
    choices = runner._system.feasibility.training_choices(lo,hi)
    parts = defaultdict(list)
    for sample in samples:
        parts[sample["unit"]].append(sample)
    details = []
    for draw in draws:
        if (draw.get("policy_id") != policy_version or draw.get("lane") != "system"
                or draw.get("training_protocol") != SYSTEM_TOKENS):
            continue
        unit = draw["draw_id"]
        for contrast in choices.get(unit, ()):
            result = _completion_sample(runner, draw, parts[unit], contrast)
            if result:
                part, new, detail = result
                if new:
                    samples.append(part)
                details.append(detail)
                break
    return {"feasibility_credit": details}


def start_choice_audit(runner, draws, version):
    """Associate each start with all its outcomes, including unpaired or failed draws.

    The final menu can be forced (a single option). In that case there is no
    sampled label or behaviour probability. Neither case creates a training unit.
    """
    cohorts = defaultdict(list)
    for draw in draws:
        system = (draw.get("anchor") or {}).get("system") or {}
        if "start_group" in system and draw.get("policy_id") == version:
            cohorts[draw["round"], system["wave"], system["start_group"]].append(draw)

    audit = []
    for (rr, wave, group), siblings in cohorts.items():
        anchor = siblings[0]["anchor"]
        system = anchor["system"]
        prefix = anchor["prefix"]
        parent = system.get("parent_draw")
        start = f"{parent}@{len(prefix)}" if parent else "root"
        choice = next((c for c in system["archive_choices"] if c.get("kind") == "start"), {})
        if choice:
            options, idx = choice["options"], choice["choice"]
            vocab = runner.policy.policy_choice_labels(len(options))
            if (choice["version"] != version or not 0 <= idx < len(options)
                    or vocab[idx] != choice["label"] or not _finite(choice["logq"])
                    or options[idx] != start):
                raise ValueError("invalid stored start menu")
        results, failures = [], []
        for draw in siblings:
            other = draw["anchor"]["system"]
            if draw["anchor"]["prefix"] != prefix or other.get("parent_draw") != parent:
                raise ValueError("siblings disagree on the executed start")
            verified = (draw["rss_proposed"] and draw["exact"] and draw["replay_ok"]
                        and draw["terminal"] == "completed" and _finite(draw["J"]))
            results.append(draw["J"] if verified else None)
            failures.append(None if verified else other.get("failure") or draw["terminal"])
        audit.append(dict(group=f"r{rr:02d}-start-{group}", wave=wave, start=start,
                          draw_ids=[d["draw_id"] for d in siblings],
                          prompt_sha=choice.get("prompt_sha"), logq=choice.get("logq"),
                          version=version, reference_J=system.get("baseline"),
                          finish_bound=system.get("target_finish_bound"),
                          outcomes=results, failures=failures))
    return audit
