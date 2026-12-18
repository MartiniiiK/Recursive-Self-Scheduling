"""Recover on-policy training samples from a strictly verified system rollout."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from numbers import Real

import numpy as np

from rss.core.siphon import MASK_MODE, siphon_guard
from rss.evolve.system_rollout import OpeningGrammar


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
    if "_failed_at" in witness:
        step = witness["_failed_at"][cut]
        return tuple(step["marking"]), tuple(step["residual"]), float(step["clock"])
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


def _turn_trace(runner, draw, anchor, system, start, actual):
    """Read executed cuts without running another simulation or inventing a failure cost."""
    failed = draw["J"] is None
    if failed:
        if (draw["terminal"] != "rejected" or draw.get("exact") or draw.get("replay_ok")
                or not system.get("physical_deadlock") or system.get("failure") != "physical deadlock"):
            return None
        steps = system["failed_steps"]
        if len(steps) != len(actual) - start or not steps:
            return None
        # Failed proposals store pre-firing states starting at the replay cut.
        # Do not backfill any fictitious data for the inherited prefix.
        cuts = dict(enumerate(steps, start))
        cuts[len(actual)] = system["failure_end"]
        witness = {"_failed_at": cuts}
        if system["partial_suffix"] != [[s["action"], s["delta"]] for s in steps]:
            return None
    else:
        witness = draw["witness"]
        if (system.get("failure") or system.get("physical_deadlock")
                or witness["actions"] != actual or witness["plan"] != actual
                or witness["outcome"] != "completed" or witness["J"] != draw["J"]
                or any(len(witness[name]) != len(actual) for name in ("states", "rs", "g", "deltas"))):
            return None

    net = runner.net
    shape = runner._roll().R0.shape
    marking = tuple(anchor["marking"])
    residual = tuple(anchor["residual"])
    clock = anchor["clock"]
    if (anchor["depth"] != start or anchor["stop_label"] != runner.stop_label
            or (marking, residual, clock) != _timed_state(runner, witness, start)):
        return None
    for i in range(start, len(actual) + 1):
        timers = np.asarray(residual, dtype=float).reshape(shape)
        if not _finite(clock) or clock < 0 or not np.isfinite(timers).all() or np.any(timers < 0):
            return None
        enabled = net.enabled(marking)
        if i == len(actual):
            at_goal = runner._roll().pn.is_goal(np.asarray(marking, dtype=np.int64), timers)
            if failed:
                return witness if not enabled.any() and not at_goal else None
            return witness if at_goal and clock == draw["J"] else None
        action = actual[i]
        if not enabled[action]:
            return None
        if failed:
            step = cuts[i]
            if step["action"] != action or step["legal"] != np.flatnonzero(enabled).tolist():
                return None
            delta = step["delta"]
        else:
            delta = witness["deltas"][i]
        after, residual, arrival = _timed_state(runner, witness, i + 1)
        # Token clocks are non-increasing within each place. Firing waits for
        # the earliest input token in each timed place, then for all inputs.
        inputs = np.flatnonzero((net.minus[:, action] > 0) & (net.op_time > 0))
        wait = max((timers[p, marking[p] - 1] for p in inputs if marking[p] <= shape[1]), default=0.)
        if (net.fire(marking, action) != after or not _finite(delta) or delta < 0
                or not math.isclose(wait, delta, abs_tol=1e-6, rel_tol=0.)
                or not math.isclose(clock + delta, arrival, abs_tol=1e-6, rel_tol=0.)):
            return None
        marking, clock = after, arrival


def _turn_prompt(store, sha):
    row = store.con.execute("select kind,text,n_tokens,ids_json from prompt where sha=?", (sha,)).fetchone()
    if not row or row[0] != "system_segment" or not row[3]:
        return None
    ids = json.loads(row[3])
    expected = hashlib.sha256((row[0] + "\x00" + row[1]).encode()).hexdigest()
    if (sha != expected or not isinstance(ids, list) or len(ids) != row[2]
            or any(type(x) is not int or x < 0 for x in ids)):
        return None
    return ids


def turn_samples(runner, draw: dict, policy_version: str, mask_cache=None) -> list[dict]:
    """One Turn per executed generation segment containing a genuine policy choice.

    Retain the full sampled context for scoring. Only the offered menu at each
    firing determines autonomy. A match with the draft, including a duplicate
    schedule, is still a sample. Inherited prefixes and explicit copies never are.
    """
    try:
        return _system_samples(runner, draw, policy_version, mask_cache, turns=True)
    except (IndexError, KeyError, TypeError, ValueError, OverflowError):
        # Fail closed on a malformed ledger entry. Never return partial credit.
        return []


def system_samples(runner, draw: dict, policy_version: str, mask_cache=None) -> list[dict]:
    return _system_samples(runner, draw, policy_version, mask_cache, turns=False)


def _system_samples(runner, draw, policy_version, mask_cache, *, turns):
    """Reconstruct the actual conditional distributions sampled in each chunk.

    The segments share a unit, so the verified makespan is counted once even
    when several timed-state prompts were needed. A preserved parent prefix
    never enters the loss. In the legacy path, if a sampled prefix replayed the
    parent's decisions, only the actions at and after the change get task
    credit. Behaviour probabilities still describe the complete sampled chunk.
    """
    actual, score = draw.get("actual") or [], draw.get("J")
    deadlock = turns and score is None
    if (
        draw.get("lane") != "system" or draw.get("training_protocol") != SYSTEM_TOKENS
        or draw.get("policy_id") != policy_version
        or (not deadlock and (draw.get("terminal") != "completed" or not draw.get("exact")
                              or not draw.get("replay_ok") or not draw.get("rss_proposed")
                              or not _finite(score)))
        or draw.get("inserted") or draw.get("moved")
        or not actual or actual != draw.get("plan")
    ):
        return []

    anchor = draw.get("anchor") or {}
    prefix = list(anchor.get("prefix") or [])
    start = len(prefix)
    if actual[:start] != prefix:
        return []
    if any(not isinstance(action, int) or not 0 <= action < runner.net.n_t for action in actual):
        return []

    system = anchor.get("system") or {}
    witness = draw.get("witness") or {}
    if turns:
        witness = _turn_trace(runner, draw, anchor, system, start, actual)
        segments = system["segments"]
        if (not witness or not segments or draw["context_sha"] != segments[0]["prompt_sha"]
                or draw["label_ids"] != [label for s in segments for label in s["label_ids"]]
                or not math.isclose(sum(s["logq"] for s in segments), draw["logq"],
                                    rel_tol=1e-6, abs_tol=1e-6)):
            return []
    elif len(witness.get("states") or []) != len(actual) or witness.get("actions") != actual:
        return []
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
        if parent_actions[:start] != prefix or (not turns and actual == parent_actions):
            return []
        if turns:
            if parent and _timed_state(runner, parent[2], start) != timed_state:
                return []
        elif baseline is None:
            if parent is not None or system.get("reference_draw") or system.get("reference_cut") is not None:
                return []
        else:
            if system.get("replay_kind") == "agent_selected" and not system.get("reference_draw"):
                return []
            if not _finite(baseline) or not _reference_ok(
                    runner, system, round_id, parent_score, baseline, timed_state):
                return []
        changed_at = start if turns else _same_actions(actual, parent_actions, start)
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
    # Old archives used physical menus in *both* waves. Require explicit
    # support metadata throughout a guarded draw to avoid crediting it under
    # a different behaviour law, including when the current menu is unchanged.
    modes = {seg.get("mask_mode") for seg in system.get("segments") or ()}
    guard = None
    if modes == {MASK_MODE} and system.get("wave") == 2:
        guard = siphon_guard(runner.net)
    elif modes != {None} or any("siphon_checks" in seg or "excluded_mass" in seg
                              for seg in system.get("segments") or ()):
        return []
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
        if turns:
            expected_marking, pre_residual, pre_clock = _timed_state(runner, witness, start)
        else:
            expected_marking = witness["states"][start - 1] if start else runner.net.start
        if marking != tuple(expected_marking):
            return []
        plan = actual[start:stop]
        labels = [int(runner.labels[t]) for t in plan]
        if labels != segment.get("label_ids"):
            return []
        prompt_sha = segment.get("prompt_sha")
        ids = (_turn_prompt(runner.store, prompt_sha) if turns else
               runner.store.prompt_ids(prompt_sha) if prompt_sha else None)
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
        if guard is not None and (blocks or first is not None):
            return []
        key = (marking, first, blocks, guard)
        if key not in masks:
            grammar = runner._grammar(marking, physical=True)
            if first is not None:
                if any(action not in grammar([]) for action in first):
                    return []
            if guard is not None:
                grammar = OpeningGrammar(grammar, guard=guard, marking=marking)
            elif blocks:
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
        if (turns or system.get("proposal_mode") == "executable_fresh") and logps is None:
            return []
        menus = [masks[key](plan[:k]) for k in range(len(plan))]
        if guard is not None:
            checks = [masks[key].siphon_check(plan[:k]) for k in range(len(plan))]
            if checks != segment.get("siphon_checks"):
                return []
            mass = segment.get("excluded_mass")
            if mass is not None and (len(mass) != len(plan) or any(
                    not _finite(x) or not 0 <= x <= 1 or (x > 1e-6 and check["physical"] == menu)
                    for x, check, menu in zip(mass, checks, menus))):
                return []
        if turns or guard is not None:
            offered = segment["offered_menus"]
            if logps is None or len(offered) != len(plan):
                return []
            for action, menu, recorded, lp in zip(plan, menus, offered, logps):
                if (action not in menu or sorted(menu) != sorted(recorded) or lp > 1e-6
                        or (len(menu) == 1 and abs(lp) > 1e-6)):
                    return []
        active = [float(start+k >= changed_at and len(menu) > 1) for k, menu in enumerate(menus)]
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
                "J": None if deadlock else float(score),
                "parent_J": baseline,
                "outcome": "physical_deadlock" if deadlock else "completed",
                "repairs": 0,
                "allowed": masks[key],
                "token_mask": active if not all(active) else None,
                "training_protocol": SYSTEM_TOKENS,
                "length_weighted": True,
                "system_branch": branch if not samples else None,
                "update_key": group,
            })
            if turns:
                timers = np.asarray(pre_residual).reshape(runner._roll().R0.shape)
                busy = np.count_nonzero(timers[runner.net.job_places] > 0)
                samples[-1].update(turn_index=i, prompt_sha=prompt_sha,
                                   pre_features=(1., start, pre_clock, int(runner.net.enabled(marking).sum()),
                                                 int(busy)))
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
        mode = seg.get("mask_mode")
        if mode is not None and (mode != MASK_MODE or info.get("wave") != 2):
            return None
        allowed = OpeningGrammar(runner._grammar(tuple(seg["marking"]), physical=True),
                                 seg.get("first_actions"), seg.get("branch_blocks"),
                                 guard=siphon_guard(runner.net) if mode else None, marking=seg["marking"])
    menu = allowed(plan[:k])
    if action not in menu or alternate not in menu:
        return None
    new = part is None
    if new:
        ids = runner.store.prompt_ids(seg["prompt_sha"])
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


def start_choice_samples(runner, draws, version):
    """One sampled final commitment per sibling cohort. Compare outcomes only within its wave."""
    from collections import defaultdict
    cohorts = defaultdict(lambda: defaultdict(list))
    for draw in draws:
        system = (draw.get("anchor") or {}).get("system") or {}
        if "start_group" in system and draw.get("policy_id") == version:
            cohorts[draw["round"], system["wave"]][system["start_group"]].append(draw)
    samples, audit = [], []
    for (rr, wave), groups in cohorts.items():
        decisions = []
        for group, siblings in groups.items():
            first = siblings[0]
            system = first["anchor"]["system"]
            choice = next((x for x in system["archive_choices"] if x.get("kind") == "start"), None)
            if not choice or choice["version"] != version:
                continue
            options, idx = choice["options"], choice["choice"]
            vocab = runner.policy.policy_choice_labels(len(options))
            if not 0 <= idx < len(options) or vocab[idx] != choice["label"] or not math.isfinite(choice["logq"]):
                raise ValueError("invalid stored start menu")
            prefix = tuple(first["anchor"]["prefix"])
            expected = f"{system['parent_draw']}@{len(prefix)}" if system.get("parent_draw") else "root"
            if options[idx] != expected or any(tuple(d["anchor"]["prefix"]) != prefix for d in siblings):
                raise ValueError("executed prefix disagrees with the recorded start")
            if any(not ((d["rss_proposed"] and d["exact"] and d["replay_ok"] and d["J"] is not None)
                        or d["anchor"]["system"].get("physical_deadlock")) for d in siblings):
                continue  # Incomplete telemetry cannot establish a dispatch outcome.
            # Unverified runs carry completion information but no synthetic makespan.
            results = [d["J"] if d["rss_proposed"] and d["exact"] and d["replay_ok"] else None for d in siblings]
            decisions.append((group, prefix, results, choice, vocab))
        for group, prefix, results, choice, vocab in decisions:
            peers = [ys for g, p, ys, _, _ in decisions if p != prefix and len(ys) == len(results)]
            if not peers:
                continue
            margins = []
            for ys in peers:
                for x in results:
                    for y in ys:
                        if x is None or y is None:
                            margins.append(float(x is not None) - float(y is not None))
                        else:
                            margins.append((y - x) / max(1., x, y))
            advantage = 0.1 * sum(margins) / len(margins)
            if abs(advantage) < 1e-12:
                continue
            idx = choice["choice"]
            ident = f"r{rr:02d}-start-{group}"
            samples.append(dict(draw_id=ident, unit=ident, prompt_ids=runner.store.prompt_ids(choice["prompt_sha"]),
                                label_ids=[vocab[idx]], plan=[idx], menu_vocab=vocab,
                                temperature=choice["temperature"], logq_old=choice["logq"],
                                allowed=lambda prefix, n=len(vocab): range(n),
                                J=None, outcome="start_choice", training_protocol="start_choice",
                                parent_J=None, start_advantage=advantage,
                                update_key=("start", rr, wave)))
            audit.append(dict(group=ident, start=choice["options"][idx], outcomes=results,
                              other_groups=len(peers), advantage=advantage))
    return samples, audit
