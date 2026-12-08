"""Recover on-policy training samples from a strictly verified system rollout."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from numbers import Real

from rss.evolve.system_rollout import OpeningGrammar
from rss.intention.dispatch_experience import dispatch_state_key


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


def _check_opportunities(runner, facts, witness, start, plan, allowed, rr, cache):
    reference_key = ("fresh_record", rr)
    if reference_key not in cache:
        cache[reference_key], = runner.store.con.execute(
            "select min(J) from system_outcome where exact=1 and round_id<?", (rr,)).fetchone()
    offsets = set()
    for fact in facts:
        k = fact["offset"]
        if not isinstance(k, int) or not 0 <= k < len(plan) or k in offsets:
            return False
        offsets.add(k)
        mark, timers, clock = _timed_state(runner, witness, start+k)
        menu = set(allowed(plan[:k]))
        if (fact["state"] != dispatch_state_key(mark, timers) or fact["target"] != cache[reference_key]
                or not math.isclose(fact["clock"], clock, abs_tol=1e-6, rel_tol=0.)
                or len(menu) < 2 or plan[k] not in menu):
            return False
        for action, remaining, draw, cut in fact["seen"]:
            source_key = ("fresh_witness", rr, draw)
            if source_key not in cache:
                cache[source_key] = _own_history(runner, draw, rr)
            source = cache[source_key]
            if not source or not 0 <= cut < len(source[0]) or action not in menu or source[0][cut] != action:
                return False
            m, r, arrival = _timed_state(runner, source[2], cut)
            if ((m, r) != (mark, timers)
                    or not math.isclose(source[1]-arrival, remaining, abs_tol=1e-6, rel_tol=0.)):
                return False
    return True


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
                "token_mask": [0.0] * copied + [1.0] * (len(plan) - copied) if copied else None,
                "training_protocol": SYSTEM_TOKENS,
                "length_weighted": True,
                "system_branch": branch if not samples else None,
                "update_key": group,
            })
            if system.get("root") and not prefix and not revision and not branch_group:
                samples[-1]["fresh_root"] = True
                samples[-1]["fresh_round"] = round_id
                samples[-1]["resource_cards"] = segment.get("resource_cards", [])
            facts = segment.get("opportunities", ())
            if facts and system.get("root") and not prefix and not revision and not branch_group:
                logps = segment.get("step_logps") or []
                if len(logps) != len(plan) or not all(map(_finite, logps)):
                    return []
                if not _check_opportunities(runner, facts, witness, start, plan, masks[key], round_id, masks):
                    return []
                samples[-1]["opportunities"] = facts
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
        ids = runner.store.prompt_ids(seg["prompt_sha"])
        if not ids:
            return None
        # This row carries completion preference only. Its missing J never ranks against a schedule.
        unit = draw["draw_id"]
        part = dict(unit=unit, draw_id=f"{unit}#completion-{cut}", start=start,
                    prompt_ids=ids, label_ids=labels, plan=plan, temperature=temp,
                    logq_old=sum(seg["step_logps"]), J=None, parent_J=None, outcome="completion_contrast",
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


def _revision_credit(con, draw, parts):
    # Only stochastic, newly sampled actions can explain a changed interval.
    intervals = list(con.execute(
        """select * from (
               select cut,stop,rival,elapsed,previous,credit from system_revision_interval
               where draw_id=? and credit>0
               union all
               select i.rival_cut,i.rival_stop,i.draw_id,i.previous,i.elapsed,
                      (i.elapsed-i.previous)/max(1.,i.previous)
               from system_revision_interval i join draw d on d.draw_id=i.rival
               where i.rival=? and d.round_id=i.round_id
           ) order by stop-cut,abs(credit),cut,rival""", (draw,draw)))
    if not intervals:
        return []
    tokens = {}
    for part in parts:
        for k, active in enumerate(part["token_mask"] or [1]*len(part["plan"])):
            if active and part.get("step_logps") and len(part["allowed"](part["plan"][:k])) > 1:
                tokens[part["start"]+k] = (part, k)
    spans, occupied = [], set()
    for start,stop,rival,elapsed,previous,adv in intervals:
        if occupied.intersection(range(start,stop)):
            continue
        active = [tokens[k] for k in range(start,stop) if k in tokens]
        if active:
            occupied.update(range(start,stop))
            spans.append((dict(draw=draw, rival=rival, start=start, stop=stop, elapsed=elapsed,
                               previous=previous, advantage=adv, sampled_choices=len(active)),active))
    for detail, active in spans:
        for part,k in active:
            values = part.setdefault("revision_weights", [0.]*len(part["plan"]))
            values[k] = detail["advantage"] / (len(active)*len(spans))
    return [detail for detail,_ in spans]


def add_system_decision_credit(samples, con):
    """Bound a verified interval's token bonus by the selection-time historical return."""

    by_draw = defaultdict(list)
    for part in samples:
        by_draw[part["unit"]].append(part)
    details = []
    revisions = []
    for draw, parts in by_draw.items():
        revisions.extend(_revision_credit(con, draw, parts))
        candidates = con.execute(
            "select * from (select facts,credit,cut,rival from system_retained_interval where draw_id=? and credit>0 "
            "union all select facts,credit,cut,rival from system_coordination where draw_id=? and credit>0 "
            "union all select facts,-loss,cut,json_extract(facts,'$.other.draw') from system_replay_loss "
            "where draw_id=?) order by (credit<0) desc,abs(credit) desc,cut,rival", (draw,draw,draw))
        for raw, credit, _, _ in candidates:
            f = json.loads(raw)
            start, stop = f["arm"]["cut"], f["arm"]["stop"]
            advantage = max(-1., min(1.,credit/max(1.,f["history"])))
            masks = []
            free_split = False
            for part in parts:
                plan = part["plan"]
                base = part["token_mask"] or [1]*len(plan)
                mask = [float(start <= part["start"]+k < stop and base[k]>0
                              and len(part["allowed"](plan[:k]))>1) for k in range(len(plan))]
                split = start - part["start"]
                if credit < 0 and 0 <= split < len(plan) and mask[split]:
                    free_split = f["other"]["action"] in part["allowed"](plan[:split])
                if any(mask):
                    masks.append((part,mask))
            if not masks:
                continue
            if credit < 0 and (not free_split or (f["terminal"] and sum(sum(m) for _,m in masks)!=1)):
                continue
            for part,mask in masks:
                part.update(decision_advantage=advantage, decision_mask=mask)
            detail = dict(draw=draw, rival=f["other"]["draw"], state=f["state"],
                                credit_from=start, credit_stop=stop, join_state=f["join_state"],
                                historical_remaining=f["history"], endpoint_lead=f["lead"],
                                retained_gain=f.get("retained",f["finish"]), advantage=advantage,
                                source=f.get("source","coordination"),
                                credited_tokens=int(sum(sum(mask) for _,mask in masks)))
            if credit < 0:
                detail.update(selection_reference=f["baseline"], reference_cut=f["reference_cut"],
                              alternate=f["other"]["action"], credited_cuts=[
                                  part["start"]+k for part,mask in masks for k,on in enumerate(mask) if on])
            details.append(detail)
            break
    return {"revision_credit": revisions, "decision_credit": {"credited_proposals":len(details),
                                "credited_tokens":sum(d["credited_tokens"] for d in details),
                                "comparisons":details}}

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
