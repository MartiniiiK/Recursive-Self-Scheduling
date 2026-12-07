"""Execution-grounded feedback for the existing fresh-start planning call."""
from __future__ import annotations

import json
import math
import re

import numpy as np


def initialize(con):
    con.execute("""create table if not exists system_plan_example (
        round_id integer, trigger integer, operation integer, facts text not null,
        primary key(round_id, trigger, operation))""")
    con.execute("""create table if not exists system_plan_trial (
        draw_id text primary key, round_id integer, example_round integer,
        trigger integer, operation integer, decision text, threshold real,
        plan text, outcome text, timing text, J real, root_reference real)""")
    con.execute("create index if not exists plan_trial_pair on system_plan_trial "
                "(trigger,operation,round_id)")


def advance_handoff(event, pair, action, before, after, step, clock, origin):
    trigger, op = pair
    if event is None:
        if action == trigger and not before[op] and after[op]:
            return dict(step=step, clock=clock, elapsed=clock - origin, outcome="enabled")
    elif event["outcome"] == "enabled":
        if action == op:
            event.update(outcome="started", lag=clock - event["clock"], start_step=step)
        elif not after[op]:
            event.update(outcome="displaced", lost_step=step)
    return event


def _events(net, witness, cut, pair=None):
    """First observed enabling of each pair and its uninterrupted opportunity to start.

    A displaced operation may start elsewhere later. Only its first enabled
    interval after the trigger tests this particular handoff.
    """
    productive = np.any(net.plus[np.asarray(net.op_time) > 0] > 0, axis=0)
    actions, clocks = witness.actions, witness.g
    start_clock = clocks[cut - 1] if cut else 0.0
    before = net.enabled(witness.states[cut - 1] if cut else net.start)
    events, pending = {}, set()
    for i in range(cut, len(actions)):
        action, clock = int(actions[i]), float(clocks[i])
        after = net.enabled(witness.states[i])
        if pair is None or action == pair[0]:
            for op in np.flatnonzero(after & ~before & productive):
                key = (action, int(op))
                if key not in events and (pair is None or key == pair):
                    pending.add(key)
        for key in tuple(pending):
            event = advance_handoff(events.get(key), key, action, before, after, i + 1, clock, start_clock)
            events[key] = event
            if event["outcome"] != "enabled":
                pending.remove(key)
        before = after
    for key in pending:
        events[key]["outcome"] = "unused"
    return events


def _timing(event):
    if event is None:
        return "condition absent"
    lag = event.get("lag")
    outcome = f"started after {lag:g}" if lag is not None else event["outcome"]
    return f"enabled at +{event['elapsed']:g}, {outcome}"


def remember_examples(con, net, rr, contrasts, witnesses):
    """Distill observations only from verified suffixes compared at one timed state."""
    cache, saved = {}, set()
    for state, slow, fast in contrasts:
        observations = []
        for arm in (slow, fast):
            key = arm.draw, arm.cut
            if key not in cache:
                cache[key] = _events(net, witnesses[arm.draw], arm.cut)
            observations.append(cache[key])
        left, right = observations
        choices = []
        for pair in (left.keys() & right.keys()) - saved:
            a, b = left[pair], right[pair]
            # Compare actual starts or a start against a displaced/unused opportunity.
            if a.get("lag") == b.get("lag"):
                continue
            choices.append((int("lag" in a and "lag" in b),
                            abs(a.get("lag", 0) - b.get("lag", 0)), pair))
        if not choices:
            continue
        pair = max(choices)[-1]
        trigger, op = pair
        released = [int(p) for p in net.resource_places if net.delta[p, trigger] > 0]
        started = [f"p{p} ({net.op_time[p]:g} time)" for p in net.job_places
                   if net.plus[p, op] and net.op_time[p] > 0]
        facts = {"state": state, "released": released, "started": started}
        for name, arm, obs in (("slow", slow, left), ("fast", fast, right)):
            facts[name] = dict(draw=arm.draw, cut=arm.cut, remaining=arm.remaining,
                               handoff=obs[pair])
        con.execute("insert or replace into system_plan_example values (?,?,?,?)",
                    (rr, *pair, json.dumps(facts)))
        saved.add(pair)
        if len(saved) == 4:
            break


def planning_examples(con, rr):
    # Rotate current evidence and previously attempted judgements. Every planning
    # prompt gets at most one contrast, always from a completed earlier round.
    newest = con.execute("select round_id,trigger,operation,facts from system_plan_example "
                         "where round_id<? order by round_id desc,trigger,operation limit 4",
                         (rr,)).fetchall()
    reused = con.execute("""select e.round_id,e.trigger,e.operation,e.facts
        from system_plan_trial t join system_plan_example e on e.round_id=t.example_round
        and e.trigger=t.trigger and e.operation=t.operation
        where t.round_id<? and t.decision in ('within','atleast') and t.J is not null
        order by t.round_id desc,t.draw_id limit 4""", (rr,)).fetchall()
    cards = {}
    for row in [*newest, *reused]:
        source, trigger, op, raw = row
        if (trigger, op) in cards:
            continue
        facts = json.loads(raw)
        text = [f"At a shared past state, T{trigger} made processing start T{op} legal."]
        if facts["released"]:
            text.append("Capacity released: " + ", ".join(f"p{p}" for p in facts["released"]) + ".")
        text.append("Work started by the follow-up: " + ", ".join(facts["started"]) + ".")
        for name in ("fast", "slow"):
            arm = facts[name]
            text.append(f"{arm['draw']}: {_timing(arm['handoff'])}; "
                        f"remaining makespan {arm['remaining']:g}.")
        # Carry forward both a met judgement and a counterexample if present.
        feedback = []
        for clause, preference in (
                ("outcome='met'", "case when J<=root_reference then 0 else 1 end"),
                ("(outcome<>'met' or J>root_reference)",
                 "case when outcome='met' and J>root_reference then 0 "
                 "when outcome in ('missed','displaced') then 1 else 2 end")):
            trial = con.execute("select draw_id,plan,outcome,timing,J,root_reference from system_plan_trial "
                                "where trigger=? and operation=? and round_id<? and "
                                "draw_id<>? and decision in ('within','atleast') and " + clause +
                                " order by " + preference + ", round_id desc, draw_id desc limit 1",
                                (trigger, op, rr, feedback[0] if feedback else "")).fetchone()
            if trial:
                draw, plan, outcome, timing, cost, reference = trial
                result = f"finish {cost:g}" if cost is not None else "no verified finish"
                if cost is not None and reference is not None:
                    result += f" vs previous same-portfolio median {reference:g}"
                feedback.append(draw)
                measured = f"{_timing(json.loads(timing))}, " if cost is not None else ""
                text.append(f"Past plan {draw}: {plan[:180]}. Observed {outcome}, {measured}{result}.")
        cards[trigger, op] = dict(source=source, trigger=trigger, operation=op,
                                  feedback=feedback, text=" ".join(text))
    return list(cards.values())


def read_judgement(plan):
    match = re.match(r"^\s*[*`]*(WITHIN|ATLEAST)\s+(\d+(?:\.\d+)?)\s*[*`]*\s*\|\s*(\S.*)",
                     plan, re.I)
    if match and math.isfinite(float(match[2])):
        return match[1].lower(), float(match[2])
    if re.match(r"^\s*[*`]*PASS[*`]*\s*\|\s*\S", plan, re.I):
        return "pass", None
    return "unparsed", None


def record_trial(con, net, rr, row):
    info = row["system"]
    card = info.get("plan_example")
    if not card:
        return
    decision, threshold = read_judgement(info["scheduling_plan"])
    pair = card["trigger"], card["operation"]
    verified = (row.get("exact") and row.get("replay_ok") and row.get("outcome") == "completed"
                and row.get("J") is not None and row.get("witness") is not None)
    event = _events(net, row["witness"], 0, pair).get(pair) if verified else None
    outcome = event["outcome"] if event else ("absent" if verified else "unverified")
    if outcome == "started" and threshold is not None:
        met = event["lag"] <= threshold if decision == "within" else event["lag"] >= threshold
        outcome = "met" if met else "missed"
    con.execute("insert or replace into system_plan_trial values (?,?,?,?,?,?,?,?,?,?,?,?)",
                (row["draw_id"], rr, card["source"], *pair, decision, threshold,
                 info["scheduling_plan"], outcome, json.dumps(event), row["J"] if verified else None,
                 card.get("root_reference")))
