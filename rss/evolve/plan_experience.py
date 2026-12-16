"""Propose resource-conditioned decisions from verified same-state continuations."""
from __future__ import annotations

import hashlib
import json
import re

from rss.evolve.coordination import POLICIES, EPS, clause_keys


def initialize(con):
    from rss.evolve import retained_intervals
    retained_intervals.initialize(con)
    con.execute(
        """create table if not exists system_coordination (
        round_id integer, draw_id text, cut integer, rival text, rival_cut integer,
        state_key text, lead real, finish real, credit real, facts text not null,
        primary key(round_id,draw_id,cut,rival,rival_cut))"""
    )
    con.execute("create index if not exists coordination_draw on system_coordination(draw_id,credit)")
    con.execute(
        """create table if not exists system_coordination_support (
        round_id integer, guard text, state_key text, success integer, failure integer, detail text,
        primary key(round_id,guard,state_key))"""
    )
    con.execute(
        """create table if not exists system_coordination_junction (
        round_id integer, draw_id text, cut integer, rival text, state_key text,
        lead real, terminal integer, primary key(round_id,draw_id,rival))"""
    )
    # New tables keep archived timing-only trials readable without promoting them to rules.
    con.execute(
        """create table if not exists system_resource_contrast (
        round_id integer, state_key text, facts text not null, primary key(round_id,state_key))"""
    )
    con.execute(
        """create table if not exists system_resource_proposal (
        draw_id text primary key, round_id integer, source_round integer, state_key text,
        plan text, verdict text, rule text)"""
    )
    con.execute(
        """create table if not exists system_resource_use (
        draw_id text, cut integer, round_id integer, author text, state_key text,
        chosen integer, followed integer, remaining real, primary key(draw_id,cut))"""
    )


def planning_examples(con, rr):
    return [
        dict(source=r, state=s, facts=json.loads(raw))
        for r, s, raw in con.execute(
            "select round_id,state_key,facts from system_resource_contrast where round_id<? "
            "and json_type(facts,'$.effects')='array' order by round_id desc,state_key limit 8",
            (rr,),
        )
    ]


def proposal_menu(card):
    """Each selectable clause has a measured source binding. None denotes PASS."""
    clauses = {clause for e in card["facts"]["effects"] if e["effect"] > EPS for clause in clause_keys(e)}
    # Make letter preferences independent of a particular rule or PASS. Persisted
    # cards regenerate the same ordering across processes and on checkpoint resume.
    def order(clause):
        key = json.dumps([card["source"], card["state"], clause], separators=(",", ":"))
        return hashlib.sha256(key.encode()).digest()

    return sorted([None, *clauses], key=order)


def clause_text(clause):
    if clause is None:
        return "PASS"
    guard, condition, abort = clause
    when = guard + (" AND " + condition if condition else "")
    return f"WHEN {when} AIM {POLICIES[guard][0]} ABORT {abort}"


def select_programs(policy, encoded, menus, temperature, batch):
    size = max(map(len,menus))
    masks = [lambda prefix, n=len(menu): range(n) for menu in menus]
    draws = policy.sample_schedule_batch(encoded,masks,1,size,temperature=temperature,
                                         batch_size=batch,label_ids=policy.policy_choice_labels(size))
    if len(draws)!=len(menus):
        raise RuntimeError("missing policy menu choice")
    choices = []
    for draw, menu in zip(draws,menus):
        plan = draw["plan"]
        if len(plan)!=1 or not 0 <= plan[0] < len(menu):
            raise RuntimeError("invalid constrained policy choice")
        choices.append(plan[0])
    return choices


def proposal_instruction(card):
    f = card["facts"]
    lines = ["Compare executed continuations from the same timed state."]
    for arm in (f["arm"], f["other"]):
        lines.append(
            f"{arm['draw']} cut {arm['cut']}: T{arm['action']}, arrival {arm['arrival']:g}, "
            f"rejoin {arm['join']:g}, overlap {arm['overlap']:g}, remaining {arm['remaining']:g}."
        )
    lines.append(
        "First shared endpoint is completion; attribution is uncertain."
        if f["terminal"]
        else "Both reached the same intermediate marking and residual clocks."
    )
    for e in f["effects"]:
        effect, abort = POLICIES[e["guard"]]
        roles = describe(e)
        metric = (
            "waiter start delay"
            if e["guard"] == "READY_WAITER"
            else "overlap with the original busy window"
        )
        lines.append(
            f"{roles}. {metric}: {e['observed']:g} vs {e['compared']:g}. "
            f"Role {e['guard']}, target {effect}, default abort {abort}. "
            f"Other observed conditions: {', '.join(e['conditions']) or 'none'}."
        )
        if not e["lost_ready_start"]:
            lines.append("Alternative abort READY_START_LOST protects another currently ready start.")
    from rss.policy.llm import choice_label
    lines.append("Select one policy for this evidence, or PASS. Emit only its letter.")
    lines.extend(f"{choice_label(i)} {clause_text(c)}" for i,c in enumerate(proposal_menu(card)))
    return "\n".join(lines)


def describe(e):
    if e["guard"] == "READY_WAITER":
        return (
            f"T{e['first']} releases P{e['place']} from holder P{e['holder']} "
            f"so ready T{e['waiter']} can start"
        )
    return (
        f"T{e['first']} starts work on P{e['output']} using capacity P{e['place']} "
        f"while P{e['holder']} is processing"
    )


def validate(plan, card, author):
    text = plan.strip().strip("`* .")
    if text.upper() == "PASS":
        return "pass", None
    m = re.fullmatch(
        r"WHEN\s+(\w+)(?:\s+AND\s+(\w+))?\s+AIM\s+(\w+)\s+ABORT\s+(\w+)",
        text.split("|", 1)[0].strip().upper(),
    )
    if not m:
        return "unparsed", None
    guard, condition, effect, abort = m.groups()
    if guard not in POLICIES or effect != POLICIES[guard][0]:
        return "unsupported_effect", None
    return _ground_clause((guard,condition or "",abort),card,author)


def chosen_rule(index,card,author):
    menu = proposal_menu(card)
    if not isinstance(index,int) or not 0<=index<len(menu):
        raise ValueError("invalid stored policy selection")
    clause = menu[index]
    return ("pass", None) if clause is None else _ground_clause(clause, card, author)


def _ground_clause(clause,card,author):
    guard, condition, abort = clause
    effect = POLICIES[guard][0]
    f = card["facts"]
    source = next(
        (
            e
            for e in f.get("effects", ())
            if (guard, condition, abort) in clause_keys(e) and e["effect"] > EPS
        ),
        None,
    )
    if not source or effect != POLICIES[guard][0] or f["route"]:
        return "unsupported_effect", None
    return (
        "supported",
        dict(
            author=author,
            state=card["state"],
            source_round=card["source"],
            guard=guard,
            condition=condition,
            effect=effect,
            abort=abort,
            measured=source["effect"],
            origin_binding=source,
            lead=f["lead"],
            terminal=f["terminal"],
        ),
    )


def past_rules(con, rr):
    rows = con.execute(
        "select rule from system_resource_proposal where round_id<? "
        "and verdict='supported' order by round_id desc,draw_id",
        (rr,),
    )
    rules, seen = [], set()
    for (raw,) in rows:
        rule = json.loads(raw)
        key = (rule.get("guard"), rule["state"], rule.get("abort"), rule.get("condition", ""))
        if key[0] in POLICIES and key not in seen:
            seen.add(key)
            rules.append(rule)
    return rules


def hypothesis_observations(rule, facts, offered, marking, timers, net):
    """Every physical realization of the agent's own clause, without ranking."""
    if not rule:
        return ()
    ready = {t for t in offered if facts[t].wait == 0 and facts[t].take
             and any(net.op_time[p] and net.plus[p, t] for p in net.job_places)}
    rows = []
    for t in offered:
        fact = facts[t]
        if rule["guard"] == "READY_WAITER":
            roles = [(p, w, fact.post_marking[p])
                     for w in fact.release_ready
                     if any(net.op_time[q] and net.plus[q,w] for q in net.job_places)
                     for p,n in fact.give if n > net.minus[p,t] and marking[p] < net.minus[p,w]]
        elif fact.overlap and any(value > 0 for _,_,value in fact.overlap):
            roles = [(p,t,marking[p]) for p,_ in fact.take]
        else:
            roles = []
        for p,w,capacity in roles:
            lost = any(any(fact.post_marking[q] < units for q,units in facts[u].take)
                       for u in ready.intersection(fact.disabled) if u != t)
            conditions = {"OTHER_START_READY": bool(ready - {t}),
                          "LAST_REQUIRED_SLOT": capacity == net.minus[p,w],
                          "WORK_IN_PROGRESS": any(net.op_time[q] > 0 and
                                                  any(v > 0 for v in timers[q, :marking[q]])
                                                  for q in net.job_places)}
            if rule["condition"] and not conditions.get(rule["condition"]):
                continue
            if lost and rule["abort"] == "READY_START_LOST":
                continue
            rows.append(dict(first=t, place=p, waiter=w, guard=rule["guard"]))
    return tuple(rows)


def record_trial(con, rr, row):
    info = row["system"]
    card = info.get("plan_example")
    if card:
        verdict, rule = chosen_rule(info["plan_choice"], card, row["draw_id"])
        con.execute(
            "insert or replace into system_resource_proposal values (?,?,?,?,?,?,?)",
            (
                row["draw_id"],
                rr,
                card["source"],
                card["state"],
                info["scheduling_plan"],
                verdict,
                json.dumps(rule) if rule else None,
            ),
        )
    verified = row.get("exact") and row.get("replay_ok") and row.get("J") is not None
    for seg in info["segments"]:
        use = seg.get("resource_rule")
        if not use:
            continue
        cut = seg["start"]
        chosen = int(row["actual"][cut]) if verified else None
        arrival = row["witness"].g[cut - 1] if verified and cut else 0
        con.execute(
            "insert or replace into system_resource_use values (?,?,?,?,?,?,?,?)",
            (
                row["draw_id"],
                cut,
                rr,
                use["author"],
                use["live_state"],
                chosen,
                int(chosen == use["first"]) if verified else None,
                row["J"] - arrival if verified else None,
            ),
        )
