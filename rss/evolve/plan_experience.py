"""Propose resource-conditioned decisions from verified same-state continuations."""
from __future__ import annotations

import json
import re


def initialize(con):
    # New tables keep archived timing-only trials readable without promoting them to rules.
    con.execute("""create table if not exists system_resource_contrast (
        round_id integer, state_key text, facts text not null, primary key(round_id,state_key))""")
    con.execute("""create table if not exists system_resource_proposal (
        draw_id text primary key, round_id integer, source_round integer, state_key text,
        plan text, verdict text, rule text)""")
    con.execute("""create table if not exists system_resource_use (
        draw_id text, cut integer, round_id integer, author text, state_key text,
        chosen integer, followed integer, remaining real, primary key(draw_id,cut))""")


def remember_examples(experience, rr, contrasts, witnesses):
    """The arms already diverge at this exact timed state. Retain the measured decision there."""
    seen = set()
    net = experience.net
    for state, slow, fast in contrasts:
        if state in seen:
            continue
        w = witnesses[fast.draw]
        marking = w.states[fast.cut - 1] if fast.cut else net.start
        places = {int(p): int(marking[p]) for p in net.resource_places
                  if any(net.minus[p, a] or net.plus[p, a] for a in (fast.action, slow.action))}
        if not places:
            continue
        facts = dict(free=places)
        for key, arm in (("fast", fast), ("slow", slow)):
            facts[key] = dict(draw=arm.draw, cut=arm.cut, action=int(arm.action),
                              wait=float(arm.wait), remaining=float(arm.remaining),
                              window=list(map(int, arm.window)), elapsed=float(arm.elapsed))
        experience.con.execute("insert or replace into system_resource_contrast values (?,?,?)",
                               (rr, state, json.dumps(facts)))
        seen.add(state)
        if len(seen) == 4:
            break


def planning_examples(con, rr):
    return [dict(source=r, state=key, facts=json.loads(facts))
            for r, key, facts in con.execute(
                "select round_id,state_key,facts from system_resource_contrast where round_id<? "
                "order by round_id desc, state_key limit 8", (rr,))]


def proposal_instruction(card):
    facts = card["facts"]
    free = ", ".join(f"P{p}={v}" for p, v in facts["free"].items())
    lines = [f"Compare your two completions from one past timed state. Free capacity: {free}."]
    for name in ("fast", "slow"):
        arm = facts[name]
        order = " ".join(f"T{t}" for t in arm["window"])
        lines.append(f"{name}: {order}; first wait {arm['wait']:g}, window {arm['elapsed']:g}, "
                     f"remaining makespan {arm['remaining']:g}.")
    lines.append("Propose a decision for a future matching state. Choose one observed capacity "
                 "condition and order the two first choices. Reply IF Pn=k THEN Ta BEFORE Tb | "
                 "short reason, or PASS. Later choices can also affect the finish.")
    return "\n".join(lines)


def validate(plan, card, author):
    text = plan.strip().replace("**", "").strip("`")
    if re.match(r"^PASS\b", text, re.I):
        return "pass", None
    m = re.fullmatch(r"IF\s+P(\d+)\s*=\s*(\d+)\s+THEN\s+T(\d+)\s+BEFORE\s+T(\d+)\s*\|\s*(.+)",
                     text, re.I)
    if not m:
        return "unparsed", None
    place, free, first, other = (int(value) for value in m.groups()[:4])
    facts = card["facts"]
    if facts["free"].get(str(place)) != free:
        return "unobserved_capacity", None
    fast, slow = facts["fast"], facts["slow"]
    if (first, other) != (fast["action"], slow["action"]) or fast["remaining"] >= slow["remaining"]:
        return "unsupported_order", None
    # Only the checked condition and action enter dispatch. Free-form rationale stays in the ledger.
    return "supported", dict(author=author, state=card["state"], place=place, free=free,
                             first=first, other=other, ready=[fast["wait"] == 0, slow["wait"] == 0],
                             gap=slow["remaining"] - fast["remaining"])


def past_rules(con, rr):
    rows = con.execute("select rule from system_resource_proposal where round_id<? "
                       "and verdict='supported' order by round_id desc,draw_id", (rr,))
    seen, rules = set(), []
    for raw, in rows:
        rule = json.loads(raw)
        key = (rule["state"], rule["place"], rule["free"], rule["first"], rule["other"], *rule["ready"])
        if key not in seen:
            rules.append(rule)
            seen.add(key)
    return rules


def matching_rule(rules, state_key, marking, offered, waits, witnesses):
    # Exact returns at this live state override a contrary suggestion from another context.
    candidates = (r for r in rules if int(marking[r["place"]]) == r["free"]
                  and r["first"] in offered and r["other"] in offered
                  and [waits[r["first"]] == 0, waits[r["other"]] == 0] == r["ready"]
                  and (r["first"] not in witnesses or r["other"] not in witnesses or
                       witnesses[r["first"]][0] < witnesses[r["other"]][0]))
    return max(candidates, key=lambda r: (r["state"] == state_key, r["gap"]), default=None)


def record_trial(con, rr, row):
    info = row["system"]
    card = info.get("plan_example")
    if card:
        verdict, rule = validate(info["scheduling_plan"], card, row["draw_id"])
        con.execute("insert or replace into system_resource_proposal values (?,?,?,?,?,?,?)",
                    (row["draw_id"], rr, card["source"], card["state"], info["scheduling_plan"],
                     verdict, json.dumps(rule) if rule else None))
    verified = row.get("exact") and row.get("replay_ok") and row.get("J") is not None
    for seg in info["segments"]:
        use = seg.get("resource_rule")
        if not use:
            continue
        cut = seg["start"]
        chosen = int(row["actual"][cut]) if verified else None
        arrival = row["witness"].g[cut - 1] if verified and cut else 0
        con.execute("insert or replace into system_resource_use values (?,?,?,?,?,?,?,?)",
                    (row["draw_id"], cut, rr, use["author"], use["live_state"], chosen,
                     int(chosen == use["first"]) if verified else None,
                     row["J"] - arrival if verified else None))
