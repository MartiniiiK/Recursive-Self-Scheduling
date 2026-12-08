"""Compare verified journeys through the same marking and residual processing times."""

from __future__ import annotations

from collections import Counter
import json
from typing import NamedTuple

from rss.intention.dispatch_experience import dispatch_state_key


class Visit(NamedTuple):
    draw: str
    cut: int
    arrival: float
    remaining: float
    action: int


class SegmentReplay:
    def __init__(self, con):
        self.con = con
        con.execute(
            "create table if not exists system_visit (draw_id text not null, cut integer not null, "
            "round_id integer not null, state_key text not null, action integer not null, "
            "arrival real not null, remaining real not null, primary key(draw_id, cut))")
        con.execute("create index if not exists system_visit_state on system_visit(state_key,round_id)")
        con.execute("create index if not exists visit_slow on system_visit(state_key,remaining desc,draw_id,cut)")
        # Recover complete historical draws on resume, including those evicted from the opening archive.
        missing = con.execute(
            "select o.draw_id,o.round_id,o.J,d.witness_json from system_outcome o "
            "join draw d on d.draw_id=o.draw_id where o.exact=1 and d.rss_proposed=1 "
            "and json_array_length(d.actual_json)>1 and not exists "
            "(select 1 from system_visit v where v.draw_id=o.draw_id)")
        for draw, rr, j, payload in missing:
            w = json.loads(payload)
            visits = ((dispatch_state_key(m, r), a, j - g, k) for k, (m, r, a, g) in
                      enumerate(zip(w["states"], w["rs"], w["actions"][1:], w["g"]), 1))
            self.record(draw, rr, j, visits)

    def record(self, draw, round_id, j, visits):
        self.con.executemany(
            "insert into system_visit values (?,?,?,?,?,?,?)",
            ((draw, cut, round_id, key, action, j - remaining, remaining)
             for key, action, remaining, cut in visits if cut))

    def opportunities(self, round_id, incumbent):
        # The two minima are observed on individual traces. A positive gap requires
        # complementary traces and vanishes once a draw realizes both advantages.
        return self.con.execute("""
            with timings as (
                select state_key, min(arrival) as arrival, min(remaining) as remaining,
                       min(arrival+remaining)-min(arrival)-min(remaining) as gain
                from system_visit where round_id < ? group by state_key
                having min(action) <> max(action) and gain > 1e-9
            ), attempts as (
                select state_key, count(distinct round_id) as n, max(round_id) as last_round
                from system_outcome where cut>0 and round_id < ? group by state_key
            )
            select t.state_key from timings t left join attempts a using(state_key)
            where coalesce(a.last_round,-100) < ?-1
            order by (t.arrival+t.remaining < ?) desc, t.gain/(1+coalesce(a.n,0)) desc,
                     t.arrival+t.remaining, t.state_key
        """, (round_id, round_id, round_id, incumbent if incumbent is not None else 0))

    def visits(self, key, round_id):
        rows = self.con.execute(
            "select draw_id,cut,arrival,remaining,action from system_visit "
            "where state_key=? and round_id<? order by round_id,draw_id,cut", (key, round_id))
        return [Visit(*row) for row in rows]


def comparison_pairs(visits):
    early = min(visits, key=lambda v: (v.arrival, v.remaining))
    short = min(visits, key=lambda v: (v.remaining, v.arrival))
    if early == short:
        # At a single decision compare against one other execution. Prefer an
        # observable difference in remaining time, then in arrival time.
        rival = max(visits, key=lambda v: (v.remaining, v.arrival))
        return (early, rival), (short, rival)
    return (early, short), (short, early)


def _interval(net, witness, start, end):
    waits = Counter()
    free = Counter()
    for k in range(start, end):
        dt = witness["deltas"][k]
        if dt:
            waits[witness["actions"][k]] += dt
            marking = witness["states"][k - 1] if k else net.start
            for p in net.resource_places:
                free[p] += dt * marking[p]
    return waits, free


def _explain(net, witnesses, intervals):
    # Attribute elapsed clock advances to the actual firings. Free capacity is
    # measured before each firing, while time is advancing.
    (fast, free_f), (slow, free_s) = (
        _interval(net, w, start, end) for w, (start, end) in zip(witnesses, intervals))
    action = max(slow.keys() | fast.keys(), key=lambda t: (slow[t] - fast[t], -t))
    msg = f"Clock advances at T{action} totalled {fast[action]:g} vs {slow[action]:g}."
    fast_w = witnesses[0]
    start, end = intervals[0]
    matching = [k for k in range(start, end) if fast_w["actions"][k] == action]
    if matching:
        k = max(matching, key=lambda k: fast_w["deltas"][k])
        history = " ".join(f"T{t}" for t in fast_w["actions"][max(start, k - 2):k + 1])
        msg += f" Faster interval: {history}, largest T{action} wait {fast_w['deltas'][k]:g}."
    else:
        msg += f" Faster interval contained no T{action} firing."
    slow_w = witnesses[1]
    start, end = intervals[1]
    k = max((k for k in range(start, end) if slow_w["actions"][k] == action),
            key=lambda k: slow_w["deltas"][k])
    history = " ".join(f"T{t}" for t in slow_w["actions"][max(start, k - 2):k + 1])
    msg += f" Slower interval, step {k + 1}: {history}, final firing waited {slow_w['deltas'][k]:g}."
    if net.resource_places:
        p = max(net.resource_places, key=lambda p: (free_s[p] - free_f[p], -p))
        msg += f" Free capacity on p{p}: {free_f[p]:g} vs {free_s[p]:g} unit-time."
    before = slow_w["states"][k - 1] if k else net.start
    occupied = [f"p{p}={int(before[p])}" for p in net.job_places if before[p] and net.op_time[p] > 0]
    if occupied:
        msg += " Occupied processing places before that wait include " + ", ".join(occupied[:5]) + "."
    return msg


def segment_evidence(net, pairs, witnesses):
    lines = []
    for prefix, (a, b) in zip((True, False), pairs):
        fast, slow = (a.arrival, b.arrival) if prefix else (a.remaining, b.remaining)
        if slow - fast <= 1e-9:
            continue
        wa, wb = witnesses[a.draw], witnesses[b.draw]
        intervals = ((0, a.cut), (0, b.cut)) if prefix else (
            (a.cut, len(wa["actions"])), (b.cut, len(wb["actions"])))
        label = "Prefix arrival" if prefix else "Suffix remaining time"
        first = "" if prefix else f" First firings T{a.action} vs T{b.action}."
        lines.append(f"{label}, {a.draw} vs {b.draw}: {fast:g} vs {slow:g}.{first} "
                     + _explain(net, (wa, wb), intervals))
    return "Same marking and residual timers. " + " ".join(lines) if lines else ""
