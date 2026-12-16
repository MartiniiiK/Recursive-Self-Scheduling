"""Read-only views of the schedules the agent selected, including off-draft states.

The renderer cannot set masks, copy cursors, rewards or replay targets. Event
identity is always (draw, cut). Time and firing counts are observations only.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from rss.core.full_schedule import State
from rss.evolve.briefing import _machine_allocation, _residual_rows
from rss.evolve.resource_facts import historical_event, missing_requirements
from rss.policy.llm import choice_label


def _units(parts):
    return ",".join(f"p{p}" + (f"x{n}" if n != 1 else "") for p, n in parts) or "-"


def _windows(old, now):
    """Multisets by place pair; no matching of tokens between different runs."""
    def group(windows):
        groups = defaultdict(list)
        for p, q, duration in windows or ():
            groups[p, q].append(duration)
        return groups

    def values(windows, groups, pair):
        if windows is None:
            return "?"
        return "+".join(f"{x:g}" for x in sorted(groups[pair])) or "-"

    left, right = group(old), group(now)
    return " ".join(f"p{p}>p{q}={values(old,left,(p,q))}/{values(now,right,(p,q))}"
                    for p, q in sorted(left.keys() | right.keys()))


def _progress(net, topology, mark):
    by_family = []
    for family in topology.families:
        initial = [p for p in family if net.start[p]]
        goals = [p for p in family if net.goal[p] and not np.any(net.minus[p])]
        if initial and goals:
            done = sum(min(int(mark[p]), int(net.goal[p])) for p in goals)
            total = sum(int(net.goal[p]) for p in goals)
            by_family.append(f"p{initial[0]}={done}/{total}")
    return ",".join(by_family)


def _capacity(net, topology, state, rows, p):
    split = _machine_allocation(net, topology, state.marking, rows, topology.resources.index(p))
    return str(int(state.marking[p])) + (f"/{split[0]}/{split[1]}" if split is not None else "/?/?")


def _timeline(net, topology, fired):
    # Group simultaneous events without turning independent firings into
    # an ordering constraint. Repeated acquisitions and returns are retained.
    changes = defaultdict(lambda: defaultdict(list))
    for clock, t in fired:
        for p in topology.resources:
            take, give = int(net.minus[p,t]), int(net.plus[p,t])
            if take or give:
                changes[p][clock].append((int(t), take, give))
    full, totals, acquisitions = [], [], []
    for p in sorted(changes):
        groups = changes[p]
        runs, starts = [], []
        a = b = 0
        for clock in sorted(groups):
            events = []
            taken = [str(t) + (f"x{take}" if take != 1 else "")
                     for t,take,_ in sorted(groups[clock]) if take]
            if taken:
                starts.append("+".join(taken) + f"@{clock:g}")
            for t, take, give in sorted(groups[clock]):
                a += take
                b += give
                amount = (f"-{take}" if take else "") + (f"+{give}" if give else "")
                events.append(f"T{t}{amount}")
            runs.append(f"{clock:g}[" + ",".join(events) + "]")
        full.append(f"p{p} " + " ".join(runs))
        totals.append(f"p{p} -{a}+{b}")
        acquisitions.append(f"p{p} " + (",".join(starts) or "-") + f" ret{b}")
    return "\n".join(full), " ".join(totals), " ".join(acquisitions)


def _case_timeline(net, topology, case):
    if not hasattr(case, "_reference_timeline"):
        case._reference_timeline = _timeline(net, topology, (
            (clock+wait, case.actions[k]) for k, (_, _, clock, wait) in case.steps.items()))
    return case._reference_timeline


def _event(net, topology, case, k):
    if not hasattr(case, "_reference_events"):
        case._reference_events = {}
    if k not in case._reference_events:
        case._reference_events[k] = historical_event(net, topology, case, k)
    return case._reference_events[k]


def _comparison(net, topology, live, rows, facts, alias, case, k):
    old = _event(net, topology, case, k)
    t = old.action
    mark, residual, clock, _ = case.steps[k]
    other = State(mark, residual, clock)
    before = _residual_rows(net, other)
    current = facts.get(t)
    jobs, resources = missing_requirements(net, live.marking, t)
    same = np.array_equal(mark, live.marking)
    exact = same and np.array_equal(np.ravel(residual), np.ravel(live.residual))
    relation = "timed_state" if exact else "marking" if same else "different"
    touched = sorted({p for p, _ in old.take + old.give})
    capacities = [(p, _capacity(net,topology,other,before,p), _capacity(net,topology,live,rows,p))
                  for p in touched]
    waits = f"{current.wait:g}" if current else "unavailable"
    line = f"{alias}@{k} T{t} at {old.firing_clock:g} wait {old.wait:g}/{waits}"
    if jobs:
        line += " missing inputs " + _units(jobs)
    if resources:
        line += " short " + _units(resources)
    if old.take:
        line += " take " + _units(old.take)
    if old.give:
        line += " return " + _units(old.give)
    windows = _windows(old.overlap, current.overlap if current else None)
    if windows:
        line += " overlap " + windows
    elif old.overlap is None or (current and current.overlap is None):
        line += " overlap unknown"
    if same:
        line += " same queues and timers" if exact else " same queues, timers differ"
    record = dict(draw=case.draw, cut=int(k), transition=t, relation=relation, enabled_now=current is not None,
                  live_wait=current.wait if current else None, source_wait=old.wait, source_clock=clock,
                  live_clock=float(live.clock), missing_jobs=jobs, missing_resources=resources,
                  overlap_then=old.overlap, overlap_now=current.overlap if current else None,
                  take=old.take, give=old.give, capacity=capacities)
    details = " ".join(f"p{p} {a}>{b}" for p,a,b in capacities)
    for p in net.job_places:
        if net.minus[p,t]:
            def queue(data):
                return f"{sum(v==0 for v in data.get(p,()))} ready,{sum(v>0 for v in data.get(p,()))} running"
            details += f" input p{p} {queue(before)}>{queue(rows)}"
    details += " then completed " + _progress(net,topology,mark)
    if old.release_ready:
        details += " then release-ready " + ",".join(f"T{a}" for a in old.release_ready)
    return record, line, details


def build_reference(net, topology, episode, facts, key):
    """Only explicitly selected schedules, comparisons and their provenance."""
    target = episode.target
    parent = getattr(target, "parent_draw", None)
    ref = getattr(target, "reference_j", None)
    cases = {c.draw: c for c in episode.cases}
    if episode.draft is not None:
        cases[episode.draft.draw] = episode.draft
    header, event_lines, long_lines, events, timelines = [], [], [], [], []
    aliases = {draw: ("D" if draw == parent else f"C{i}") for i, draw in enumerate(cases)}
    selected = dict.fromkeys((parent, k) for k in episode.edit_cuts)
    if target is not None:
        selected.setdefault((parent, len(episode.prefix)), None)
        if ref is not None:
            arrival = getattr(target, "arrival", episode.state.clock)
            header.append(f"Frozen at entry {parent}@{len(episode.prefix)} arrival {arrival:g}, "
                          f"same-state remaining {ref-arrival:g}, equivalent finish {ref:g} "
                          f"from {getattr(target,'reference_draw',None)}@{getattr(target,'reference_cut',None)}. "
                          "This is the entry reference only.")
    for item in episode.references:
        for who, where in (("draw","cut"), ("rival","rival_cut")):
            if item.get(who) in cases and item.get(where) is not None:
                selected.setdefault((item[who], int(item[where])), None)
    rows = _residual_rows(net, episode.state)
    for draw, case in cases.items():
        alias = aliases[draw]
        tag = f"J={case.cost:g}" if case.cost is not None else "incomplete, observed fragment only"
        header.append(f"{alias}={draw} {tag}")
        timelines.append((alias, _case_timeline(net,topology,case)))
        if case.cost is not None:
            for cut in case.cuts_by_state.get(key, ()):
                header.append(f"Same queues and timers at {alias}@{cut}, observed remaining "
                              f"{case.cost-case.steps[cut][2]:g} including later decisions.")
    missing = []
    for draw, k in selected:
        if draw not in cases or k not in cases[draw].steps:
            missing.append(f"{draw}@{k}")
            continue
        item, line, details = _comparison(net,topology,episode.state,rows,facts,aliases[draw],cases[draw],k)
        events.append(item)
        event_lines.append(line)
        long_lines.append(f"{line} {details}")
    if cases:
        inherited = cases.get(parent)
        prefix = ((clock+wait,inherited.actions[k]) for k,(_,_,clock,wait) in inherited.steps.items()
                  if k < len(episode.prefix)) if inherited else ()
        actual = [(s["clock"]+s["delta"],s["action"]) for s in episode.fired_steps]
        timelines.append(("Live executed" if not inherited or inherited.cost is not None else "Live recorded fragment",
                          _timeline(net,topology,[*prefix,*actual])))
    if missing:
        header.append("No recorded state for " + ",".join(missing))
    return dict(header="\n".join(header), events=events, event_lines=event_lines, long_lines=long_lines,
                timelines=timelines, missing=missing, reference_J=ref)


def history_text(view, level):
    if level == "partial" or not view["timelines"]:
        return ""
    if level == "full":
        header, field = "Machine events by time [T -take +return].", 0
    elif level in ("compact","summary"):
        header, field = "Acquisitions per machine T-number@time (+ simultaneous), ret=units returned.", 2
    else:
        header, field = "Machine totals -taken +returned.", 1
    times = [f"{name} {pair[field]}" for name,pair in view["timelines"]]
    return "\n".join([header,*times])


def live_text(net, topology, state):
    """Lossless nonzero marking and ordered timer slots. The label table is separate."""
    rows = _residual_rows(net,state)
    places = []
    for p in net.job_places:
        if state.marking[p]:
            slots = rows.get(p, ())
            clocks = "[" + ",".join(f"{v:g}" for v in slots) + "]" if any(slots) else ""
            places.append(f"p{p}x{int(state.marking[p])}{clocks}")
    capacities = " ".join(f"p{p}={_capacity(net,topology,state,rows,p)}" for p in topology.resources)
    blocked = []
    for t, (src, _) in topology.moves.items():
        timers = rows.get(src)
        if not timers or (net.op_time[src] and (len(timers) != state.marking[src] or timers[-1] > 0)):
            continue
        jobs, short = missing_requirements(net,state.marking,t)
        if not jobs and short:
            blocked.append(f"T{t} needs {_units(short)}")
    return ("# Timed manufacturing state\nJobs[residual slots] " + " ".join(places) +
            "\nCompleted " + _progress(net,topology,state.marking) +
            "\nMachines free/processing/ready-held " + capacities +
            ("\nReady inputs blocked " + " ".join(blocked) if blocked else ""))


def compact_links(net):
    def outputs(t):
        return ",".join(f"p{p}" + (f"x{int(net.plus[p,t])}" if net.plus[p,t] != 1 else "")
                        + (f"({net.op_time[p]:g})" if net.op_time[p] else "")
                        for p in net.job_places if net.plus[p,t]) or "-"
    def arcs(places, matrix, t):
        return _units((p,int(matrix[p,t])) for p in places if matrix[p,t])
    return " ".join(
        f"{choice_label(t)}=T{t} " + arcs(net.job_places,net.minus,t) + ">" +
        outputs(t) + " -" + arcs(net.resource_places,net.minus,t) +
        " +" + arcs(net.resource_places,net.plus,t) for t in range(net.n_t))
