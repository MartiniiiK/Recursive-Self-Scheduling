"""Decision dossier for the scheduler agent.

The closed loop used to hand the model a state dump: the executed prefix in labels, the
nonzero marking, the residual clocks, a 38-line label table, and an instruction to keep
emitting labels.  Nothing in it said *what the run is trying to achieve*, *what the
current record is*, *what each legal next firing would cost*, or *why the last edits at
this position failed*.  A policy cannot learn a decision it is never asked to make.

This module builds the missing blocks.  Every function is pure, cheap and defensive: it
runs inside the sampling loop, so on any missing field it returns ``""`` rather than
raising.  The numbers it prints are all computable from the timed state, so nothing here
invents information -- it only surfaces what the harness already knows.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np


# ---------------------------------------------------------------- small helpers
def _lab(t: int) -> str:
    """The label the model must emit for transition ``t`` (matches the label table)."""
    try:
        from rss.policy.llm import choice_label

        return str(choice_label(int(t)))
    except Exception:                                    # noqa: BLE001
        return f"T{int(t)}"


def _next_transitions(net) -> dict:
    """``job place -> [transition]`` for transitions that consume a token there.

    ``minus[p, t]`` counts the tokens transition ``t`` removes from place ``p``, so a
    positive entry is a consumption (``delta = plus - minus`` is negative there).
    """
    out: dict = {}
    minus = np.asarray(net.minus)
    for t in range(int(net.n_t)):
        for p in net.job_places:
            if minus[int(p), t] > 0:
                out.setdefault(int(p), []).append(int(t))
    return out


def _resource_inputs(net) -> dict:
    """Resource places consumed by each transition."""
    minus = np.asarray(net.minus)
    return {t: [int(p) for p in net.resource_places if minus[int(p), t] > 0]
            for t in range(int(net.n_t))}


def _residual_rows(net, state) -> dict:
    """``job place -> [residual times of its tokens]`` from a timed state."""
    m = np.asarray(state.marking, dtype=np.int64)
    r = np.asarray(state.residual, dtype=np.float64)
    if r.ndim == 1:                       # flattened (n_p * k)
        width = int(r.size // max(1, int(net.n_p)))
        r = r.reshape(int(net.n_p), width)
    out: dict = {}
    for p in net.job_places:
        n = int(m[int(p)])
        if n <= 0:
            continue
        out[int(p)] = [float(x) for x in r[int(p), :n]]
    return out


# ------------------------------------------------------------------- C1 objective
def objective_block(*, instance: str, record_J: Optional[float],
                    parent_J: Optional[float], budget: int, window: int = 0,
                    target: Optional[float] = None, lane: str = "") -> str:
    """What this run is optimising, right now, in numbers.

    Every archived prompt omitted this, so the model was asked to shorten a schedule it
    was never told the makespan of.  ``target`` defaults to the record: a proposal that
    merely ties it is worthless, which is exactly the advantage rule the update applies.
    """
    parts = [f"Instance {instance}."]
    if record_J is None:
        parts.append("No verified schedule yet: any executable order is useful.")
    else:
        tgt = float(target if target is not None else record_J)
        parts.append(f"Current best verified makespan: J={float(record_J):g}.")
        if parent_J is not None:
            gap = float(parent_J) - float(record_J)
            parts.append(f"Reference continuation from this prefix: J={float(parent_J):g} "
                         f"({gap:+g} vs the committed record).")
        parts.append(f"Objective: minimise the makespan; you must get below {tgt:g}.")
    if budget:
        parts.append(f"Decision budget: {int(budget)} firing label(s)"
                     + (f" (the rest of the order is kept as recorded)." if window
                        else " (the whole remaining order)."))
    if lane:
        parts.append(f"Channel: {lane}.")
    return "# Objective\n" + "\n".join(parts)


# --------------------------------------------------------------- C2 timed state
def resource_block(net, state, *, tail: Optional[np.ndarray] = None,
                   bound: Optional[float] = None, top: int = 6) -> str:
    """Per-resource load and per-job remaining time at the current timed state.

    A dispatching decision is a choice of which waiting job to start on which machine;
    without the queue per machine the model can only imitate the order it was shown.
    """
    nxt = _next_transitions(net)
    res = _resource_inputs(net)
    rows = _residual_rows(net, state)
    if not rows:
        return ""
    m = np.asarray(state.marking, dtype=np.int64)

    # queue per resource: jobs whose token sits on a place whose next transition needs it
    queue: dict = {}
    for p, times in rows.items():
        options = nxt.get(int(p)) or []
        for t in options:
            for r in res[int(t)]:
                queue.setdefault(r, []).append(
                    {"place": int(p), "residual": max(times), "op": float(net.op_time[p]),
                     "label": _lab(int(t))})
    lines = ["# Machine state (measured clock, not an estimate)"]
    for r in sorted(queue, key=lambda k: (-len(queue[k]), k))[:int(top)]:
        jobs = sorted(queue[r], key=lambda x: -x["residual"])[:int(top)]
        free = int(m[int(r)])
        busiest = "  ".join(
            f"p{j['place']}:{j['residual']:g}/{j['op']:g}->{j['label']}" for j in jobs)
        lines.append(f"machine p{r}: {free} free, {len(queue[r])} possible next uses | {busiest}")
    if bound is not None:
        lines.append(f"Remaining-time lower bound (contention ignored): {float(bound):g}. "
                     f"Absolute finish lower bound: {float(state.clock) + float(bound):g}.")
    if tail is not None:
        slow = sorted(((float(tail[p]), int(p)) for p in net.job_places),
                      reverse=True)[:3]
        lines.append("slowest remaining job routes: " + ", ".join(
            f"p{p}:{t:g}" for t, p in slow))
    return "\n".join(lines)


@dataclass(frozen=True)
class _SystemTopology:
    resources: tuple[int, ...]
    moves: dict[int, tuple[int, int]]
    families: tuple[tuple[int, ...], ...]
    holds: dict[int, tuple]
    tail: np.ndarray
    downstream_load: dict


def system_status_topology(net) -> _SystemTopology:
    """Compile job paths and the resource units a token must carry at a place."""
    from rss.core.full_schedule import tail_time

    jobs = tuple(map(int, net.job_places))
    resources = tuple(map(int, net.resource_places))
    neighbours = {p: set() for p in jobs}
    outgoing = defaultdict(list)
    predecessors = dict.fromkeys(jobs, 0)
    moves = {}
    for t in range(net.n_t):
        inputs = [p for p in jobs if net.minus[p, t]]
        outputs = [p for p in jobs if net.plus[p, t]]
        for p in inputs + outputs:
            neighbours[p].update(inputs + outputs)
        if (len(inputs) != 1 or len(outputs) != 1 or inputs[0] == outputs[0]
                or net.minus[inputs[0], t] != 1 or net.plus[outputs[0], t] != 1):
            continue
        first, second = inputs[0], outputs[0]
        moves[t] = first, second
        outgoing[first].append((second, t))
        predecessors[second] += 1

    remaining = set(jobs)
    families = []
    for seed in jobs:
        if seed not in remaining:
            continue
        component, stack = set(), [seed]
        while stack:
            place = stack.pop()
            if place in remaining:
                remaining.remove(place)
                component.add(place)
                stack.extend(neighbours[place] & remaining)
        if any(net.start[p] for p in component):
            families.append(tuple(sorted(component)))

    # A resource released by a job was acquired earlier on the same path. Show
    # productive vs ready-held units only if all incoming paths agree and the
    # current allocations account for every unit missing from the resource place.
    holds = {}
    if len(moves) == net.n_t:
        capacity = tuple(int(net.start[p]) for p in resources)
        pending = defaultdict(list)
        queue = deque(p for p, degree in predecessors.items() if not degree)
        while queue:
            place = queue.popleft()
            estimates = pending[place]
            if net.start[place]:
                estimates.append((0,) * len(resources))
            units = []
            for i, cap in enumerate(capacity):
                options = {path[i] for path in estimates}
                fixed = options.pop() if len(options) == 1 else None
                units.append(fixed if fixed is not None and 0 <= fixed <= cap else None)
            holds[place] = tuple(units)
            for dest, t in outgoing[place]:
                pending[dest].append(tuple(
                    None if held is None else held + int(net.minus[p, t]) - int(net.plus[p, t])
                    for p, held in zip(resources, units)
                ))
                predecessors[dest] -= 1
                if not predecessors[dest]:
                    queue.append(dest)
    # Per resource, minimise required unit-time over the available routes independently.
    # Only publish this bound on job-flow DAGs with known held capacities throughout.
    load = {}
    if len(holds) == len(jobs) and all(None not in units for units in holds.values()):
        for p in reversed(holds):
            options = [load[q] + np.asarray(holds[q]) * net.op_time[q] for q, _ in outgoing[p]]
            load[p] = np.min(options, axis=0) if options else np.zeros(len(resources))
    return _SystemTopology(resources, moves, tuple(families), holds, tail_time(net), load)


def _machine_allocation(net, topology, marking, rows, index):
    """Split held resource capacity when the timed marking proves the split."""
    productive = ready_held = 0
    for place, times in rows.items():
        allocation = topology.holds.get(place)
        held = allocation[index] if allocation is not None else None
        if held is None or (held and len(times) != marking[place]):
            return None
        active = sum(residual > 0 for residual in times)
        productive += held * active
        ready_held += held * (marking[place] - active)
    resource = topology.resources[index]
    if productive + ready_held != net.start[resource] - marking[resource]:
        return None
    return productive, ready_held


def draft_comparison(net, topology, state, legal, draft, cuts, cursor, actions):
    """Describe a verified event from the agent's draft without replaying it.

    A selected cut remains an observation about the *old* run. Neither the
    firing count nor a shared machine identifies a live timed state or job.
    This function has no access to the execution cursor or the action mask
    for writing. Only the executor can authorize reuse.
    """
    if draft is None or draft.cost is None:
        return None
    live = tuple(state.marking)
    same = [k for k, (m, _, _, _) in draft.steps.items()
            if k >= cursor and tuple(m) == live]
    exact = [k for k in same if np.array_equal(draft.steps[k][1], state.residual)]
    # A shared marking with different clocks is useful context, never a
    # remaining-time reference. Avoid picking among ambiguous occurrences.
    if len(exact) == 1:
        cut, relation = exact[0], "timed_state"
    elif len(same) == 1:
        cut, relation = same[0], "marking"
    else:
        # Follow the agent's own selected events in order, without comparing
        # cut indices to progress in a different schedule. A repeated firing
        # of the same transition need not refer to the same job token.
        observed = Counter(actions)
        pending, previous = [], []
        for k in cuts:
            if k < cursor or k not in draft.steps:
                continue
            t = draft.actions[k]
            move = topology.moves.get(t)
            shared = any((net.minus[p, t] or net.plus[p, t]) and
                         any(net.minus[p, a] or net.plus[p, a] for a in legal)
                         for p in topology.resources)
            if t in legal or (move and live[move[0]]) or shared:
                if observed[t] <= draft.actions[:k].count(t):
                    pending.append(k)
                elif t in legal or (move and live[move[0]]):
                    previous.append(k)
        if not (pending or previous):
            return None
        cut, relation = pending[0] if pending else previous[-1], "resource"
    t = int(draft.actions[cut])
    m, residual, clock, wait = draft.steps[cut]
    from rss.core.full_schedule import State
    before = _residual_rows(net, State(m, residual, clock))
    now = _residual_rows(net, state)
    resources = [p for p in topology.resources if net.minus[p, t] or net.plus[p, t]]
    live_wait = legal.get(t)
    label = {"timed_state": "same marking and timers", "marking": "same marking, different timers",
             "resource": "different state, selected resource event"}[relation]
    lines = [f"Draft {draft.draw}@{cut} (finish {draft.cost:g}, {label}). "
             f"At {clock:g}, T{t} fired after {wait:g}. "
             + (f"Now T{t} would wait {live_wait:g}." if live_wait is not None else f"Now T{t} is unavailable.")]

    def capacity(mark, rows, p):
        split = _machine_allocation(net, topology, mark, rows, topology.resources.index(p))
        return f"{int(mark[p])} free" + (f", {split[0]} processing, {split[1]} ready-held" if split else "")

    for p in resources[:3]:
        change = int(net.plus[p, t]) - int(net.minus[p, t])
        lines.append(f"p{p} (T{t} free capacity change {change:+d}) "
                     f"draft {capacity(m, before, p)} vs now {capacity(live, now, p)}.")
    if t in topology.moves:
        source, dest = topology.moves[t]
        def queue(rows):
            times = rows.get(source, ())
            return f"{sum(x == 0 for x in times)} ready, {sum(x > 0 for x in times)} processing"
        lines.append(f"Input p{source} draft {queue(before)} vs now {queue(now)}.")
        if net.op_time[dest] > 0:
            # Already-running operations still active when this event fired.
            # No projection or simulated continuation of the live schedule.
            overlap = [p for p, times in before.items() if any(x > wait for x in times)]
            if overlap:
                counts = ", ".join(f"p{p} {sum(x > wait for x in before[p])}/"
                                   f"{sum(x > 0 for x in now.get(p, []))}" for p in overlap[:3])
                lines.append(f"At the draft start of p{dest}, other operations still active (then/now): {counts}.")
    lines.append("Decide whether this coordination still fits the live queues. Use only current legal choices.")
    return dict(draw=draft.draw, cut=int(cut), relation=relation, transition=t,
                resources=list(map(int, resources)), source_clock=float(clock), source_wait=float(wait),
                live_clock=float(state.clock), live_wait=live_wait, text="\n".join(lines))


def system_status_block(net, state, legal: Mapping[int, float], *,
                        topology: Optional[_SystemTopology] = None, top: int = 4) -> str:
    """Summarize measured queue, occupancy and immediate firing effects.

    The waits come from the timed simulator. Marking changes, progress and
    structural enabling use only the current Petri net and its arc matrices.
    """
    topology = topology if topology is not None else system_status_topology(net)
    marking = np.asarray(state.marking, dtype=np.int64)
    rows = _residual_rows(net, state)
    resources = topology.resources
    limit = max(1, int(top))
    finished = {p for family in topology.families for p in family
                if net.goal[p] and not np.any(net.minus[p, :])}
    lines = ["# Timed manufacturing state"]
    if topology.downstream_load:
        work = np.zeros(len(resources))
        for p, times in rows.items():
            work += marking[p] * topology.downstream_load[p] + sum(times) * np.asarray(topology.holds[p])
        bounds = [f"p{p} ≥{work[i] / net.start[p]:g}" for i, p in enumerate(resources) if net.start[p] > 0]
        lines.append("Minimum remaining processing time per machine pool (capacity-adjusted): "
                     + ", ".join(bounds))
    progress = []
    completed_lots = total_lots = 0
    for family in topology.families:
        sources = [p for p in family if net.start[p]]
        goals = [p for p in family if p in finished]
        if not goals:
            continue
        total = sum(int(net.start[p]) for p in sources)
        done = sum(min(int(marking[p]), int(net.goal[p])) for p in goals)
        completed_lots += done
        total_lots += total
        ongoing = {p: rows[p] for p in family if p in rows and p not in finished}
        unprocessed = sum(
            sum(times) + int(marking[p]) * (topology.tail[p] - net.op_time[p])
            for p, times in ongoing.items()
        )
        positions = sorted(ongoing, key=lambda p: (-topology.tail[p], p))
        details = []
        for p in positions[:3]:
            active = ",".join(f"{remaining:g}" for remaining in ongoing[p] if remaining > 0)
            details.append(f"p{p}×{marking[p]}" + (f"[{active}]" if active else ""))
        locations = " ".join(details) or "-"
        if len(positions) > 3:
            locations += f" +{len(positions) - 3} places"
        label = "/".join(f"p{p}" for p in sources)
        progress.append((done == total, -unprocessed, label,
                         f"{label} {done}/{total} at goal, "
                         f"remaining work ≥{unprocessed:g}, at {locations}"))
    if progress:
        shown = sorted(progress)[:limit]
        lines.append(f"Completed lots {completed_lots}/{total_lots}. "
                     "Remaining processing summed across lots by source family. "
                     "Brackets show active timers. " + " | ".join(item[-1] for item in shown))
        if len(progress) > len(shown):
            lines.append(f"{len(progress) - len(shown)} further job families.")

    # A blocked entrant needs job tokens already ready at their oldest slots
    # and one or more unavailable resource units in this marking.
    blocked = {}
    for t, (source, _) in topology.moves.items():
        if source not in rows:
            continue
        times = rows[source]
        if net.op_time[source] and (len(times) != marking[source] or times[-1] > 0):
            continue
        short = tuple(p for p in resources if net.minus[p, t] > marking[p])
        if short:
            blocked[t] = short
    machine_lines = []
    for i, p in enumerate(resources):
        shortages = [t for t, missing in blocked.items() if p in missing]
        releasing = [(wait, t) for t, wait in legal.items() if net.plus[p, t] > net.minus[p, t]]
        ready = [t for t, wait in legal.items() if wait == 0 and net.minus[p, t] > net.plus[p, t]]
        occupancy = _machine_allocation(net, topology, marking, rows, i)
        text = f"p{p}: {marking[p]}/{net.start[p]} free"
        if occupancy is not None:
            productive, held = occupancy
            text += f", {productive} processing, {held} held by ready jobs"
        if shortages:
            text += " | ready queued " + ", ".join(_lab(t) for t in shortages[:3])
            if len(shortages) > 3:
                text += f" (+{len(shortages) - 3})"
        if ready:
            text += " | can start " + ", ".join(_lab(t) for t in ready[:3])
        if releasing:
            wait, transition = min(releasing)
            text += f" | earliest enabled release {_lab(transition)} at +{wait:g}"
        machine_lines.append((-len(shortages), int(marking[p]), p, text))
    lines.extend(item[-1] for item in sorted(machine_lines)[:limit + 2])
    if len(machine_lines) > limit + 2:
        lines.append(f"{len(machine_lines) - limit - 2} further resources.")

    changes = []
    for t, wait in legal.items():
        difference = net.plus[:, t] - net.minus[:, t]
        impacts = [f"p{p} {marking[p]}→{marking[p] + difference[p]} free"
                   for p in resources if difference[p]]
        if not impacts:
            continue
        successor = marking + difference
        unlocked = [other for other in blocked if np.all(successor >= net.minus[:, other])]
        source, dest = topology.moves.get(t, (None, None))
        if dest is not None and net.op_time[dest]:
            impacts.append(f"p{source}→p{dest} starts {net.op_time[dest]:g} work")
        if unlocked:
            impacts.append("enables " + ", ".join(_lab(other) for other in unlocked[:3]))
        changes.append((not unlocked, t, f"{_lab(t)} +{wait:g}: " + ", ".join(impacts)))
    if changes:
        lines.append("Immediate effects of selected enabled firings. "
                     + " | ".join(item[-1] for item in sorted(changes)[:limit]))
    return "\n".join(lines)


# ------------------------------------------------------------ C3 candidate effects
def candidate_block(net, state, roller, *, tail: Optional[np.ndarray] = None,
                    k: int = 5) -> str:
    """For each legal next firing: clock advance and the resulting lower bound.

    This is the block that turns a 38-way label choice into a small informed choice.
    ``delta`` is what the transition forces the clock to advance now; the bound after it
    is the earliest possible finish if the rest were chosen perfectly.  Ranking by that
    bound is not a rule the model must follow -- it is the consequence of each option,
    the same quantity the search is scored on.
    """
    from rss.core.full_schedule import remaining_time_bound

    M = np.asarray(state.marking, dtype=np.int64)
    R = np.asarray(state.residual, dtype=np.float64)
    if R.ndim == 1:
        R = R.reshape(np.asarray(roller.R0).shape)
    minus = np.asarray(net.minus)
    plus = np.asarray(net.plus)
    resources = net.resource_places
    jobs = net.job_places
    rows = []
    for t in np.nonzero(net.enabled(M))[0]:
        try:
            delta, _done, _ok, M2, R2 = roller.step_at(M, R, int(t))
        except Exception:                                  # noqa: BLE001
            continue
        try:
            bound = float(delta) + remaining_time_bound(net, M2, R2, tail=tail)
        except Exception:                                  # noqa: BLE001
            bound = float("nan")
        src = ",".join(f"p{p}" for p in jobs if minus[p, t]) or "-"
        dst = ",".join(f"p{p}" for p in jobs if plus[p, t]) or "-"
        takes = ",".join(f"p{p}×{int(minus[p, t])}" for p in resources if minus[p, t]) or "-"
        releases = ",".join(f"p{p}×{int(plus[p, t])}" for p in resources if plus[p, t]) or "-"
        rows.append({"t": int(t), "delta": float(delta), "bound": bound,
                     "src": src, "dst": dst, "takes": takes, "releases": releases})
    if not rows:
        return ""
    rows.sort(key=lambda x: (x["bound"], x["delta"]))
    keep = rows[:max(1, int(k))]
    lines = ["# Legal next firings and their consequence (lower bound = if the rest were "
             "optimal)"]
    for row in keep:
        lower_J = float(state.clock) + row["bound"]
        lines.append(f"{_lab(row['t'])}: advances clock {row['delta']:g}, job "
                     f"{row['src']}→{row['dst']}, takes {row['takes']}, releases "
                     f"{row['releases']}, finish no earlier than {lower_J:g} (absolute clock)")
    if len(rows) > len(keep):
        lines.append(f"({len(rows) - len(keep)} further legal firings have a later bound)")
    return "\n".join(lines)


# ------------------------------------------------------------ C4 failure ledger
def failure_ledger(store, *, anchor: Mapping, k: int = 4) -> str:
    """Verified edit outcomes at the same timed state and under the same edit budget."""
    fields = ("marking", "residual", "window", "budget", "tail_after")
    scope = tuple(anchor.get(key) for key in fields)
    rows = store.con.execute(
        "select round_id, J, parent_j, lcp, anchor_json from draw "
        "where training_protocol='anchor_suffix' and exact=1 and replay_ok=1 "
        "and J is not null and parent_j is not null and anchor_json is not null "
        "order by round_id desc, slot")
    lost, won = [], []
    for rr, J, par, lcp, raw in rows:
        old = json.loads(raw)
        if old.get("clock") is None or tuple(old.get(key) for key in fields) != scope:
            continue
        delta = float(J) - float(par)
        item = {"round": int(rr), "remaining": float(J) - float(old["clock"]),
                "delta": delta, "lcp": int(lcp or 0)}
        (won if delta < -1e-9 else lost).append(item)
        if len(won) + len(lost) >= k + 4:
            break
    lines = ["# Verified edits at this timed state and horizon"]
    if not (lost or won):
        return "\n".join([*lines, "No comparable verified edit in this run."])
    if won:
        best = min(won, key=lambda x: x["remaining"])
        lines.append(f"Best here: round {best['round']} used {best['remaining']:g} remaining time "
                     f"({best['delta']:+g} vs its parent).")
    for item in lost[:int(k)]:
        lines.append(f"Round {item['round']}: {item['remaining']:g} remaining time "
                     f"({item['delta']:+g} vs its parent), copied {item['lcp']} leading label(s).")
    return "\n".join(lines)


# ----------------------------------------------------------------- C5 menu brief
def menu_brief(cards: Sequence, record_J: Optional[float], *, kind: str = "junction",
               top: int = 6) -> str:
    """Menu options with the quantity the choice is actually about.

    A junction card used to read "state step 46: 2 routes, arrival 1200..1300, remaining
    145..210" -- the model had to infer that the composed makespan is
    ``min arrival + min remaining``.  It is printed now, together with the gap to the
    record, and the list is ordered by it.
    """
    scored = []
    for card in cards:
        pred = None
        try:
            pred = float(card.arrival_lo) + float(card.remaining_lo)
        except AttributeError:
            leg = getattr(card, "leg", None)
            pred = None if leg is None else float(leg)
        scored.append((pred, card))
    scored.sort(key=lambda x: (x[0] is None, x[0]))
    lines = []
    for pred, card in scored[:int(top)]:
        text = card.render()
        if pred is not None:
            if kind == "junction":
                gap = ("" if record_J is None
                       else f", Δ {pred - float(record_J):+.0f} vs record")
                text = f"{text} -> joined makespan would be {pred:g}{gap}"
            else:
                text = f"{text} -> this piece alone takes {pred:g}"
        lines.append(text)
    head = ("# Options (each line is a real recorded state or piece; the joined makespan "
            "is the sum of the two measured halves)")
    return head + "\n" + "\n".join(lines)


# ---------------------------------------------------------- C6 previous round
def progress_block(store, round_idx: int, *, k: int = 6) -> str:
    """The last few rounds' best and median, so a proposal has a sense of progress."""
    try:
        rows = list(store.con.execute(
            "select round_id, min(J), count(*) from draw where J is not null and "
            "round_id<=? group by round_id order by round_id desc limit ?",
            (int(round_idx), int(k))))
    except Exception:                                      # noqa: BLE001
        return ""
    if not rows:
        return ""
    lines = ["# Recent rounds (own proposals, verified only)"]
    for rr, best, n in rows:
        lines.append(f"round {int(rr)}: best {float(best):g} over {int(n)} executed")
    return "\n".join(lines)


def fill(blocks: Sequence[str], limit: int, fallback: str = "") -> str:
    """Join blocks, dropping optional tail blocks to stay under ``limit`` characters.

    The prompts are tokenised by the caller; this keeps the *text* under a conservative
    character budget so the required blocks never get truncated from the left.
    """
    out: list[str] = []
    used = 0
    for block in blocks:
        if not block:
            continue
        if used + len(block) + 2 > int(limit):
            continue
        out.append(block)
        used += len(block) + 2
    return "\n\n".join(out) if out else fallback
