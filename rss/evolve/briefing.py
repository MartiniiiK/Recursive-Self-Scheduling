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
