"""Measured losses against the reference frozen when a replay point was selected."""

from __future__ import annotations

import json
import math

from rss.intention.dispatch_experience import dispatch_state_key


def _window(actions, waits, start, size):
    return list(zip(actions[start:start + size], waits[start:start + size]))


def _format_window(window):
    return " ".join(f"T{a}(+{dt:g})" for a, dt in window)


def _contrast(actions, waits, cut, ref, ref_cut):
    # Both suffixes start at the same timed state. Absolute step numbers can differ.
    offset = 0
    length = min(len(actions), len(ref["actions"]) - ref_cut)
    while offset < length and actions[offset] == ref["actions"][ref_cut + offset]:
        offset += 1
    if offset == length:
        return {"shared": offset}
    i, j = cut + offset, ref_cut + offset
    size = min(4, length - offset)
    actual = _window(actions, waits, offset, size)
    witness = _window(ref["actions"], ref["deltas"], j, size)
    return {"shared": offset, "actual_step": i + 1, "ref_step": j + 1,
            "actual_window": actual, "ref_window": witness,
            "wait_delta": sum(w for _, w in actual) - sum(w for _, w in witness)}


def _localized_loss(w, cut, ref, ref_cut):
    """From a shared timed state, find a slower order reaching no better work-in-progress."""
    def state(trace, step):
        return tuple(trace["states"][step - 1]), tuple(trace["rs"][step - 1])

    ref_steps = {state(ref, j): j for j in range(ref_cut, len(ref["actions"]) + 1)}
    best = None
    for start in range(cut, len(w["actions"])):
        other = ref_steps.get(state(w, start))
        if other is None or other >= len(ref["actions"]) or w["actions"][start] == ref["actions"][other]:
            continue
        for end in range(start + 1, min(start + 4, len(w["actions"])) + 1):
            marking, timers = state(w, end)
            for stop in range(other + 1, min(other + 4, len(ref["actions"])) + 1):
                other_marking, other_timers = state(ref, stop)
                if marking != other_marking or any(b > a for a, b in zip(timers, other_timers)):
                    continue
                elapsed = w["g"][end - 1] - w["g"][start - 1]
                alternative = ref["g"][stop - 1] - ref["g"][other - 1]
                loss = elapsed - alternative
                if loss > 1e-9 and (best is None or loss > best["wait_delta"]):
                    best = dict(state=dispatch_state_key(*state(w, start)), actual_step=start + 1,
                                ref_step=other + 1, actual_window=_window(w["actions"], w["deltas"],
                                                                          start, end - start),
                                ref_window=_window(ref["actions"], ref["deltas"], other, stop - other),
                                wait_delta=loss)
    return best


class ContinuationFailures:
    def __init__(self, con):
        self.con = con
        con.execute("""create table if not exists system_continuation_failure (
            draw_id text primary key, round_id integer not null, state_key text not null,
            cut integer not null, reference_draw text, reference_cut integer,
            selected_J real, actual_J real, overrun real, detail_json text not null)""")
        con.execute("create index if not exists continuation_failure_state "
                    "on system_continuation_failure(state_key, round_id)")
        cols = {c[1] for c in con.execute("pragma table_info(system_continuation_failure)")}
        if "loss_state" not in cols:
            con.execute("alter table system_continuation_failure add column loss_state text")
        if "localized_checked" not in cols:
            con.execute("alter table system_continuation_failure add column localized_checked integer default 0")
        con.execute("create index if not exists continuation_loss_state "
                    "on system_continuation_failure(loss_state, round_id)")
        # A resumed run may predate this table. Use its recorded anchor, never a newer witness.
        rows = con.execute("""
            select o.draw_id,o.round_id,d.anchor_json,d.witness_json,o.J,o.exact
            from system_outcome o join draw d using(draw_id)
            where o.cut>0 and json_extract(d.anchor_json,'$.system.baseline') is not null
            and (o.exact=0 or o.J>json_extract(d.anchor_json,'$.system.baseline')+1e-9)
            and not exists(select 1 from system_continuation_failure f where f.draw_id=o.draw_id
                           and f.localized_checked=1)
        """)
        for draw, rr, raw_anchor, raw_w, cost, exact in rows:
            anchor = json.loads(raw_anchor)
            w = json.loads(raw_w) if exact and raw_w else None
            self.observe(draw, rr, anchor, cost if exact else None, w)

    def observe(self, draw, rr, anchor, cost, witness):
        info = anchor.get("system") or {}
        baseline = info.get("baseline")
        key = info.get("state_key")
        cut = len(anchor.get("prefix") or [])
        if not cut or not key or baseline is None or (cost is not None and cost <= baseline + 1e-9):
            return
        source, ref_cut = info.get("reference_draw"), info.get("reference_cut")
        overrun = cost - baseline if cost is not None else None
        detail = {}
        localized = None
        if cost is None:
            detail["reason"] = info.get("failure") or "no verified completion"
            partial = info.get("partial_suffix") or []
            actions = [a for a, _ in partial]
            waits = [dt for _, dt in partial]
            arrival = anchor.get("clock")
            actual_key = key
        elif witness is not None:
            # Online witnesses are objects; restores read their serialized fields.
            w = witness if isinstance(witness, dict) else vars(witness)
            actions, waits = w["actions"][cut:], w["deltas"][cut:]
            arrival = w["g"][cut - 1]
            actual_key = dispatch_state_key(w["states"][cut - 1], w["rs"][cut - 1])
        else:
            actions, waits, arrival, actual_key = [], [], None, None
        row = self.con.execute(
            "select witness_json from draw where draw_id=? and round_id<? and exact=1 and replay_ok=1",
            (source, rr)).fetchone()
        ref = json.loads(row[0]) if row and row[0] else None
        if (ref and isinstance(ref_cut, int) and 0 < ref_cut < len(ref["actions"])
                and actual_key == key and arrival is not None
                and dispatch_state_key(ref["states"][ref_cut - 1], ref["rs"][ref_cut - 1]) == key
                and math.isclose(arrival + ref["J"] - ref["g"][ref_cut - 1], baseline,
                                 rel_tol=0.0, abs_tol=1e-6)):
            detail.update(_contrast(actions, waits, cut, ref, ref_cut))
            if cost is not None:
                localized = _localized_loss(w, cut, ref, ref_cut)
                if localized:
                    detail["localized"] = localized
        else:
            detail["unavailable"] = "selected reference could not be verified"
        self.con.execute("""
            insert into system_continuation_failure
            (draw_id,round_id,state_key,cut,reference_draw,reference_cut,selected_J,actual_J,
             overrun,detail_json,loss_state,localized_checked) values (?,?,?,?,?,?,?,?,?,?,?,1)
            on conflict(draw_id) do update set loss_state=excluded.loss_state,
                detail_json=excluded.detail_json,localized_checked=1
        """, (draw, rr, key, cut, source, ref_cut, baseline, cost, overrun, json.dumps(detail),
              localized["state"] if localized else None))

    def candidates(self, rr, incumbent):
        # Only retry a measured loss. Earlier arrival and proven remaining time determine competitiveness.
        # Give new failures a chance; space retries of unresolved states further apart.
        return self.con.execute("""
            with failures as (
                select loss_state as state_key,max(round_id) as last_loss,
                       max(json_extract(detail_json,'$.localized.wait_delta')) as loss
                from system_continuation_failure where round_id<? and loss_state is not null
                group by loss_state
            ), quality as (
                select f.state_key,min(v.arrival)+min(v.remaining) as attainable
                from failures f join system_visit v using(state_key)
                where v.round_id<? group by f.state_key
            ), retries as (
                select o.state_key,max(o.round_id) as last_retry,count(distinct o.round_id) as n
                from system_outcome o join draw d using(draw_id)
                where o.round_id<? and json_extract(d.anchor_json,'$.system.replay_kind')='failure_revisit'
                group by o.state_key
            )
            select f.state_key from failures f join quality q using(state_key)
            left join retries r using(state_key)
            where (r.n is null or ?-r.last_retry>min(6,r.n))
            and not exists (select 1 from system_outcome o where o.state_key=f.state_key
                            and o.round_id>=f.last_loss and o.round_id<? and o.local_gain>1e-9)
            order by (q.attainable < ?) desc, coalesce(r.n,0), q.attainable,
                     f.loss desc, f.last_loss desc, f.state_key
        """, (rr, rr, rr, rr, rr, incumbent if incumbent is not None else 0))

    def observations(self, rr, key, draws):
        """All exact-state failures count. Only an explicitly read case gets a narrative."""
        attempts, incomplete, gaps, details = 0, 0, [], []
        for row in self.con.execute(
                "select draw_id,reference_draw,selected_J,actual_J,overrun,detail_json "
                "from system_continuation_failure where (loss_state=? or state_key=?) and round_id<? "
                "order by round_id,draw_id", (key, key, rr)):
            attempts += 1
            if row[3] is None:
                incomplete += 1
            elif row[4] is not None:
                gaps.append(float(row[4]))
            if row[0] in draws and json.loads(row[5]).get("actual_window") is not None:
                details.append(self._detail(row, key))
        if not attempts:
            return ""
        text = f"At this entry or loss state, {attempts} recorded failures, {incomplete} unfinished."
        if gaps:
            text += f" Finish gaps vs their own entry references {min(gaps):+g} to {max(gaps):+g}."
        return "\n".join([text, *details])

    def prompt(self, rr, key):
        row = self.con.execute(
            "select draw_id,reference_draw,selected_J,actual_J,overrun,detail_json "
            "from system_continuation_failure where (loss_state=? or state_key=?) and round_id<? "
            "and json_extract(detail_json,'$.actual_window') is not null "
            "order by (loss_state is ?) desc, (actual_J is not null) desc, "
            "case when loss_state=? then json_extract(detail_json,'$.localized.wait_delta') end desc, "
            "round_id desc,overrun desc,draw_id limit 1", (key, key, rr, key, key)).fetchone()
        if row is None:
            return ""
        return self._detail(row, key)

    @staticmethod
    def _detail(row, key):
        draw, source, baseline, cost, gap, raw = row
        detail = json.loads(raw)
        local = detail.get("localized")
        if local and local["state"] == key:
            return (f"{draw} step {local['actual_step']} {_format_window(local['actual_window'])} vs "
                    f"{source} step {local['ref_step']} {_format_window(local['ref_window'])}. "
                    f"Same end marking, reference residual timers all equal or shorter. "
                    f"Extra elapsed {local['wait_delta']:g}. "
                    f"Whole attempt {gap:+g} against its original reference.")
        result = (f"finish {cost:g} vs {baseline:g} at the attempt's arrival ({gap:+g})."
                  if cost is not None else f"{detail['reason']}. No measured finish.")
        return (f"{draw} vs {source}: shared {detail['shared']} firings after the anchor, "
                f"first difference at steps {detail['actual_step']}/{detail['ref_step']} (1-based). "
                f"Attempt {_format_window(detail['actual_window'])}, reference {_format_window(detail['ref_window'])}. "
                f"Window wait difference {detail['wait_delta']:+g}, {result}\n"
                "The finish gap includes later decisions. Choose whether to change the "
                "opening order or keep it and revise the later handoff.")
