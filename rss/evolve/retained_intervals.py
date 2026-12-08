"""Retrospective timing comparisons using completed, self-generated witnesses only."""
from collections import Counter, defaultdict
import json
from types import SimpleNamespace

from rss.evolve.coordination import EPS, Path, intervals


def initialize(con):
    con.execute("""create table if not exists system_revision_interval (
        round_id integer, draw_id text, cut integer, stop integer, rival text,
        rival_cut integer, rival_stop integer, origin text, endpoint text,
        elapsed real, previous real, credit real, primary key(draw_id,cut,rival,rival_cut))""")
    con.execute("create index if not exists revision_reference on system_revision_interval(rival,round_id)")
    con.execute("create index if not exists revision_endpoints on system_revision_interval(origin,endpoint,round_id)")
    con.execute("""create table if not exists system_replay_loss (
        draw_id text, cut integer, loss real, facts text not null, primary key(draw_id,cut))""")
    con.execute(
        """create table if not exists system_retained_interval (
        draw_id text, round_id integer, cut integer, state_key text,
        rival text, retained real, credit real, facts text, primary key(draw_id,cut))"""
    )
    con.execute(
        "create index if not exists retained_state on system_retained_interval(state_key,round_id)"
    )


def preserved_intervals(a, b, i, j, seen):
    # Work backwards: a lead that disappears at any subsequent shared state
    # cannot be attributed to this interval even if it reappears before finish.
    aligned = set()
    spans = list(intervals(a, b, i, j, aligned))
    floor = b.clock[-1] - a.clock[-1]
    for i, j, x, y in reversed(spans):
        origin = b.clock[j] - a.clock[i]
        end = b.clock[y] - a.clock[x]
        floor = min(floor, end)
        saved = floor - origin
        floor = min(floor, origin)
        if (i, j) in seen:
            continue
        if saved > EPS and a.keys[i] == b.keys[j]:
            yield i, j, x, y, end - origin, saved
    seen.update(aligned)


def _waits(path, start, stop):
    waits = Counter()
    for k in range(start, stop):
        waits[path.actions[k]] += path.clock[k + 1] - path.clock[k]
    return waits


def observe_revision(experience, rr, row, paths):
    """Compare durations between matching endpoints, independently of terminal rank."""
    a = paths[row["draw_id"]]
    info = row["anchor"]["system"]
    con = experience.con
    refs = list(dict.fromkeys(filter(None, [info.get("parent_draw"), *info.get("archive_cases", ())])))
    refs = [ref for ref in refs if con.execute(
        "select 1 from system_outcome where draw_id=? and exact=1 and round_id<?", (ref,rr)).fetchone()]
    if not refs:
        prior = con.execute("select draw_id from system_outcome where round_id<? and exact=1 "
                            "order by J,round_id,draw_id limit 1", (rr,)).fetchone()
        if prior:
            refs.append(prior[0])
    for ref in refs:
        if ref not in paths:
            raw, _ = experience._segment_witness(ref)
            if not raw or raw.get("J") is None:
                continue
            paths[ref] = Path(experience, ref, SimpleNamespace(**raw), 0)
        b = paths[ref]
        for i,j,x,y in intervals(a,b,0,0):
            if i < a.start or a.keys[i] != b.keys[j] or a.keys[x] != b.keys[y]:
                continue
            elapsed, previous = a.clock[x]-a.clock[i], b.clock[y]-b.clock[j]
            if previous < elapsed - EPS:
                # A newly observed comparison can reveal an older donor. Its actions
                # enter memory without being relabelled as samples of the live policy.
                con.execute("insert or ignore into system_revision_interval values (?,?,?,?,?,?,?,?,?,?,?,?)",
                            (rr,ref,j,y,a.draw,i,x,b.keys[j],b.keys[y],previous,elapsed,0.))
            if elapsed >= previous - EPS:
                continue
            # Local evidence stays retrievable even when a later decision lost the lead.
            prior_time, = con.execute("select min(elapsed) from system_revision_interval "
                                      "where origin=? and endpoint=? and round_id<?",
                                      (a.keys[i],a.keys[x],rr)).fetchone()
            baseline = previous if prior_time is None else min(previous, prior_time)
            adv = max(0., baseline-elapsed) / max(1., baseline)
            con.execute("insert or replace into system_revision_interval values (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (rr,a.draw,i,x,ref,j,y,a.keys[i],a.keys[x],elapsed,previous,adv))


def observe_replay_loss(experience, rr, row, paths):
    """Use only the completed reference frozen when this replay was selected."""
    info = row["anchor"]["system"]
    ref, cut = info.get("reference_draw"), info.get("reference_cut")
    baseline = info.get("baseline")
    if info["root"] or ref is None or cut is None or baseline is None or row["J"] <= baseline + EPS:
        return
    prior = experience.con.execute(
        "select 1 from system_outcome where draw_id=? and exact=1 and round_id<?", (ref, rr)
    ).fetchone()
    if not prior:
        return
    if ref not in paths:
        w, _ = experience._segment_witness(ref)
        paths[ref] = Path(experience, ref, SimpleNamespace(**w), 0)
    fast, slow = paths[ref], paths[row["draw_id"]]
    start = slow.start
    if not 0 <= cut < len(fast.actions) or start >= len(slow.actions):
        return
    ref_remaining = fast.clock[-1] - fast.clock[cut]
    if fast.keys[cut] != slow.keys[start] or abs(slow.clock[start] + ref_remaining - baseline) > 1e-6:
        return
    overrun = row["J"] - baseline
    for i,j,x,y,lead,saved in preserved_intervals(fast,slow,cut,start,set()):
        if fast.actions[i] == slow.actions[j] or fast.keys[x] != slow.keys[y]:
            continue
        loss = min(saved, overrun)
        facts = dict(arm=dict(cut=j,stop=y,action=slow.actions[j]),
                     other=dict(draw=ref,action=fast.actions[i],cut=i,stop=x),
                     state=slow.keys[j],join_state=slow.keys[y],lead=-lead,
                     finish=-overrun,retained=-saved,history=ref_remaining,
                     baseline=baseline,reference_cut=cut,source="replay_loss",
                     terminal=y==len(slow.actions) or x==len(fast.actions))
        experience.con.execute("insert or replace into system_replay_loss values (?,?,?,?)",
                               (slow.draw,j,loss,json.dumps(facts)))


def observe(experience, rr, current, paths, best):
    """Keep one evidenced interval per divergence. Slow witnesses explain;
    only improvement over the pre-round best remaining time earns local credit."""
    con = experience.con
    slow = {}
    for a in current:
        winners = {}
        compared = defaultdict(set)
        for k in range(a.start, len(a.actions)):
            state = a.keys[k]
            if state not in best:
                continue
            if state not in slow:
                if k == 0:
                    row = con.execute(
                        "select J,draw_id,0 from system_outcome where exact and round_id<? "
                        "order by J desc,draw_id limit 1",
                        (rr,),
                    ).fetchone()
                else:
                    row = con.execute(
                        "select remaining,draw_id,cut from system_visit where state_key=? and round_id<? "
                        "order by remaining desc,draw_id,cut limit 1",
                        (state, rr),
                    ).fetchone()
                slow[state] = row
            ref = slow[state]
            if not ref or a.clock[-1] - a.clock[k] >= ref[0] - EPS:
                continue
            _, draw, cut = ref
            if draw not in paths:
                raw, _ = experience._segment_witness(draw)
                paths[draw] = Path(experience, draw, SimpleNamespace(**raw), 0)
            b = paths[draw]
            if a.keys[k] != b.keys[cut] or (k, cut) in compared[draw]:
                continue
            for i, j, x, y, lead, saved in preserved_intervals(a, b, k, cut, compared[draw]):
                history = best.get(a.keys[i])
                if history is None:
                    continue
                remaining = a.clock[-1] - a.clock[i]
                credit = max(0.0, min(saved, history[0] - remaining))
                if i not in winners or saved > winners[i][0]:
                    winners[i] = saved, b, j, x, y, lead, credit, history[0]
        for i, (saved, b, j, x, y, lead, credit, history) in winners.items():
            _record(experience, rr, a, b, i, j, x, y, lead, saved, credit, history)


def _record(experience, rr, a, b, i, j, x, y, lead, saved, credit, history):
    fast_wait, slow_wait = _waits(a, i, x), _waits(b, j, y)
    t = max(slow_wait.keys() | fast_wait.keys(), key=lambda t: (slow_wait[t] - fast_wait[t], -t))
    facts = dict(
        arm=a.arm(experience, i, x),
        other=b.arm(experience, j, y),
        state=a.keys[i],
        join_state=a.keys[x] if a.keys[x] == b.keys[y] else None,
        terminal=x == len(a.actions) or y == len(b.actions),
        route=Counter(a.actions[i:x]) != Counter(b.actions[j:y]),
        history=history,
        lead=lead,
        retained=saved,
        source="historical_interval",
        finish=(b.clock[-1] - b.clock[j]) - (a.clock[-1] - a.clock[i]),
        wait_action=t,
        wait=[fast_wait[t], slow_wait[t]],
    )
    experience.con.execute(
        "insert or replace into system_retained_interval values (?,?,?,?,?,?,?,?)",
        (a.draw, rr, i, a.keys[i], b.draw, saved, credit, json.dumps(facts)),
    )


def evidence(f):
    a, b = f["arm"], f["other"]
    endpoint = "completion" if f["terminal"] else "a shared timed state"
    kind = "different routes" if f["route"] else "different operation orders"
    return (
        f"Same marking and residual clocks, {kind}. {a['draw']}[{a['cut']}:{a['stop']}] "
        f"vs {b['draw']}[{b['cut']}:{b['stop']}], starting T{a['action']} vs T{b['action']}: elapsed "
        f"{a['join']-a['arrival']:g} vs {b['join']-b['arrival']:g} to {endpoint}; "
        f"at least {f['retained']:g} of the lead persisted through finish. "
        f"Clock advance at T{f['wait_action']}: {f['wait'][0]:g} vs {f['wait'][1]:g}; "
        f"processing overlap {a['overlap']:g} vs {b['overlap']:g}. "
        "These measurements describe the whole interval."
    )
