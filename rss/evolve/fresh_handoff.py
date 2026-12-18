"""Measured replay-versus-draft intervals for existing fresh segment prompts."""
from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache

import numpy as np

from rss.evolve.agent_archive import _read_case
from rss.intention.dispatch_experience import dispatch_state_key
from rss.policy.llm import choice_label


class ReplayHandoffs:
    def __init__(self, runner, round_id):
        self.runner = runner
        self.round_id = round_id
        self.cards = {}
        self.by_draw = defaultdict(list)
        self.at_state = {}
        self.child = {}
        self.load = lru_cache(maxsize=32)(lambda draw: _read_case(runner, draw))
        for draw, cut, stop, parent, j, y, origin, endpoint, elapsed, previous in runner.store.con.execute("""
                select i.draw_id,i.cut,i.stop,i.rival,i.rival_cut,i.rival_stop,
                       i.origin,i.endpoint,i.elapsed,i.previous from system_revision_interval i
                join system_outcome o on o.draw_id=i.draw_id and o.parent_draw=i.rival
                join system_outcome p on p.draw_id=i.rival
                where o.exact and p.exact and i.round_id<? and o.round_id<? and p.round_id<o.round_id
                  and i.elapsed<i.previous
                order by o.J, o.round_id desc, i.draw_id, i.cut""", (round_id, round_id)):
            self.by_draw[draw].append(dict(source=draw, parent=parent, cut=cut, stop=stop,
                                           parent_cut=j, parent_stop=y, origin=origin, endpoint=endpoint,
                                           elapsed=elapsed, previous=previous))
            self.at_state.setdefault(origin, draw)
            self.at_state.setdefault(endpoint, draw)
            self.child.setdefault(parent, draw)
        self.default = next(iter(self.by_draw), None)

    def match(self, cases, key, budget):
        # Consult the agent's cases first. A default witness also has to match
        # an observed position on the path; it is never an imposed opening.
        draws = dict.fromkeys([*(c.draw for c in cases), *(self.child.get(c.draw) for c in cases),
                               self.at_state.get(key), self.default])
        candidates = []
        for priority, draw in enumerate(draws):
            if draw not in self.by_draw:
                continue
            source = self.load(draw)
            for position in source.cuts_by_state.get(key, ()):
                for span in self.by_draw[draw]:
                    distance = span["cut"] - position
                    if position == span["stop"]:
                        phase = "handoff"
                    elif span["cut"] < position < span["stop"] and span["stop"]-position < budget:
                        phase = "conditional_rejoin"
                        distance = span["stop"] - position
                    elif 0 <= distance < budget:
                        phase = "origin" if distance == 0 else "conditional"
                    else:
                        continue
                    candidates.append(((phase.startswith("conditional"), priority, max(0, distance),
                                        span["elapsed"] - span["previous"]), span, phase))
        if not candidates:
            return None
        _, span, phase = min(candidates, key=lambda item: item[0])
        cache_key = span["source"], span["cut"], span["parent_cut"], phase
        if cache_key in self.cards:
            return self.cards[cache_key]
        source = self.load(span["source"])
        parent = self.load(span["parent"])
        cut, j = span["cut"], span["parent_cut"]
        stop, y = span["stop"], span["parent_stop"]
        m, residual, start, _ = source.steps[cut]
        exp = self.runner._system
        starts = [source.actions[cut], parent.actions[j]]
        roles = []
        for action in starts:
            jobs = [f"p{p}({int(m[p])} present)" for p in exp.job_input[action]]
            take = [f"p{p}({int(m[p])} free)" for p in exp.takes[action]]
            release = [f"p{p}" for p in exp.releases[action]]
            work = [f"p{p}({exp.net.op_time[p]:g})" for p in exp.job_output[action]]
            roles.append(f"{choice_label(action)} from {','.join(jobs) or '-'}, "
                         f"take {','.join(take) or '-'}, release {','.join(release) or '-'}, "
                         f"next work {','.join(work) or '-'}")
        active = np.asarray(residual).reshape(exp.shape).max(axis=1)
        busy = ','.join(f'p{p}({active[p]:g})' for p in np.flatnonzero(active > 0)) or 'none'
        after = source.cost - (start + span["elapsed"])
        parent_after = parent.cost - (parent.steps[j][2] + span["previous"])
        final_gap = span["previous"] - span["elapsed"] + parent_after - after

        # Count only measured shared states in forward order, normalizing out
        # the arrival difference already present before this edit.
        retained = min(final_gap, span["previous"] - span["elapsed"])
        last_parent = y
        for k in range(stop+1, len(source.actions)):
            mark, timers, arrival, _ = source.steps[k]
            peers = parent.cuts_by_state.get(dispatch_state_key(mark, timers), ())
            index = bisect_right(peers, last_parent)
            if index < len(peers):
                last_parent = peers[index]
                gap = (parent.steps[last_parent][2] - parent.steps[j][2]) - (arrival - start)
                retained = min(retained, gap)
        retained = max(0.0, retained)

        def sequence(case, begin, end):
            labels = ' '.join(choice_label(a) for a in case.actions[begin:min(begin+4,end)])
            if not labels:
                return 'finished'
            return labels + (' ...' if end-begin > 4 else '')

        scope = {"origin": "At these queues and timers", "handoff": "You are at the measured rejoin",
                 "conditional_rejoin": "This segment may reach the historical rejoin; consider the next allocation there",
                 "conditional": "If these fork conditions arise in this segment, compare the two options"}[phase]
        text = (f"{scope}. Replay {source.draw} vs draft {parent.draw}. At the fork: "
                f"{' / '.join(roles)}; active timers (max per place) {busy}. "
                f"First waits {source.steps[cut][3]:g}/{parent.steps[j][3]:g}. "
                f"Observed orders {sequence(source,cut,stop)} / {sequence(parent,j,y)} "
                f"rejoined the same timed state in {span['elapsed']:g}/{span['previous']:g}. "
                f"From rejoin: {sequence(source,stop,len(source.actions))} / "
                f"{sequence(parent,y,len(parent.actions))}, remaining {after:g}/{parent_after:g}. "
                f"Lead kept at subsequent measured joins and finish: {retained:g}. "
                f"Net lead at finish measured from fork: {final_gap:+g}. Other orders are open.")
        # A third witnessed continuation can expose the downstream choice that
        # lost this advantage, even when the edit and draft share their tail.
        alternate = self.runner.store.con.execute(
            """select remaining,draw_id,cut from system_visit where state_key=? and round_id<?
               order by remaining desc,draw_id,cut limit 1""", (span["endpoint"], self.round_id)).fetchone()
        counterexample = None
        if alternate and alternate[0] > max(after, parent_after):
            remaining, draw, k = alternate
            other = self.load(draw)
            text += (f" Another completion from that rejoin ({draw}) took {remaining:g} remaining, "
                     f"starting {sequence(other,k,len(other.actions))}.")
            counterexample = dict(draw=draw, cut=k, remaining=remaining)
        card = dict(span, phase=phase, counterexample=counterexample, text=text,
                    source_first=starts[0], parent_first=starts[1], source_after=after,
                    parent_after=parent_after, retained=retained, finish_gain=final_gap)
        self.cards[cache_key] = card
        return card


def audit_handoffs(episode):
    """Follow actually shown comparisons across segment boundaries using executed states."""
    displays = [seg for seg in episode.segments if seg.get("replay_handoff")]
    if not displays:
        return
    visits = defaultdict(list)
    for cut, step in enumerate(episode.fired_steps):
        visits[dispatch_state_key(step["marking"], step["residual"])].append((cut, step["clock"]))
    end = episode.state
    visits[dispatch_state_key(end.marking, end.residual)].append((len(episode.actions), end.clock))
    for seg in displays:
        card = seg["replay_handoff"]

        def first(key, minimum):
            return next((v for v in visits[key] if v[0] >= minimum), None)

        origin = join = None
        if card["phase"] in ("handoff", "conditional_rejoin"):
            join = first(card["endpoint"], seg["start"])
        else:
            origin = first(card["origin"], seg["start"])
            if origin:
                join = first(card["endpoint"], origin[0] + 1)
        result = dict(segment_first=episode.actions[seg["start"]], origin=None, rejoin=None)
        for name, visit in (("origin", origin), ("rejoin", join)):
            if visit:
                k, clock = visit
                action = episode.actions[k] if k < len(episode.actions) else None
                result[name] = dict(cut=k, clock=clock, action=action,
                                    in_shown_segment=seg["start"] <= k < seg["stop"])
        if origin and join:
            result["elapsed"] = join[1] - origin[1]
        seg["handoff_observation"] = result
