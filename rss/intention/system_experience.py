"""Archive and decision evidence for self-generated, whole-system scheduling."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import hashlib
from itertools import combinations
import json
import math
from types import SimpleNamespace

import numpy as np

from rss.core.full_schedule import remaining_time_bound, tail_time
from rss.evolve import plan_experience
from rss.evolve.positions import resource_inputs
from rss.intention.dispatch_experience import dispatch_state_key
from rss.intention.continuation_failures import ContinuationFailures
from rss.intention.feasibility import FeasibilityMemory, marking_key
from rss.evolve import retained_intervals
from rss.intention.segment_replay import SegmentReplay, comparison_pairs, segment_evidence


_EPS = 1e-9
_OPENINGS = 24
_EXPLORATORY_OPENINGS = 8
_FAMILY_MEMBERS = 4
_FOCUS_STATES = 32
_EARLY_CUT = 12

_SCHEMA = """
create table if not exists system_lesson(
    round_id integer not null, state_key text not null, pattern text not null,
    slower text not null, faster text not null, gap real not null, detail text not null,
    primary key(round_id, state_key, slower, faster)
);
create index if not exists system_lesson_pattern on system_lesson(pattern, round_id);
create index if not exists system_lesson_state on system_lesson(state_key, round_id);
create table if not exists system_opening(
    opening text primary key, draw_id text not null, round_id integer not null,
    J real not null, opening_bound real not null, actions_json text not null,
    cuts_json text not null, family text
);
create table if not exists system_state_witness(
    state_key text not null, action integer not null, remaining real not null,
    draw_id text not null, cut integer not null,
    primary key(state_key, action)
);
create table if not exists system_state_action(
    state_key text not null, action integer not null, remaining real not null,
    draw_id text not null, n integer not null, primary key(state_key, action)
);
create table if not exists system_evidence(
    draw_id text not null, cut integer not null, round_id integer not null,
    state_key text not null, pattern text not null, action integer not null,
    alternate integer not null, alternate_draw text not null,
    gain real not null, relative_gain real not null, paired integer not null default 0,
    primary key(draw_id, cut)
);
create index if not exists system_evidence_pattern on system_evidence(pattern, state_key);
create table if not exists system_outcome(
    draw_id text primary key, round_id integer not null, parent_draw text,
    cut integer not null, state_key text, J real, reference_J real, local_gain real,
    global_gain real, exact integer not null, opening text
);
create index if not exists system_outcome_state on system_outcome(state_key);
create table if not exists system_focus(
    state_key text primary key, draw_id text not null, round_id integer not null,
    family text not null, J real not null, actions_json text not null,
    cut_json text not null, gain real not null, record integer not null, following integer not null
);
"""


@dataclass(frozen=True)
class SystemTarget:
    prefix: tuple[int, ...]
    parent_draw: str
    reference_j: float
    historical_action: int
    arrival: float
    lower_bound: float
    evidence: str
    state_key: str
    actions: tuple[int, ...]
    reference_draw: str | None = None
    reference_cut: int | None = None
    family: str = ""
    replay_kind: str = "archive"
    contention_actions: tuple[int, ...] = ()
    contention_kind: str | None = None
    segment_timings: dict | None = None


@dataclass(frozen=True)
class _Contention:
    actions: tuple[int, int]
    kind: str
    resources: tuple[int, ...]
    detail: str


@dataclass(frozen=True)
class _Decision:
    cut: int
    state: str
    action: int
    clock: float
    bound: float
    rivals: dict[int, str]

    def values(self):
        return self.cut, self.state, self.action, self.clock, self.bound, self.rivals


@dataclass(frozen=True)
class _Attempt:
    round_id: int
    kind: str
    gain: float


@dataclass(frozen=True)
class _TargetCandidate:
    target: SystemTarget
    novelty: int
    score: float
    priority: float
    attempts: tuple[_Attempt, ...]
    contention: _Contention | None

    @property
    def state(self):
        return self.target.state_key

    @property
    def family(self):
        return self.target.family


@dataclass
class _Schedule:
    draw: str
    j: float
    actions: list[int]
    opening: str
    family: str
    bound: float
    start: int
    visits: list[tuple[str, int, float, int]]
    decisions: list[_Decision]
    group: str | None = None
    global_gain: float = 0.0

def _batches(values):
    keys = sorted(set(values))
    for i in range(0, len(keys), 400):
        yield keys[i:i + 400]


def _signed(value):
    return int(value > _EPS) - int(value < -_EPS)


def _encode(value):
    return json.dumps(value, separators=(",", ":"))


def _read_decision(cut):
    return _Decision(*cut[:5], {int(action): pattern for action, pattern in cut[5].items()})


class SystemExperience:
    """Retain measured openings and compare genuinely different actions at exact states."""

    def __init__(self, store, net, roller):
        self.con = store.con
        self.replay = {}
        self.early_cuts = {}
        self.target_stats = {}
        self.net = net
        self.initial_residual = np.asarray(roller.R0, dtype=float).ravel()
        self.shape = np.asarray(roller.R0).shape
        self.tail = tail_time(net)
        self.takes = resource_inputs(net)
        self.initial_level = net.phi(net.start)
        self.releases = {t: tuple(int(p) for p in net.resource_places if net.plus[p, t] > 0)
                         for t in range(net.n_t)}
        self.timed_inputs = {
            t: np.flatnonzero((net.minus[:, t] > 0) & (net.op_time > 0))
            for t in range(net.n_t)
        }
        self.job_input = {
            t: tuple(p for p in net.job_places if net.minus[p, t] > 0)
            for t in range(net.n_t)
        }
        self.job_output = {
            t: tuple(p for p in net.job_places if net.plus[p, t] > 0)
            for t in range(net.n_t)
        }
        self.opening_depth = max(2, (net.H + 2) // 3)
        # Execute individual statements to leave transaction ownership with the runner.
        for statement in _SCHEMA.strip().split(";"):
            if statement.strip():
                self.con.execute(statement)
        if not self._has_column("system_evidence", "paired"):
            self.con.execute("alter table system_evidence add column paired integer not null default 0")
        if not self._has_column("system_opening", "family"):
            self.con.execute("alter table system_opening add column family text")
        if self.con.execute("select 1 from system_outcome where exact=1 limit 1").fetchone() and (
            not self.con.execute("select 1 from system_state_witness limit 1").fetchone()
            or self.con.execute("select 1 from system_opening where family is null limit 1").fetchone()
        ):
            self._restore_witnesses()
        self.segments = SegmentReplay(self.con)
        self.failures = ContinuationFailures(self.con)
        plan_experience.initialize(self.con)
        self.feasibility = FeasibilityMemory(self.con, net.start)

    def _has_column(self, table, name):
        return any(column[1] == name for column in self.con.execute(f"pragma table_info({table})"))

    def _restore_witnesses(self):
        """Rebuild exact references and resource families when resuming a previous ledger."""
        self.con.execute("delete from system_opening")
        sources = self.con.execute(
            "select o.draw_id, o.round_id, o.J, d.actual_json, d.witness_json "
            "from system_outcome o join draw d on d.draw_id=o.draw_id "
            "where o.exact=1 and d.witness_json is not null order by o.round_id, d.slot")
        for draw, round_id, j, actions_json, witness_json in sources:
            actions = json.loads(actions_json)
            witness = SimpleNamespace(**json.loads(witness_json))
            schedule = self._measure(draw, witness, actions, j, start=0)
            self._store_visits(schedule)
            self._store_opening(schedule, round_id)
        self._limit_archive()

    def _opening(self, actions, clocks):
        # Group simultaneous acquisitions on each machine. Changes in interleaving
        # across independent machines must not buy extra representatives.
        orders = {p: [] for p in self.net.resource_places}
        for cut, (t, clock) in enumerate(zip(actions, clocks)):
            for p in self.takes[t]:
                groups = orders[p]
                if not groups or groups[-1][0] != clock:
                    groups.append((clock, cut, []))
                groups[-1][2].append(t)
        early = [[p, [sorted(ts) for _, cut, ts in groups if cut < self.opening_depth]]
                 for p, groups in orders.items()]
        family = [[p, [sorted(ts) for _, _, ts in groups[:2]]] for p, groups in orders.items()]
        if not orders:
            early = actions[:self.opening_depth]
            family = actions[:min(4, self.opening_depth)]
        return hashlib.sha256(_encode([early, family]).encode()).hexdigest(), _encode(family)

    def _wait(self, action, marking, clocks):
        # The physical simulator advances to the largest residual of the
        # oldest tracked token on a timed input place.
        places = self.timed_inputs[action]
        slots = marking[places] - 1
        tracked = (0 <= slots) & (slots < self.shape[1])
        return float(np.max(clocks[places[tracked], slots[tracked]], initial=0.0))

    def _pattern(self, first, other, wait_first, wait_other, shared, cut, marking):
        phase = min(3, 4 * cut // max(self.net.H, 1))
        queues = [min(2, sum(int(marking[p]) for p in self.job_input[t])) for t in (first, other)]
        return "op:" + _encode([first, other, phase, shared, wait_first <= _EPS,
                                 wait_other <= _EPS, _signed(wait_first - wait_other), queues])

    def _rivals(self, chosen, marking, clocks, legal, cut):
        wait = self._wait(chosen, marking, clocks)
        rivals = {}
        for other in legal:
            if other == chosen:
                continue
            shared = tuple(p for p in self.takes[chosen] if p in self.takes[other]
                           and self.net.minus[p, chosen] + self.net.minus[p, other] > marking[p])
            uses_resource = (self.takes[chosen] or self.releases[chosen]
                             or self.takes[other] or self.releases[other])
            alternative = self._wait(other, marking, clocks)
            if shared or (uses_resource and abs(wait - alternative) > _EPS):
                rivals[other] = self._pattern(chosen, other, wait, alternative, shared, cut, marking)
        return rivals

    def _early_contention(self, marking, clocks, legal):
        """Find a pair whose execution order changes capacity or processing time."""
        for first, other in combinations(legal, 2):
            shared = tuple(p for p in self.takes[first] if p in self.takes[other]
                           and (marking[p] + self.net.plus[p, first] <
                                self.net.minus[p, first] + self.net.minus[p, other]
                                or marking[p] + self.net.plus[p, other] <
                                self.net.minus[p, first] + self.net.minus[p, other]))
            if shared:
                machines = ", ".join(f"p{p}" for p in shared)
                return _Contention((first, other), "shared_capacity", shared,
                                   f"T{first} and T{other} compete for capacity on {machines}.")

        waits = {action: self._wait(action, marking, clocks) for action in legal}
        waiting = sorted((t for t in legal if waits[t] > _EPS), key=lambda t: (waits[t], t))
        for ready in legal:
            if waits[ready] > _EPS or not self.takes[ready]:
                continue
            for other in waiting:
                # A ready acquisition can process while an independent operation
                # waits; reversing the order gives the new token less processing.
                timed_output = any(self.net.op_time[p] > _EPS and marking[p] < self.shape[1]
                                   and p not in self.job_input[other] and p not in self.job_output[other]
                                   for p in self.job_output[ready])
                if timed_output:
                    return _Contention((ready, other), "parallel_wait", self.takes[ready],
                                       f"T{ready} can start processing now. T{other} would advance "
                                       f"the clock by {waits[other]:g} first.")
        return None

    def _early_decisions(self, draw, path, j):
        """Inspect the timed snapshots of a verified opening, including after releases."""
        if draw in self.early_cuts:
            return self.early_cuts[draw]
        row = self.con.execute("select witness_json from draw where draw_id=?", (draw,)).fetchone()
        if not row or not row[0]:
            return []
        witness = json.loads(row[0])
        if tuple(witness["actions"]) != path:
            return []
        decisions = []
        for cut in range(1, min(_EARLY_CUT, len(path) // 3) + 1):
            chosen = path[cut]
            marking = np.asarray(witness["states"][cut - 1], dtype=np.int64)
            clocks = np.asarray(witness["rs"][cut - 1], dtype=float).reshape(self.shape)
            legal = tuple(map(int, np.flatnonzero(self.net.enabled(marking))))
            contention = self._early_contention(marking, clocks, legal)
            if contention is None:
                continue
            previous = path[cut - 1]
            previous_marking = witness["states"][cut - 2] if cut > 1 else self.net.start
            if (self.releases[previous] and witness["deltas"][cut - 1] > _EPS
                    and int(np.count_nonzero(self.net.enabled(previous_marking))) == 1):
                contention = replace(contention, detail=(
                    f"The preceding mandatory firing T{previous} released a resource. "
                    f"{contention.detail}"))
            clock = float(witness["g"][cut - 1])
            bound = _finish_bound(self.net, marking, clocks, self.tail, clock, j)
            key = dispatch_state_key(marking, clocks.ravel())
            phase = max(0, self.net.phi(marking) - self.initial_level)
            rivals = self._rivals(chosen, marking, clocks, legal, phase)
            decisions.append((_Decision(cut, key, chosen, clock, bound, rivals), contention))
        self.early_cuts[draw] = decisions
        return decisions

    def _measure(self, draw, witness, actions, j, start):
        opening, family = self._opening(actions, witness.g)
        opening_bound = j
        decisions = []
        visits = []
        for cut, chosen in enumerate(actions):
            if not cut:
                marking, residual, clock = self.net.start, self.initial_residual, 0.0
            else:
                marking = witness.states[cut - 1]
                residual = witness.rs[cut - 1]
                clock = float(witness.g[cut - 1])
            marking = np.asarray(marking, dtype=np.int64)
            clocks = np.asarray(residual, dtype=float).reshape(self.shape)
            state = dispatch_state_key(marking, clocks.ravel())
            visits.append((state, chosen, j - clock, cut))
            if cut == self.opening_depth:
                opening_bound = _finish_bound(self.net, marking, clocks, self.tail, clock, j)
            legal = tuple(map(int, np.flatnonzero(self.net.enabled(marking))))
            if len(legal) < 2:
                continue
            phase_step = max(0, self.net.phi(marking) - self.initial_level)
            rivals = self._rivals(chosen, marking, clocks, legal, phase_step)
            if rivals:
                bound = _finish_bound(self.net, marking, clocks, self.tail, clock, j)
                decisions.append(_Decision(cut, state, chosen, clock, bound, rivals))
        return _Schedule(draw, j, actions, opening, family, opening_bound, start, visits,
                         decisions)

    def _history(self, states):
        history = defaultdict(dict)
        for batch in _batches(states):
            params = ",".join("?" for _ in batch)
            sql = ("select state_key, action, remaining, draw_id, n from system_state_action "
                   f"where state_key in ({params})")
            for key, action, remaining, draw, count in self.con.execute(sql, batch):
                history[key][action] = (remaining, draw, count)
        return history

    def _witnesses(self, states):
        witnesses = defaultdict(dict)
        for batch in _batches(states):
            params = ",".join("?" for _ in batch)
            sql = ("select state_key, action, remaining, draw_id, cut from system_state_witness "
                   f"where state_key in ({params})")
            for key, action, remaining, draw, cut in self.con.execute(sql, batch):
                witnesses[key][action] = (remaining, draw, cut)
        return witnesses

    def _attempt_history(self, states, round_id):
        attempts = defaultdict(list)
        for batch in _batches(states):
            params = ",".join("?" for _ in batch)
            sql = ("select o.state_key, o.round_id, "
                   "coalesce(json_extract(d.anchor_json, '$.system.replay_kind'),'archive') as kind, "
                   "max(coalesce(o.local_gain,0)) from system_outcome o join draw d "
                   "on d.draw_id=o.draw_id and d.round_id=o.round_id "
                   f"where o.cut>0 and o.round_id<? and o.state_key in ({params}) "
                   "group by o.state_key,o.round_id,kind order by o.state_key,o.round_id desc")
            for key, attempt_round, kind, gain in self.con.execute(sql, (round_id, *batch)):
                attempts[key].append(_Attempt(attempt_round, kind, gain))
        return attempts

    @staticmethod
    def _failed_streak(attempts):
        return next((i for i, attempt in enumerate(attempts) if attempt.gain > _EPS), len(attempts))

    def _on_cooldown(self, attempts, round_id):
        if not attempts:
            return False
        streak = self._failed_streak(attempts)
        return round_id - attempts[0].round_id <= min(6, 2 ** min(streak, 3) - 1)

    def _replay_window(self, draw, cut):
        if draw not in self.replay:
            row = self.con.execute("select actual_json from draw where draw_id=?", (draw,)).fetchone()
            if not row or not row[0]:
                return ""
            self.replay[draw] = json.loads(row[0])
        actions = " ".join(f"T{t}" for t in self.replay[draw][cut:cut + 4])
        return f" Verified short continuation: {actions}." if actions else ""

    def _segment_witness(self, draw):
        payload, family = self.con.execute(
            "select witness_json,json_extract(anchor_json,'$.system.opening_family') "
            "from draw where draw_id=?", (draw,)).fetchone()
        return json.loads(payload), family

    def _segment_target(self, round_id, incumbent, used, *, retry=False):
        candidates = self.failures.candidates if retry else self.segments.opportunities
        for key, in candidates(round_id, incumbent):
            if key in used:
                continue
            pairs = comparison_pairs(self.segments.visits(key, round_id))
            early, short = pairs[0][0], pairs[1][0]
            draw, cut, arrival, remaining, action = early
            other, other_cut, _, short_remaining, _ = short
            w, family = self._segment_witness(draw)
            m = np.asarray(w["states"][cut - 1] if cut else self.net.start)
            clocks = np.asarray(w["rs"][cut - 1] if cut else self.initial_residual).reshape(self.shape)
            bound = _finish_bound(self.net, m, clocks, self.tail, arrival, arrival + remaining)
            if incumbent is not None and bound >= incumbent - _EPS:
                continue
            if retry:
                evidence = f"Best verified remaining time at this decision: {short_remaining:g}."
            else:
                other_w, _ = self._segment_witness(other)
                evidence = segment_evidence(self.net, pairs, {draw: w, other: other_w})
            return SystemTarget(tuple(w["actions"][:cut]), draw, arrival + short_remaining,
                                action, arrival, bound,
                                evidence,
                                key, tuple(map(int, np.flatnonzero(self.net.enabled(m)))),
                                other, other_cut, family or "",
                                "failure_revisit" if retry else "segment_comparison",
                                segment_timings={"parent_arrival": arrival, "parent_remaining": remaining,
                                                 "reference_arrival": short.arrival,
                                                 "reference_remaining": short_remaining})

    def _gain_junction(self, round_id, incumbent, used):
        """Replay the first measured opportunity in the winning continuation."""
        rows = self.con.execute("""
            select c.state_key,c.draw_id,c.cut,o.J,c.lead,c.rival,c.round_id,c.terminal
            from system_coordination_junction c join system_outcome o using(draw_id)
            where c.round_id<? and o.exact
            order by c.terminal,o.J,c.cut,c.lead desc,c.draw_id""", (round_id,)).fetchall()
        history = self._attempt_history({row[0] for row in rows} - used, round_id)
        for key, draw, cut, cost, saved, parent, won_round, terminal in rows:
            if key in used:
                continue
            attempts = [a for a in history[key] if a.kind == "gain_junction" and a.round_id > won_round]
            if self._on_cooldown(attempts, round_id):
                continue
            w, family = self._segment_witness(draw)
            m = np.asarray(w["states"][cut - 1] if cut else self.net.start)
            clocks = np.asarray(w["rs"][cut - 1] if cut else self.initial_residual).reshape(self.shape)
            actions = tuple(map(int, np.flatnonzero(self.net.enabled(m))))
            if len(actions) < 2:
                continue
            arrival = w["g"][cut - 1] if cut else 0.
            bound = _finish_bound(self.net, m, clocks, self.tail, arrival, cost)
            if incumbent is not None and bound >= incumbent - _EPS:
                continue
            remaining, ref_draw, ref_cut = min(self._witnesses([key])[key].values())
            ref_arrival = self._segment_witness(ref_draw)[0]["g"][ref_cut-1] if ref_cut else 0.
            endpoint = "completion (whole interval only)" if terminal else "the next shared timed state"
            evidence = (f"At this decision {draw} changed resource use against {parent}. "
                        f"It reached {endpoint} {saved:g} earlier from here. "
                        f"Best verified remaining time {remaining:g}.")
            return SystemTarget(tuple(w["actions"][:cut]), draw, arrival + remaining,
                                w["actions"][cut], arrival, bound, evidence, key, actions,
                                ref_draw, ref_cut, family or "", "gain_junction",
                                segment_timings={"source_rival": parent, "source_saved": saved,
                                                 "terminal_only": bool(terminal),
                                                 "source_cut": cut, "source_round": won_round,
                                                 "parent_arrival": arrival, "parent_remaining": cost-arrival,
                                                 "reference_arrival": ref_arrival,
                                                 "reference_remaining": remaining})

    def _feasibility_target(self, round_id, used, learned):
        ranked = []
        for mark, bad, good, draw, cut, n, rounds, direct in self.feasibility.contrasts():
            if not direct and rounds < 2:
                continue
            errors, opportunities, mastered = self.feasibility.recent(mark, bad, good)
            if mastered:
                learned.add(mark)
            elif errors:
                ranked.append((errors/opportunities, errors, direct, mark, bad, good, draw, cut,
                               n, rounds, opportunities))
        for _, errors, direct, mark, bad, good, draw, cut, n, rounds, opportunities in sorted(ranked, reverse=True):
            w, family = self._segment_witness(draw)
            m = np.asarray(w["states"][cut-1] if cut else self.net.start)
            clocks = np.asarray(w["rs"][cut-1] if cut else self.initial_residual).reshape(self.shape)
            key = dispatch_state_key(m, clocks.ravel())
            if key in used:
                continue
            # Space retries by physical marking, including cuts at the root. Makespan gains
            # at this cut belong to the separate timing objective.
            recent = self.con.execute("""select 1 from draw where round_id >= ? and round_id < ?
                and json_extract(anchor_json,'$.system.replay_kind')='feasibility'
                and json_extract(anchor_json,'$.system.segment_timings.marking')=? limit 1""",
                (round_id-2,round_id,mark)).fetchone()
            if recent:
                continue
            arrival = w["g"][cut-1] if cut else 0.
            remaining, ref, ref_cut = min(self._witnesses([key])[key].values())
            bound = _finish_bound(self.net,m,clocks,self.tail,arrival,arrival+remaining)
            return SystemTarget(tuple(w["actions"][:cut]),draw,arrival+remaining,good,arrival,bound,
                                self.feasibility.describe(bad,good,n,direct),key,
                                tuple(map(int,np.flatnonzero(self.net.enabled(m)))),ref,ref_cut,
                                family or "", "feasibility",
                                segment_timings=dict(marking=mark,rejected=bad,completed_action=good,
                                                     witness=draw,witness_cut=cut,failed_draws=n,
                                                     failed_rounds=rounds,direct=bool(direct),
                                                     free_errors=errors,free_opportunities=opportunities))

    def retained_prompt(self, state, rr, offered=None):
        rows = self.con.execute(
            "select facts from system_retained_interval where state_key=? and round_id<? "
            "order by json_extract(facts,'$.arm.remaining'),credit desc,retained desc,round_id desc,draw_id",
            (state,rr))
        for raw, in rows:
            f = json.loads(raw)
            if offered is None or all(f[side]["action"] in offered for side in ("arm","other")):
                return retained_intervals.evidence(f)
        return ""

    def _retained_target(self, rr, incumbent, used, learned):
        rows = self.con.execute(
            """select facts from (select *,row_number() over (
            partition by state_key order by json_extract(facts,'$.arm.remaining'),credit desc,
            retained desc,round_id desc,draw_id) as rank
            from system_retained_interval where round_id<?) where rank=1 and state_key not in
            (select state_key from system_outcome o join draw d using(draw_id)
             where o.round_id>=? and o.round_id<? and
             json_extract(d.anchor_json,'$.system.replay_kind')='retained_interval')
            order by round_id desc,credit desc,retained desc,draw_id""", (rr,rr-2,rr))
        fallback = None
        for raw, in rows:
            f = json.loads(raw)
            state, arm = f["state"], f["arm"]
            if state in used:
                continue
            if arm["cut"] == 0:
                observations = """select c.rr,d.J,c.slot,c.cut,c.menu from system_free_choice c
                    join draw d on d.draw_id=c.draw where c.cut=0 and d.exact and d.replay_ok and c.rr<?"""
                params = (rr,)
            else:
                observations = """select c.rr,v.remaining,c.slot,c.cut,c.menu from system_visit v
                    join system_free_choice c on c.draw=v.draw_id and c.cut=v.cut
                    where v.state_key=? and c.rr<?"""
                params = (state,rr)
            recent = self.con.execute(
                f"select * from ({observations}) where ? in (select value from json_each(menu)) "
                "and ? in (select value from json_each(menu)) order by rr desc,slot desc,cut desc limit 8",
                (*params,arm["action"],f["other"]["action"])).fetchall()
            if len(recent)>=4 and len({v[0] for v in recent})>=2 and all(
                    v[1] <= arm["remaining"]+_EPS for v in recent):
                continue
            # Either witnessed prefix can reach the exact divergence. A slower
            # suffix may still have the earlier arrival or pass a retired hazard.
            prefixes = []
            for side in (arm, f["other"]):
                w, family = self._segment_witness(side["draw"])
                cut = side["cut"]
                downstream = bool(learned and cut and (marking_key(self.net.start) in learned or
                                  any(marking_key(s) in learned for s in w["states"][:cut-1])))
                prefixes.append((downstream,side,w,family))
            downstream,side,w,family = min(prefixes,key=lambda p:(not p[0],p[1]["arrival"]))
            cut = side["cut"]
            m = np.asarray(w["states"][cut-1] if cut else self.net.start)
            clocks = np.asarray(w["rs"][cut-1] if cut else self.initial_residual).reshape(self.shape)
            legal = tuple(map(int,np.flatnonzero(self.net.enabled(m))))
            if len(legal)<2:
                continue
            rem, ref, ref_cut = min(self._witnesses([state])[state].values())
            arrival = side["arrival"]
            bound = _finish_bound(self.net,m,clocks,self.tail,arrival,arrival+rem)
            if incumbent is not None and bound >= incumbent-_EPS:
                continue
            target = SystemTarget(tuple(w["actions"][:cut]),side["draw"],arrival+rem,
                                  side["action"],arrival,bound,retained_intervals.evidence(f),
                                  state,legal,ref,ref_cut,family or "", "retained_interval",
                                  segment_timings=dict(source=arm["draw"], rival=f["other"]["draw"],
                                                       retained=f["retained"],downstream=downstream))
            if downstream or not learned:
                return target
            if fallback is None:
                fallback = target
        return fallback

    def targets(self, round_id, limit, incumbent) -> list[SystemTarget]:
        """Give early physical choices and productive replay their own cohort budgets."""
        early_quota = min(2, max(1, limit // 2)) if limit > 0 else 0
        self.target_stats = {
            "early_contention_requested": early_quota,
            "early_contention_available": 0,
            "early_contention_eligible": 0,
            "early_contention_selected": 0,
            "early_contention_fallback": None,
            "productive_recall_selected": 0,
            "gain_junction_selected": 0,
            "feasibility_selected": 0,
            "segment_comparison_selected": 0,
            "failure_revisit_selected": 0,
            "failure_groups_returned_to_fresh": 0,
        }
        if limit <= 0:
            return []
        candidates = []
        archive = self.con.execute(
            "select family, draw_id, J, actions_json, cuts_json from system_opening "
            "where round_id < ? order by J, draw_id", (round_id,))
        for family, draw, j, actions, cuts in archive:
            path = tuple(json.loads(actions))
            candidates.extend((family, draw, j, path, _read_decision(cut), "archive", 0.0, None, 0)
                              for cut in json.loads(cuts))
            candidates.extend((family, draw, j, path, decision, "early_contention", 0.0, contention, 0)
                              for decision, contention in self._early_decisions(draw, path, j))
        focus = self.con.execute(
            "select family, draw_id, J, actions_json, cut_json, gain, record, following, round_id "
            "from system_focus f where round_id<? and round_id>=? and exists (select 1 "
            "from system_coordination_junction c where c.draw_id=f.draw_id and c.state_key=f.state_key)", (round_id, round_id - 8))
        for family, draw, j, actions, cut, gain, record, following, won_round in focus:
            kind = "after_win" if following else "winning_state"
            priority = (0.12 + 2 * gain + 0.15 * record) * (0.85 if following else 1.0)
            candidates.append((family, draw, j, tuple(json.loads(actions)), _read_decision(json.loads(cut)),
                               kind, priority, None, won_round))

        candidates = [candidate for candidate in candidates
                      if incumbent is None or candidate[4].bound < incumbent - _EPS]
        keys = {candidate[4].state for candidate in candidates}
        history = self._history(keys)
        # Revisit a decision for which independent slow continuations have a
        # measured alternative. Cooldowns and the fixed early quota still apply.
        loss_support = {}
        for batch in _batches(keys):
            marks = ",".join("?" for _ in batch)
            loss_support.update((key, (count, gap)) for key, count, gap in self.con.execute(
                f"select state_key,count(distinct slower),avg(gap) from system_lesson "
                f"where round_id<? and state_key in ({marks}) group by state_key", (round_id, *batch)))
        witnesses = self._witnesses(keys)
        target_attempts = self._attempt_history(keys, round_id)
        ranked = []
        stopped_focus = 0
        for family, draw, j, path, d, kind, priority, contention, won_round in candidates:
            attempts = tuple(target_attempts[d.state])
            if won_round:
                recall_attempts = tuple(attempt for attempt in attempts
                                        if attempt.round_id > won_round and attempt.kind == kind)
                missed = self._failed_streak(recall_attempts)
                if missed >= 3 or self._on_cooldown(recall_attempts, round_id):
                    stopped_focus += 1
                    continue
                priority *= 0.65 ** missed
            rivals = d.rivals
            observed = history[d.state]
            remaining, reference_draw, reference_cut = min(
                [(j - d.clock, draw, d.cut), *witnesses[d.state].values()])
            reference = d.clock + remaining
            action_counts = {a: observed.get(a, (None, None, 0))[2] for a in rivals}
            actions = sorted(rivals, key=lambda a: (action_counts[a], a))
            if len(actions) < 2:
                legal_recorded = set(witnesses[d.state]) - {d.action, *actions}
                actions.extend(sorted(legal_recorded)[:1])
            evidence = (f"Historical firing T{d.action} at this state. "
                        f"Best verified completion from here: {reference:g}."
                        + self._replay_window(reference_draw, reference_cut))
            if contention:
                evidence = f"{contention.detail} {evidence}"
                action_counts = {a: observed.get(a, (None, None, 0))[2] for a in contention.actions}
            scale = max(1.0, float(incumbent if incumbent is not None else j))
            potential = max(0.0, scale - d.bound) / scale
            novelty = sum(n == 0 for n in action_counts.values())
            score = (potential - 0.18 * d.cut / len(path)
                     - 0.035 * min(8, sum(action_counts.values())) - 0.035 * min(8, len(attempts))
                     - 0.32 * max(0.0, reference - scale) / scale + priority)
            losses, gap = loss_support.get(d.state, (0, 0.0))
            score += min(1.0, gap / scale) * losses / (losses + 2)
            target = SystemTarget(path[:d.cut], draw, reference, d.action, d.clock, d.bound,
                                  evidence, d.state, tuple(actions + [d.action]), reference_draw,
                                  reference_cut, family, kind,
                                  contention.actions if contention else (),
                                  contention.kind if contention else None)
            ranked.append(_TargetCandidate(target, novelty, score, priority, attempts, contention))

        early = [entry for entry in ranked if entry.contention]
        early_open = [entry for entry in early if not self._on_cooldown(entry.attempts, round_id)]
        early_states = {entry.state for entry in early_open}
        self.target_stats.update(early_contention_available=len({entry.state for entry in early}),
                                 early_contention_eligible=len(early_states),
                                 productive_recall_cooled=stopped_focus)
        recall = [entry for entry in ranked if entry.priority > 0]
        preferred_kind = "after_win" if round_id % 2 else "winning_state"
        recall.sort(key=lambda entry: (entry.target.replay_kind != preferred_kind,
                                      -entry.priority, -entry.score, entry.state))
        recall_pick = next((entry for entry in recall
                            if len(early_states - {entry.state}) >= min(early_quota, len(early_states))),
                           None)
        picked, families, states = [], set(), set()
        contention_classes = set()

        def pick(entry):
            picked.append(entry.target)
            states.add(entry.state)
            families.add(entry.family)
            if entry.contention:
                contention_classes.add((entry.contention.kind, entry.contention.resources))

        for _ in range(early_quota):
            available = [entry for entry in early_open if entry.state not in states
                         and (recall_pick is None or entry.state != recall_pick.state)]
            if not available:
                break
            chosen = min(available, key=lambda entry: (
                entry.family in families,
                (entry.contention.kind, entry.contention.resources) in contention_classes,
                len(entry.attempts), -entry.score, -entry.novelty, entry.state))
            pick(chosen)
        early_selected = len(picked)
        self.target_stats["early_contention_selected"] = early_selected
        if early_selected < early_quota:
            self.target_stats["early_contention_fallback"] = (
                "no_verified_contention" if not early else
                "states_in_cooldown" if len(early_states) < min(early_quota, len({e.state for e in early}))
                else "too_few_distinct_states"
            )
        if len(picked) < limit:
            next_recall = recall_pick or next((entry for entry in recall if entry.state not in states), None)
            junction = self._gain_junction(round_id, incumbent, states) if round_id % 2 else None
            retry_turn = round_id % 2 == 0 or (next_recall is None and junction is None)
            retry = self._segment_target(round_id, incumbent, states, retry=True) if retry_turn else None
            learned = set()
            viability = self._feasibility_target(round_id,states,learned) if round_id % 2 == 0 else None
            speed = self._retained_target(round_id,incumbent,states,learned)
            self.target_stats["mastered_failure_markings"] = len(learned)
            last_timing_kind = self.con.execute(
                """select json_extract(anchor_json,'$.system.replay_kind') as kind from draw
                where round_id<? and kind in ('retained_interval','gain_junction')
                order by round_id desc,slot limit 1""", (round_id,)).fetchone() if speed and junction else None
            if speed is not None and (speed.segment_timings["downstream"] or
                                      (viability is None and (not last_timing_kind or
                                                             last_timing_kind[0] != "retained_interval"))):
                picked.append(speed)
                states.add(speed.state_key)
                families.add(speed.family)
                self.target_stats["retained_interval_selected"] = 1
            elif viability is not None:
                picked.append(viability)
                states.add(viability.state_key)
                families.add(viability.family)
                self.target_stats["feasibility_selected"] = 1
            elif retry is not None:
                picked.append(retry)
                states.add(retry.state_key)
                families.add(retry.family)
                self.target_stats["failure_revisit_selected"] = 1
            elif junction is not None:
                picked.append(junction)
                states.add(junction.state_key)
                families.add(junction.family)
                self.target_stats["gain_junction_selected"] = 1
            elif retry_turn:
                # Leave this pair unassigned so the rollout starts both proposals at the root.
                limit -= 1
                self.target_stats["failure_groups_returned_to_fresh"] = 1
            elif next_recall is not None:
                pick(next_recall)

        if len(picked) < limit:
            segment = self._segment_target(round_id, incumbent, states)
            if segment is not None:
                picked.append(segment)
                states.add(segment.state_key)
                families.add(segment.family)
                self.target_stats["segment_comparison_selected"] = 1

        while len(picked) < limit:
            available = [entry for entry in ranked if not entry.contention and entry.state not in states]
            if not available:
                break
            active = [entry for entry in available if not self._on_cooldown(entry.attempts, round_id)]
            viable = active or available
            diverse = [entry for entry in viable if entry.family not in families] or viable
            if (round_id + len(picked)) % 3 == 0:
                selected = min(diverse, key=lambda entry: (-entry.novelty, -entry.score, entry.state))
            else:
                selected = min(diverse, key=lambda entry: (-entry.score, -entry.novelty, entry.state))
            pick(selected)
        self.target_stats["productive_recall_selected"] = sum(
            target.replay_kind in {"winning_state", "after_win"} for target in picked)
        return picked

    def context(self, round_id, state=None, recent=()) -> str:
        if state is None:
            return ""
        marking = np.asarray(state.marking, dtype=np.int64)
        clocks = np.asarray(state.residual, dtype=float).reshape(self.shape)
        legal = tuple(map(int, np.flatnonzero(self.net.enabled(marking))))
        if len(legal) < 2:
            return ""
        state_key = dispatch_state_key(marking, clocks.ravel())
        current = [(gap, detail) for key, _, _, _, gap, detail in recent if key == state_key]
        if current:
            return "Same timed state, this round: " + max(current)[1]
        observed = self._witnesses((state_key,))[state_key]
        ranked = sorted((remaining, t) for t, (remaining, _, _) in observed.items() if t in legal)
        visits = self.segments.visits(state_key, round_id) if ranked else []
        if len(visits) > 1:
            pairs = comparison_pairs(visits)
            draws = set()
            (early, late), (short, long) = pairs
            if late.arrival - early.arrival > _EPS:
                draws.update((early.draw, late.draw))
            if long.remaining - short.remaining > _EPS:
                draws.update((short.draw, long.draw))
            if draws:
                return segment_evidence(self.net, pairs, {d: self._segment_witness(d)[0] for d in draws})
        if ranked:
            completions = ", ".join(f"T{t} → {state.clock + remaining:g}" for remaining, t in ranked[:2])
            _, best = ranked[0]
            _, draw, start = observed[best]
            return (f"Same timed state, best verified completion by first firing: {completions}."
                    + self._replay_window(draw, start))

        # Generalized advice needs live role bindings. It is inserted by the dispatch prompt.
        return ""

    def observe(self, round_id, rows, incumbent) -> dict:
        """Store verified completions and only credit newly generated decisions."""
        self.feasibility.observe(round_id, rows, self.net.start)
        completed = []
        root_families = set()
        verified_families = set()
        known_families = {family for family, in self.con.execute(
            "select family from system_opening union "
            "select json_extract(anchor_json,'$.system.opening_family') from draw where round_id<?",
            (round_id,)) if family is not None}
        stored = {draw for draw, in self.con.execute(
            "select draw_id from system_outcome where round_id=?", (round_id,))}
        for row in rows:
            draw = row["draw_id"]
            if draw in stored:
                continue
            stored.add(draw)
            anchor = row.get("anchor") or {}
            prefix = anchor.get("prefix") or []
            info = row.get("system") or anchor.get("system") or {}
            parent = info.get("parent_draw") or anchor.get("parent_draw")
            reference = row.get("parent_J")
            exact = _verified(row)
            j = float(row["J"]) if exact else None
            if prefix:
                self.failures.observe(draw, round_id, anchor, j, row.get("witness"))
            global_gain = float(incumbent) - j if exact and incumbent is not None else None
            state_key = info.get("state_key")
            opening = None
            if exact:
                schedule = self._measure(draw, row["witness"], row["actual"], j, len(prefix))
                opening = schedule.opening
                info["opening_family"] = schedule.family
                if anchor.get("system") is not None:
                    anchor["system"]["opening_family"] = schedule.family
                verified_families.add(schedule.family)
                if not prefix:
                    root_families.add(schedule.family)
                if prefix:
                    state_key = schedule.visits[len(prefix)][0]
                    clock = j - schedule.visits[len(prefix)][2]
                    references = self._witnesses((state_key,))[state_key].values()
                    reference = min([reference if reference is not None else math.inf,
                                     *(clock + remaining for remaining, _, _ in references)])
                    if not math.isfinite(reference):
                        reference = None
                schedule.group = info.get("branch_group")
                schedule.global_gain = global_gain or 0.0
                completed.append(schedule)
            local = reference - j if exact and reference is not None else None
            self.con.execute(
                "insert into system_outcome values (?,?,?,?,?,?,?,?,?,?,?)",
                (draw, round_id, parent, len(prefix), state_key, j, reference, local,
                 global_gain, int(exact), opening))

        groups = {s.draw:s.group for s in completed}
        comparisons = 0
        paired_comparisons = 0
        for schedule in completed:
            self._store_visits(schedule)
            self.segments.record(schedule.draw, round_id, schedule.j, schedule.visits)
            self._store_opening(schedule, round_id)
            self._remember_gain(round_id, schedule)
            localized = {}
            for cut,source,credit,raw in self.con.execute(
                    "select cut,rival,credit,facts from system_coordination where round_id=? "
                    "and draw_id=? and credit>0 order by cut,credit desc,rival", (round_id,schedule.draw)):
                localized.setdefault(cut,(source,credit,json.loads(raw)))
            for decision in schedule.decisions:
                if decision.cut < schedule.start:
                    continue
                remaining = schedule.j - decision.clock
                state, action = decision.state, decision.action
                self.con.execute(
                    "insert into system_state_action values (?,?,?,?,1) "
                    "on conflict(state_key,action) do update set n=n+1, "
                    "remaining=min(remaining,excluded.remaining), "
                    "draw_id=case when excluded.remaining<remaining then excluded.draw_id "
                    "else draw_id end", (state, action, remaining, schedule.draw))

                if decision.cut not in localized:
                    continue
                source, gain, facts = localized[decision.cut]
                alternate = facts["other"]["action"]
                if alternate not in decision.rivals:
                    continue
                paired = int(bool(schedule.group and groups.get(source)==schedule.group))
                self.con.execute("insert into system_evidence values (?,?,?,?,?,?,?,?,?,?,?)",
                                 (schedule.draw,decision.cut,round_id,state,decision.rivals[alternate],
                                  action,alternate,source,gain,gain/max(1.,facts["history"]),paired))
                comparisons += 1
                paired_comparisons += paired

        self._limit_archive()
        self.con.execute(
            "delete from system_focus where state_key not in (select state_key from system_focus "
            "order by round_id desc, record desc, gain desc, state_key limit ?)", (_FOCUS_STATES,))
        return dict(self.summary(), verified_routes=len(completed), comparisons_added=comparisons,
                    paired_comparisons_added=paired_comparisons,
                    fresh=sum(not (row.get("anchor") or {}).get("prefix") for row in rows),
                    exact_repairs=sum(s.start > 0 for s in completed),
                    roots_opening_families=len(root_families),
                    proposal_opening_families=len(verified_families),
                    new_opening_families=len(verified_families - known_families),
                    **self.target_stats)

    def _store_visits(self, schedule):
        # Inherited firings can certify a feasible completion from a state.
        # Only separately recorded generated firings earn decision credit.
        self.con.executemany(
            "insert into system_state_witness values (?,?,?,?,?) "
            "on conflict(state_key,action) do update set remaining=excluded.remaining, "
            "draw_id=excluded.draw_id, cut=excluded.cut "
            "where excluded.remaining<system_state_witness.remaining",
            ((state, action, remaining, schedule.draw, cut)
             for state, action, remaining, cut in schedule.visits))

    def _store_opening(self, schedule, round_id):
        horizon = max(1, len(schedule.actions) // 2)
        cuts = [decision.values() for decision in schedule.decisions if 0 < decision.cut < horizon]
        self.con.execute(
            "insert into system_opening values (?,?,?,?,?,?,?,?) "
            "on conflict(opening) do update set draw_id=excluded.draw_id, "
            "round_id=excluded.round_id,J=excluded.J,opening_bound=excluded.opening_bound, "
            "actions_json=excluded.actions_json,cuts_json=excluded.cuts_json,family=excluded.family "
            "where excluded.J<system_opening.J",
            (schedule.opening, schedule.draw, round_id, schedule.j, schedule.bound,
             _encode(schedule.actions), _encode(cuts), schedule.family))

    def _remember_gain(self, round_id, schedule):
        # A whole-schedule win alone does not locate a useful decision.
        rows = self.con.execute("select cut, max(lead) from system_coordination_junction "
                                "where round_id=? and draw_id=? group by cut order by cut",
                                (round_id,schedule.draw))
        decisions = {d.cut:d for d in schedule.decisions}
        for cut, lead in rows:
            d = decisions.get(cut)
            if d is None or not cut:
                continue
            gain = lead / max(1.,schedule.j-d.clock+lead)
            self.con.execute("insert or replace into system_focus values (?,?,?,?,?,?,?,?,?,?)",
                             (d.state,schedule.draw,round_id,schedule.family,schedule.j,
                              _encode(schedule.actions),_encode(d.values()),gain,
                              int(schedule.global_gain>_EPS),0))

    def _limit_archive(self):
        rows = self.con.execute(
            "select opening, family, J, opening_bound, round_id from system_opening order by J, opening")
        families = defaultdict(list)
        for row in rows:
            families[row[1]].append(row)
        leaders = [family[0] for family in families.values()]
        competitive = _OPENINGS - _EXPLORATORY_OPENINGS
        keep = leaders[:competitive]
        exploratory = sorted(leaders[competitive:], key=lambda row: (row[3], -row[4], row[2], row[0]))
        keep.extend(exploratory[:_OPENINGS - len(keep)])
        if len(keep) < _OPENINGS:
            # Give each retained family another representative before adding the next.
            for rank in range(1, _FAMILY_MEMBERS):
                alternatives = (group[rank] for group in families.values() if len(group) > rank)
                keep.extend(sorted(alternatives, key=lambda row: (row[2], row[0]))
                            [:_OPENINGS - len(keep)])
        if keep:
            params = ",".join("?" for _ in keep)
            self.con.execute(f"delete from system_opening where opening not in ({params})",
                             [row[0] for row in keep])

    def summary(self) -> dict:
        openings, families = self.con.execute(
            "select count(*), count(distinct family) from system_opening").fetchone()
        comparisons, wins, paired = self.con.execute(
            "select count(*), coalesce(sum(gain>?),0), coalesce(sum(paired),0) from system_evidence",
            (_EPS,)).fetchone()
        return {"openings": openings, "opening_families": families, "comparisons": comparisons,
                "comparison_wins": wins, "paired_comparisons": paired}


def _finish_bound(net, marking, clocks, tail, clock, j):
    bound = clock + remaining_time_bound(net, marking, clocks, tail)
    return bound if math.isfinite(bound) and bound <= j + _EPS else clock


def _verified(row):
    j = row.get("J")
    return bool(row.get("mode") == "generate" and row.get("rss_proposed") and row.get("witness")
                and row.get("outcome") == "completed" and row.get("exact") and row.get("replay_ok")
                and not row.get("inserted") and not row.get("moved") and j is not None
                and math.isfinite(j) and row.get("actual") and row["actual"] == row.get("plan"))
