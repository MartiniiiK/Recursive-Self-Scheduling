"""Archive and decision evidence for self-generated, whole-system scheduling."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from types import SimpleNamespace

import numpy as np

from rss.core.full_schedule import remaining_time_bound, tail_time
from rss.evolve.fresh_resources import ResourceMemory
from rss.evolve import plan_experience
from rss.evolve.positions import resource_inputs
from rss.intention.dispatch_experience import dispatch_state_key
from rss.intention.continuation_failures import ContinuationFailures
from rss.intention.feasibility import FeasibilityMemory, marking_key
from rss.evolve import retained_intervals
from rss.intention.segment_replay import SegmentReplay


_EPS = 1e-9
_OPENINGS = 24
_EXPLORATORY_OPENINGS = 8
_FAMILY_MEMBERS = 4
_FOCUS_STATES = 32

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
    reference_j: float | None
    historical_action: int
    arrival: float
    lower_bound: float | None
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
class _Decision:
    cut: int
    state: str
    action: int
    clock: float
    bound: float
    rivals: dict[int, str]

    def values(self):
        return self.cut, self.state, self.action, self.clock, self.bound, self.rivals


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


class SystemExperience:
    """Retain measured openings and compare genuinely different actions at exact states."""

    def __init__(self, store, net, roller):
        self.con = store.con
        self.resource_memory = ResourceMemory()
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

    def seed_bootstrap(self, draw, witness):
        """Make a round-zero physical witness queryable without an online decision or reward."""
        schedule = self._measure(draw, witness, list(witness.actions), float(witness.J), start=0)
        self.con.execute(
            "insert into system_outcome(draw_id,round_id,cut,J,exact,opening) values (?,0,0,?,1,?)",
            (draw, schedule.j, schedule.opening))
        self._store_visits(schedule)
        self.segments.record(draw, 0, schedule.j, schedule.visits)
        self._store_opening(schedule, 0)
        self.con.executemany(
            "insert into system_feas_visit values (?,?,0,?,?,1,0)",
            ((draw, cut, marking_key(witness.states[cut - 1] if cut else self.net.start),
              int(action)) for cut, action in enumerate(witness.actions)))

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

    def _witnesses(self, states):
        witnesses = defaultdict(dict)
        for batch in _batches(states):
            params = ",".join("?" for _ in batch)
            sql = ("select state_key, action, remaining, draw_id, cut from system_state_witness "
                   f"where state_key in ({params})")
            for key, action, remaining, draw, cut in self.con.execute(sql, batch):
                witnesses[key][action] = (remaining, draw, cut)
        return witnesses

    def _segment_witness(self, draw):
        payload, family = self.con.execute(
            "select witness_json,json_extract(anchor_json,'$.system.opening_family') "
            "from draw where draw_id=?", (draw,)).fetchone()
        return json.loads(payload), family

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
                    new_opening_families=len(verified_families - known_families))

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
