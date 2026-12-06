"""Archive and decision evidence for self-generated, whole-system scheduling."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np

from rss.core.full_schedule import remaining_time_bound, tail_time
from rss.evolve.positions import resource_inputs
from rss.intention.dispatch_experience import dispatch_state_key


_EPS = 1e-9
_OPENINGS = 24
_EXPLORATORY_OPENINGS = 8
_EVIDENCE_PER_ROUTE = 4

_SCHEMA = """
create table if not exists system_opening(
    opening text primary key, draw_id text not null, round_id integer not null,
    J real not null, opening_bound real not null, actions_json text not null,
    cuts_json text not null
);
create table if not exists system_state_action(
    state_key text not null, action integer not null, remaining real not null,
    draw_id text not null, n integer not null, primary key(state_key, action)
);
create table if not exists system_evidence(
    draw_id text not null, cut integer not null, round_id integer not null,
    state_key text not null, pattern text not null, action integer not null,
    alternate integer not null, alternate_draw text not null,
    gain real not null, relative_gain real not null,
    primary key(draw_id, cut)
);
create index if not exists system_evidence_pattern on system_evidence(pattern, state_key);
create table if not exists system_outcome(
    draw_id text primary key, round_id integer not null, parent_draw text,
    cut integer not null, state_key text, J real, reference_J real, local_gain real,
    global_gain real, exact integer not null, opening text
);
create index if not exists system_outcome_state on system_outcome(state_key);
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


@dataclass(frozen=True)
class _Decision:
    cut: int
    state: str
    action: int
    clock: float
    bound: float
    rivals: dict[int, str]


def _batches(values):
    keys = sorted(set(values))
    for i in range(0, len(keys), 400):
        yield keys[i:i + 400]


def _signed(value):
    return int(value > _EPS) - int(value < -_EPS)


def _reversed_pattern(pattern):
    phase, roles, shared, ready, other_ready, wait, downstream = json.loads(pattern)
    return json.dumps([phase, roles[2:] + roles[:2], shared, other_ready, ready,
                       -wait, -downstream], separators=(",", ":"))


class SystemExperience:
    """Retain measured openings and compare genuinely different actions at exact states."""

    def __init__(self, store, net, roller):
        self.con = store.con
        self.net = net
        self.initial_residual = np.asarray(roller.R0, dtype=float).ravel()
        self.shape = np.asarray(roller.R0).shape
        self.tail = tail_time(net)
        self.takes = resource_inputs(net)
        self.releases = {t: tuple(int(p) for p in net.resource_places if net.plus[p, t] > 0)
                         for t in range(net.n_t)}
        self.timed_inputs = {
            t: np.flatnonzero((net.minus[:, t] > 0) & (net.op_time > 0))
            for t in range(net.n_t)
        }
        self.job_tail = {
            t: max((float(self.tail[p]) for p in net.job_places if net.plus[p, t] > 0),
                   default=0.0)
            for t in range(net.n_t)
        }
        self.opening_depth = max(2, (net.H + 2) // 3)
        # Execute individual statements to leave transaction ownership with the runner.
        for statement in _SCHEMA.strip().split(";"):
            if statement.strip():
                self.con.execute(statement)

    def _opening(self, actions):
        seq = [t for t in actions[:self.opening_depth] if self.takes[t]]
        data = seq or list(actions[:self.opening_depth])
        return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()

    def _wait(self, action, marking, clocks):
        # The physical simulator advances to the largest residual of the
        # oldest tracked token on a timed input place.
        places = self.timed_inputs[action]
        slots = marking[places] - 1
        tracked = (0 <= slots) & (slots < self.shape[1])
        return float(np.max(clocks[places[tracked], slots[tracked]], initial=0.0))

    def _pattern(self, first, other, wait_first, wait_other, shared, cut):
        phase = min(3, 4 * cut // max(self.net.H, 1))
        roles = [self.takes[first], self.releases[first], self.takes[other], self.releases[other]]
        return json.dumps([phase, roles, shared, wait_first <= _EPS, wait_other <= _EPS,
                           _signed(wait_first - wait_other),
                           _signed(self.job_tail[first] - self.job_tail[other])],
                          separators=(",", ":"))

    def _decisions(self, witness, actions, j):
        opening_bound = j
        decisions = []
        for cut, chosen in enumerate(actions):
            if not cut:
                marking, residual, clock = self.net.start, self.initial_residual, 0.0
            else:
                marking = witness.states[cut - 1]
                residual = witness.rs[cut - 1]
                clock = float(witness.g[cut - 1])
            marking = np.asarray(marking, dtype=np.int64)
            clocks = np.asarray(residual, dtype=float).reshape(self.shape)
            if cut == self.opening_depth:
                opening_bound = _finish_bound(self.net, marking, clocks, self.tail, clock, j)
            legal = np.flatnonzero(self.net.enabled(marking))
            if len(legal) < 2:
                continue
            wait = self._wait(chosen, marking, clocks)
            rivals = {}
            for other in map(int, legal):
                if other == chosen:
                    continue
                shared = tuple(p for p in self.takes[chosen] if p in self.takes[other]
                               and self.net.minus[p, chosen] + self.net.minus[p, other]
                               > marking[p])
                if not shared and not (self.takes[chosen] or self.releases[chosen]
                                       or self.takes[other] or self.releases[other]):
                    continue
                alternative = self._wait(other, marking, clocks)
                if not shared and abs(wait - alternative) <= _EPS:
                    continue
                rivals[other] = self._pattern(chosen, other, wait, alternative, shared, cut)
            if rivals:
                state = dispatch_state_key(marking, clocks.ravel())
                bound = _finish_bound(self.net, marking, clocks, self.tail, clock, j)
                decisions.append(_Decision(cut, state, chosen, clock, bound, rivals))
        return opening_bound, decisions

    def _history(self, states):
        history = defaultdict(dict)
        for batch in _batches(states):
            params = ",".join("?" for _ in batch)
            sql = ("select state_key, action, remaining, draw_id, n from system_state_action "
                   f"where state_key in ({params})")
            for key, action, remaining, draw, count in self.con.execute(sql, batch):
                history[key][action] = (remaining, draw, count)
        return history

    def _support(self, patterns):
        """Give each exact state one vote before aggregating structural matches."""
        scores = defaultdict(dict)
        for batch in _batches(patterns):
            params = ",".join("?" for _ in batch)
            sql = ("select pattern, state_key, avg(relative_gain), count(*) "
                   f"from system_evidence where pattern in ({params}) group by pattern, state_key")
            for pattern, state, gain, count in self.con.execute(sql, batch):
                scores[pattern][state] = (gain, count)
        return scores

    def targets(self, round_id, limit, incumbent) -> list[SystemTarget]:
        """Allocate broad early repairs across distinct resource-order openings."""
        if limit <= 0:
            return []
        rows = self.con.execute(
            "select opening, draw_id, J, actions_json, cuts_json from system_opening "
            "where round_id < ? order by J, draw_id", (round_id,))
        candidates = []
        for opening, draw, j, actions, cuts in rows:
            path = tuple(json.loads(actions))
            for pos, state, chosen, clock, bound, rivals in json.loads(cuts):
                if incumbent is not None and bound >= incumbent - _EPS:
                    continue
                candidates.append((opening, draw, j, path, pos, state, chosen, clock, bound,
                                   {int(a): _reversed_pattern(k) for a, k in rivals.items()}))
        history = self._history(item[5] for item in candidates)
        prior = self._support(pattern for item in candidates for pattern in item[9].values())
        ranked = []
        for opening, draw, j, path, pos, state, chosen, clock, bound, rivals in candidates:
            observed = history[state]
            attempts = {a: observed.get(a, (None, None, 0))[2] for a in rivals}
            support = {}
            for a, pattern in rivals.items():
                transferable = [gain for key, (gain, _) in prior[pattern].items() if key != state]
                support[a] = sum(transferable) / (len(transferable) + 3)
            reference = clock + min((remaining for remaining, _, _ in observed.values()),
                                    default=j - clock)
            actions = sorted(rivals, key=lambda a: (attempts[a], -support[a], a))
            evidence = [f"Historical firing T{chosen} at this exact state. "
                        f"Best observed completion from here: {reference:g}."]
            for a in actions[:4]:
                count = sum(n for key, (_, n) in prior[rivals[a]].items() if key != state)
                if count:
                    evidence.append(f"T{a}: {count} different-action comparisons in other "
                                    f"matching states, relative gain score {support[a]:+.3f}.")
            scale = max(1.0, float(incumbent if incumbent is not None else j))
            potential = max(0.0, scale - bound) / scale
            # Preserving an old opening is cheap; a competitive early bound plus
            # actual untried choices makes the scarce repair slots useful.
            novelty = sum(n == 0 for n in attempts.values())
            score = (potential + 0.4 * max(support.values()) - 0.25 * pos / len(path)
                     - 0.06 * min(8, sum(attempts.values()))
                     - 0.15 * max(0.0, reference - scale) / scale)
            target = SystemTarget(path[:pos], draw, reference, chosen, clock, bound,
                                  "\n".join(evidence), state, tuple(actions + [chosen]))
            ranked.append((opening, target, novelty, score))

        picked, opened, states = [], set(), set()
        while ranked and len(picked) < limit:
            available = [r for r in ranked if r[1].state_key not in states]
            if not available:
                break
            diverse = [r for r in available if r[0] not in opened] or available
            if (round_id + len(picked)) % 3 == 0:
                key = lambda item: (-item[2], -item[3], item[1].state_key)
            else:
                key = lambda item: (-item[3], -item[2], item[1].state_key)
            opening, target, _, _ = min(diverse, key=key)
            picked.append(target)
            states.add(target.state_key)
            opened.add(opening)
        return picked

    def context(self, round_id) -> str:
        rows = self.con.execute(
            "select pattern, count(*), avg(relative_gain) from system_evidence "
            "where round_id < ? group by pattern having count(*) >= 2 "
            "order by abs(avg(relative_gain)) * count(*) / (count(*) + 3.0) desc, pattern limit 3",
            (round_id,))
        facts = []
        for pattern, count, relative_gain in rows:
            phase, roles, shared, ready, other_ready, _, _ = json.loads(pattern)
            candidate_takes, candidate_releases, rival_takes, rival_releases = roles
            fmt = lambda places: "/".join(f"p{x}" for x in places) or "-"
            facts.append(f"At phase {phase + 1}/4, next firing takes/releases "
                         f"{fmt(candidate_takes)}/{fmt(candidate_releases)} "
                         f"vs {fmt(rival_takes)}/{fmt(rival_releases)} "
                         f"(ready {ready}/{other_ready}, shared {fmt(shared)}): "
                         f"observed mean relative gain {relative_gain:+.3f} in {count} "
                         "same-state action comparisons.")
        return "\n".join(facts)

    def observe(self, round_id, rows, incumbent) -> dict:
        """Commit factual differences from exact self-generated schedules only."""
        completed = []
        comparisons = 0
        for row in rows:
            anchors = row.get("anchor") or {}
            prefix = anchors.get("prefix") or []
            info = row.get("system") or anchors.get("system") or {}
            parent = info.get("parent_draw") or anchors.get("parent_draw")
            reference = row.get("parent_J")
            exact = _verified(row)
            j = float(row["J"]) if exact else None
            actions = row.get("actual") or []
            opening = self._opening(actions) if exact else None
            local = (float(reference) - j) if exact and reference is not None else None
            global_gain = (float(incumbent) - j) if exact and incumbent is not None else None
            added = self.con.execute(
                "insert or ignore into system_outcome values (?,?,?,?,?,?,?,?,?,?,?)",
                (row["draw_id"], round_id, parent, len(prefix), info.get("state_key"), j,
                 reference, local, global_gain, int(exact), opening)).rowcount
            if not added or not exact:
                continue
            bound, decisions = self._decisions(row["witness"], actions, j)
            completed.append((row["draw_id"], opening, j, actions, bound, len(prefix), decisions))

        history = self._history(d.state for _, _, _, _, _, _, ds in completed for d in ds)
        observed = defaultdict(dict)
        for draw, _, j, _, _, start, decisions in completed:
            for d in decisions:
                if d.cut < start:
                    continue
                remaining = j - d.clock
                old = observed[d.state].get(d.action)
                if old is None or remaining < old[0]:
                    observed[d.state][d.action] = (remaining, draw, 0)

        for draw, opening, j, actions, bound, start, decisions in completed:
            horizon = max(1, len(actions) // 2)
            cuts = [(d.cut, d.state, d.action, d.clock, d.bound, d.rivals)
                    for d in decisions if d.cut < horizon]
            self.con.execute(
                "insert into system_opening values (?,?,?,?,?,?,?) "
                "on conflict(opening) do update set draw_id=excluded.draw_id, "
                "round_id=excluded.round_id,J=excluded.J,opening_bound=excluded.opening_bound,"
                "actions_json=excluded.actions_json,cuts_json=excluded.cuts_json "
                "where excluded.J<system_opening.J",
                (opening, draw, round_id, j, bound, json.dumps(actions), json.dumps(cuts)))
            used_states = set()
            earned = 0
            for decision in decisions:
                if decision.cut < start:
                    continue
                remaining = j - decision.clock
                state, action = decision.state, decision.action
                self.con.execute(
                    "insert into system_state_action values (?,?,?,?,1) "
                    "on conflict(state_key,action) do update set n=n+1, "
                    "remaining=min(remaining,excluded.remaining), "
                    "draw_id=case when excluded.remaining<remaining then excluded.draw_id "
                    "else draw_id end", (state, action, remaining, draw))
                if earned >= _EVIDENCE_PER_ROUTE or state in used_states:
                    continue
                alternatives = [(item[0], item[1], other) for other in decision.rivals
                                for bank in (history[state], observed[state])
                                if (item := bank.get(other)) is not None and item[1] != draw]
                if alternatives:
                    reference, source, other = min(alternatives)
                    gain = reference - remaining
                    self.con.execute(
                        "insert into system_evidence values (?,?,?,?,?,?,?,?,?,?)",
                        (draw, decision.cut, round_id, state, decision.rivals[other], action,
                         other, source, gain, gain / max(1.0, abs(reference))))
                    earned += 1
                    comparisons += 1
                    used_states.add(state)

        self._limit_archive()
        return dict(self.summary(), verified_routes=len(completed), comparisons_added=comparisons,
                    fresh=sum(not (row.get("anchor") or {}).get("prefix") for row in rows),
                    exact_repairs=sum(start > 0 for _, _, _, _, _, start, _ in completed))

    def _limit_archive(self):
        rows = list(self.con.execute(
            "select opening, J, opening_bound, round_id from system_opening order by J, opening"))
        if len(rows) <= _OPENINGS:
            return
        competitive = _OPENINGS - _EXPLORATORY_OPENINGS
        keep = [row[0] for row in rows[:competitive]]
        # Retain promising openings by clock and bound as well as finish quality.
        exploratory = sorted(rows[competitive:], key=lambda row: (row[2], -row[3], row[1], row[0]))
        keep.extend(row[0] for row in exploratory[:_EXPLORATORY_OPENINGS])
        params = ",".join("?" for _ in keep)
        self.con.execute(f"delete from system_opening where opening not in ({params})", keep)

    def summary(self) -> dict:
        openings, = self.con.execute("select count(*) from system_opening").fetchone()
        comparisons, = self.con.execute("select count(*) from system_evidence").fetchone()
        wins, = self.con.execute("select count(*) from system_evidence where gain>?", (_EPS,)).fetchone()
        return {"openings": openings, "comparisons": comparisons, "comparison_wins": wins}


def _finish_bound(net, marking, clocks, tail, clock, j):
    bound = clock + remaining_time_bound(net, marking, clocks, tail)
    return bound if math.isfinite(bound) and bound <= j + _EPS else clock


def _verified(row):
    j = row.get("J")
    return bool(row.get("mode") == "generate" and row.get("rss_proposed") and row.get("witness")
                and row.get("outcome") == "completed" and row.get("exact") and row.get("replay_ok")
                and not row.get("inserted") and not row.get("moved") and j is not None
                and math.isfinite(j) and row.get("actual") and row["actual"] == row.get("plan"))
