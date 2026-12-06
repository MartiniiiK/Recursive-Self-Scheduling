"""Executable resource-order experience mined from RSS's verified proposals."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from rss.core.full_schedule import remaining_time_bound, tail_time
from rss.evolve.positions import resource_inputs


_EPS = 1e-9
_PARENTS = 12
_ACTIONS = 6


def _key(value) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def dispatch_state_key(marking, residual) -> str:
    """Content key for the exact PN marking and residual clocks at a cut."""
    return _key((list(map(int, marking)), list(map(float, residual))))


def _batches(keys, size=400):
    values = sorted(set(keys))
    for start in range(0, len(values), size):
        yield values[start:start + size]


def _compare(left, right):
    if abs(left - right) <= _EPS:
        return 0
    return 1 if left > right else -1


@dataclass(frozen=True)
class DispatchTarget:
    prefix: tuple[int, ...]
    parent_draw: str
    reference_j: float
    actions: tuple[int, ...]
    state_key: str
    historical_action: int
    cards: dict[int, str]
    patterns: dict[int, str]
    lower_bound: float
    arrival: float
    support: dict[int, int] = field(default_factory=dict)

    def describe(self) -> dict:
        return {**vars(self), "cut": len(self.prefix)}


_TABLES = (
    "create table if not exists dispatch_parent ("
    "signature text primary key, draw_id text not null, round_id integer not null, "
    "J real not null, actions_json text not null, cuts_json text not null)",
    "create table if not exists dispatch_state ("
    "state_key text primary key, remaining real not null, draw_id text not null)",
    "create table if not exists dispatch_action ("
    "state_key text not null, action integer not null, n integer not null, "
    "remaining real, primary key(state_key, action))",
    "create table if not exists dispatch_strategy ("
    "pattern text not null, state_key text not null, n integer not null, "
    "wins integer not null, losses integer not null, failures integer not null, "
    "relative_gain real not null, last_draw text not null, best_draw text, "
    "best_gain real, primary key(pattern, state_key))",
    "create table if not exists dispatch_observed (draw_id text primary key)",
    "create table if not exists dispatch_outcome ("
    "draw_id text primary key, round_id integer not null, state_key text not null, "
    "action integer not null, pattern text not null, exact integer not null, "
    "reference_J real not null, J real, local_gain real, global_gain real, "
    "context_json text not null)",
    "create index if not exists dispatch_outcome_state on dispatch_outcome(state_key)",
)


class DispatchExperience:
    """Keep exact-state measurements and share only resource roles across states."""

    def __init__(self, store, net, roller):
        self.con = store.con
        self.net = net
        self.initial_residual = np.asarray(roller.R0, dtype=float).ravel().tolist()
        self.shape = np.asarray(roller.R0).shape
        self.tail = tail_time(net)
        self.takes = resource_inputs(net)
        self.releases = {t: tuple(int(p) for p in net.resource_places if net.plus[p, t] > 0)
                         for t in range(net.n_t)}
        self.job_inputs = {t: tuple(int(p) for p in net.job_places if net.minus[p, t] > 0)
                           for t in range(net.n_t)}
        self.job_tail = {t: max((float(self.tail[p]) for p in net.job_places
                                 if net.plus[p, t] > 0), default=0.0)
                         for t in range(net.n_t)}
        for sql in _TABLES:
            self.con.execute(sql)

    def _signature(self, actions):
        orders = defaultdict(list)
        for action in actions:
            for resource in self.takes[action]:
                orders[resource].append(action)
        return _key(sorted(orders.items()))

    def _visits(self, witness, length):
        for i in range(length):
            if i == 0:
                marking = self.net.start.tolist()
                residual = self.initial_residual
                arrival = 0.0
            else:
                marking = list(witness.states[i - 1])
                residual = list(witness.rs[i - 1])
                arrival = float(witness.g[i - 1])
            yield i, marking, residual, arrival, dispatch_state_key(marking, residual)

    def _cuts(self, visits, actions, j):
        for i, marking, residual, arrival, state in visits:
            action = actions[i]
            if not self.takes[action]:
                continue
            enabled = tuple(map(int, np.flatnonzero(self.net.enabled(marking))))
            conflicts = []
            for resource in self.takes[action]:
                options = tuple(t for t in enabled if resource in self.takes[t])
                demand = sum(int(self.net.minus[resource, t]) for t in options)
                if len(options) >= 2 and demand > int(marking[resource]):
                    conflicts.append((len(options), resource, options))
            if not conflicts:
                continue
            _, resource, options = max(conflicts)
            clocks = np.asarray(residual, dtype=float).reshape(self.shape)
            # Each physical job input must have enough tokens ready to fire. Its
            # order statistic supplies a readiness feature without simulating a rollout.
            waits = {t: max((float(np.sort(clocks[p, :marking[p]])[
                int(self.net.minus[p, t]) - 1]) for p in self.job_inputs[t]), default=0.0)
                     for t in options}
            patterns, descriptions = {}, {}
            for t in options:
                rival = min((other for other in options if other != t),
                            key=lambda other: (-self.job_tail[other], waits[other], other))
                pattern = {"queue_size": min(3, len(options)),
                           "free_capacity": min(3, int(marking[resource])),
                           "required_capacity": int(self.net.minus[resource, t]),
                           "candidate_ready": waits[t] <= _EPS,
                           "rival_ready": waits[rival] <= _EPS,
                           "relative_wait": _compare(waits[t], waits[rival]),
                           "relative_downstream": _compare(self.job_tail[t], self.job_tail[rival]),
                           "releases": min(2, len(self.releases[t])),
                           "rival_releases": min(2, len(self.releases[rival]))}
                patterns[t] = json.dumps(pattern, separators=(",", ":"))
                descriptions[t] = (f"Shares resource p{resource} with T{rival}; "
                                   f"job ready in {waits[t]:g} vs {waits[rival]:g}; "
                                   f"downstream work bound {self.job_tail[t]:g} vs "
                                   f"{self.job_tail[rival]:g}; "
                                   f"releases {len(self.releases[t])} resource(s).")
            lower = arrival + remaining_time_bound(self.net, marking, clocks, self.tail)
            if not math.isfinite(lower) or lower > j + _EPS:
                lower = arrival
            yield {"cut": i, "state_key": state, "arrival": arrival,
                   "lower_bound": lower, "historical_action": action,
                   "patterns": patterns, "descriptions": descriptions,
                   "wait_spread": max(waits.values()) - min(waits.values())}

    def _states(self, keys):
        best, choices = {}, defaultdict(dict)
        for chunk in _batches(keys):
            params = ",".join("?" for _ in chunk)
            best.update(self.con.execute(
                f"select state_key, remaining from dispatch_state where state_key in ({params})",
                chunk))
            for state, action, n, remaining in self.con.execute(
                f"select state_key, action, n, remaining from dispatch_action "
                f"where state_key in ({params})", chunk):
                choices[state][action] = (n, remaining)
        return best, choices

    def _knowledge(self, patterns, candidates):
        totals = defaultdict(lambda: [0, 0, 0, 0, 0.0, 0])
        observations = {}
        examples = defaultdict(list)
        for chunk in _batches(patterns):
            params = ",".join("?" for _ in chunk)
            for pattern, state, n, wins, losses, failures, gain, draw, best_gain in self.con.execute(
                "select pattern, state_key, n, wins, losses, failures, relative_gain, "
                f"best_draw, best_gain from dispatch_strategy where pattern in ({params})", chunk):
                # Give each visited timed state one contribution to the score even
                # if rollout repeatedly returned to that state.
                score = (gain + 0.1 * (wins - losses - failures)) / n
                observed = (n, wins, losses, failures, score, 1)
                totals[pattern] = [a + b for a, b in zip(totals[pattern], observed)]
                if state in candidates:
                    observations[pattern, state] = observed
                if best_gain is not None:
                    examples[pattern].append((best_gain, draw, state))
                    examples[pattern] = sorted(examples[pattern], reverse=True)[:2]
        return totals, observations, examples

    def _probe_counts(self, keys):
        counts = {}
        for chunk in _batches(keys):
            params = ",".join("?" for _ in chunk)
            counts.update(self.con.execute(
                f"select state_key, count(*) from dispatch_outcome where state_key in ({params}) "
                "group by state_key", chunk))
        return counts

    def targets(self, round_id, limit, incumbent) -> list[DispatchTarget]:
        """Allocate existing slots over diverse self-generated competitive prefixes."""
        if int(limit) <= 0:
            return []
        parents = list(self.con.execute(
            "select signature, draw_id, J, actions_json, cuts_json from dispatch_parent "
            "where round_id < ? order by J, draw_id", (round_id,)))
        candidates = {}
        for signature, draw, j, actions, raw in parents:
            route = tuple(json.loads(actions))
            for cut in json.loads(raw):
                state = cut["state_key"]
                if incumbent is not None and cut["lower_bound"] >= float(incumbent) - _EPS:
                    continue
                priority = (cut["arrival"], j, draw, cut["cut"])
                if state not in candidates or priority < candidates[state][0]:
                    candidates[state] = (priority, signature, draw, route, cut)
        if not candidates:
            return []
        best, used = self._states(candidates)
        pattern_keys = (pattern for _, _, _, _, cut in candidates.values()
                        for pattern in cut["patterns"].values())
        knowledge, same_state, examples = self._knowledge(pattern_keys, candidates)
        probes = self._probe_counts(candidates)
        ranked = []
        for state, ((_, j, _, _), signature, draw, route, cut) in candidates.items():
            if state not in best:
                continue
            arrival = cut["arrival"]
            reference_j = arrival + best[state]
            patterns = {int(t): pattern for t, pattern in cut["patterns"].items()}
            attempts = used[state]
            scores, cards, supports = {}, {}, {}
            for action, pattern in patterns.items():
                n, remaining = attempts.get(action, (0, None))
                local = same_state.get((pattern, state), (0, 0, 0, 0, 0.0, 0))
                support, wins, losses, failures, score, other_states = (
                    a - b for a, b in zip(knowledge[pattern], local))
                supports[action] = support
                scores[action] = score / (other_states + 3)
                prior = (f"{n} attempt(s) here; fastest observed remaining {remaining:g}."
                         if remaining is not None else f"{n} attempt(s) here, no exact completion.")
                card = f"{cut['descriptions'][str(action)]} {prior}"
                if support:
                    card += (f" In {other_states} other timed state(s) with this resource pattern: "
                             f"{wins} shorter, {losses} slower, {failures} incomplete or repaired "
                             f"out of {support} comparable or attempted outcomes.")
                    example = next((row for row in examples[pattern] if row[2] != state), None)
                    if example is not None:
                        card += f" Shorter observed completion: {example[1]} ({example[0]:g} saved)."
                cards[action] = card
            actions = sorted(patterns, key=lambda a: (a in attempts, -scores[a],
                                                      attempts.get(a, (0, None))[0], a))
            untried = [a for a in actions if a not in attempts]
            actions = (untried if len(untried) >= 2 else actions)[:_ACTIONS]
            learned = max(scores[a] for a in actions)
            novel = sum(a not in attempts for a in actions)
            clock_scale = max(1.0, float(incumbent) if incumbent is not None else j)
            gap = max(0.0, reference_j - clock_scale) / clock_scale
            headroom = max(0.0, clock_scale - cut["lower_bound"]) / clock_scale
            tried = probes.get(state, 0)
            progress = cut["cut"] / len(route)
            # Actual measured potential and transferred evidence rank exploitation.
            # The separate exploration rotation reserves genuinely untried choices.
            value = (learned + 0.2 * headroom - gap + 0.05 * cut["wait_spread"] / clock_scale
                     + 0.1 * min(progress, 1.0 - progress) - 0.025 * min(tried, 8))
            target = DispatchTarget(route[:cut["cut"]], draw, reference_j, tuple(actions), state,
                                    cut["historical_action"], {a: cards[a] for a in actions},
                                    {a: patterns[a] for a in actions}, cut["lower_bound"], arrival,
                                    {a: supports[a] for a in actions})
            ranked.append((signature, target, novel, value, tried))
        # Put different resource-order parents first where the archive supports it.
        out, seen = [], set()
        for slot in range(min(int(limit), len(ranked))):
            diverse = [row for row in ranked if row[0] not in seen] or ranked
            if (round_id + slot) % 3 == 0:
                key = lambda row: (not row[2], row[4], -row[3], row[1].state_key)
            else:
                key = lambda row: (-row[3], not row[2], row[4], row[1].state_key)
            picked = min(diverse, key=key)
            ranked.remove(picked)
            seen.add(picked[0])
            out.append(picked[1])
        return out

    @staticmethod
    def _verified(row):
        witness = row.get("witness")
        return bool(row.get("mode") == "generate" and row.get("rss_proposed") and witness is not None
                    and row.get("outcome") == "completed" and row.get("exact")
                    and row.get("replay_ok") and not row.get("inserted") and not row.get("moved")
                    and row.get("J") is not None and math.isfinite(row["J"])
                    and row.get("actual") and row["actual"] == row.get("plan"))

    def _observe_action(self, state, action, remaining):
        self.con.execute(
            "insert into dispatch_action values (?,?,1,?) on conflict(state_key,action) "
            "do update set n=n+1,remaining=case "
            "when excluded.remaining is null then remaining when remaining is null then excluded.remaining "
            "else min(remaining,excluded.remaining) end", (state, action, remaining))

    def _observe_pattern(self, pattern, state, draw, gain, failed, reference):
        relative = 0.0 if gain is None else max(-1.0, min(1.0, gain / max(1.0, reference)))
        win = gain is not None and gain > _EPS
        best_gain = gain if win else None
        self.con.execute(
            "insert into dispatch_strategy values (?,?,1,?,?,?,?,?,?,?) "
            "on conflict(pattern,state_key) do update set n=n+1,wins=wins+excluded.wins,"
            "losses=losses+excluded.losses,failures=failures+excluded.failures,"
            "relative_gain=relative_gain+excluded.relative_gain,last_draw=excluded.last_draw,"
            "best_draw=case when excluded.best_gain is not null and "
            "(best_gain is null or excluded.best_gain>best_gain) then excluded.best_draw else best_draw end,"
            "best_gain=case when excluded.best_gain is null then best_gain when best_gain is null "
            "then excluded.best_gain else max(best_gain,excluded.best_gain) end",
            (pattern, state, int(win), int(gain is not None and gain < -_EPS), int(failed),
             relative, draw, draw if win else None, best_gain))

    def observe(self, round_id, rows, incumbent) -> dict:
        """Publish a completed round's model decisions inside the runner transaction."""
        verified = []
        for row in rows:
            if self._verified(row):
                if not self.con.execute("insert or ignore into dispatch_observed values (?)",
                                        (row["draw_id"],)).rowcount:
                    continue
                actions = tuple(row["actual"])
                visits = list(self._visits(row["witness"], len(actions)))
                verified.append((row, actions, visits, list(self._cuts(visits, actions, row["J"]))))
        best, _ = self._states(cut["state_key"] for _, _, _, cuts in verified for cut in cuts)
        own_visits = {row["draw_id"]: visits for row, _, visits, _ in verified}
        targeted = {}
        for row in rows:
            decision = row.get("dispatch") or {}
            if decision.get("action") is None:
                continue
            state, action = decision["state_key"], int(decision["action"])
            ref, arrival = float(decision["reference_j"]), float(decision["arrival"])
            cut, draw = int(decision["cut"]), row["draw_id"]
            actual = row.get("actual") or []
            visits = own_visits.get(draw, ())
            exact = (0 <= cut < len(visits) and visits[cut][4] == state
                     and abs(visits[cut][3] - arrival) <= _EPS and int(actual[cut]) == action)
            j = float(row["J"]) if exact else None
            gain = ref - j if exact else None
            global_gain = float(incumbent) - j if exact and incumbent is not None else None
            inserted = self.con.execute(
                "insert or ignore into dispatch_outcome values (?,?,?,?,?,?,?,?,?,?,?)",
                (draw, round_id, state, action, decision["pattern"], int(exact), ref, j,
                 gain, global_gain, json.dumps(decision))).rowcount
            if inserted:
                self._observe_action(state, action, j - arrival if exact else None)
                self._observe_pattern(decision["pattern"], state, draw, gain, not exact, ref - arrival)
            targeted[draw] = (cut, gain, global_gain, exact)
        for row, actions, visits, cuts in verified:
            draw, j = row["draw_id"], float(row["J"])
            decision = targeted.get(draw)
            start = decision[0] if decision else len((row.get("anchor") or {}).get("prefix", ()))
            self.con.execute(
                "insert into dispatch_parent values (?,?,?,?,?,?) on conflict(signature) do update "
                "set draw_id=excluded.draw_id,round_id=excluded.round_id,J=excluded.J,"
                "actions_json=excluded.actions_json,cuts_json=excluded.cuts_json where excluded.J<J",
                (self._signature(actions), draw, round_id, j, json.dumps(actions), json.dumps(cuts)))
            # Include states where another action avoided the conflict entirely:
            # the reference is fastest exact own continuation, regardless of first action.
            for _, _, _, arrival, state in visits:
                self.con.execute(
                    "insert into dispatch_state values (?,?,?) on conflict(state_key) do update "
                    "set remaining=excluded.remaining,draw_id=excluded.draw_id "
                    "where excluded.remaining<remaining", (state, j - arrival, draw))
            for cut in cuts:
                state, action, pos = cut["state_key"], cut["historical_action"], cut["cut"]
                remaining = j - cut["arrival"]
                if pos < start or (decision and pos == start):
                    continue
                self._observe_action(state, action, remaining)
                if state in best:
                    self._observe_pattern(cut["patterns"][action], state, draw,
                                          best[state] - remaining, False, best[state])
        self.con.execute("delete from dispatch_parent where signature not in "
                         "(select signature from dispatch_parent order by J, draw_id limit ?)",
                         (_PARENTS,))
        summary = self.summary()
        summary.update(verified_routes=len(verified), attempts=len(targeted),
                       exact_attempts=sum(int(x[3]) for x in targeted.values()),
                       local_wins=sum(int(x[1] is not None and x[1] > _EPS) for x in targeted.values()),
                       global_wins=sum(int(x[2] is not None and x[2] > _EPS) for x in targeted.values()))
        return summary

    def summary(self) -> dict:
        parents, = self.con.execute("select count(*) from dispatch_parent").fetchone()
        states, = self.con.execute("select count(*) from dispatch_state").fetchone()
        patterns, = self.con.execute("select count(distinct pattern) from dispatch_strategy").fetchone()
        return {"resource_orders": parents, "timed_states": states, "patterns": patterns}
