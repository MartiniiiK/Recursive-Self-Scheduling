"""Evolve dispatch priorities by rolling out suffixes from verified schedules."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from typing import Optional, Sequence, Tuple

import numpy as np

from rss.core.full_schedule import tail_time


@dataclass
class RolloutResult:
    actions: Optional[Tuple[int, ...]] = None
    J: Optional[float] = None
    cut: Optional[int] = None
    probes: int = 0
    firings: int = 0
    elite_n: int = 0
    source_actions: Optional[Tuple[int, ...]] = None
    source_J: Optional[float] = None
    source_cut: Optional[int] = None


@dataclass
class _Route:
    actions: Tuple[int, ...]
    J: float
    weights: np.ndarray
    states: Optional[list] = None


class PrefixRollouts:
    """Mutate dispatch priorities and inherit verified prefixes from an elite pool.

    Parents remain in contention even after a round with no incumbent improvement.
    Each sampled suffix accounts for one probe. The scalar PN independently
    validates candidates before they enter the pool or can replace the record.
    """

    _POOL_SIZE = 24
    _BATCH_SIZE = 256

    def __init__(self, net, roller) -> None:
        self.net = net
        self.pn = roller.pn
        minus = np.asarray(self.pn.LMINUS)
        plus = np.asarray(self.pn.LPLUS)
        self._times = np.asarray(self.pn.operationTimes)
        self._goal = np.asarray(self.pn.GoalM)
        self._delta = (plus - minus).T
        pre_count = int(np.count_nonzero(minus, axis=0).max())
        self._inputs = np.zeros((pre_count, net.n_t), dtype=np.intp)
        self._required = np.zeros_like(self._inputs)
        for t in range(net.n_t):
            places = np.flatnonzero(minus[:, t])
            self._inputs[:len(places), t] = places
            self._required[:len(places), t] = minus[places, t]
        self._timed_inputs = (self._required > 0) & (self._times[self._inputs] > 0)
        # PN.step adds one timer at each timed output and shifts the other timers.
        self._outputs = (plus.T > 0) & (self._times > 0)
        jobs = np.asarray(net.job_places)
        self._source = jobs[np.argmin(net.delta[jobs], axis=0)]
        self._destination = jobs[np.argmax(net.delta[jobs], axis=0)]
        self._duration = self._times[self._destination]
        tails = tail_time(net)
        self._tail = tails[self._destination]
        self._source_tail = tails[self._source]
        positive = self._times[self._times > 0]
        self._time_scale = max(1.0, float(np.median(positive)) if positive.size else 1.0)
        self._prior = np.zeros(7 + net.n_t)
        self._prior[:2] = (1.0, -1.0)
        self._mut_scale = np.r_[.4, .42, .09, .4, .4, .1, .25,
                                np.full(net.n_t, self._time_scale * .1125)]
        self._restart_scale = np.r_[2., 1., .3, 1., 1., .6, 1.,
                                    np.full(net.n_t, self._time_scale * .25)]
        self._pool: list[_Route] = []
        self._batch = True
        self._audited = False

    def snapshot(self) -> dict:
        """Persist only sequences and dispatch parameters. States are reconstructible."""
        return {"batch": self._batch,
                "pool": [{"actions": list(route.actions), "J": route.J,
                          "weights": route.weights.tolist()} for route in self._pool]}

    def restore(self, snapshot: dict) -> None:
        self._batch = bool(snapshot.get("batch", True))
        self._pool = [
            _Route(tuple(row["actions"]), float(row["J"]), np.asarray(row["weights"], dtype=float))
            for row in snapshot.get("pool", ())]

    def _moves(self, marking: np.ndarray, residual: np.ndarray):
        tokens = marking[:, self._inputs]
        legal = (tokens >= self._required).all(axis=1)
        token_index = tokens - 1  # the PN consumes the oldest token in a place
        timers = residual[np.arange(len(marking))[:, None, None], self._inputs,
                          np.clip(token_index, 0, residual.shape[2] - 1)]
        timed = self._timed_inputs & (token_index >= 0) & (token_index < residual.shape[2])
        return legal, np.where(timed, timers, 0).max(axis=1)

    def _step_batch(self, marking, residual, actions, waits):
        after = marking + self._delta[actions]
        remaining = np.maximum(residual - waits[:, None, None], 0)
        rows, places = np.nonzero(self._outputs[actions])
        remaining[rows, places, 1:] = remaining[rows, places, :-1]
        remaining[rows, places, 0] = self._times[places]
        return after, remaining

    def _replay(self, route: _Route, result: RolloutResult, parent=None, cut: int = 0) -> None:
        if route.states is not None:
            return
        audit = self._batch and not self._audited
        if parent is None:
            marking, residual = self.pn.get_initial_state()
            states = [(marking, residual, 0.0)]
        else:
            states = parent.states[:cut + 1]
        for t in route.actions[cut:]:
            marking, residual, clock = states[-1]
            enabled = (self.pn.get_enabled_transitions(marking) > 0
                       if audit or not self._batch else self.net.enabled(marking))
            if not enabled[t]:
                raise RuntimeError(f"prefix rollout selected disabled transition {t}")
            new_m, new_r, delta = self.pn.step(marking, residual, t)
            states.append((new_m, new_r, clock + float(delta)))
            result.firings += 1
            if audit and self._batch:
                legal, wait = self._moves(marking[None], residual[None])
                batch_m, batch_r = self._step_batch(marking[None], residual[None],
                                                     np.array([t]), wait[:, t])
                if (not np.array_equal(legal[0], enabled)
                        or not np.array_equal(batch_m[0], new_m)
                        or not np.array_equal(batch_r[0], new_r)
                        or float(wait[0, t]) != float(delta)):
                    self._batch = False
        marking, residual, clock = states[-1]
        if not self.pn.is_goal(marking, residual) or not isclose(clock, route.J, rel_tol=0., abs_tol=1e-6):
            raise RuntimeError("prefix rollout disagreed with scalar Petri-net replay")
        route.states = states
        if audit:
            self._audited = True

    def _register(self, route: _Route) -> None:
        if any(member.actions == route.actions for member in self._pool):
            return
        self._pool.append(route)
        self._pool.sort(key=lambda member: member.J)
        del self._pool[self._POOL_SIZE:]

    def _mutate(self, parents: Sequence[_Route], rng) -> Tuple[np.ndarray, np.ndarray]:
        width = len(parents)
        weights = np.stack([parent.weights for parent in parents])
        restart = rng.random(width) < .15
        weights[restart] = rng.normal(size=(int(restart.sum()), weights.shape[1])) * self._restart_scale
        scale = rng.choice([.25, 1., 2.], size=(width, 1))
        weights += rng.normal(size=weights.shape) * self._mut_scale * scale
        noise = rng.choice([0., .125, .375, .625, 1.25], size=(width, 1)) * self._time_scale
        return weights, noise

    def _sample(self, width: int, rng, incumbent: _Route, result: RolloutResult) -> None:
        rank = np.exp(-.10 * np.arange(len(self._pool)))
        picked = rng.choice(len(self._pool), width, p=rank / rank.sum())
        parents = [self._pool[i] for i in picked]
        cuts = rng.integers(0, [len(parent.actions) for parent in parents])
        cuts[rng.random(width) < .13] = 0
        weights, noise = self._mutate(parents, rng)
        for parent in parents:
            self._replay(parent, result)
        states = [parent.states[k] for parent, k in zip(parents, cuts)]
        marking = np.stack([state[0] for state in states])
        residual = np.stack([state[1] for state in states])
        clocks = np.array([state[2] for state in states])
        suffixes = [[] for _ in parents]
        done = np.zeros(width, dtype=bool)
        alive = np.arange(width)
        checking_batch = self._batch
        for step in range(self.net.H_bound):
            if not len(alive):
                break
            current_m, current_r = marking[alive], residual[alive]
            legal, waits = self._moves(current_m, current_r)
            if not checking_batch:
                legal = np.stack([self.pn.get_enabled_transitions(row) > 0 for row in current_m])
            delayed = waits > 0
            priority = weights[alive, :, None]
            scores = (priority[:, 0] * waits + priority[:, 1] * self._duration
                      + priority[:, 2] * self._tail + priority[:, 3] * self._duration * ~delayed
                      + priority[:, 4] * delayed * self._time_scale * .875
                      + priority[:, 5] * current_r[:, self._destination, 0]
                      + priority[:, 6] * self._source_tail * current_m[:, self._source]
                      + weights[alive, 7:] + noise[alive] * rng.random(legal.shape))
            scores[~legal] = np.inf
            valid = np.flatnonzero(legal.any(axis=1))
            if not len(valid):
                break
            active = alive[valid]
            actions = scores[valid].argmin(axis=1)
            if checking_batch:
                elapsed = waits[valid, actions]
                after, remaining = self._step_batch(current_m[valid], current_r[valid], actions, elapsed)
                success = (after == self._goal).all(axis=1) & (remaining <= 0).all(axis=(1, 2))
            else:
                stepped = [self.pn.step(marking[i], residual[i], int(t))
                           for i, t in zip(active, actions)]
                after, remaining, elapsed = map(np.asarray, zip(*stepped))
                success = np.array([self.pn.is_goal(m, r) for m, r in zip(after, remaining)])
            marking[active], residual[active] = after, remaining
            clocks[active] += elapsed
            done[active] = success
            for i, t in zip(active, actions):
                suffixes[i].append(int(t))
            result.firings += len(active)
            alive = active[(~success) & (cuts[active] + step + 1 < self.net.H_bound)]
        result.probes += width

        verified = []
        known_actions = {member.actions for member in self._pool}
        for i in sorted(np.flatnonzero(done), key=clocks.__getitem__):
            if len(self._pool) == self._POOL_SIZE and clocks[i] > self._pool[-1].J:
                break
            prefix = parents[i].actions[:cuts[i]]
            actions = prefix + tuple(suffixes[i])
            if actions in known_actions:
                continue
            member = _Route(actions, float(clocks[i]), weights[i])
            try:
                self._replay(member, result, parent=parents[i], cut=int(cuts[i]))
            except RuntimeError:
                if not checking_batch:
                    raise
                self._batch = False
                return  # the next probe batch will use scalar semantics
            if checking_batch and not self._batch:
                return
            verified.append((member, parents[i], int(cuts[i])))
            known_actions.add(actions)
            if len(verified) == self._POOL_SIZE:
                break
        for member, source, source_cut in verified:
            self._register(member)
            limit = incumbent.J if result.J is None else result.J
            if member.J < limit - 1e-9:
                result.actions, result.J = member.actions, member.J
                result.cut = next((i for i, (left, right) in enumerate(zip(incumbent.actions,
                                                                          member.actions))
                                   if left != right), min(len(incumbent.actions), len(member.actions)))
                result.source_actions, result.source_J = source.actions, source.J
                result.source_cut = source_cut

    def improve(self, actions: Sequence[int], parent_J: float, *, budget: int, rng,
                parents: Sequence[Tuple[Sequence[int], float]] = ()) -> RolloutResult:
        """Probe `budget` completions and return a strict improvement, if any."""
        result = RolloutResult()
        if budget <= 0 or not len(actions):
            return result
        incumbent = _Route(tuple(int(t) for t in actions), float(parent_J), self._prior)
        self._register(incumbent)
        for sequence, makespan in parents:
            if len(sequence):
                self._register(_Route(tuple(int(t) for t in sequence), float(makespan), self._prior))
        for start in range(0, budget, self._BATCH_SIZE):
            self._sample(min(self._BATCH_SIZE, budget - start), rng, incumbent, result)
        result.elite_n = len(self._pool)
        return result
