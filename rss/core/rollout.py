"""Rollout machinery shared by MCTS, feasibility probes and evidence harvesting.

Everything here runs without the neural policy: the default policy is a
`DispatchProgram` (a linear rule over the 12 interpretable features), which is what
makes a rollout cost milliseconds instead of a GPU forward pass.

One simulator instance is reused as scratch space; `Sim` construction re-parses the PN
files, so allocating one per node would dominate the runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from rss.core.features import PNFeatures
from rss.core.program import DispatchProgram

INF = float("inf")

#: larger than any feasible makespan in these instances, so feasibility dominates
FAIL_PENALTY = 1.0e6


@dataclass
class StepOutcome:
    action: int
    delta: float
    done: bool
    success: bool


class Roller:
    """Owns one instance and a single scratch simulator."""

    def __init__(self, name: str):
        from rss.core.sim import Sim
        self.name = name
        self._sim = Sim(name)
        self.pf = PNFeatures(self._sim.pn)
        self.M0 = np.array(self._sim.M, copy=True)
        self.R0 = np.array(self._sim.R, copy=True)
        self.rollouts = 0
        self.steps_simulated = 0

    # ------------------------------------------------------------------ basics
    def reset(self, M: np.ndarray, R: np.ndarray):
        sim = self._sim
        sim.M = np.array(M, copy=True)
        sim.R = np.array(R, copy=True)
        sim.t = 0
        sim._sync_env()
        sim.env.state_M = sim.M
        sim.env.state_R = sim.R
        sim.env.current_makespan = 0.0
        sim.env.current_step = 0
        return sim

    @property
    def pn(self):
        """The parsed PN, for the simulator's own terminal test (``is_goal``)."""
        return self._sim.pn

    def sim(self):
        return self.reset(self.M0, self.R0)

    @staticmethod
    def state_key(M: np.ndarray, R: np.ndarray) -> Tuple[int, ...]:
        return tuple(int(x) for x in M) + tuple(int(round(float(x))) for x in np.asarray(R).ravel())

    def enabled(self, sim) -> np.ndarray:
        sim.env.state_M = sim.M
        sim.env.state_R = sim.R
        return sim.env.get_action_mask()

    def ctx(self) -> dict:
        return {"fifo_first": {}, "tick": 0,
                "fired_work": np.zeros(self.pf.n_jobs, dtype=np.float64)}

    def prior(self, prog: DispatchProgram, sim, ctx: dict, mask: np.ndarray,
              temperature: float = 0.6) -> Tuple[List[int], Dict[int, float], Dict[str, np.ndarray]]:
        acts, feats = self.pf.candidate_features(sim.M, sim.R, mask, None, ctx)
        if not acts:
            return [], {}, {}
        scores = np.array(prog.scores(feats), dtype=float)
        z = scores / max(temperature, 1e-6)
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        return acts, {a: float(pi) for a, pi in zip(acts, p)}, feats

    # ------------------------------------------------------------------ rollout
    def rollout_at(self, M: np.ndarray, R: np.ndarray, prog: DispatchProgram,
                   max_steps: int = 4000) -> float:
        """Accumulated cost from (M,R) to the goal; INF when the rollout deadlocks."""
        sim = self.reset(M, R)
        ctx = self.ctx()
        clock = 0.0
        steps = 0
        while steps < max_steps:
            mask = self.enabled(sim)
            acts, _, feats = self.prior(prog, sim, ctx, mask)
            if not acts:
                self.rollouts += 1
                return INF
            ctx["tick"] += 1
            for t in acts:
                ctx["fifo_first"].setdefault(t, ctx["tick"])
            a = prog.select(acts, feats)
            _, _, _, done, info = sim.step(a)
            clock += float(info.get("makespan_increment", 0.0))
            j = int(self.pf.job_of[a])
            if 0 <= j < self.pf.n_jobs and self.pf.op_place_of[a] >= 0:
                ctx["fired_work"][j] += float(self.pf.op_times[self.pf.op_place_of[a]])
            steps += 1
            self.steps_simulated += 1
            if done:
                self.rollouts += 1
                return clock if info.get("success") else INF
        self.rollouts += 1
        return INF

    def step_at(self, M: np.ndarray, R: np.ndarray, action: int):
        """One transition; returns (delta, done, success, M', R')."""
        sim = self.reset(M, R)
        _, _, _, done, info = sim.step(int(action))
        self.steps_simulated += 1
        return (float(info.get("makespan_increment", 0.0)), bool(done),
                bool(info.get("success", False)),
                np.array(sim.M, copy=True), np.array(sim.R, copy=True))

    def score(self, prog: DispatchProgram, max_steps: int = 4000) -> float:
        """Makespan of one full episode, or a feasibility penalty.

        The penalty is strictly larger than any feasible makespan, so a deadlock can never
        look better than a slow schedule.  Used as the single judge everywhere.
        """
        ms = self.rollout_at(self.M0, self.R0, prog, max_steps=max_steps)
        return ms if ms < INF else FAIL_PENALTY

    def rollout_actions(self, M: np.ndarray, R: np.ndarray, prog: DispatchProgram,
                        max_steps: int = 4000):
        """Same as ``rollout_at`` but also returns the action sequence.

        Needed whenever a rollout tail has to become a concrete trajectory that the next
        round can keep improving, rather than just a scalar cost.
        """
        sim = self.reset(M, R)
        ctx = self.ctx()
        clock = 0.0
        acts_out: List[int] = []
        steps = 0
        while steps < max_steps:
            mask = self.enabled(sim)
            acts, _, feats = self.prior(prog, sim, ctx, mask)
            if not acts:
                self.rollouts += 1
                return INF, []
            ctx["tick"] += 1
            for t in acts:
                ctx["fifo_first"].setdefault(t, int(ctx["tick"]))
            a = prog.select(acts, feats)
            _, _, _, done, info = sim.step(a)
            clock += float(info.get("makespan_increment", 0.0))
            acts_out.append(int(a))
            j = int(self.pf.job_of[a])
            if 0 <= j < self.pf.n_jobs and self.pf.op_place_of[a] >= 0:
                ctx["fired_work"][j] += float(self.pf.op_times[self.pf.op_place_of[a]])
            steps += 1
            self.steps_simulated += 1
            if done:
                self.rollouts += 1
                return (clock, acts_out) if info.get("success") else (INF, [])
        self.rollouts += 1
        return INF, []

    def episode_steps(self, prog: DispatchProgram, max_steps: int = 4000) -> int:
        """Number of transitions one deterministic episode needs (for budget accounting)."""
        sim = self.reset(self.M0, self.R0)
        ctx = self.ctx()
        steps = 0
        while steps < max_steps:
            mask = self.enabled(sim)
            acts, _, feats = self.prior(prog, sim, ctx, mask)
            if not acts:
                break
            ctx["tick"] += 1
            for t in acts:
                ctx["fifo_first"].setdefault(t, ctx["tick"])
            _, _, _, done, _ = sim.step(prog.select(acts, feats))
            steps += 1
            if done:
                break
        return steps
