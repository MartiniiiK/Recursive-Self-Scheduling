"""Deterministic evaluation of dispatch programs on timed Petri nets.

The simulator is the *only* judge: a program is scored by the makespan it actually
produces, and nothing else.  Failed schedules (deadlock / timeout) receive a penalty
strictly larger than any feasible makespan, so feasibility always dominates.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.environ.get(
    "RSS_ENV",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "env")))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import Sim, make_agent, nn_logits  # noqa: E402
from PN import PN  # noqa: E402

from .features import PNFeatures
from .program import DispatchProgram

FAIL_PENALTY = 1.0e6


@dataclass
class StepRecord:
    step: int
    chosen: int
    candidates: List[int]
    scores: List[float]
    delta: float
    makespan_after: float
    enabled_count: int


@dataclass
class RunResult:
    name: str
    success: bool
    deadlock: bool
    makespan: Optional[float]
    steps: int
    trace: List[StepRecord] = field(default_factory=list)
    actions: Tuple[int, ...] = ()
    feat_trace: List[Tuple[List[int], Dict[str, np.ndarray]]] = field(default_factory=list)

    @property
    def score(self) -> float:
        if self.success and self.makespan is not None:
            return float(self.makespan)
        return FAIL_PENALTY + 1e3 * self.steps


class Evaluator:
    """Caches the per-instance static analysis and the frozen policy."""

    def __init__(self):
        self._feats: Dict[str, PNFeatures] = {}
        self._pn: Dict[str, PN] = {}
        self._agent: Dict[str, object] = {}

    def features(self, name: str) -> PNFeatures:
        if name not in self._feats:
            pn = PN(name)
            self._pn[name] = pn
            self._feats[name] = PNFeatures(pn)
        return self._feats[name]

    def agent(self, name: str):
        if name not in self._agent:
            self._agent[name] = make_agent(name)
        return self._agent[name]

    # ------------------------------------------------------------------ rollout
    def run(self, name: str, program: DispatchProgram, explain: bool = False,
            record_feats: bool = False, ignore_overrides: bool = False) -> RunResult:
        pf = self.features(name)
        agent = self.agent(name)
        sim = Sim(name)
        ctx: Dict[str, object] = {
            "fifo_first": {},
            "tick": 0,
            "fired_work": np.zeros(pf.n_jobs, dtype=np.float64),
        }
        trace: List[StepRecord] = []
        feat_trace: List[Tuple[List[int], Dict[str, np.ndarray]]] = []
        actions: List[int] = []
        done = False
        info: dict = {}
        steps = 0

        while not done and steps < 4000:
            obs, am = sim.obs()
            logits, _ = nn_logits(agent, obs, am)
            acts, feats = pf.candidate_features(sim.M, sim.R, am, logits, ctx)
            if not acts:
                break
            ctx["tick"] = int(ctx["tick"]) + 1
            fifo = ctx["fifo_first"]  # type: ignore[assignment]
            for t in acts:
                fifo.setdefault(t, int(ctx["tick"]))

            chosen = program.select(acts, feats)
            forced = None if ignore_overrides else program.overrides.get(steps)
            if forced is not None and forced in acts:
                chosen = int(forced)
            if record_feats:
                feat_trace.append((list(acts), {k: np.array(v) for k, v in feats.items()}))
            scores = program.scores(feats) if explain else []
            n_enabled = len(acts)
            actions.append(chosen)

            obs, am, r, done, info = sim.step(chosen)
            if explain:
                trace.append(StepRecord(
                    step=steps, chosen=chosen, candidates=acts, scores=scores,
                    delta=float(info.get("makespan_increment", 0.0)),
                    makespan_after=float(info.get("makespan", 0.0)),
                    enabled_count=n_enabled,
                ))
            j = int(pf.job_of[chosen])
            if 0 <= j < pf.n_jobs and pf.op_place_of[chosen] >= 0:
                ctx["fired_work"][j] += float(pf.op_times[pf.op_place_of[chosen]])  # type: ignore[index]
            steps += 1

        return RunResult(
            name=name,
            success=bool(info.get("success", False)),
            deadlock=bool(info.get("deadlock", False)),
            makespan=float(info["makespan"]) if info.get("success") else None,
            steps=steps,
            trace=trace,
            actions=tuple(actions),
            feat_trace=feat_trace,
        )

    # ------------------------------------------------------------------ batches
    def evaluate(
        self,
        program: DispatchProgram,
        instances: List[str],
        baseline: Optional[Dict[str, float]] = None,
    ) -> Tuple[float, Dict[str, float], Dict[str, RunResult]]:
        """Return (mean relative gap vs baseline, per-instance makespan, raw results)."""
        per: Dict[str, float] = {}
        raw: Dict[str, RunResult] = {}
        gaps: List[float] = []
        for name in instances:
            res = self.run(name, program)
            raw[name] = res
            per[name] = res.score
            if baseline is not None:
                b = baseline.get(name)
                if b and b > 0 and res.success:
                    gaps.append((res.score - b) / b)
                else:
                    gaps.append(0.5 if res.success else 1.0)
        mean_gap = float(np.mean(gaps)) if gaps else 0.0
        return mean_gap, per, raw

    def baseline_scores(self, instances: List[str]) -> Dict[str, float]:
        b: Dict[str, float] = {}
        prog = DispatchProgram(weights={"b_nn": 1.0}, name="nn_only")
        for name in instances:
            b[name] = self.run(name, prog).score
        return b
