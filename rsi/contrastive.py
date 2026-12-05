"""Contrastive trajectory diagnosis with two-level credit assignment.

ModularRSI's core claim is that generalisable harness RSI is a *credit assignment*
problem at two levels: which mechanism to change, and which behaviour to change.  Its
strongest tool is comparing successful and failed trajectories **on the same task**, so
task difficulty cancels out.

We adapt that here.  For one instance we take two programs from the archive -- the one
that achieved the lowest makespan and the one that achieved the highest -- align their
decision sequences, find the first divergence, and decompose the score gap at that step
into per-feature contributions.  The dominant feature group names the mechanism.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .evaluator import RunResult
from .program import DispatchProgram

FEATURE_MODULES: Dict[str, str] = {
    "b_nn": "prior",
    "t_cp": "critical_path",
    "t_ops": "critical_path",
    "t_jobrem": "critical_path",
    "t_op": "critical_path",
    "t_conflict": "contention",
    "t_block": "contention",
    "t_queued": "contention",
    "t_delta": "readiness",
    "t_slack": "readiness",
    "t_fifo": "readiness",
    "t_newly": "flexibility",
}


@dataclass
class Divergence:
    instance: str
    step: int
    winner_program: str
    loser_program: str
    winner_action: int
    loser_action: int
    feature_delta: Dict[str, float]
    module_scores: Dict[str, float]
    makespan_gap: float
    clock_gap: float

    @property
    def module(self) -> str:
        return max(self.module_scores.items(), key=lambda kv: abs(kv[1]))[0]

    def to_dict(self) -> dict:
        return {
            "instance": self.instance,
            "step": self.step,
            "winner_action": self.winner_action,
            "loser_action": self.loser_action,
            "feature_delta": {k: round(v, 3) for k, v in
                              sorted(self.feature_delta.items(), key=lambda kv: -abs(kv[1]))[:6]},
            "module_scores": {k: round(v, 3) for k, v in self.module_scores.items()},
            "module": self.module,
            "makespan_gap": round(self.makespan_gap, 3),
            "clock_gap": round(self.clock_gap, 3),
        }


@dataclass
class Finding:
    module: str
    direction: Dict[str, float]
    votes: int
    instances: List[str] = field(default_factory=list)
    evidence: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"module": self.module, "votes": self.votes, "instances": self.instances,
                "direction": {k: round(v, 3) for k, v in self.direction.items()},
                "evidence": self.evidence[:3]}


def _pick(haystack: List[int], needle: int) -> Optional[int]:
    try:
        return haystack.index(needle)
    except ValueError:
        return None


def diagnose_pair(instance: str, winner_prog: DispatchProgram, run_w: RunResult,
                  loser_prog: DispatchProgram, run_l: RunResult) -> Optional[Divergence]:
    """First decision step where the two programs disagree, with per-feature attribution."""
    if not (run_w.success and run_l.success):
        return None
    if not run_w.feat_trace or not run_l.feat_trace:
        return None
    n = min(len(run_w.actions), len(run_l.actions), len(run_w.feat_trace), len(run_l.feat_trace))
    step = 0
    while step < n and run_w.actions[step] == run_l.actions[step]:
        step += 1
    if step >= n:
        return None

    acts_w, feats_w = run_w.feat_trace[step]
    acts_l, feats_l = run_l.feat_trace[step]
    aw, al = run_w.actions[step], run_l.actions[step]

    # both actions must be comparable at the *same* state for the delta to mean anything
    shared = set(acts_w) & set(acts_l)
    if aw not in shared or al not in shared or aw == al:
        return None

    iw = acts_w.index(al)   # loser action inside the winner's state
    il = acts_l.index(aw)   # winner action inside the loser's state

    # Attribution is the weight-free feature margin between the two actions:
    #   margin_k = z_k[winner_action] - z_k[loser_action]
    # A positive margin_k means "the better action scores higher on feature k", so the
    # incumbent should weight k positively.  This is the actionable direction and it does
    # not depend on the loser's weight vector, which is arbitrary.
    fdelta: Dict[str, float] = {}
    for k in feats_l:
        if k not in feats_w:
            continue
        if k == "b_nn":
            # rescaling the neural prior alone is a global scale, not a mechanism; the
            # actionable content is always in the structural features
            continue
        margin = float(feats_l[k][il] - feats_l[k][iw])
        if abs(margin) > 1e-9:
            fdelta[k] = margin

    module_scores: Dict[str, float] = {}
    for k, v in fdelta.items():
        m = FEATURE_MODULES.get(k, "other")
        module_scores[m] = module_scores.get(m, 0.0) + v

    clock_gap = 0.0
    if step < len(run_w.trace) and step < len(run_l.trace):
        clock_gap = float(run_l.trace[step].delta - run_w.trace[step].delta)

    return Divergence(
        instance=instance, step=step,
        winner_program=winner_prog.name, loser_program=loser_prog.name,
        winner_action=aw, loser_action=al,
        feature_delta=fdelta, module_scores=module_scores,
        makespan_gap=float(run_l.score - run_w.score), clock_gap=clock_gap,
    )


def aggregate_findings(divs: List[Divergence], min_votes: int = 2) -> List[Finding]:
    """Vote across *distinct instances* on the single dominant feature per divergence.

    Grouping by feature (not by module) matters: three instances can disagree on module
    while agreeing that `t_cp` is under-weighted, and that agreement is the signal.
    """
    buckets: Dict[str, List[Tuple[str, float]]] = {}  # feature -> [(instance, weight)]
    for d in divs:
        if not d.feature_delta:
            continue
        top_k, top_v = max(d.feature_delta.items(), key=lambda kv: abs(kv[1]))
        buckets.setdefault(top_k, []).append((d.instance, top_v / max(d.makespan_gap, 1e-6)))

    findings: List[Finding] = []
    for feat, rows in buckets.items():
        instances = sorted({r[0] for r in rows})
        if len(instances) < min_votes:
            continue
        # sign consistency: if the instances disagree on direction, the finding is noise
        signs = [1 if r[1] > 0 else -1 for r in rows]
        if len(set(signs)) > 1 and abs(sum(signs)) < len(signs):
            continue
        module = FEATURE_MODULES.get(feat, "other")
        mag = float(np.mean([abs(r[1]) for r in rows]))
        findings.append(Finding(
            module=module,
            direction={feat: float(np.sign(sum(signs)) * 1.0)},
            votes=len(instances),
            instances=instances,
            evidence=[d.to_dict() for d in divs if d.feature_delta and
                      max(d.feature_delta.items(), key=lambda kv: abs(kv[1]))[0] == feat],
        ))
    findings.sort(key=lambda f: -f.votes)
    return findings


def module_vote_share(findings: List[Finding]) -> Dict[str, float]:
    tot = sum(f.votes for f in findings) or 1
    return {f.module: f.votes / tot for f in findings}
