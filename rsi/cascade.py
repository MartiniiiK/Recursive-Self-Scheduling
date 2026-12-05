"""CASCADE: compute-matched, screen-gated, contrastively attributed program evolution.

Six stages, each mapped to one letter:

  C  contrastive diagnosis      -> rsi.contrastive.diagnose_pair / aggregate_findings
  A  attributed credit ledger   -> Ledger below (mechanism-level module + behaviour-level delta)
  S  screen gate                -> leakage_screen + cross-family check
  C  compute-matched acceptance -> best_of_n_random with the same rollout budget
  A  annealed edit budget       -> annealed_budget
  D  diagnosis-driven routing   -> route_workflow
  E  evolving improver          -> SkillLibrary (which workflow pays off per diagnosis)

Everything is measured in **rollouts**, not in "programs", because the whole point of the
HDA protocol is that gains must not come from spending more compute than the baseline.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .backends import ChatBackend
from .contrastive import Divergence, Finding, aggregate_findings, diagnose_pair, module_vote_share
from .evaluator import Evaluator, RunResult
from .features import FEATURE_NAMES
from .program import DispatchProgram, seed_programs

WORKFLOWS = {
    "critical_path": "W_cp",
    "contention": "W_contention",
    "readiness": "W_ready",
    "flexibility": "W_flex",
    "prior": "W_prior",
    "other": "W_explore",
}

# which features each workflow is allowed to touch (module-restricted editing)
WORKFLOW_FEATURES = {
    "W_cp": ["t_cp", "t_ops", "t_jobrem", "t_op"],
    "W_contention": ["t_conflict", "t_block", "t_queued"],
    "W_ready": ["t_delta", "t_slack", "t_fifo"],
    "W_flex": ["t_newly", "t_block"],
    "W_prior": ["b_nn"],
    "W_explore": [f for f in FEATURE_NAMES if f != "b_nn"],
}


# --------------------------------------------------------------------- utilities
def annealed_budget(t: int, T: int, b_max: int = 4, b_min: int = 1) -> int:
    """RRSI's cosine-annealed L0 budget: many edits early, attributable edits late."""
    if T <= 1:
        return b_min
    val = b_min + (b_max - b_min) * 0.5 * (1.0 + math.cos(math.pi * t / T))
    return max(b_min, int(math.ceil(val)))


def random_program(rng: random.Random, name: str = "rand") -> DispatchProgram:
    """The compute-matched baseline sampler: same seed family, no diagnosis."""
    w = {"b_nn": 1.0 if rng.random() < 0.7 else 0.0}
    for f in FEATURE_NAMES:
        if f == "b_nn":
            continue
        if rng.random() < 0.6:
            w[f] = rng.gauss(0.0, 0.5)
    return DispatchProgram(weights=w, name=name, operator="random_search").project()


class Counter:
    """Counts rollouts so that every comparison is compute-matched."""

    def __init__(self, evaluator: Evaluator):
        self.ev = evaluator
        self.n = 0
        self.cache: Dict[Tuple[str, str], RunResult] = {}
        self.baseline: Dict[str, float] = {}

    def run(self, instance: str, prog: DispatchProgram, **kw) -> RunResult:
        key = (instance, prog.signature())
        if not kw and key in self.cache:
            return self.cache[key]
        self.n += 1
        res = self.ev.run(instance, prog, **kw)
        if not kw:
            self.cache[key] = res
        return res

    def score(self, prog: DispatchProgram, members: Sequence[str]) -> float:
        """Mean *relative* gap vs the frozen policy.

        Raw makespan means are dominated by the largest instance of a family, which makes
        acceptance decisions ignore the small ones.  Relative normalisation is the same
        protocol used by RRSI / HDA when they compare across task sets.
        """
        gaps = []
        for m in members:
            s = self.run(m, prog).score
            b = self.baseline.get(m)
            if b is None:
                b = self.ev.run(m, DispatchProgram(weights={"b_nn": 1.0})).score
                self.baseline[m] = b
                self.n += 1
            gaps.append((s - b) / max(b, 1e-9))
        return float(np.mean(gaps))


def best_of_n_random(evaluator: Evaluator, members: Sequence[str], rollout_budget: int,
                     rng: random.Random) -> Tuple[DispatchProgram, float, int]:
    """Compute-matched baseline: random program search under the *same* rollout budget."""
    c = Counter(evaluator)
    best, best_s = DispatchProgram(weights={"b_nn": 1.0}, name="nn_only"), float("inf")
    i = 0
    while c.n + len(members) <= rollout_budget:
        cand = random_program(rng, name=f"rand{i}")
        s = c.score(cand, members)
        if s < best_s - 1e-9:
            best, best_s = cand, s
        i += 1
    return best, best_s, c.n


# ------------------------------------------------------------------------ ledger
@dataclass
class LedgerEntry:
    round: int
    module: str
    workflow: str
    hypothesis: str
    budget: int
    parent_score: float
    child_score: float
    accepted: bool
    rejected_by: str = ""
    proposed: Dict[str, float] = field(default_factory=dict)

    @property
    def delta(self) -> float:
        return self.parent_score - self.child_score

    def to_dict(self) -> dict:
        return {"round": self.round, "module": self.module, "workflow": self.workflow,
                "hypothesis": self.hypothesis, "budget": self.budget,
                "parent": round(self.parent_score, 3), "child": round(self.child_score, 3),
                "delta": round(self.delta, 3), "accepted": self.accepted,
                "rejected_by": self.rejected_by,
                "proposed": {k: round(v, 3) for k, v in self.proposed.items()}}


@dataclass
class SkillLibrary:
    """Evolving improver: workflow yield per diagnosis, plus reusable lessons."""

    stats: Dict[Tuple[str, str], Dict[str, float]] = field(default_factory=dict)
    lessons: List[dict] = field(default_factory=list)

    def record(self, module: str, workflow: str, delta: float, accepted: bool) -> None:
        st = self.stats.setdefault((module, workflow), {"n": 0.0, "acc": 0.0, "gain": 0.0})
        st["n"] += 1
        st["acc"] += int(accepted)
        st["gain"] += max(delta, 0.0)

    def best_workflow(self, module: str, default: str) -> str:
        rows = [(wf, s) for (m, wf), s in self.stats.items() if m == module and s["n"] >= 1]
        if not rows:
            return default
        return max(rows, key=lambda kv: (kv[1]["acc"] / kv[1]["n"], kv[1]["gain"] / kv[1]["n"]))[0]

    def summary(self) -> dict:
        return {
            "stats": {f"{m}/{w}": {"n": int(s["n"]), "acc": int(s["acc"]),
                                   "gain": round(s["gain"], 3)} for (m, w), s in self.stats.items()},
            "lessons": self.lessons[-12:],
        }


# ----------------------------------------------------------------------- screens
LEAK_TOKENS = ("instance", "pn_name", "step", "override", "family_id")


def leakage_screen(patch: dict) -> Optional[str]:
    """Reject edits that key on instance identity or absolute step indices.

    Only the *actionable* part of a patch is inspected.  Free-text diagnosis and lesson
    fields naturally mention words like "step", and screening prose would reject every
    honest explanation, so they are excluded.
    """
    weights = patch.get("weights") or patch.get("set_weights") or {}
    overrides = patch.get("overrides") or {}
    if not isinstance(weights, dict):
        return "leakage:weights is not an object"
    for k in weights:
        if k not in FEATURE_NAMES:
            return f"leakage:unknown feature '{k}'"
    if overrides:
        return "leakage:step-level overrides are not allowed (instance-specific shortcut)"
    blob = json.dumps(weights, ensure_ascii=False).lower()
    for tok in ("instance", "pn_name", "step"):
        if tok in blob:
            return f"leakage:weights mention '{tok}'"
    return None


def truncate_to_budget(parent: DispatchProgram, weights: Dict[str, float], budget: int,
                       allowed: Sequence[str], max_abs_delta: float = 1.0) -> Dict[str, float]:
    """Keep only the `budget` largest changes, restricted to the workflow's module.

    Changes are expressed as *deltas* relative to the parent and clamped to
    ``max_abs_delta``: an unbounded jump (a model happily writes ±1.0 on a 0 baseline)
    routinely deadlocks every instance in the family.
    """
    deltas = []
    for k, v in weights.items():
        if k not in FEATURE_NAMES or k not in allowed:
            continue
        d = float(v) - float(parent.weights.get(k, 0.0))
        if abs(d) > 1e-9:
            deltas.append((abs(d), k, float(np.clip(d, -max_abs_delta, max_abs_delta))))
    deltas.sort(reverse=True)
    out = dict(parent.weights)
    for _, k, d in deltas[:budget]:
        out[k] = float(np.clip(float(parent.weights.get(k, 0.0)) + d, -5.0, 5.0))
    return out


# ---------------------------------------------------------------------- proposer
def deterministic_patch(parent: DispatchProgram, findings: List[Finding],
                        allowed: Sequence[str], budget: int,
                        rng: random.Random) -> List[Tuple[Dict[str, float], str]]:
    """No-LLM path: coherent multi-feature patches along the voted directions.

    A measurement on these instances showed that *single*-feature tilts are almost always
    flat or harmful while multi-feature combinations do move makespan, so the primitive
    must be a combination.  The number of simultaneously moved features is capped by the
    annealed budget, which is what makes late-round edits attributable.
    """
    pool: List[Tuple[str, float]] = []
    for f in findings:
        for k, d in f.direction.items():
            if k in allowed:
                pool.append((k, d))
    if not pool:
        f = rng.choice([x for x in allowed if x != "b_nn"] or ["t_cp"])
        s = rng.choice([-1.0, 1.0])
        out = []
        for step in (0.4, 0.8):
            w = dict(parent.weights)
            w[f] = float(np.clip(w.get(f, 0.0) + s * step, -5, 5))
            out.append((w, f"blind tilt {f} {s*step:+.2f}"))
        return out

    picked = pool[:max(1, budget)]
    out: List[Tuple[Dict[str, float], str]] = []
    for scale in (0.4, 0.8):
        w = dict(parent.weights)
        for k, d in picked:
            w[k] = float(np.clip(w.get(k, 0.0) + d * scale, -5.0, 5.0))
        out.append((w, f"coherent patch on {[k for k, _ in picked]} @{scale}"))
        # the same patch with the neural prior weakened, so the heuristic can dominate
        w2 = dict(w)
        w2["b_nn"] = float(np.clip(w2.get("b_nn", 1.0) * 0.5, 0.0, 5.0))
        out.append((w2, f"coherent patch on {[k for k, _ in picked]} @{scale}, b_nn*0.5"))
    return out


LLM_SYSTEM = """You are the patch writer inside CASCADE, a recursive self-improvement loop
for Petri-net scheduling.

You are given contrastive evidence: on the same instance, the incumbent dispatch program
and a weaker program disagree at one decision step; the per-feature margin is decomposed
for you, and the votes say how many distinct instances agree.

SEMANTICS OF `direction` -- read this carefully, it is the part people get wrong:
  direction[f] = +1  means the winning action scores HIGHER on feature f than the losing
                     action, so INCREASING the weight of f makes the incumbent choose the
                     winning action. Use a POSITIVE weight delta.
  direction[f] = -1  means the winning action scores LOWER on f, so DECREASING the weight
                     of f (moving it in the negative direction) is what helps.
  The sign of `direction` is already the sign of the weight change you should make.
  Do not re-derive it from the diagnosis text and do not invert it.

Write ONE JSON object:
{"diagnosis": "...", "module": "critical_path|contention|readiness|flexibility|prior",
 "weights": {feature: value, ...}, "lesson": "one transferable sentence"}

Rules:
- features must come from the given list; unknown features are dropped;
- you may edit AT MOST `max_edits` features, and only those in `allowed_features`;
- weights are clamped to [-5, 5]; keep b_nn unless the evidence says otherwise;
- never mention instance names, step numbers or anything instance-specific: such edits are
  rejected before evaluation;
- `recent_ledger` shows edits already tried, with the exact `proposed` weight change and
  the resulting `delta` (negative = the schedule got worse; a value below -100 means
  every instance deadlocked). Do not repeat a proposed vector. Do not move a feature
  further in a direction that already failed -- halve the step or change feature instead.
- keep each weight change small: |delta| between 0.1 and 0.6. Large jumps (|delta| >= 1.0)
  destroy feasibility."""


def llm_patch(backend: ChatBackend, parent: DispatchProgram, findings: List[Finding],
              workflow: str, allowed: Sequence[str], budget: int,
              family_desc: dict, ledger: List[LedgerEntry]) -> Optional[dict]:
    payload = {
        "family": family_desc,
        "incumbent_weights": {k: round(v, 3) for k, v in parent.weights.items()},
        "routed_workflow": workflow,
        "allowed_features": list(allowed),
        "max_edits": budget,
        "findings": [f.to_dict() for f in findings[:3]],
        "recent_ledger": [e.to_dict() for e in ledger[-6:]],
    }
    try:
        raw = backend.chat(
            [{"role": "system", "content": LLM_SYSTEM},
             {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            max_new_tokens=512, temperature=0.7)
    except Exception as exc:  # pragma: no cover - backend dependent
        print(f"[CASCADE] llm error: {exc}")
        return None
    from .proposer import _extract_json
    return _extract_json(raw)


# -------------------------------------------------------------------------- loop
@dataclass
class FamilyResult:
    family: str
    members: List[str]
    holdout: List[str]
    baseline: float
    cascade: float
    randmatched: float
    randmatched_rollouts: int
    cascade_rollouts: int
    program: dict
    ledger: List[dict]
    findings: List[dict]
    skills: dict

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in
                ("family", "members", "holdout", "baseline", "cascade", "randmatched",
                 "randmatched_rollouts", "cascade_rollouts", "program", "ledger",
                 "findings", "skills")}


def search_family(evaluator: Evaluator, members: List[str], holdout: List[str],
                  rollout_budget: int, rng: random.Random,
                  backend: Optional[ChatBackend] = None,
                  skills: Optional[SkillLibrary] = None,
                  rounds: int = 6, b_max: int = 4, b_min: int = 1,
                  min_votes: int = 2, verbose: bool = True) -> FamilyResult:
    skills = skills or SkillLibrary()
    c = Counter(evaluator)

    # ---- seeds (the baseline-equivalent program is always incumbent #0)
    seeds = [DispatchProgram(weights={"b_nn": 1.0}, name="nn_only")] + seed_programs()[1:3]
    scored = []
    for p in seeds:
        if c.n + len(members) > rollout_budget:
            break
        scored.append((c.score(p, members), p))
    scored.sort(key=lambda x: x[0])
    incumbent_s, incumbent = scored[0]
    # the frozen policy is seed #0; its gap is 0 by construction
    for m in members:
        if m not in c.baseline:
            c.baseline[m] = c.run(m, seeds[0]).score
    baseline = 0.0
    ok = [(s, p) for s, p in scored if s < 10.0]  # gap < 1000% == feasible schedule
    worst_s, worst = (ok[-1] if len(ok) >= 2 else (incumbent_s, incumbent))

    ledger: List[LedgerEntry] = []
    all_findings: List[Finding] = []
    tried: set = set()  # programme signatures already evaluated in this family

    for t in range(rounds):
        if c.n + 4 * len(members) > rollout_budget:
            break

        # ---- stage C: contrastive diagnosis on each member
        divs: List[Divergence] = []
        for m in members:
            rw = c.run(m, incumbent, explain=True, record_feats=True)
            rl = c.run(m, worst, explain=True, record_feats=True)
            d = diagnose_pair(m, incumbent, rw, worst, rl)
            if d is not None:
                divs.append(d)
        findings = aggregate_findings(divs, min_votes=min_votes)
        all_findings = findings or all_findings

        # ---- stage D: route a workflow from the vote share
        share = module_vote_share(findings) if findings else {}
        module = max(share.items(), key=lambda kv: kv[1])[0] if share else "other"
        default_wf = WORKFLOWS.get(module, "W_explore")
        workflow = skills.best_workflow(module, default_wf)
        allowed = WORKFLOW_FEATURES[workflow]

        # ---- stage A: annealed edit budget
        budget = annealed_budget(t, rounds, b_max, b_min)

        # ---- propose: one LLM patch, or a small line search along the routed direction
        proposals: List[Tuple[Dict[str, float], str]] = []
        lesson = ""
        patch: Optional[dict] = None
        if backend is not None:
            patch = llm_patch(backend, incumbent, findings, workflow, allowed, budget,
                              {"family_members": len(members)}, ledger)
        if patch and isinstance(patch.get("weights"), dict):
            verdict = leakage_screen(patch)
            if verdict:
                ledger.append(LedgerEntry(t, module, workflow, str(patch.get("diagnosis", ""))[:120],
                                          budget, incumbent_s, incumbent_s, False, verdict))
                continue
            proposals.append((truncate_to_budget(incumbent, patch["weights"], budget, allowed),
                              str(patch.get("diagnosis", ""))[:120]))
            # a gentler half-step of the same edit: models routinely overshoot, and the
            # half-step costs one extra family evaluation
            proposals.append((truncate_to_budget(incumbent, patch["weights"], budget, allowed,
                                                 max_abs_delta=0.3),
                              str(patch.get("diagnosis", ""))[:120] + " [half-step]"))
            lesson = str(patch.get("lesson", ""))
        else:
            proposals = deterministic_patch(incumbent, findings, allowed, budget, rng)

        # ---- evaluate proposals until the rollout budget for this round is used up
        round_cap = min(rollout_budget, c.n + 3 * len(members))
        best_child, best_s, best_hyp = None, float("inf"), ""
        tried_candidates = []
        reject = ""

        def _try(batch: List[Tuple[Dict[str, float], str]], best):
            """Evaluate unseen candidates from `batch`; returns (child, score, hyp)."""
            nonlocal round_cap
            for weight_dict, hyp in batch:
                if c.n + len(members) > round_cap:
                    break
                child = incumbent.clone(name=f"c{t}_{workflow}", parent=incumbent.name,
                                        generation=t + 1, operator=workflow)
                child.weights = weight_dict
                child = child.project()
                sig = child.signature()
                if sig in tried:
                    # RRSI: a hypothesis already falsified must not consume budget again
                    continue
                tried.add(sig)
                child_s = c.score(child, members)
                tried_candidates.append((child, child_s, hyp))
                if child_s < best[1] - 1e-9:
                    best = (child, child_s, hyp)
            return best

        tried.add(incumbent.signature())
        best_child, best_s, best_hyp = _try(proposals, (best_child, best_s, best_hyp))
        if best_child is None:
            # every LLM proposal was a repeat -> fall back to the diagnosis-driven search
            fallback = deterministic_patch(incumbent, findings, allowed, budget, rng)
            best_child, best_s, best_hyp = _try(fallback, (best_child, best_s, best_hyp))

        if best_child is None:
            break

        # ---- stage S: cross-family / held-out instance must not degrade
        if holdout:
            base_hold = float(np.mean([c.run(h, incumbent).score for h in holdout]))
            child_hold = float(np.mean([c.run(h, best_child).score for h in holdout]))
            if child_hold > base_hold + 1e-9:
                reject = f"holdout degraded {base_hold:.2f}->{child_hold:.2f}"

        child, child_s, hyp = best_child, best_s, best_hyp

        # ---- stage C (acceptance): strict improvement, deterministic simulator -> band 0
        accepted = (not reject) and child_s < incumbent_s - 1e-9
        proposed = {k: v for k, v in child.weights.items()
                    if abs(v - float(incumbent.weights.get(k, 0.0))) > 1e-9}
        ledger.append(LedgerEntry(t, module, workflow, hyp, budget, incumbent_s, child_s,
                                  accepted, reject, proposed))
        skills.record(module, workflow, incumbent_s - child_s, accepted)
        if lesson:
            skills.lessons.append({"module": module, "workflow": workflow,
                                   "lesson": lesson[:160], "accepted": accepted})

        if accepted:
            incumbent, incumbent_s = child, child_s
        if child_s < 10.0 and child_s > worst_s:
            worst, worst_s = child, child_s

        if verbose:
            flag = "  +" if accepted else ("  x" if reject else "   ")
            print(f"    {flag} r{t} {workflow:13s} b={budget} module={module:13s} "
                  f"{ledger[-1].parent_score:7.2f} -> {child_s:7.2f} "
                  f"{'' if not reject else '[' + reject + ']'}")

    return FamilyResult(
        family="", members=list(members), holdout=list(holdout),
        baseline=incumbent_s, cascade=incumbent_s,
        randmatched=float("nan"), randmatched_rollouts=0, cascade_rollouts=c.n,
        program=incumbent.to_dict(),
        ledger=[e.to_dict() for e in ledger],
        findings=[f.to_dict() for f in all_findings],
        skills=skills.summary(),
    )
