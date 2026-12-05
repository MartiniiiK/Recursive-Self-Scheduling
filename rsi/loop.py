"""The recursive self-improvement loop.

Structure (one *cycle* per scheduling instance):

    archive  <- seeds (baseline-equivalent program + classic rules + portable programs)
    repeat G times:
        parent  <- score-proportional selection from the archive     (stepping stones kept)
        child   <- proposer(parent, context)                          (LLM or evolutionary)
        score   <- deterministic simulation on the instance           (the only judge)
        archive <- child admitted if it does not regress its parent,
                   so a temporarily worse specialist can still be a stepping stone
    best <- argmin over the archive

Between cycles the *improver* is updated: operator statistics decide which mutation
operators get sampled next, and the insights extracted from this instance are prepended
to the brief of the next one.  That is the recursive part -- the thing that improves
becomes better at improving, and the yardstick never changes (makespan).
"""
from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .evaluator import Evaluator, RunResult
from .features import FEATURE_NAMES
from .program import Archive, ArchiveEntry, DispatchProgram, seed_programs
from .proposer import Brief, EvoProposer, LLMProposer, OPERATORS, build_bottleneck_report


# ------------------------------------------------------------------------- memory
@dataclass
class Insight:
    text: str
    operator: str
    used: int = 0
    accepted: int = 0

    @property
    def precision(self) -> float:
        return self.accepted / max(self.used, 1)


@dataclass
class GlobalMemory:
    """Portable knowledge accumulated across instances -- the improver's experience."""

    insights: List[Insight] = field(default_factory=list)
    operator_stats: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        op: {"attempts": 0.0, "accepted": 0.0, "gain": 0.0} for op in OPERATORS})
    portable: List[Tuple[str, DispatchProgram]] = field(default_factory=list)
    cycles: List[dict] = field(default_factory=list)
    # signed evidence per feature: which direction of tilt has been paying off.
    # This is the machine-readable counterpart of ReEvo's "verbal gradient".
    feature_dir: Dict[str, float] = field(default_factory=dict)

    def prior(self) -> Dict[str, float]:
        """Sampling prior over operators, updated multiplicatively by measured yield."""
        out = {}
        for op, s in self.operator_stats.items():
            base = 1.0 / len(OPERATORS)
            if s["attempts"] < 1:
                out[op] = base
                continue
            acc = s["accepted"] / s["attempts"]          # how often it produced an admission
            gain = s["gain"] / s["attempts"]             # how much makespan it bought
            out[op] = max(1e-3, base * (0.3 + 2.0 * acc) * (1.0 + 8.0 * max(gain, 0.0)))
        tot = sum(out.values())
        return {k: v / tot for k, v in out.items()}

    def remember(self, text: str, operator: str, accepted: bool) -> None:
        if not text:
            return
        for ins in self.insights:
            if ins.text == text:
                ins.used += 1
                ins.accepted += int(accepted)
                return
        self.insights.append(Insight(text=text, operator=operator, used=1, accepted=int(accepted)))
        if len(self.insights) > 24:
            self.insights.sort(key=lambda i: (-i.precision, -i.used))
            del self.insights[16:]

    def top_insights(self, k: int = 8) -> List[str]:
        ranked = sorted(self.insights, key=lambda i: (-i.precision, -i.used))[:k]
        return [i.text for i in ranked]

    def record_direction(self, parent: DispatchProgram, child: DispatchProgram, gain: float) -> None:
        """Credit the feature tilts that actually reduced makespan."""
        if gain <= 0:
            return
        for f, w in child.weights.items():
            d = float(w) - float(parent.weights.get(f, 0.0))
            if abs(d) > 1e-9:
                self.feature_dir[f] = 0.7 * self.feature_dir.get(f, 0.0) + 0.3 * (1.0 if d > 0 else -1.0) * min(gain, 1.0)


# ------------------------------------------------------------------------ context
class SearchContext:
    def __init__(self, evaluator: Evaluator, instance: str, baseline: float,
                 memory: GlobalMemory, rng: random.Random):
        self.ev = evaluator
        self.instance = instance
        self.baseline = baseline
        self.memory = memory
        self.rng = rng
        self.cache: Dict[str, RunResult] = {}
        self._ove_cache: Dict[str, Tuple[Optional[int], Optional[int]]] = {}
        self.history: List[dict] = []
        self.archive: Optional[Archive] = None
        self.operator_hint: Optional[str] = None
        self.n_evals = 0

    # ------------------------------------------------------------------ running
    def run(self, prog: DispatchProgram, explain: bool = False) -> RunResult:
        sig = prog.signature()
        if sig in self.cache and (not explain or self.cache[sig].trace):
            return self.cache[sig]
        res = self.ev.run(self.instance, prog, explain=explain)
        self.cache[sig] = res
        self.n_evals += 1
        return res

    def score(self, prog: DispatchProgram) -> float:
        return self.run(prog).score

    # ------------------------------------------------------- override local search
    def best_override(self, parent: DispatchProgram, max_trials: int = 6) -> Tuple[Optional[int], Optional[int]]:
        """Find the single forced action that buys the most makespan, if any."""
        sig = parent.signature()
        if sig in self._ove_cache:
            return self._ove_cache[sig]
        base = self.run(parent, explain=True)
        if not base.success:
            self._ove_cache[sig] = (None, None)
            return None, None
        cand_steps = [r for r in base.trace if r.enabled_count > 1]
        cand_steps = sorted(cand_steps, key=lambda r: -r.delta)[:max_trials]

        best_gain, best = 0.0, (None, None)
        trials = 0
        for r in cand_steps:
            for alt in r.candidates:
                if alt == r.chosen or trials >= max_trials:
                    continue
                trials += 1
                child = parent.clone(generation=parent.generation + 1, parent=parent.name,
                                     operator="ove_probe")
                child.overrides = dict(parent.overrides)
                child.overrides[int(r.step)] = int(alt)
                sc = self.score(child)
                gain = base.score - sc
                if gain > best_gain + 1e-9:
                    best_gain, best = gain, (int(r.step), int(alt))
            if trials >= max_trials:
                break
        self._ove_cache[sig] = best
        return best

    # --------------------------------------------------------------------- brief
    def build_brief(self, parent: DispatchProgram) -> Brief:
        run = self.run(parent, explain=True)
        pf = self.ev.features(self.instance)
        top = self.archive.summary(6) if self.archive else []
        return Brief(
            instance=self.instance,
            baseline_makespan=self.baseline,
            parent=parent.to_dict(),
            parent_makespan=run.score,
            improvement_pct=round(100.0 * (self.baseline - run.score) / max(self.baseline, 1e-9), 2),
            bottleneck=build_bottleneck_report(run, pf, top_k=6),
            history=self.history[-8:],
            insights=self.memory.top_insights(8),
            operator_hint=self.operator_hint or "",
            archive_top=top,
            feature_names=list(FEATURE_NAMES),
            feature_gradient={k: round(v, 3) for k, v in
                              sorted(self.memory.feature_dir.items(), key=lambda kv: -abs(kv[1]))[:8]},
        )


# --------------------------------------------------------------------------- loop
@dataclass
class CycleResult:
    instance: str
    baseline: float
    best: float
    best_program: dict
    evals: int
    accepted: int
    accepted_early: int
    operator_attempts: Dict[str, int]
    operator_accepted: Dict[str, int]
    trajectory: List[dict]


def improve_instance(
    evaluator: Evaluator,
    instance: str,
    memory: GlobalMemory,
    proposer,
    rng: random.Random,
    evals_budget: int = 80,
    verbose: bool = True,
) -> CycleResult:
    baseline_prog = DispatchProgram(weights={"b_nn": 1.0}, name="nn_only")
    baseline = evaluator.run(instance, baseline_prog).score

    ctx = SearchContext(evaluator, instance, baseline, memory, rng)
    archive = Archive()
    ctx.archive = archive

    # ---- seeds: the guaranteed floor, the classic rules, and everything portable
    carried = [p for origin, p in memory.portable if origin != instance]
    seeds = seed_programs() + [p.clone(name=f"{p.name}@carry") for p in carried]
    for p in seeds:
        res = ctx.run(p)
        archive.add(ArchiveEntry(program=p, train_score=res.score,
                                 per_instance={instance: res.score},
                                 behaviour=_behaviour(res)))

    accepted = 0
    accepted_early = 0
    traj: List[dict] = []
    best_score = archive.best().train_score
    snap_attempts = {op: s["attempts"] for op, s in memory.operator_stats.items()}
    snap_accepted = {op: s["accepted"] for op, s in memory.operator_stats.items()}

    gen = 0
    while ctx.n_evals < evals_budget:
        parent_entry = archive.parents(rng, temperature=0.15)
        parent = parent_entry.program

        child, op, insight = proposer.propose(parent, ctx)
        if child.signature() == parent.signature():
            gen += 1
            if gen > evals_budget * 3:
                break
            continue

        res = ctx.run(child)
        gain = parent_entry.train_score - res.score
        ok = res.score <= parent_entry.train_score + 1e-9
        if ok:
            admitted = archive.add(ArchiveEntry(
                program=child, train_score=res.score, per_instance={instance: res.score},
                insights=[insight] if insight else [], behaviour=_behaviour(res)))
            accepted += int(admitted)
            if res.score < best_score - 1e-9:
                best_score = res.score
                accepted_early += 1

        memory.remember(insight, op, ok)
        if ok and gain > 1e-9:
            memory.record_direction(parent, child, gain / max(baseline, 1e-9))
        st = memory.operator_stats.setdefault(op, {"attempts": 0.0, "accepted": 0.0, "gain": 0.0})
        st["attempts"] += 1
        # the meta-level signal is *progress*, not mere non-regression: an operator that
        # only ever reproduces the parent's score must not become the favourite.
        st["accepted"] += int(gain > 1e-9)
        st["gain"] += max(gain, 0.0) / max(baseline, 1e-9)

        traj.append({
            "gen": gen, "operator": op, "parent": parent.name,
            "parent_score": round(parent_entry.train_score, 3),
            "child_score": round(res.score, 3),
            "delta": round(-gain, 3), "accepted": bool(ok),
            "insight": insight,
        })
        ctx.history.append({"operator": op, "delta": round(-gain, 3), "accepted": bool(ok),
                            "insight": insight})
        if verbose:
            flag = "  +" if ok else "   "
            print(f"  {flag} g={gen:3d} {op:10s} {parent_entry.train_score:7.2f} -> {res.score:7.2f} "
                  f"({-gain:+.2f})  {insight[:60]}")
        gen += 1

    best_entry = archive.best()
    attempts = {op: int(s["attempts"] - snap_attempts.get(op, 0.0)) for op, s in memory.operator_stats.items()}
    acc = {op: int(s["accepted"] - snap_accepted.get(op, 0.0)) for op, s in memory.operator_stats.items()}

    return CycleResult(
        instance=instance,
        baseline=baseline,
        best=best_entry.train_score,
        best_program=best_entry.program.to_dict(),
        evals=ctx.n_evals,
        accepted=accepted,
        accepted_early=accepted_early,
        operator_attempts=attempts,
        operator_accepted=acc,
        trajectory=traj,
    )


def _behaviour(res: RunResult) -> str:
    return ",".join(str(a) for a in res.actions[:40]) + f"|{len(res.actions)}"


# --------------------------------------------------------------------- meta level
def meta_reflect(memory: GlobalMemory, cycle: CycleResult, top_k: int = 4) -> None:
    """Fold this cycle's evidence back into the improver (operator prior + insights)."""
    best_ops = sorted(
        ((op, st) for op, st in memory.operator_stats.items() if st["attempts"] >= 1),
        key=lambda kv: -(kv[1]["accepted"] / kv[1]["attempts"]),
    )[:top_k]
    memory.cycles.append({
        "instance": cycle.instance,
        "baseline": cycle.baseline,
        "best": cycle.best,
        "gain_pct": round(100.0 * (cycle.baseline - cycle.best) / max(cycle.baseline, 1e-9), 2),
        "evals": cycle.evals,
        "accepted": cycle.accepted,
        "prior": {k: round(v, 4) for k, v in memory.prior().items()},
        "best_operators": [(op, round(st["accepted"] / max(st["attempts"], 1), 3)) for op, st in best_ops],
    })
    # carry the best program forward as a portable prior for *other* instances only;
    # replaying an instance's own tuned program would fake the recursion measurement.
    prog = DispatchProgram.from_dict(cycle.best_program)
    prog = prog.clone(name=f"carry_{cycle.instance}", parent=prog.name)
    if not any(p.signature() == prog.signature() for _, p in memory.portable):
        memory.portable.append((cycle.instance, prog))
    if len(memory.portable) > 8:
        memory.portable = memory.portable[-8:]
