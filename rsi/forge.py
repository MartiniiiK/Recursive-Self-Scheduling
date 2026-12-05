"""The FORGE loop, driven by the objective the paper actually claims.

## Why the objective is the *trajectory*, not the rule

Two measurements forced this (see RESULTS_FORGE.md):

1. Distilling the searched best path back into a linear rule returns the seed rule
   exactly (+0.00% at every regularisation strength).  The search's improvement lives in
   state-specific deviations that a single linear ranking cannot express.
2. Improving the seed rule's own cost made the final *searched* trajectory worse
   (281 -> 323 at equal iterations) because a sharper prior narrows the tree that the
   evidence collector explores.

So "a better rule" is neither necessary nor sufficient for "a better schedule".  The
deliverable is the trajectory; the rule is an internal steering device; and the object
that is edited, archived and transferred is the harness.

The objective is therefore

    J(h) = sum_i min( C_rule(i; h), C_search(i; h, B) )

i.e. the total makespan you actually get if you run the whole pipeline with harness ``h``
and budget ``B`` on instance ``i``.  The ``min`` is not decoration: Cost-MCTS keeps the
best complete path it found, so the pipeline can never return worse than its own default
policy.  ``J`` is comparable across arms at equal ``B`` because ``B`` is counted in
simulated transitions.

One generation = journal one harness with the full pipeline, then queue candidate
harnesses proposed from the evidence it produced.  Acceptance compares ``J``; the best
harness ever seen is the incumbent, so an accepted edit can never be lost.
"""
from __future__ import annotations

import json
import hashlib
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .diagnose import Diagnoser, Edit, legalize, realize_rule
from .evidence import EvidencePackage, collect
from .harness import Controller, Harness
from .program import DispatchProgram, seed_programs
from .rollout import FAIL_PENALTY, INF, Roller

CLASSIC = ("SPT", "SRPT", "LRPT", "FIFO")


# --------------------------------------------------------------------- baselines
def classic_programs() -> Dict[str, DispatchProgram]:
    return {p.name: p for p in seed_programs() if p.name in CLASSIC}


def best_classic_rule(rollers: Dict[str, Roller]) -> Tuple[str, Dict[str, float]]:
    """Pick the single classic rule with the best mean normalised makespan.

    One rule for the whole instance set, not one per instance: choosing per instance
    would be an oracle baseline.
    """
    progs = classic_programs()
    table: Dict[str, Dict[str, float]] = {}
    for name, r in rollers.items():
        table[name] = {rn: r.score(p) for rn, p in progs.items()}
    ratios: Dict[str, float] = {}
    for rn in progs:
        ratios[rn] = float(np.mean([table[n][rn] / max(min(table[n].values()), 1e-9)
                                    for n in rollers]))
    winner = min(ratios, key=lambda k: ratios[k])
    return winner, {n: table[n][winner] for n in rollers}


# ----------------------------------------------------------------------- records
@dataclass
class GenRecord:
    gen: int
    harness_id: str
    parent_id: Optional[str]
    note: str
    seed_total: float          # sum of the harness rule's own rollout cost
    best_total: float          # sum of the searched best found
    objective: float           # sum of per-instance min(seed, best)
    reduction: float           # 1 - objective / coarse_total
    steps: int
    rollouts: int
    unit: float                # reduction per 10k simulated transitions
    n_divergences: int
    val_rule_cost: float = float("nan")
    accepted: bool = False

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        for k in ("seed_total", "best_total", "objective", "reduction", "unit",
                  "val_rule_cost"):
            v = d[k]
            d[k] = None if v is None or not math.isfinite(v) else round(float(v), 4)
        return d


@dataclass
class Candidate:
    harness: Harness
    edit: Optional[Edit]
    note: str


# -------------------------------------------------------------------------- loop
class Forge:
    def __init__(self, train: Dict[str, Roller], harness: Harness, diagnoser: Diagnoser,
                 val: Optional[Dict[str, Roller]] = None, verbose: bool = True):
        self.train = train
        self.val = val or {}
        self.harness = harness
        self.diag = diagnoser
        self.verbose = verbose

        # arm-A reference: the coarse seed rule's own cost, no search at all
        self.coarse_rule = dict(harness.rule)
        self.coarse_total = self.rule_total(self.coarse_rule)
        self.coarse_per = self.rule_per(self.coarse_rule)

        self.generations: List[GenRecord] = []
        self.queue: List[Candidate] = []
        self.rejected: List[Edit] = []
        self.ledger: List[dict] = []
        self.best_harness = harness
        self.best_obj = float("inf")
        self.best_pkg: Optional[EvidencePackage] = None
        self._pending: Optional[Candidate] = None
        self.t0 = time.time()

    # ---------------------------------------------------------------- evaluation
    def rule_per(self, weights: Dict[str, float]) -> Dict[str, float]:
        prog = DispatchProgram(weights=dict(weights), name="rule")
        return {n: r.score(prog) for n, r in self.train.items()}

    def rule_total(self, weights: Dict[str, float]) -> float:
        return float(sum(self.rule_per(weights).values()))

    def evaluate(self, h: Harness) -> Tuple[EvidencePackage, float, Dict[str, float]]:
        """Run the whole pipeline for one harness.  Returns (evidence, objective, per-inst)."""
        pkg = collect(self.train, h)
        per = {n: min(pkg.per_instance_seed[n], pkg.per_instance_best[n]) for n in self.train}
        return pkg, float(sum(per.values())), per

    def val_cost(self, weights: Dict[str, float]) -> float:
        if not self.val:
            return float("nan")
        prog = DispatchProgram(weights=dict(weights), name="val")
        return float(sum(r.score(prog) for r in self.val.values()))

    # ------------------------------------------------------------------- proposals
    def make_candidates(self, pkg: EvidencePackage, h: Harness, k: int) -> List[Candidate]:
        raw = self.diag.propose(pkg, h, k, rejected=self.rejected)
        out: List[Candidate] = []
        seen: set = set()
        for e in raw:
            le = legalize(e, h, pkg)
            if le is None:
                continue
            if le.key() in seen:
                continue
            seen.add(le.key())
            tag = hashlib.sha1(le.key().encode()).hexdigest()[:8]
            if le.op == "search_config":
                cfg = dict(h.controller.to_dict())
                for key, v in le.payload.items():
                    cfg[key] = v
                cand = h.child(tag, controller=Controller.from_dict(cfg))
            else:
                cand = h.child(tag, rule=realize_rule(le, h, pkg))
            out.append(Candidate(cand, le, le.why))
        return out

    # ------------------------------------------------------------------------ main
    def run(self, gens: int, max_steps: Optional[int] = None,
            evolve_every: int = 2, evolve: bool = True) -> dict:
        from .evolve import evolve_harness

        for g in range(gens):
            if max_steps is not None and sum(x.steps for x in self.generations) >= max_steps:
                if self.verbose:
                    print(f"  budget {max_steps} exhausted after {g} generations")
                break
            # ---- 1. journal the current harness through the full pipeline
            pkg, obj, per = self.evaluate(self.harness)
            accepted = obj < self.best_obj - 1e-9
            if accepted:
                self.best_obj = obj
                self.best_harness = self.harness
                self.best_pkg = pkg
            unit = ((self.coarse_total - obj) / max(self.coarse_total, 1e-9)
                    / max(pkg.steps, 1) * 1e4)
            note = self._pending.note if self._pending is not None else ""
            if self._pending is not None and self._pending.edit is not None:
                self.ledger.append({"gen": g, "op": self._pending.edit.op,
                                    "payload": self._pending.edit.payload,
                                    "why": self._pending.edit.why,
                                    "accepted": accepted,
                                    "parent_obj": round(self.best_obj, 1),
                                    "child_obj": round(obj, 1)})
            rec = GenRecord(
                gen=g, harness_id=self.harness.harness_id,
                parent_id=self.harness.parent, note=note,
                seed_total=pkg.seed_makespan, best_total=pkg.search_best,
                objective=obj, reduction=1.0 - obj / max(self.coarse_total, 1e-9),
                steps=pkg.steps, rollouts=pkg.rollouts, unit=unit,
                n_divergences=len(pkg.divergences),
                val_rule_cost=self.val_cost(self.harness.rule), accepted=accepted)
            self.generations.append(rec)
            if self.verbose:
                red = rec.reduction
                print(f"  g{g:<2d} h={self.harness.harness_id} "
                      f"seed={pkg.seed_makespan:7.0f} best={pkg.search_best:7.0f} "
                      f"J={obj:7.0f} red={red*100:+5.1f}% steps={pkg.steps:6d} "
                      f"u={unit:5.2f} div={rec.n_divergences:2d}"
                      f"{'  *' if accepted else ''}")

            # ---- 2. if the last candidate lost, fall back to the incumbent
            if not accepted and self.best_obj < float("inf") and g > 0:
                self.harness = self.best_harness
                if self._pending is not None and self._pending.edit is not None:
                    e = self._pending.edit
                    self.rejected.append(Edit(
                        e.op, e.payload, source=e.source,
                        why=f"pipeline gave J={obj:.0f} vs incumbent "
                            f"{self.best_obj:.0f}"))
                    if len(self.rejected) > 24:
                        self.rejected = self.rejected[-24:]
            self._pending = None

            # ---- 3. refill the queue from the evidence we just produced
            if not self.queue:
                k = self.harness.controller.candidates_per_round
                self.queue = self.make_candidates(pkg, self.harness, k)
                if self.verbose and self.queue:
                    print(f"       queued {len(self.queue)} candidates: "
                          + "; ".join(c.edit.op for c in self.queue if c.edit))
                # every ``evolve_every`` generations, also queue an edit of the improver
                # itself, and let the same judge decide whether it was worth it
                if evolve and (g + 1) % evolve_every == 0:
                    h2, note = evolve_harness(self.harness, self.ledger, g + 1)
                    if h2 is not None:
                        self.queue.append(Candidate(h2, None, f"harness: {note}"))
                        if self.verbose:
                            print(f"       {note}")
                if not self.queue:
                    self.rejected.clear()   # nothing left to try: allow repeats next time

            # ---- 4. take the next candidate
            if self.queue:
                nxt = self.queue.pop(0)
                nxt.harness.generation = g + 1
                self.harness = nxt.harness
                self._pending = nxt

        return self.report()

    # --------------------------------------------------------------------- report
    def report(self) -> dict:
        best = self.best_harness
        per = None
        return {
            "harness": best.to_dict(),
            "best_objective": round(self.best_obj, 3),
            "coarse_total": round(self.coarse_total, 3),
            "reduction_pct": round(100.0 * (1 - self.best_obj / max(self.coarse_total, 1e-9)), 2),
            "generations": [g.to_dict() for g in self.generations],
            "ledger": self.ledger,
            "evaluated_harnesses": len(self.generations),
            "steps": int(sum(g.steps for g in self.generations)),
            "seconds": round(time.time() - self.t0, 1),
            "rejected": [{"op": e.op, "payload": e.payload, "why": e.why}
                         for e in self.rejected[-12:]],
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(self.report(), fh, indent=2, ensure_ascii=False)
