"""Evidence packing: turn raw reachable-tree hits into something a diagnoser can read.

Three kinds of evidence are produced, with increasing cost:

* path level  -- ``(rule, makespan)`` per coarse seed, one rollout each;
* node level  -- V-hat of a node, free from the already expanded subtree;
* counterfactual edge -- ``(state, a -> a', completion)``, one rollout per edge.

The important derived quantity is ``direction``.  For every harvested divergence node we
take the best counterfactual alternative and the action the *current rule* would have
taken, and accumulate over nodes

    direction[f] = sum_n w_n * (z_f(winner_n) - z_f(rule_choice_n)) / sum_n w_n

with ``w_n = min(gain_n, 3 * median_gain)`` so that one spectacular node cannot dominate.
Because the features are already z-scored *within* the state, the margin is comparable
across states and instances, and because it is a difference of features rather than of
weights it does not depend on the scale of the current rule.

``support[f]`` is the fraction of the accumulated weight that agrees with the sign of
``direction[f]``; below ~0.6 the entry is noise.

This is the only place where the raw tree becomes a claim, and it never uses an instance
name.  That is what makes the same evidence readable on a new manufacturing system.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .harness import Harness
from .mcts import CostMCTS
from .program import DispatchProgram, seed_programs
from .rollout import FAIL_PENALTY, INF, Roller

SKIP_FEATURES = ("b_nn",)   # the frozen-policy logit is not an actionable rule term
HARVEST_DEPTH = 48          # nodes harvested per MCTS run for statistics
PROMPT_DEPTH = 8            # nodes shown to the diagnoser (token budget)


@dataclass
class EvidencePackage:
    instances: List[str]
    structure: Dict[str, float]
    seeds: List[dict]                                  # coarse rules, one rollout each
    per_instance: List[dict]                           # mcts stats per (instance, seed)
    divergences: List[dict]                            # compact, token-bounded
    direction: Dict[str, float]
    support: Dict[str, float]
    pairs: List[Tuple[Dict[str, float], Dict[str, float], float]] = field(default_factory=list)
    path_pairs: List[Tuple[Dict[str, float], Dict[str, float]]] = field(default_factory=list)
    seed_makespan: float = 0.0                         # sum over instances, harness rule
    search_best: float = 0.0                           # sum over instances, best found
    per_instance_best: Dict[str, float] = field(default_factory=dict)
    per_instance_seed: Dict[str, float] = field(default_factory=dict)
    steps: int = 0
    rollouts: int = 0

    @property
    def reduction(self) -> float:
        """Relative reduction of the *trajectory* cost bought by the evidence budget."""
        if self.seed_makespan <= 0 or self.seed_makespan >= FAIL_PENALTY:
            return 0.0
        return (self.seed_makespan - self.search_best) / self.seed_makespan

    def to_prompt_dict(self) -> dict:
        return {
            "structure": self.structure,
            "coarse_seeds": self.seeds,
            "search": {
                "seed_total": round(self.seed_makespan, 1),
                "best_found_total": round(self.search_best, 1),
                "reduction_pct": round(100 * self.reduction, 1),
                "n_divergence_nodes": len(self.divergences),
            },
            "direction": {k: round(v, 3) for k, v in self.direction.items()},
            "support": {k: round(v, 2) for k, v in self.support.items()},
            "divergences": self.divergences,
        }

    def render(self) -> str:
        return json.dumps(self.to_prompt_dict(), ensure_ascii=False, separators=(",", ":"))


def _structure(roller: Roller) -> Dict[str, float]:
    pf = roller.pf
    n_jobs = max(pf.n_jobs, 1)
    n_res = int(pf.is_res.sum())
    chains = [0] * n_jobs
    for t in range(pf.n_t):
        j = int(pf.job_of[t])
        if 0 <= j < n_jobs:
            chains[j] += 1
    total_work = float(pf.job_work.sum()) or 1.0
    shared = sum(1 for p in range(pf.n_p)
                 if pf.is_res[p] and int((pf.lminus[p] > 0).sum()) > 1)
    return {
        "n_jobs": n_jobs,
        "n_resources": n_res,
        "n_transitions": int(pf.n_t),
        "n_places": int(pf.n_p),
        "mean_chain": round(float(np.mean(chains)) if chains else 0.0, 2),
        "depth_ratio": round(float(np.clip(pf.cp_max / total_work, 0.0, 1.0)), 3),
        "contention": round(shared / max(n_res, 1), 3),
    }


def _compact(feats: Dict[str, float], k: int = 5, thr: float = 0.25) -> Dict[str, float]:
    items = [(n, float(v)) for n, v in feats.items()
             if n not in SKIP_FEATURES and abs(float(v)) >= thr]
    items.sort(key=lambda kv: -abs(kv[1]))
    return {n: round(v, 2) for n, v in items[:k]}


# --------------------------------------------------------------------- collection
def roll_coarse(roller: Roller) -> List[dict]:
    """One rollout per classic rule: cheap coverage of the trajectory space."""
    out = []
    for p in seed_programs():
        if p.name.startswith("nn"):
            continue
        ms = roller.rollout_at(roller.M0, roller.R0, p)
        out.append({"rule": p.name, "makespan": None if ms >= INF else round(ms, 1)})
    out.sort(key=lambda d: d["makespan"] if d["makespan"] is not None else INF)
    return out


def collect(rollers: Dict[str, Roller], harness: Harness,
            budget: Optional[int] = None, seconds: Optional[float] = None) -> EvidencePackage:
    """Run the Cost-MCTS collector on every instance and pack the findings."""
    ctrl = harness.controller
    rule = harness.program()
    rules = {p.name: p for p in seed_programs()}
    instances = list(rollers.keys())

    seeds_rows: List[dict] = []
    per_inst: List[dict] = []
    all_div: List[dict] = []
    dir_sum: Dict[str, float] = {}
    pos_sum: Dict[str, float] = {}
    tot_w: Dict[str, float] = {}
    pairs: List[Tuple[Dict[str, float], Dict[str, float], float]] = []
    path_pairs: List[Tuple[Dict[str, float], Dict[str, float]]] = []
    per_best: Dict[str, float] = {}
    per_seed: Dict[str, float] = {}

    steps0 = sum(r.steps_simulated for r in rollers.values())
    roll0 = sum(r.rollouts for r in rollers.values())

    for name, roller in rollers.items():
        st = _structure(roller)
        coarse = roll_coarse(roller)
        for c in coarse[:2]:
            seeds_rows.append(dict(c))
        per_seed[name] = roller.rollout_at(roller.M0, roller.R0, rule)
        best_here = per_seed[name]

        for sname in ctrl.seeds:
            prog = rule if sname in ("harness", "current") else rules.get(sname)
            if prog is None:
                continue
            mcts = CostMCTS(roller, prog, c_puct=ctrl.c_puct,
                            prior_temperature=ctrl.prior_temperature)
            mst = mcts.search(int(ctrl.cf_per_round), max_seconds=ctrl.search_seconds)
            ev = mcts.harvest(top_k=HARVEST_DEPTH)
            per_inst.append({"structure": st, "seed": sname, **mst,
                             "n_divergence_nodes": ev["n_divergence_nodes"]})
            if mst["best_cost"] is not None:
                best_here = min(best_here, mst["best_cost"])

            nodes = ev["divergence_nodes"]
            gains = [d["information_gain"] for d in nodes]
            cap = 3.0 * float(np.median(gains)) if gains else 1.0
            for d in nodes:
                chosen = d.get("chosen") or {}
                cf = chosen.get("features") or {}
                alts = [a for a in d["alternatives"]
                        if "features" in a and a["action"] != chosen.get("action")]
                if not cf or not alts:
                    continue
                win = alts[0]
                w = float(min(d["information_gain"], cap)) if cap > 0 else 0.0
                if w <= 0:
                    continue
                for f, v in cf.items():
                    if f in SKIP_FEATURES or f not in win["features"]:
                        continue
                    m = float(win["features"][f]) - float(v)
                    dir_sum[f] = dir_sum.get(f, 0.0) + w * m
                    pos_sum[f] = pos_sum.get(f, 0.0) + (w if m > 0 else 0.0)
                    tot_w[f] = tot_w.get(f, 0.0) + w
                pairs.append((dict(win["features"]), dict(cf), w))

            # distill the best *complete* path: the strongest signal for "turn the found
            # trajectory back into a rule", and the only one that sees whole episodes.
            # Kept separate from the counterfactual pairs: mixing them saturates the fit
            # and it degenerates into a rescaling of the default policy.
            path_pairs.extend(mcts.best_path_pairs())

            for d in nodes[:PROMPT_DEPTH]:
                chosen = d.get("chosen") or {}
                cf = chosen.get("features") or {}
                alts = [a for a in d["alternatives"]
                        if "features" in a and a["action"] != chosen.get("action")]
                if not cf or not alts:
                    continue
                all_div.append({
                    "depth": d["depth"],
                    "gain": d["information_gain"],
                    "rule_choice": {
                        "completion": next((a["completion"] for a in d["alternatives"]
                                            if a["action"] == chosen.get("action")), None),
                        "features": _compact(cf)},
                    "better": [{"completion": a["completion"],
                                "delta_vs_best": a["delta_vs_best"],
                                "features": _compact(a["features"])}
                               for a in alts[:2]],
                })

        per_best[name] = best_here

    direction = {f: float(dir_sum[f] / max(tot_w[f], 1e-12)) for f in dir_sum}
    support = {f: float(pos_sum[f] / max(tot_w[f], 1e-12)) for f in pos_sum}
    all_div.sort(key=lambda d: -d["gain"])

    return EvidencePackage(
        instances=instances,
        structure=_structure(next(iter(rollers.values()))) if rollers else {},
        seeds=seeds_rows[:8],
        per_instance=per_inst,
        divergences=all_div[: ctrl.top_divergences],
        direction=direction,
        support=support,
        pairs=pairs,
        path_pairs=path_pairs,
        seed_makespan=float(sum(per_seed.values())),
        search_best=float(sum(per_best.values())),
        per_instance_best={k: round(v, 1) for k, v in per_best.items()},
        per_instance_seed={k: round(v, 1) for k, v in per_seed.items()},
        steps=sum(r.steps_simulated for r in rollers.values()) - steps0,
        rollouts=sum(r.rollouts for r in rollers.values()) - roll0,
    )


# --------------------------------------------------------------------- rule fitting
def preference_pairs(pkg: EvidencePackage, allowed: Optional[Sequence[str]] = None,
                     source: str = "cf") -> Tuple[np.ndarray, np.ndarray]:
    """Stack (winner - loser) feature margins for the ranking fit.

    ``source='cf'``   uses the counterfactual edges (state -> alternative action);
    ``source='path'`` uses the best complete path the collector found.
    They are different arguments about what to learn, so they are different edits.
    """
    feats = [f for f in pkg.direction if f not in SKIP_FEATURES]
    if allowed is not None:
        feats = [f for f in feats if f in allowed]
    if not feats:
        return np.zeros((0, 0)), np.zeros(0)
    X, w = [], []
    if source == "path":
        rows = [(win, lose, 1.0) for win, lose in pkg.path_pairs]
    else:
        rows = list(pkg.pairs)
    for win, lose, weight in rows:
        row = [float(win.get(f, 0.0)) - float(lose.get(f, 0.0)) for f in feats]
        if all(abs(x) < 1e-9 for x in row):
            continue
        X.append(row)
        w.append(float(weight))
    if not X:
        return np.zeros((0, len(feats))), np.zeros(len(feats))
    return np.asarray(X, dtype=float), np.asarray(w, dtype=float)


def fit_weights(pkg: EvidencePackage, allowed: Optional[Sequence[str]] = None,
                l2: float = 0.05, rounds: int = 400, lr: float = 0.5,
                max_abs: float = 3.0, source: str = "cf") -> Dict[str, float]:
    """Logistic ranking fit on the harvested preference pairs (numpy, no sklearn).

    Maximise ``sum_i w_i * log sigmoid(v . (x_win - x_lose)) - l2/2 * |v|^2``.
    Only the actionable features are fitted; the caller decides what to do with the bias.
    """
    feats = [f for f in pkg.direction if f not in SKIP_FEATURES]
    if allowed is not None:
        feats = [f for f in feats if f in allowed]
    X, wt = preference_pairs(pkg, feats, source=source)
    if X.size == 0:
        return {}
    v = np.zeros(X.shape[1])
    scale = float(np.sqrt(len(wt)))
    for _ in range(rounds):
        m = X @ v
        s = 1.0 / (1.0 + np.exp(-np.clip(m, -30, 30)))
        grad = X.T @ (wt * (1.0 - s)) - l2 * v
        n = float(np.linalg.norm(grad))
        if n < 1e-12:
            break
        v = np.clip(v + lr * grad / n * scale, -max_abs, max_abs)
    return {f: float(x) for f, x in zip(feats, v)}
