"""End-to-end FORGE experiments: arms A/B/C/D/E in one driver.

Arms (DESIGN_V5 section 7.2, with the objective corrected to the searched trajectory):

  A  coarse seed     best classic rule on TRAIN, no search at all          -> 0% by definition
  B  random edits    identical pipeline, identical budget, coin diagnoser   -> A7 veto
  C  FORGE + LLM     frozen instruct model writes the harness edits
  D  FORGE + rules   hand-written operator library, no language model
  E  transfer        evolve the harness on TRAIN, then use it on TEST

Every arm is charged in *simulated transitions*, and every arm is scored on the same
objective: the total makespan you actually obtain by running the pipeline
``min(rule rollout, searched best)`` on each instance.  Reduction is measured against the
coarse seed rule on the same instance set.

    python tools/run_forge.py --arm A B D --gens 10
    RSI_LLM_PATH=/home/kyle/models/Qwen3-4B-Instruct-2507 python tools/run_forge.py --arm C
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsi.diagnose import Diagnoser, Edit, LLMDiagnoser, RuleDiagnoser  # noqa: E402
from rsi.evidence import EvidencePackage  # noqa: E402
from rsi.forge import Forge, best_classic_rule, classic_programs  # noqa: E402
from rsi.harness import Controller, Harness  # noqa: E402
from rsi.program import DispatchProgram  # noqa: E402
from rsi.rollout import Roller  # noqa: E402

TRAIN = ["ChenFig5_11", "ChenFig5_22", "ChenFig5_33", "ChenFig5_44", "ChenFig5_55"]
VAL = ["new4x3_1111", "new4x3_2111"]
TEST = ["ChenFig6_111", "ChenFig6_222", "ChenFig6_333", "ChenFig6_444",
        "new4x3_2211", "new4x3_2222",
        "Chen2011Big_11112", "Chen2011Big_22222", "Chen2011Big_33333"]


# ------------------------------------------------------------------ random arm
class RandomDiagnoser(Diagnoser):
    """Compute-matched control: same loop, same budget, no diagnosis at all.

    Draws edits uniformly from the grammar.  If this arm keeps up with C or D, the
    evidence pipeline bought nothing and the paper's main claim is dead (A7).
    """

    name = "random"

    def __init__(self, rng: random.Random):
        self.rng = rng

    def propose(self, pkg: EvidencePackage, harness: Harness, k: int,
                rejected=None) -> List[Edit]:
        from rsi.features import FEATURE_NAMES
        ctrl = harness.controller
        pool = list(harness.edit_grammar) or ["set_weight"]
        out: List[Edit] = []
        for _ in range(max(k, 1)):
            op = self.rng.choice(pool)
            if op == "set_weight":
                n = self.rng.randint(1, max(1, ctrl.max_feature_edits))
                feats = self.rng.sample([f for f in FEATURE_NAMES if f != "b_nn"], n)
                ch = {f: round(self.rng.uniform(-ctrl.max_abs_delta, ctrl.max_abs_delta), 3)
                      for f in feats}
                out.append(Edit("set_weight", {"changes": ch}, why="uniform draw",
                                source="random"))
            elif op == "fit_rule":
                out.append(Edit("fit_rule",
                                {"l2": float(self.rng.choice([0.05, 0.2, 0.5])),
                                 "source": self.rng.choice(["cf", "path"])},
                                why="uniform draw", source="random"))
            elif op == "search_config":
                pay: dict = {"cf_per_round": self.rng.choice([200, 300, 450, 600])}
                if self.rng.random() < 0.5:
                    pay["c_puct"] = round(self.rng.uniform(0.5, 2.0), 2)
                out.append(Edit("search_config", pay, why="uniform draw", source="random"))
        return out


# --------------------------------------------------------------------- helpers
def make_rollers(names: List[str]) -> Dict[str, Roller]:
    return {n: Roller(n) for n in names}


def rule_totals(rule: Dict[str, float], rollers: Dict[str, Roller]) -> Dict[str, float]:
    prog = DispatchProgram(weights=dict(rule), name="ref")
    return {n: r.score(prog) for n, r in rollers.items()}


def classic_table(rollers: Dict[str, Roller]) -> str:
    progs = classic_programs()
    lines = [f"  {'instance':22s}" + "".join(f"{k:>11s}" for k in progs)]
    for n, r in rollers.items():
        lines.append(f"  {n:22s}" + "".join(f"{r.score(p):11.1f}" for p in progs.values()))
    return "\n".join(lines)


def make_harness(seed_rule: Dict[str, float], args) -> Harness:
    return Harness(harness_id="h0", rule=dict(seed_rule),
                   controller=Controller(candidates_per_round=args.candidates,
                                         cf_per_round=args.cf,
                                         search_seconds=args.seconds,
                                         seeds=args.seeds))


def arm_summary(rep: dict, rollers: Dict[str, Roller], coarse: Dict[str, float]) -> dict:
    """Per-instance view of the final harness, re-run once with the full pipeline."""
    h = Harness.from_dict(rep["harness"])
    forge = Forge(rollers, h, RuleDiagnoser(), verbose=False)
    pkg, obj, per = forge.evaluate(h)
    return {
        "objective": round(obj, 2),
        "coarse_total": round(sum(coarse.values()), 2),
        "reduction_pct": round(100 * (1 - obj / max(sum(coarse.values()), 1e-9)), 2),
        "per_instance": {k: round(v, 1) for k, v in per.items()},
        "coarse_per_instance": {k: round(v, 1) for k, v in coarse.items()},
        "rule": h.rule,
        "controller": h.controller.to_dict(),
        "edit_grammar": h.edit_grammar,
        "skills": [s.to_dict() for s in h.skills],
    }


# ------------------------------------------------------------------------ arms
def run_arm(arm: str, train, test, gens: int, args, seed_name: str, seed_rule) -> dict:
    t0 = time.time()
    coarse_train = rule_totals(seed_rule, train)
    h = make_harness(seed_rule, args)

    if arm == "A":
        return {"arm": "A", "reduction_pct": 0.0, "objective": sum(coarse_train.values()),
                "coarse_total": sum(coarse_train.values()), "steps": 0,
                "per_instance": {k: round(v, 1) for k, v in coarse_train.items()},
                "harness": h.to_dict(), "ref_rule": seed_name}

    if arm == "B":
        diag: Diagnoser = RandomDiagnoser(random.Random(args.seed))
    elif arm == "C":
        from rsi.backends import from_env
        backend = from_env()
        if backend is None:
            raise SystemExit("arm C needs RSI_LLM_PATH or an OpenAI-compatible endpoint")
        print(f"  backend: {backend.name}")
        diag = LLMDiagnoser(backend, temperature=args.temperature, fallback=RuleDiagnoser())
    else:
        diag = RuleDiagnoser()

    forge = Forge(train, h, diag, val=make_rollers(VAL), verbose=True)
    rep = forge.run(gens=gens, max_steps=args.budget)
    out = arm_summary(rep, train, coarse_train)
    out.update({"arm": arm, "diagnoser": getattr(diag, "name", "?"),
                "calls": getattr(diag, "calls", None),
                "parsed": getattr(diag, "parsed", None),
                "steps": rep["steps"], "seconds": round(time.time() - t0, 1),
                "generations": rep["generations"],
                "harness": rep["harness"], "ref_rule": seed_name,
                "curve": [g["reduction"] for g in rep["generations"]]})
    return out


def run_transfer(h_final: Harness, seed_rule: Dict[str, float], train, test,
                 gens: int, args) -> dict:
    """E arm: does the harness itself move to a structurally different family?"""
    print("\n=== arm E | transfer to held-out family ===")
    coarse_test = rule_totals(seed_rule, test)
    base = sum(coarse_test.values())
    out: dict = {"coarse_total": round(base, 2),
                 "coarse_per_instance": {k: round(v, 1) for k, v in coarse_test.items()}}

    # E0 -- the frozen rule alone (no search).  Measured because the negative result is
    # informative: searched gains are not expressible as a linear rule.
    rt = rule_totals(h_final.rule, test)
    out["E0_frozen_rule"] = {
        "total": round(sum(rt.values()), 2),
        "reduction_pct": round(100 * (1 - sum(rt.values()) / max(base, 1e-9)), 2),
        "per_instance": {k: round(v, 1) for k, v in rt.items()}}

    # E1 -- frozen harness, rule kept (warm start), full pipeline, no edits
    f1 = Forge(test, h_final, RuleDiagnoser(), verbose=False)
    pkg1, obj1, per1 = f1.evaluate(h_final)
    out["E1_frozen_harness_warm_start"] = {
        "total": round(obj1, 2), "steps": pkg1.steps,
        "reduction_pct": round(100 * (1 - obj1 / max(base, 1e-9)), 2),
        "per_instance": {k: round(v, 1) for k, v in per1.items()}}

    # E2 -- frozen harness, rule reset to the coarse seed, full pipeline, no edits
    h_reset = h_final.without_rule().reset_rule(seed_rule)
    f2 = Forge(test, h_reset, RuleDiagnoser(), verbose=False)
    pkg2, obj2, per2 = f2.evaluate(h_reset)
    out["E2_frozen_harness_cold_start"] = {
        "total": round(obj2, 2), "steps": pkg2.steps,
        "reduction_pct": round(100 * (1 - obj2 / max(base, 1e-9)), 2),
        "per_instance": {k: round(v, 1) for k, v in per2.items()}}

    # E3 -- the *default* harness with the same budget: isolates what evolution bought
    h_plain = make_harness(seed_rule, args)
    f3 = Forge(test, h_plain, RuleDiagnoser(), verbose=False)
    pkg3, obj3, per3 = f3.evaluate(h_plain)
    out["E3_plain_harness"] = {
        "total": round(obj3, 2), "steps": pkg3.steps,
        "reduction_pct": round(100 * (1 - obj3 / max(base, 1e-9)), 2),
        "per_instance": {k: round(v, 1) for k, v in per3.items()}}

    # E4 -- run the whole loop on TEST with the transferred harness (cold start)
    f4 = Forge(test, h_reset, RuleDiagnoser(), verbose=True)
    rep4 = f4.run(gens=gens, max_steps=max(pkg1.steps, 1) * gens // 4)
    out["E4_transferred_loop"] = {
        "total": rep4["best_objective"],
        "reduction_pct": round(100 * (1 - rep4["best_objective"] / max(base, 1e-9)), 2),
        "steps": rep4["steps"], "curve": [g["reduction"] for g in rep4["generations"]]}
    out["transferred_harness"] = h_final.to_dict()
    return out


# ------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", nargs="+", default=["A", "B", "C", "D", "E"],
                    choices=["A", "B", "C", "D", "E"])
    ap.add_argument("--gens", type=int, default=12)
    ap.add_argument("--budget", type=int, default=120000,
                    help="total simulated transitions per arm (compute matching)")
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--cf", type=int, default=200)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--seeds", nargs="*", default=["harness", "SPT", "LRPT"])
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/forge")
    ap.add_argument("--transfer-source", default="D", choices=["C", "D"])
    args = ap.parse_args()

    print("loading instances ...")
    train = make_rollers(TRAIN)
    test = make_rollers(TEST)
    os.makedirs(args.out, exist_ok=True)
    print("classic rules on TRAIN:\n" + classic_table(train))
    print("classic rules on TEST:\n" + classic_table(test))

    seed_name, _ = best_classic_rule(train)
    seed_rule = dict(classic_programs()[seed_name].weights)
    print(f"\ncoarse seed = {seed_name} {seed_rule}")

    results: dict = {"config": vars(args), "seed_rule": seed_rule,
                     "seed_rule_name": seed_name}
    for arm in args.arm:
        if arm == "E":
            continue
        try:
            results[arm] = run_arm(arm, train, test, args.gens, args, seed_name, seed_rule)
            with open(os.path.join(args.out, f"arm_{arm}.json"), "w") as fh:
                json.dump(results[arm], fh, indent=2, ensure_ascii=False)
        except SystemExit as exc:
            print(f"  skip arm {arm}: {exc}")

    if "E" in args.arm:
        src = results.get(args.transfer_source) or results.get("D") or next(
            (v for k, v in results.items() if isinstance(v, dict) and "harness" in v), None)
        if src is not None:
            results["E"] = run_transfer(Harness.from_dict(src["harness"]), seed_rule,
                                        train, test, max(4, args.gens // 2), args)
            with open(os.path.join(args.out, "arm_E.json"), "w") as fh:
                json.dump(results["E"], fh, indent=2, ensure_ascii=False)

    # ---------------------------------------------------------------- summary
    print("\n" + "=" * 80)
    print(f"{'arm':5s}{'train J':>10s}{'reduction%':>12s}{'steps':>10s}{'calls':>7s}"
          f"{'sec':>8s}")
    for arm in ("A", "B", "C", "D"):
        if arm not in results:
            continue
        r = results[arm]
        print(f"{arm:5s}{r['objective']:10.0f}{r['reduction_pct']:12.2f}"
              f"{r['steps']:10d}{str(r.get('calls') or '-'):>7s}"
              f"{r.get('seconds', 0):8.1f}")
    if "E" in results:
        e = results["E"]
        print(f"\ntransfer to TEST (coarse total {e['coarse_total']:.0f}):")
        for key in ("E0_frozen_rule", "E3_plain_harness", "E1_frozen_harness_warm_start",
                    "E2_frozen_harness_cold_start", "E4_transferred_loop"):
            r = e.get(key)
            if r:
                print(f"  {key:34s} J={r['total']:8.0f}  "
                      f"reduction={r['reduction_pct']:+7.2f}%  steps={r.get('steps', 0)}")

    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"\nwrote {args.out}/summary.json")


if __name__ == "__main__":
    main()
