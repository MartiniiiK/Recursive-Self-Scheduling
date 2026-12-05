"""Run CASCADE: family clustering, per-family search, compute-matched baseline, report.

    python run_cascade.py --instances A B C ... --budget 120 --folds 3

Every family is searched with a fixed **rollout budget**.  The same budget is then spent
by a plain random program search (`best-of-N`), which is the HDA-style compute-matched
baseline: if CASCADE does not beat it, the gain came from the extra search, not from the
mechanism.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime
from typing import Dict, List

from rsi.backends import from_env
from rsi.cascade import FamilyResult, SkillLibrary, best_of_n_random, search_family
from rsi.evaluator import Evaluator
from rsi.families import build_families, describe_family

DEFAULT_INSTANCES = [
    "ChenFig5_11", "ChenFig5_22", "ChenFig5_33", "ChenFig6_111", "ChenFig6_222",
    "ChenFig6_333", "new4x3_1111", "new4x3_2222", "Chen2011Big_11112", "Chen2011Big_33333",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="*", default=None)
    ap.add_argument("--budget", type=int, default=160, help="rollouts per family (shared by both arms)")
    ap.add_argument("--folds", type=int, default=3, help="number of instance families")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--b-max", type=int, default=4)
    ap.add_argument("--b-min", type=int, default=1)
    ap.add_argument("--min-votes", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    instances = args.instances or DEFAULT_INSTANCES
    rng = random.Random(args.seed)
    backend = from_env()
    print(f"[CASCADE] backend={backend.name if backend else 'deterministic (no LLM)'}")
    print(f"[CASCADE] instances={instances} folds={args.folds} budget={args.budget}")

    ev = Evaluator()
    fams = build_families(ev, instances, k=args.folds)
    for f, ms in fams.items():
        print(f"[CASCADE] {f}: {ms}  {describe_family(ev, ms)}")

    skills = SkillLibrary()
    results: List[FamilyResult] = []

    for p in range(max(1, args.passes)):
        for f, members in fams.items():
            if len(members) < 2:
                print(f"[CASCADE] skip {f} (needs >=2 members); adding {members[0]} to nearest family is left to the router")
                continue
            # held-out evidence: one member of each *other* family (cross-family gate)
            holdout = [other[0] for of, other in fams.items() if of != f and other]
            print(f"\n[CASCADE] === pass {p+1} family {f}: train={members} holdout={holdout}")
            t0 = time.time()
            res = search_family(ev, members, holdout, args.budget, rng, backend=backend,
                                skills=skills, rounds=args.rounds,
                                b_max=args.b_max, b_min=args.b_min,
                                min_votes=args.min_votes)
            res.family = f

            # ---- compute-matched baseline: same rollout count, no diagnosis at all
            rr = random.Random(args.seed * 1000 + p)
            prog, rscore, used = best_of_n_random(ev, members, res.cascade_rollouts, rr)
            res.randmatched = rscore
            res.randmatched_rollouts = used
            results.append(res)

            gap_end = res.cascade
            gap_rand = rscore
            print(f"[CASCADE] {f}: gap_end={gap_end:+.4f} | rand@{used}={gap_rand:+.4f} "
                  f"| C-R={gap_end-gap_rand:+.4f} | rollouts={res.cascade_rollouts} "
                  f"| {time.time()-t0:.1f}s")

    print("\n" + "=" * 88)
    print(f"{'family':8s} {'n':>2s} {'CASCADE gap':>12s} {'gain vs base':>13s} "
          f"{'rand gap':>9s} {'gain vs base':>13s} {'C-R':>8s}")
    tb = tc = tr = 0.0
    for r in results:
        tb += r.baseline
        tc += r.cascade
        tr += r.randmatched
        print(f"{r.family:8s} {len(r.members):2d} {r.cascade:+12.4f} {-100*r.cascade:+13.2f} "
              f"{r.randmatched:+9.4f} {-100*r.randmatched:+13.2f} {r.cascade-r.randmatched:+8.4f}")
    print("-" * 88)
    print(f"{'MEAN':8s} {sum(len(r.members) for r in results):2d} {tc/len(results):+12.4f} "
          f"{-100*tc/len(results):+13.2f} {tr/len(results):+9.4f} "
          f"{-100*tr/len(results):+13.2f} {(tc-tr)/len(results):+8.4f}")
    print("gaps are mean relative makespan vs the frozen policy; negative is better. "
          "C-R < 0 means CASCADE beats the compute-matched random search.")
    print("=" * 88)

    out_dir = args.out or os.path.join("runs", "cascade_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "cascade_report.json"), "w") as fh:
        json.dump({
            "backend": backend.name if backend else "deterministic",
            "budget": args.budget, "folds": args.folds, "seed": args.seed,
            "total_baseline": tb, "total_cascade": tc, "total_randmatched": tr,
            "families": {r.family: r.to_dict() for r in results},
            "skills": skills.summary(),
        }, fh, indent=2, ensure_ascii=False)
    print(f"[CASCADE] report -> {os.path.join(out_dir, 'cascade_report.json')}")


if __name__ == "__main__":
    main()
