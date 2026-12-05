"""Diagnostic: is anything in the evidence package actionable as a linear rule?

Run:  python tools/debug_fit.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsi.evidence import collect, fit_weights  # noqa: E402
from rsi.forge import best_classic_rule, classic_programs  # noqa: E402
from rsi.harness import Controller, Harness  # noqa: E402
from rsi.program import DispatchProgram  # noqa: E402
from rsi.rollout import Roller  # noqa: E402

TRAIN = ["ChenFig5_11", "ChenFig5_22", "ChenFig5_33", "ChenFig5_44", "ChenFig5_55"]


def main() -> None:
    rollers = {n: Roller(n) for n in TRAIN}
    name, ref = best_classic_rule(rollers)
    print("baseline rule on TRAIN:", name, {k: round(v, 1) for k, v in ref.items()})
    seed = dict(classic_programs()[name].weights)

    h = Harness(rule=seed, controller=Controller(cf_per_round=200, search_seconds=30))
    pkg = collect(rollers, h)
    print(f"collect: steps={pkg.steps} rollouts={pkg.rollouts} pairs={len(pkg.pairs)} "
          f"div={len(pkg.divergences)}")
    print("direction:", {k: round(v, 3) for k, v in
                         sorted(pkg.direction.items(), key=lambda kv: -abs(kv[1]))})
    print("support  :", {k: round(v, 2) for k, v in
                         sorted(pkg.support.items(), key=lambda kv: -abs(kv[1]))})

    def gap(w):
        prog = DispatchProgram(weights=dict(w), name="t")
        rows = {n: r.score(prog) for n, r in rollers.items()}
        g = np.mean([(rows[n] - ref[n]) / ref[n] for n in rollers])
        return 100 * g, rows

    print("\nseed rule gap:", round(gap(seed)[0], 2), "%")

    for l2 in (0.01, 0.05, 0.2):
        w = fit_weights(pkg, l2=l2)
        full = dict(seed)
        full.update(w)
        g, rows = gap(full)
        print(f"\nfit l2={l2}: gap={g:+.2f}%  weights="
              f"{ {k: round(v, 2) for k, v in sorted(w.items(), key=lambda kv: -abs(kv[1]))[:6]} }")
        print("   per-instance:", {k: round(v, 1) for k, v in rows.items()})

    # single-feature sweeps over the direction, to see the response surface
    print("\nfeature sweep (delta on top-4 features by |direction|):")
    top = [k for k, _ in sorted(pkg.direction.items(), key=lambda kv: -abs(kv[1]))][:4]
    for f in top:
        row = []
        for d in (-0.5, -0.25, -0.1, 0.1, 0.25, 0.5):
            w = dict(seed)
            w[f] = w.get(f, 0.0) + d
            row.append(f"{d:+.2f}:{gap(w)[0]:+6.2f}")
        print(f"  {f:10s} " + "  ".join(row))


if __name__ == "__main__":
    main()
