"""Is the *allocation* of the evidence budget a real lever?

This is the experiment the whole controller rests on.  At a fixed number of simulated
transitions, we vary only how that budget is split -- number of default policies tried,
iterations per policy, exploration constant, prior sharpness -- and measure the objective
J = sum_i min(rule rollout, searched best).

If the spread across allocations is small, no harness edit can buy anything and the
loop is decoration.  If it is large, the harness has something real to learn and the
diagnoser has a target.

    python tools/probe_controller.py
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsi.forge import Forge, best_classic_rule, classic_programs  # noqa: E402
from rsi.harness import Controller, Harness  # noqa: E402
from rsi.rollout import Roller  # noqa: E402

TRAIN = ["ChenFig5_11", "ChenFig5_22", "ChenFig5_33", "ChenFig5_44", "ChenFig5_55"]
BUDGET = 108_000     # simulated transitions per configuration


def main() -> None:
    rollers = {n: Roller(n) for n in TRAIN}
    name, _ = best_classic_rule(rollers)
    seed = dict(classic_programs()[name].weights)
    print(f"coarse seed = {name} {seed}")

    configs = [
        ("3 seeds x 200 iters", dict(seeds=["harness", "SPT", "LRPT"], cf_per_round=200)),
        ("1 seed  x 600 iters", dict(seeds=["harness"], cf_per_round=600)),
        ("1 seed  x 600 (SRPT)", dict(seeds=["SRPT"], cf_per_round=600)),
        ("2 seeds x 300 iters", dict(seeds=["harness", "SPT"], cf_per_round=300)),
        ("5 seeds x 120 iters", dict(seeds=["harness", "SPT", "SRPT", "LRPT", "FIFO"],
                                     cf_per_round=120)),
        ("3 seeds, c_puct 0.4", dict(seeds=["harness", "SPT", "LRPT"], cf_per_round=200,
                                     c_puct=0.4)),
        ("3 seeds, c_puct 2.5", dict(seeds=["harness", "SPT", "LRPT"], cf_per_round=200,
                                     c_puct=2.5)),
        ("3 seeds, prior T 1.2", dict(seeds=["harness", "SPT", "LRPT"], cf_per_round=200,
                                      prior_temperature=1.2)),
        ("3 seeds, prior T 2.0", dict(seeds=["harness", "SPT", "LRPT"], cf_per_round=200,
                                      prior_temperature=2.0)),
        ("3 seeds, prior T 0.25", dict(seeds=["harness", "SPT", "LRPT"], cf_per_round=200,
                                       prior_temperature=0.25)),
    ]

    rows = []
    coarse = None
    for label, kw in configs:
        h = Harness(harness_id="probe", rule=dict(seed),
                    controller=Controller(search_seconds=120.0, **kw))
        f = Forge(rollers, h, diagnoser=None, verbose=False)  # type: ignore[arg-type]
        if coarse is None:
            coarse = f.coarse_total
        pkg, obj, per = f.evaluate(h)
        unit = (coarse - obj) / coarse / max(pkg.steps, 1) * 1e4
        rows.append({"config": label, "objective": round(obj, 1),
                     "reduction_pct": round(100 * (1 - obj / coarse), 2),
                     "steps": pkg.steps, "unit": round(unit, 3),
                     "per_instance": {k: round(v, 1) for k, v in per.items()}})
        print(f"  {label:24s} J={obj:7.1f}  red={100*(1-obj/coarse):+6.2f}%  "
              f"steps={pkg.steps:6d}  unit={unit:6.3f}")

    best = min(rows, key=lambda r: r["objective"])
    worst = max(rows, key=lambda r: r["objective"])
    print(f"\nbest  {best['config']:24s} J={best['objective']:.0f}")
    print(f"worst {worst['config']:24s} J={worst['objective']:.0f}")
    print(f"spread = {100*(worst['objective']-best['objective'])/worst['objective']:.2f}% "
          f"of the worst objective, at equal simulated-transition budget")

    os.makedirs("runs/forge", exist_ok=True)
    with open("runs/forge/probe_controller.json", "w") as fh:
        json.dump({"coarse_total": coarse, "rows": rows}, fh, indent=2)


if __name__ == "__main__":
    main()
