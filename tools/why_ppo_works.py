#!/usr/bin/env python3
"""Diagnose why the state-only PPO baseline lands so close to the exact optimum.

The observation S = (M, R) contains no hand-crafted feature, yet the deterministic
policy PPO converges to is within a few percent of the optimum on most instances.
Three mechanisms can produce that observation, and they have different implications
for how the result should be reported:

M1  instance insensitivity -- the makespan barely depends on the firing order, so
    even a uniform-random non-idling policy reaches the optimum.  The RL number
    would then say nothing about scheduling.
M2  shallow optimality -- a parameter-free myopic rule readable from (M, R) alone
    already reaches the optimum, so the learned network only has to reproduce a
    one-step rule.
M3  genuine learning -- both the random policy and the myopic rule are far from
    the optimum, and the learned policy is close to it.  The explanation is then
    sample size: one deterministic instance, 20000 episodes, a branching factor of
    a handful of transitions.

Every instance is measured under all of them in a single pass, so each instance
falls into exactly one bucket.

Two reporting quantities are also separated.  ``best`` in the training summaries is
a running minimum over 20000 *sampled* episodes, which is a best-of-N selection and
therefore optimistic; ``greedy`` is the deterministic policy at the end of training
and is the only number that describes what was learned.

Usage::

    python tools/why_ppo_works.py --rollouts 200
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                                   # noqa: E402

from rsi.rollout import Roller                                      # noqa: E402
from rsi.traj import EpisodeTask                                    # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RL = ROOT / "runs" / "rl_state_20k"
OUT = ROOT / "runs" / "paper"

INSTANCES = [
    "new4x3_1111", "new4x3_2111", "new4x3_2211", "new4x3_2221",
    "new4x3_2222", "xiong98_1111", "xiong98_1212", "xiong98_2121",
    "xiong98_2222", "ChenFig5_11", "ChenFig5_22", "ChenFig5_33",
    "ChenFig5_44", "ChenFig5_55", "ChenFig6_111", "ChenFig6_222",
    "ChenFig6_333", "ChenFig6_444", "Chen2011Big_11112", "Chen2011Big_22222",
]


def rollout(instance: str, choose, rng, max_steps: int = 4000):
    """One episode under ``choose(acts, raw, rng) -> index into acts``."""
    roller = Roller(instance)
    task = EpisodeTask(roller, instance, max_steps=max_steps)
    widths = []
    while task.running:
        peek = task.peek()
        if peek is None:
            break
        _fm, acts, _feats = peek
        _racts, raw = task.peek_raw()
        widths.append(len(acts))
        task.take(int(choose(acts, raw, rng)))
    return task.outcome, task.makespan, widths


def choose_random(acts, raw, rng):
    return int(rng.integers(len(acts)))


def choose_earliest(acts, raw, rng):
    """Fire the enabled transition that advances the clock least. State-only."""
    return int(np.argmin(np.asarray(raw["delta"], dtype=np.float64)))


def summary_of(algo: str, instance: str) -> dict:
    p = RL / instance / algo / "summary.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def greedy_ms(d: dict):
    g = d.get("greedy") or {}
    return g.get("ms_mean"), int(d.get("greedy_valid") or 0), int((g.get("n") or 0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--instances", nargs="*", default=None)
    args = ap.parse_args()
    names = args.instances or INSTANCES

    optimum = {}
    for row in json.loads((ROOT / "runs" / "forge" / "optimum_capped.json").read_text()):
        optimum[row["instance"]] = (row.get("optimum"), bool(row.get("exact")))
    pdr = json.loads((ROOT / "runs" / "pdr_table.json").read_text())

    rng = np.random.default_rng(args.seed)
    rows = []
    t0 = time.time()
    for name in names:
        h = (pdr.get(name) or {}).get("H")
        opt, exact = optimum.get(name, (None, False))
        pdr_best = ((pdr.get(name) or {}).get("naive") or {}).get("best_PDR")
        pdr_rule = ((pdr.get(name) or {}).get("naive") or {}).get("best_rule")

        ppo = summary_of("ppo", name)
        dqn = summary_of("dqn", name)
        ppo_g, ppo_gv, ppo_gn = greedy_ms(ppo)
        dqn_g, dqn_gv, _ = greedy_ms(dqn)

        # uniform-random non-idling policy
        r_ms, r_bad, widths = [], 0, []
        for _ in range(args.rollouts):
            out, ms, w = rollout(name, choose_random, rng)
            widths.extend(w)
            if out == "completed" and ms is not None:
                r_ms.append(float(ms))
            else:
                r_bad += 1
        r_valid = len(r_ms) / max(1, len(r_ms) + r_bad)

        out, ms, w = rollout(name, choose_earliest, rng)
        early = float(ms) if (out == "completed" and ms is not None) else None
        early_valid = out == "completed"

        rows.append({
            "instance": name, "H": h, "optimum": opt, "exact": exact,
            "pdr_best": pdr_best, "pdr_rule": pdr_rule,
            "ppo_greedy": ppo_g, "ppo_greedy_valid": ppo_gv,
            "ppo_greedy_n": ppo_gn, "ppo_best": ppo.get("best_over_all"),
            "ppo_last10": (ppo.get("last10") or {}).get("ms_mean"),
            "dqn_greedy": dqn_g, "dqn_greedy_valid": dqn_gv,
            "dqn_best": dqn.get("best_over_all"),
            "rand_valid": round(r_valid, 3),
            "rand_min": min(r_ms) if r_ms else None,
            "rand_med": float(np.median(r_ms)) if r_ms else None,
            "rand_n_valid": len(r_ms),
            "earliest": early, "earliest_valid": early_valid,
            "branch_mean": float(np.mean(widths)) if widths else None,
            "branch_max": int(max(widths)) if widths else None,
            "ppo_hidden": (ppo.get("config") or {}).get("hidden"),
            "ppo_episodes": ppo.get("episodes"),
            "ppo_steps": ppo.get("steps_total"),
        })
        r = rows[-1]
        print(f"[diag] {name:22s} H={str(h):>3s} rand {r['rand_valid']:.2f} "
              f"min {r['rand_min']} med {r['rand_med']} | earliest {r['earliest']} "
              f"| ppo {r['ppo_greedy']} best {r['ppo_best']} | PDR {r['pdr_best']} "
              f"| opt {r['optimum']} ({time.time() - t0:.0f}s)", flush=True)

    # ---------------------------------------------------------------- ratios
    def ratio(v, o):
        if v is None or o is None:
            return None
        return round(float(v) / float(o) - 1.0, 4)

    for r in rows:
        o = r["optimum"]
        for k in ("pdr_best", "ppo_greedy", "ppo_best", "dqn_greedy",
                  "rand_min", "rand_med", "earliest"):
            r[f"{k}_rel"] = ratio(r[k], o)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "why_ppo_works.json").write_text(json.dumps(rows, indent=1))
    hdr = ["instance", "H", "branch_mean", "branch_max", "rand_valid", "rand_min",
           "rand_med", "earliest", "pdr_best", "ppo_best", "ppo_greedy",
           "dqn_greedy", "optimum"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        cells = []
        for k in hdr:
            v = r.get(k)
            if isinstance(v, float):
                v = round(v, 2)
            cells.append("--" if v is None else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    (OUT / "why_ppo_works.md").write_text("\n".join(lines) + "\n")
    print(f"[diag] wrote {OUT/'why_ppo_works.md'}")

    # ------------------------------------------------------- bucket verdicts
    def near(v, o, tol):
        return v is not None and o is not None and v <= o * (1 + tol)

    print("\nbuckets (tol 2% on makespan):")
    for r in rows:
        o = r["optimum"]
        m1 = near(r["rand_min"], o, 0.02)
        m2 = r["earliest"] is not None and near(r["earliest"], o, 0.02)
        m3 = r["ppo_greedy"] is not None and near(r["ppo_greedy"], o, 0.02)
        tag = ("M1 easy" if m1 else ("M2 shallow" if m2 else
                                     ("M3 learned" if m3 else "none")))
        print(f"  {r['instance']:22s} opt {str(o):>7s} rand_min "
              f"{str(r['rand_min']):>7s} earliest {str(r['earliest']):>7s} "
              f"ppo {str(r['ppo_greedy']):>7s}  -> {tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
