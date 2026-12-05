#!/usr/bin/env python3
"""Convergence figures for the learning baselines.

Two figures, both written to ``runs/paper``:

``fig_rl_convergence.png``
    Reward and loss in one image: columns are the two algorithms, rows the two
    quantities.  Every instance is a thin line and the cross-instance mean is the
    bold black line, so a reader can see at once whether the runs converge and
    whether one algorithm is systematically noisier than the other.

``fig_rl_reward_by_instance.png``
    One panel per instance with both algorithms on the same axes, for the
    appendix.

Reward here is the mean episode return of the iteration.  The per-step credit is
``-delta / norm``, so the return telescopes to ``-J / norm``: the curve rising
towards zero is the makespan falling.  Loss is the value loss for PPO and the
Huber TD loss for DQN; neither is comparable across the two algorithms in
magnitude, which is why they are not overlaid.

Usage::

    python tools/paper_figures.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                 # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.paper_table import INSTANCES, _plateau                   # noqa: E402

# The figures show the state-only baselines: observation S = (M, R), no
# engineered features.  The 20000-episode runs are the reported budget; the
# 1000-episode runs are kept as a short-budget companion and used only when the
# long run for that instance is missing.
BASE = ROOT / "runs" / "rl_state_20k"
EXT = ROOT / "runs" / "rl_state_1k"


def pick(inst: str, algo: str):
    """Prefer the run that plateaued; among those, the one with the larger budget."""
    found = []
    for base in (EXT, BASE):
        d = base / inst / algo
        if (d / "summary.json").exists():
            found.append(d)
    if not found:
        return None
    plateaued = [d for d in found if _plateau(d / "train_log.jsonl")]
    return (plateaued or found)[-1]


def read_log(path: Path) -> List[dict]:
    recs = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return recs


def curves(algo: str) -> Dict[str, List[dict]]:
    out = {}
    for _model, inst, _lot in INSTANCES:
        d = pick(inst, algo)
        if d is None:
            continue
        recs = read_log(d / "train_log.jsonl")
        if recs:
            out[inst] = recs
    return out


def conv_figure(out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharex="col")
    for col, algo in enumerate(("ppo", "dqn")):
        data = curves(algo)
        for row, key in enumerate(("makespan", "loss")):
            ax = axes[row][col]
            xs, ys = [], []
            for inst, recs in data.items():
                ep = [r["episodes"] for r in recs]
                if key == "makespan":
                    v = [r.get("ms_mean") for r in recs]
                else:
                    v = [r.get("loss") for r in recs]
                pairs = [(x, y) for x, y in zip(ep, v)
                         if isinstance(y, (int, float))]
                if len(pairs) < 2:
                    continue
                ax.plot([p[0] for p in pairs], [p[1] for p in pairs],
                        lw=0.7, alpha=0.45, color="tab:blue" if algo == "ppo"
                        else "tab:orange")
                xs.append([p[0] for p in pairs])
                ys.append([p[1] for p in pairs])
            if ys:
                lo = min(min(x) for x in xs)
                hi = max(max(x) for x in xs)
                grid = np.linspace(lo, hi, 120)
                mean = []
                for g in grid:
                    vals = []
                    for x, y in zip(xs, ys):
                        idx = int(np.argmin(np.abs(np.array(x) - g)))
                        vals.append(y[idx])
                    mean.append(float(np.mean(vals)))
                ax.plot(grid, mean, lw=2.2, color="black", label="mean over instances")
                ax.legend(fontsize=8, loc="best")
            ax.set_title(f"{algo.upper()} — {key}", fontsize=10)
            ax.grid(alpha=0.25)
            if row == 1:
                ax.set_xlabel("episodes")
            if key == "makespan":
                ax.set_ylabel("mean makespan of completed\nepisodes (lower is better)")
            else:
                ax.set_ylabel("training loss")
    fig.suptitle("Learning baselines: mean makespan and training loss "
                 "(5000 episodes; extended to 20000 where the run had not plateaued)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "fig_rl_convergence.png", dpi=160)
    plt.close(fig)
    print(f"wrote {out / 'fig_rl_convergence.png'}")


def per_instance(out: Path) -> None:
    n = len(INSTANCES)
    cols, rows = 4, (n + 3) // 4
    fig, axes = plt.subplots(rows, cols, figsize=(13, 2.3 * rows), sharex=True)
    for ax, (_model, inst, lot) in zip(axes.ravel(), INSTANCES):
        for algo, color in (("ppo", "tab:blue"), ("dqn", "tab:orange")):
            d = pick(inst, algo)
            if d is None:
                continue
            recs = read_log(d / "train_log.jsonl")
            pts = [(r["episodes"], r.get("ms_mean")) for r in recs
                   if isinstance(r.get("ms_mean"), (int, float))]
            if len(pts) > 1:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=1.1,
                        color=color, label=algo.upper())
        ax.set_title(f"{inst}  ({lot})", fontsize=8)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Mean makespan per iteration (lower is better)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "fig_rl_reward_by_instance.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out / 'fig_rl_reward_by_instance.png'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "paper"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    conv_figure(out)
    per_instance(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
