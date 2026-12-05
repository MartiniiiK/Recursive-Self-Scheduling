#!/usr/bin/env python3
"""Collect every statistic of the 20000-episode PPO/DQN runs into one table.

One row per (instance, algorithm).  Everything the runner recorded is carried
through: how many of the 20000 episodes were valid, how long the run took and how
that time splits between sampling and the gradient steps, how many transitions were
simulated, the makespan attained, when it was attained, the quality of the terminal
policy, and the convergence verdicts.

Outputs ``runs/paper/table_rl_20k.md`` and ``runs/paper/table_rl_20k.csv``.

Usage::

    python tools/rl_20k_stats.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.paper_table import INSTANCES, optimum_map                  # noqa: E402

DEFAULT_SRC = ROOT / "runs" / "rl_state_20k"

COLUMNS = [
    ("instance", "instance"),
    ("algo", "algo"),
    ("episodes", "episodes"),
    ("valid", "valid_episodes"),
    ("valid_pct", "valid_rate"),
    ("deadlock", "deadlock_episodes"),
    ("wall_min", "wall_minutes"),
    ("sample_min", "sample_minutes"),
    ("update_min", "update_minutes"),
    ("s_per_ep", "seconds_per_episode"),
    ("steps", "steps_total"),
    ("steps_per_s", "steps_per_second"),
    ("best", "best_over_all"),
    ("best_ep", "best_episode_index"),
    ("best_min", "best_seconds"),
    ("last10_valid", "last10_valid"),
    ("last10_mean", "last10"),
    ("greedy_valid", "greedy_valid"),
    ("greedy", "greedy"),
    ("plateau", "plateau"),
    ("converged", "converged"),
]


def load(src: Path) -> List[dict]:
    rows = []
    for summ in sorted(src.glob("*/*/summary.json")):
        try:
            d = json.loads(summ.read_text())
        except json.JSONDecodeError:
            continue
        d["_path"] = str(summ.parent.relative_to(ROOT))
        d["_last10_mean"] = (d.get("last10") or {}).get("ms_mean")
        d["_greedy_mean"] = (d.get("greedy") or {}).get("ms_mean")
        rows.append(d)
    rows.sort(key=lambda d: (d.get("instance", ""), d.get("algo", "")))
    return rows


def cell(d: dict, key: str):
    if key == "last10":
        return d.get("_last10_mean")
    if key == "greedy":
        return d.get("_greedy_mean")
    return d.get(key)


def fmt(v, nd=2):
    if v is None:
        return "--"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--outdir", default=str(ROOT / "runs" / "paper"))
    args = ap.parse_args(argv)
    src, out = Path(args.src), Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(src)
    if not rows:
        print(f"no runs under {src}")
        return 1
    opt = optimum_map()
    H_MAP = {}
    try:
        import lab                                                # noqa: F401
        from lab.full_schedule import Net
        for _m, inst, _l in INSTANCES:
            try:
                H_MAP[inst] = Net.read(inst).H
            except Exception:                                     # noqa: BLE001
                H_MAP[inst] = None
    except Exception:                                             # noqa: BLE001
        pass

    head = ["instance", "H", "algo", "episodes", "valid", "valid %", "deadlock",
            "wall (min)", "sample (min)", "update (min)", "s/episode", "steps",
            "steps/s", "best", "best@ep", "best@s", "last10 valid",
            "last10 mean", "greedy valid", "greedy", "plateau", "strict conv",
            "optimum", "gap"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    csv_rows = []
    for d in rows:
        inst = d.get("instance")
        o = opt.get(inst, {})
        optimum = o.get("optimum") if o.get("exact") else None
        best = d.get("best_over_all")
        gap = (round(best - optimum, 1) if (best is not None and optimum is not None)
               else None)
        rec = {
            "instance": inst,
            "H": H_MAP.get(inst),
            "algo": d.get("algo"),
            "episodes": d.get("episodes"),
            "valid": d.get("valid_episodes"),
            "valid %": (round(100 * d["valid_rate"], 1)
                        if d.get("valid_rate") is not None else None),
            "deadlock": d.get("deadlock_episodes"),
            "wall (min)": d.get("wall_minutes"),
            "sample (min)": d.get("sample_minutes"),
            "update (min)": d.get("update_minutes"),
            "s/episode": d.get("seconds_per_episode"),
            "steps": d.get("steps_total"),
            "steps/s": d.get("steps_per_second"),
            "best": best,
            "best@ep": d.get("best_episode_index"),
            "best@s": d.get("best_seconds"),
            "last10 valid": d.get("last10_valid"),
            "last10 mean": d.get("_last10_mean"),
            "greedy valid": d.get("greedy_valid"),
            "greedy": d.get("_greedy_mean"),
            "plateau": d.get("plateau"),
            "strict conv": d.get("converged"),
            "optimum": optimum,
            "gap": gap,
        }
        csv_rows.append(rec)
        lines.append("| " + " | ".join(fmt(rec[h]) for h in head) + " |")

    (out / "table_rl_20k.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (out / "table_rl_20k.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=head)
        w.writeheader()
        for r in csv_rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})

    # aggregates, per algorithm and overall
    def _agg(sel, name):
        eps = sum(r.get("episodes") or 0 for r in sel)
        val = sum(r.get("valid_episodes") or 0 for r in sel)
        wall = sum(r.get("wall_minutes") or 0 for r in sel)
        gaps = [g for g in (r.get("_gap") for r in sel) if g is not None]
        hits = sum(1 for r in sel if r.get("_gap") == 0)
        known = sum(1 for r in sel if r.get("_gap") is not None)
        return (f"| {name} | {len(sel)} | {eps} | {val} "
                f"({100 * val / max(1, eps):.1f} %) | {wall:.1f} "
                f"| {(wall / max(1, len(sel))):.1f} "
                f"| {sum(r.get('steps_total') or 0 for r in sel):,} "
                f"| {hits}/{known} "
                f"| {('%.2f' % (sum(gaps) / len(gaps))) if gaps else '--'} |")

    named = []
    for d in rows:
        inst = d.get("instance")
        o = opt.get(inst, {})
        optimum = o.get("optimum") if o.get("exact") else None
        best = d.get("best_over_all")
        d["_gap"] = (round(best - optimum, 1)
                     if (best is not None and optimum is not None) else None)
        named.append(d)
    agg_lines = ["| arm | runs | episodes | valid | run-minutes | min/run | steps "
                 "| optimal hits | mean gap |",
                 "|---|---|---|---|---|---|---|---|---|"]
    for algo in ("ppo", "dqn"):
        agg_lines.append(_agg([d for d in named if d.get("algo") == algo],
                              algo.upper()))
    agg_lines.append(_agg(named, "both"))
    (out / "table_rl_20k_aggregate.md").write_text("\n".join(agg_lines) + "\n",
                                                  encoding="utf-8")
    print("\n".join(agg_lines))

    # aggregates
    tot = len(rows)
    tot_eps = sum(r["episodes"] or 0 for r in rows)
    tot_valid = sum(r["valid_episodes"] or 0 for r in rows)
    tot_min = sum(r["wall_minutes"] or 0 for r in rows)
    print(f"{tot} runs, {tot_eps} episodes, {tot_valid} valid "
          f"({100 * tot_valid / max(1, tot_eps):.1f} %), "
          f"{tot_min:.1f} run-minutes (sequential-equivalent "
          f"{tot_min / 60:.2f} h)")
    print(f"wrote {out / 'table_rl_20k.md'} and .csv")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
