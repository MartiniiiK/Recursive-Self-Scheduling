#!/usr/bin/env python3
"""One CSV per training budget, written inside that budget's run directory.

Every ``runs/rl_state_<budget>/`` directory holds one training summary per
(instance, algorithm).  This tool flattens them into ``<that dir>/results.csv`` so
that a run directory is self-describing: the numbers the paper table needs -- mean
makespan over the terminal window, its min and max, the successful/total count and
the total training time -- sit next to the runs that produced them, and a new
budget produces its own file with no extra bookkeeping.

Run with no arguments it finds every ``runs/rl_state_*`` directory and writes all of
them, which is what the fleet launchers do at the end of a sweep::

    python tools/rl_state_csv.py                          # all budgets
    python tools/rl_state_csv.py --root runs/rl_state_1k  # one budget
    python tools/rl_state_csv.py --root runs/rl_state_1k --tex

The terminal window is the last 10% of the budget, so it is 100 episodes at 1000 and
2000 at 20000; the window is recorded in each summary as ``terminal_window``.  Where
a summary predates a field (the 20000-episode runs were written before ``ms_max``
existed) the column is left empty and the reason is written into ``note`` rather
than being silently zero-filled.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ORDER = [
    "ChenFig5_11", "ChenFig5_22", "ChenFig5_33", "ChenFig5_44", "ChenFig5_55",
    "ChenFig6_111", "ChenFig6_222", "ChenFig6_333", "ChenFig6_444",
    "new4x3_1111", "new4x3_2111", "new4x3_2211", "new4x3_2221", "new4x3_2222",
    "xiong98_1111", "xiong98_1212", "xiong98_2121", "xiong98_2222",
    "Chen2011Big_11112", "Chen2011Big_22222",
]

COLUMNS = [
    # identity
    "instance", "model", "lot", "H", "algo", "budget", "episodes",
    "episodes_per_iter",
    # feasibility over the whole budget
    "valid_episodes", "valid_rate", "deadlock_episodes",
    # terminal window (last 10%): what the paper table reports
    "term_episodes", "term_valid", "term_mean", "term_min", "term_max",
    "term_std",
    # every successful episode of the budget
    "all_valid", "all_mean", "all_min", "all_max", "all_std",
    # best seen during training, and the deterministic policy at the end
    "best", "best_episode", "best_seconds", "greedy", "greedy_valid",
    # cost
    "wall_s", "wall_min", "sample_s", "update_s", "s_per_episode",
    "steps_total", "steps_per_s", "dqn_updates",
    # reference
    "optimum", "gap_term_mean", "gap_greedy",
    # provenance
    "converged", "plateau", "note", "source",
]


def split_name(name: str):
    if "_" not in name:
        return name, ""
    model, digits = name.rsplit("_", 1)
    if digits.isdigit():
        return model, "(" + ",".join(digits) + ")"
    return name, ""


def optima() -> dict:
    """Exact optimum per instance, preferring the capped 600 s protocol."""
    out = {}
    for fname in ("optimum.json", "optimum_capped.json"):
        p = ROOT / "runs" / "forge" / fname
        if not p.exists():
            continue
        rows = json.loads(p.read_text())
        if isinstance(rows, dict):
            rows = [rows]
        for r in rows:
            if isinstance(r, dict) and r.get("instance") and r.get("optimum") is not None:
                out[r["instance"]] = r["optimum"]
    return out


def h_map() -> dict:
    p = ROOT / "runs" / "pdr_table.json"
    if not p.exists():
        return {}
    return {k: v.get("H") for k, v in json.loads(p.read_text()).items()}


def order_key(name: str):
    return (ORDER.index(name) if name in ORDER else 99, name)


def rows_for(root: Path, opt: dict, hm: dict) -> list:
    rows = []
    for summary in sorted(root.glob("*/*/summary.json")):
        d = json.loads(summary.read_text())
        inst = d["instance"]
        algo = d["algo"]
        term = d.get("terminal_window") or {}
        last = d.get("last10") or {}
        allv = d.get("makespan_all_valid") or {}
        greedy = d.get("greedy") or {}
        model, lot = split_name(inst)

        episodes = d.get("episodes")
        t_mean = term.get("mean", last.get("ms_mean"))
        t_min = term.get("min", last.get("ms_min"))
        t_max = term.get("max", last.get("ms_max"))
        t_valid = term.get("valid", d.get("last10_valid"))
        t_eps = term.get("episodes", d.get("last10_episodes"))
        o = opt.get(inst)
        g = greedy.get("ms_mean")

        notes = []
        if t_max is None and t_valid:
            notes.append("max not recorded: summary predates ms_max")
        if t_valid == 0:
            notes.append("no successful episode in the terminal window")
        if g is None:
            notes.append("deterministic policy deadlocks")
        if o is None:
            notes.append("no exact optimum within the 600 s protocol")
        if not d.get("valid_episodes"):
            notes.append("no successful episode in the whole budget")

        rows.append({
            "instance": inst, "model": model, "lot": lot, "H": hm.get(inst),
            "algo": algo, "budget": episodes if episodes else inst,
            "episodes": episodes,
            "episodes_per_iter": (d.get("config") or {}).get("episodes_per_iter"),
            "valid_episodes": d.get("valid_episodes"),
            "valid_rate": d.get("valid_rate"),
            "deadlock_episodes": d.get("deadlock_episodes"),
            "term_episodes": t_eps, "term_valid": t_valid,
            "term_mean": t_mean, "term_min": t_min, "term_max": t_max,
            "term_std": term.get("std", last.get("ms_std")),
            "all_valid": allv.get("n"), "all_mean": allv.get("mean"),
            "all_min": allv.get("min"), "all_max": allv.get("max"),
            "all_std": allv.get("std"),
            "best": d.get("best_over_all"),
            "best_episode": d.get("best_episode_index"),
            "best_seconds": d.get("best_seconds"),
            "greedy": g, "greedy_valid": d.get("greedy_valid"),
            "wall_s": d.get("wall_seconds"), "wall_min": d.get("wall_minutes"),
            "sample_s": (None if d.get("sample_minutes") is None
                         else round(60 * d["sample_minutes"], 2)),
            "update_s": (None if d.get("update_minutes") is None
                         else round(60 * d["update_minutes"], 2)),
            "s_per_episode": d.get("seconds_per_episode"),
            "steps_total": d.get("steps_total"),
            "steps_per_s": d.get("steps_per_second"),
            "dqn_updates": d.get("dqn_updates"),
            "optimum": o,
            "gap_term_mean": (round(t_mean - o, 2)
                              if (t_mean is not None and o is not None) else None),
            "gap_greedy": (round(g - o, 2)
                           if (g is not None and o is not None) else None),
            "converged": d.get("converged"), "plateau": d.get("plateau"),
            "note": "; ".join(notes),
            "source": str(summary.relative_to(ROOT)),
        })
    rows.sort(key=lambda r: (order_key(r["instance"]), r["algo"]))
    for r in rows:
        for k in ("term_mean", "term_min", "term_max", "term_std", "all_mean",
                  "all_min", "all_max", "all_std", "greedy"):
            if isinstance(r.get(k), float):
                r[k] = round(r[k], 3)
        if isinstance(r.get("valid_rate"), float):
            r["valid_rate"] = round(r["valid_rate"], 4)
    return rows


def write_csv(root: Path, rows: list) -> Path:
    out = root / "results.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS})
    return out


def aggregate(rows: list, algo: str) -> dict:
    sel = [r for r in rows if r["algo"] == algo]
    eps = sum((r["episodes"] or 0) for r in sel)
    val = sum((r["valid_episodes"] or 0) for r in sel)
    wall = sum((r["wall_s"] or 0) for r in sel)
    gaps = [r["gap_term_mean"] for r in sel if r["gap_term_mean"] is not None]
    return {"runs": len(sel), "episodes": eps, "valid": val,
            "valid_pct": (100 * val / eps) if eps else float("nan"),
            "run_minutes": wall / 60.0,
            "mean_gap": (sum(gaps) / len(gaps)) if gaps else float("nan")}


def write_md(root: Path, rows: list) -> Path:
    lines = [f"# {root.relative_to(ROOT)} -- PPO / DQN results", ""]
    budgets = sorted({r["episodes"] for r in rows if r["episodes"]})
    lines.append(f"Budget: {', '.join(str(b) for b in budgets)} episodes per run, "
                 f"{len(rows)} runs.  Terminal window: last 10% of the budget.")
    lines += ["", "| algorithm | runs | episodes | valid | valid % | run-minutes | mean gap vs optimum |",
              "|---|---|---|---|---|---|---|"]
    for algo in ("ppo", "dqn"):
        a = aggregate(rows, algo)
        if not a["runs"]:
            continue
        lines.append(f"| {algo.upper()} | {a['runs']} | {a['episodes']} | {a['valid']} "
                     f"| {a['valid_pct']:.1f} | {a['run_minutes']:.1f} "
                     f"| {a['mean_gap']:.2f} |")
    hdr = ["instance", "algo", "term_episodes", "term_valid", "term_mean",
           "term_min", "term_max", "greedy", "best", "wall_s", "optimum"]
    lines += ["", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        lines.append("| " + " | ".join(
            "--" if r.get(k) in (None, "") else str(r.get(k)) for k in hdr) + " |")
    out = root / "results.md"
    out.write_text("\n".join(lines) + "\n")
    return out


def write_tex(root: Path, rows: list) -> Path:
    """Panel-(b) rows: mean, [min,max] and valid for PPO and DQN, per instance."""
    by = {(r["instance"], r["algo"]): r for r in rows}
    groups = [("ChenFig5", ["ChenFig5_11", "ChenFig5_22", "ChenFig5_33",
                            "ChenFig5_44", "ChenFig5_55"]),
              ("ChenFig6", ["ChenFig6_111", "ChenFig6_222", "ChenFig6_333",
                            "ChenFig6_444"]),
              ("new4x3", ["new4x3_1111", "new4x3_2111", "new4x3_2211",
                          "new4x3_2221", "new4x3_2222"]),
              ("xiong98", ["xiong98_1111", "xiong98_1212", "xiong98_2121",
                           "xiong98_2222"]),
              ("Chen2011Big", ["Chen2011Big_11112", "Chen2011Big_22222"])]

    def mean(r):
        v = (r or {}).get("term_mean")
        return "\\rssmissing" if v in (None, "") else f"{float(v):.2f}"

    def rng(r):
        if r is None or r.get("term_min") in (None, ""):
            return "\\rssmissing"
        lo, hi = r["term_min"], r.get("term_max")
        f = lambda x: str(int(x)) if float(x) == int(float(x)) else f"{float(x):.2f}"
        return (f"[{f(lo)},{f(hi)}]" if hi not in (None, "")
                else f"[{f(lo)},--]")

    def valid(r):
        if r is None or r.get("term_valid") in (None, ""):
            return "\\rssmissing"
        return f"{r['term_valid']}/{r['term_episodes']}"

    lines = []
    for gi, (model, names) in enumerate(groups):
        for j, inst in enumerate(names):
            ppo, dqn = by.get((inst, "ppo")), by.get((inst, "dqn"))
            lot = (ppo or dqn or {}).get("lot", "")
            head = (f"\\multirow{{{len(names)}}}{{*}}{{\\textbf{{{model}}}}}"
                    if j == 0 else "")
            lines.append(f"    {head} & {lot}"
                         f" & {mean(ppo)} & {rng(ppo)} & {valid(ppo)}"
                         f" & {mean(dqn)} & {rng(dqn)} & {valid(dqn)} \\\\")
        if gi != len(groups) - 1:
            lines.append("    \\addlinespace[1.5pt]")
    out = root / "results_rows.tex"
    out.write_text("\n".join(lines) + "\n")
    return out


def budget_dirs(explicit=None) -> list:
    if explicit:
        p = Path(explicit)
        return [(p if p.is_absolute() else ROOT / p)]
    return sorted(p for p in (ROOT / "runs").glob("rl_state_*") if p.is_dir())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None,
                    help="one run directory; default is every runs/rl_state_*")
    ap.add_argument("--tex", action="store_true", help="also write results_rows.tex")
    args = ap.parse_args()

    opt, hm = optima(), h_map()
    rc = 0
    for root in budget_dirs(args.root):
        rows = rows_for(root, opt, hm)
        if not rows:
            print(f"[csv] {root}: no summaries, skipped")
            continue
        csvp = write_csv(root, rows)
        mdp = write_md(root, rows)
        extra = ""
        if args.tex:
            extra = f", {write_tex(root, rows).name}"
        print(f"[csv] {csvp.relative_to(ROOT)}: {len(rows)} rows"
              f" (also {mdp.name}{extra})")
        for algo in ("ppo", "dqn"):
            a = aggregate(rows, algo)
            if a["runs"]:
                print(f"[csv]   {algo.upper()}: {a['runs']} runs, "
                      f"{a['episodes']} episodes, {a['valid']} valid "
                      f"({a['valid_pct']:.1f}%), {a['run_minutes']:.1f} run-min, "
                      f"mean gap {a['mean_gap']:.2f}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
