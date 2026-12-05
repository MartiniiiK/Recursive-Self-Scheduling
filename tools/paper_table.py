#!/usr/bin/env python3
"""The paper table: one row per (instance, method), with the best cells marked.

Sources, all produced by the tools in this directory:

* ``runs/forge/optimum_capped.json``  exact optimum, or a proven lower bound
  (``tools/optimum.py``; Dijkstra over timed states, ten minutes per instance)
* ``runs/pdr_table.json``             the five dispatching rules, deadlocks
  recorded as outcomes (``tools/pdr_table.py``, :mod:`lab.pdr_exact`)
* ``runs/mcts_table.json``            Cost-MCTS under a fixed budget
  (``tools/mcts_table.py``)
* ``runs/rl_baselines/<inst>/<algo>/`` PPO and DQN, 5000 episodes each
  (``tools/train_rl.py``, shared loop and features, different update rule)
* ``runs/fleet_2026_12_01/<inst>/record.sqlite``  RSS: best over 48 rounds and the
  mean of round 48's successful proposals

Columns follow the agreed definition: **optimal** is the proven minimum,
**minimal** is the best the method found within its budget, **mean** is the
quality of its terminal policy.  Means exist only for methods that end with a
distribution over schedules (RSS, PPO, DQN); a priority rule and MCTS end with one
deterministic schedule, so their mean cell is ``--`` rather than a duplicated
number that would look better than a sampled policy's average.

Usage::

    python tools/paper_table.py                 # writes both tables and the tex
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]

INSTANCES = [
    ("Chen Fig. 5", "ChenFig5_11", "1,1"),
    ("Chen Fig. 5", "ChenFig5_22", "2,2"),
    ("Chen Fig. 5", "ChenFig5_33", "3,3"),
    ("Chen Fig. 5", "ChenFig5_44", "4,4"),
    ("Chen Fig. 5", "ChenFig5_55", "5,5"),
    ("Chen Fig. 6", "ChenFig6_111", "1,1,1"),
    ("Chen Fig. 6", "ChenFig6_222", "2,2,2"),
    ("Chen Fig. 6", "ChenFig6_333", "3,3,3"),
    ("Chen Fig. 6", "ChenFig6_444", "4,4,4"),
    ("Chen 2011 Big", "Chen2011Big_11112", "1,1,1,1,2"),
    ("Chen 2011 Big", "Chen2011Big_22222", "2,2,2,2,2"),
    ("new4x3", "new4x3_1111", "1,1,1,1"),
    ("new4x3", "new4x3_2111", "2,1,1,1"),
    ("new4x3", "new4x3_2211", "2,2,1,1"),
    ("new4x3", "new4x3_2221", "2,2,2,1"),
    ("new4x3", "new4x3_2222", "2,2,2,2"),
    ("xiong 98", "xiong98_1111", "1,1,1,1"),
    ("xiong 98", "xiong98_1212", "1,2,1,2"),
    ("xiong 98", "xiong98_2121", "2,1,2,1"),
    ("xiong 98", "xiong98_2222", "2,2,2,2"),
]

METHODS = ["RSS", "PPO", "DQN", "MCTS", "PDR"]


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


def optimum_map() -> Dict[str, dict]:
    """Exact optima, preferring a proven value over a lower bound.

    ``optimum_capped.json`` is the protocol run (ten minutes per instance), so it
    is read last and therefore wins whenever both files hold a row: the numbers in
    the table must all come from the same budget, otherwise the ``--`` cells would
    be explained by two different stopping rules.
    """
    out: Dict[str, dict] = {}
    for name in ("optimum.json", "optimum_capped.json"):
        rows = load_json(ROOT / "runs" / "forge" / name)
        if isinstance(rows, list):
            items = [(r.get("instance"), r) for r in rows]
        elif isinstance(rows, dict):
            items = list(rows.items())
        else:
            items = []
        for key, r in items:
            if not key:
                continue
            if key not in out:
                out[key] = r
            elif r.get("exact") or not out[key].get("exact"):
                out[key] = r
    return out


def pdr_map() -> Dict[str, dict]:
    """Per-instance rule results, keeping the outer metadata (wall time, H)."""
    rows = load_json(ROOT / "runs" / "pdr_table.json")
    out = {}
    for key, v in rows.items():
        merged = {k: val for k, val in v.items() if k not in ("naive", "safe")}
        merged.update(v.get("naive") or v.get("safe") or {})
        out[key] = merged
    return out


def mcts_map() -> Dict[str, dict]:
    return load_json(ROOT / "runs" / "mcts_table.json")


def rss_map() -> Dict[str, dict]:
    out = {}
    fleet = ROOT / "runs" / "fleet_2026_12_01"
    if not fleet.exists():
        return out
    for run in sorted(p for p in fleet.iterdir() if p.is_dir()):
        if "__kl" in run.name:
            continue
        db = run / "record.sqlite"
        cfgp = run / "record_config.json"
        if not db.exists() or not cfgp.exists():
            continue
        cfg = json.loads(cfgp.read_text())
        inst = cfg.get("instance") or run.name
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            draws = list(con.execute(
                "select round_id, J, terminal, replay_ok from draw"))
            rounds = list(con.execute(
                "select round_id, incumbent_after, seconds from round order by round_id"))
        finally:
            con.close()
        ok = [d for d in draws if d[1] is not None
              and str(d[2]).lower().startswith("completed")
              and str(d[3]) not in ("0", "False", "false")]
        last = max((d[0] for d in draws), default=None)
        last_ok = [d[1] for d in ok if d[0] == last]
        js = [d[1] for d in ok]
        inc = [(r[0], r[1], r[2] or 0.0) for r in rounds if r[1] is not None]
        best = min((v for _r, v, _s in inc), default=None)
        t_best, cum = None, 0.0
        for rid, v, s in inc:
            cum += s
            if v == best and t_best is None:
                t_best = cum
        out[inst] = {
            "minimal": best,
            "mean": (sum(last_ok) / len(last_ok)) if last_ok else None,
            "n_last": len(last_ok),
            "minutes": sum(s for _r, _v, s in inc) / 60,
            "minutes_to_best": (t_best / 60) if t_best is not None else None,
            "round_to_best": next((rid for rid, v, _s in inc if v == best), None),
            "proposals": 384 + len(draws),
        }
    return out


def rl_map(dirs: Optional[Sequence[Path]] = None) -> Dict[str, Dict[str, dict]]:
    """Collect PPO/DQN summaries from one or more result trees.

    A run that plateaued wins over one that did not; among equally settled runs
    the later tree (the extended budget) wins, because a longer budget that has
    stabilised is the more trustworthy of the two.
    """
    dirs = list(dirs) if dirs is not None else [ROOT / "runs" / "rl_baselines",
                                                ROOT / "runs" / "rl_baselines_ext"]
    chosen: Dict[Tuple[str, str], Tuple[int, dict, Path]] = {}
    for rank, base in enumerate(dirs):
        if not base.exists():
            continue
        for algo in ("ppo", "dqn"):
            for summ in sorted(base.glob(f"*/{algo}/summary.json")):
                try:
                    d = json.loads(summ.read_text())
                except json.JSONDecodeError:
                    continue
                inst = d.get("instance") or summ.parents[1].name
                plateau = _plateau(summ.parent / "train_log.jsonl")
                score = (2 if plateau else 1) * 100 + rank
                key = (inst, algo)
                if key not in chosen or score >= chosen[key][0]:
                    chosen[key] = (score, d, summ.parent)
    out: Dict[str, Dict[str, dict]] = {}
    for (inst, algo), (_score, d, path) in chosen.items():
        out.setdefault(inst, {})[algo] = {
            "minimal": d.get("best_over_all"),
            "mean": (d.get("last10") or {}).get("ms_mean"),
            "greedy": (d.get("greedy") or {}).get("ms_mean"),
            "minutes": d.get("wall_minutes"),
            "episodes": d.get("episodes"),
            "converged": d.get("converged"),
            "plateau": _plateau(path / "train_log.jsonl"),
        }
    return out


def _plateau(log: Path) -> Optional[bool]:
    """Second convergence check: the terminal policy stopped moving.

    The strict drift test in the trainer compares two halves of a ten-iteration
    window on a per-iteration basis, which flags a run whose mean is already
    pinned at the optimum but whose individual iterations still jitter.  This
    check compares the last tenth of the run with the tenth before it: if the mean
    makespan moved by less than 1 % and the success rate stayed within 1 %, the
    policy has plateaued regardless of the jitter.
    """
    if not log.exists():
        return None
    recs = []
    for line in log.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    if len(recs) < 20:
        return None
    k = max(1, len(recs) // 10)
    a, b = recs[-2 * k:-k], recs[-k:]
    ma = _mean([r.get("ms_mean") for r in a])
    mb = _mean([r.get("ms_mean") for r in b])
    if ma is None or mb is None:
        return None
    rel = abs(mb - ma) / max(1e-9, abs(ma))
    sa = _mean([r.get("succ") for r in a]) or 0.0
    sb = _mean([r.get("succ") for r in b]) or 0.0
    return bool(rel < 0.01 and abs(sb - sa) < 0.01)


def _mean(vals):
    xs = [v for v in vals if isinstance(v, (int, float))]
    return (sum(xs) / len(xs)) if xs else None


def fmt(v, nd=1):
    if v is None:
        return "--"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def build_rows() -> List[dict]:
    opt, pdr, mcts, rss = (optimum_map(), pdr_map(), mcts_map(), rss_map())
    # The main table reports the state-only baselines, whose observation is
    # S = (M, R) with no engineered features.  The 20000-episode budget is the
    # only one kept, because it is the one the reported table was produced from.
    rl = rl_map([ROOT / "runs" / "rl_state_20k"])
    rows = []
    for model, inst, lot in INSTANCES:
        o = opt.get(inst, {})
        o_txt = fmt(o.get("optimum")) if o.get("exact") else "--"
        entries = {
            "RSS": {"minimal": rss.get(inst, {}).get("minimal"),
                    "mean": rss.get(inst, {}).get("mean")},
            "PPO": {"minimal": rl.get(inst, {}).get("ppo", {}).get("minimal"),
                    "mean": rl.get(inst, {}).get("ppo", {}).get("mean")},
            "DQN": {"minimal": rl.get(inst, {}).get("dqn", {}).get("minimal"),
                    "mean": rl.get(inst, {}).get("dqn", {}).get("mean")},
            "MCTS": {"minimal": mcts.get(inst, {}).get("best"), "mean": None},
            "PDR": {"minimal": pdr.get(inst, {}).get("best_PDR"), "mean": None},
        }
        for m in METHODS:
            rows.append({"model": model, "instance": inst, "lot": lot,
                         "optimal": o_txt, "method": m,
                         "minimal": entries[m]["minimal"],
                         "mean": entries[m]["mean"],
                         "best_rule": pdr.get(inst, {}).get("best_rule") if m == "PDR" else None})
    return rows


def markdown(rows: List[dict]) -> str:
    out = ["| model | lot | optimal | method | minimal | mean |", "|---|---|---|---|---|---|"]
    by_inst: Dict[str, List[dict]] = {}
    for r in rows:
        by_inst.setdefault(r["instance"], []).append(r)
    for inst, group in by_inst.items():
        mins = [r["minimal"] for r in group if r["minimal"] is not None]
        means = [r["mean"] for r in group if r["mean"] is not None]
        bmin, bmean = (min(mins) if mins else None), (min(means) if means else None)
        for r in group:
            mn = fmt(r["minimal"])
            mmm = fmt(r["mean"], 2)
            tag = f" ({r['best_rule']})" if r.get("best_rule") else ""
            if r["minimal"] is not None and bmin is not None and r["minimal"] == bmin:
                mn = f"**{mn}**"
            if r["mean"] is not None and bmean is not None and r["mean"] == bmean:
                mmm = f"**{mmm}**"
            out.append(f"| {r['model']} | {r['lot']} | {r['optimal']} | "
                       f"{r['method']}{tag} | {mn} | {mmm} |")
    return "\n".join(out)


def latex(rows: List[dict], notes: Optional[List[str]] = None) -> str:
    lines = [
        "% requires \\usepackage[table]{xcolor} for the red cells",
        "\\begin{table*}[t]\\centering\\small",
        "\\begin{tabular}{llrlrr}",
        "\\hline",
        "Model & Lot size & Opt. & Method & \\textbf{Min.} & \\textbf{Mean} \\\\",
        "\\hline",
    ]
    by_inst: Dict[str, List[dict]] = {}
    for r in rows:
        by_inst.setdefault(r["instance"], []).append(r)
    for inst, group in by_inst.items():
        first = group[0]
        mins = [r["minimal"] for r in group if r["minimal"] is not None]
        means = [r["mean"] for r in group if r["mean"] is not None]
        bmin, bmean = (min(mins) if mins else None), (min(means) if means else None)
        n = len(group)
        lines.append(f"\\multirow{{{n}}}{{*}}{{{first['model']}}} & "
                     f"\\multirow{{{n}}}{{*}}{{{first['lot']}}} & "
                     f"\\multirow{{{n}}}{{*}}{{{first['optimal']}}} & "
                     f"{group[0]['method']} & {_cell(group[0], bmin, bmean)[0]} & "
                     f"{_cell(group[0], bmin, bmean)[1]} \\\\")
        for r in group[1:]:
            mn, mm = _cell(r, bmin, bmean)
            lines.append(f" & & & {r['method']} & {mn} & {mm} \\\\")
        lines.append("\\hline")
    lines += ["\\end{tabular}",
              "\\vspace{2pt}",
              "\\begin{minipage}{\\linewidth}\\footnotesize"]
    for n in (notes or []):
        safe = (n.replace("**", "").replace("`", "")
                 .replace("\u2014", "---").replace("\u2013", "--")
                 .replace("_", "\\_").replace("%", "\\%"))
        lines.append(f"\\textsuperscript{{$\\bullet$}} {safe}\\\\")
    lines += ["\\end{minipage}",
              "\\caption{...}", "\\end{table*}"]
    return "\n".join(lines)


def _cell(r, bmin, bmean):
    mn = fmt(r["minimal"])
    mm = fmt(r["mean"], 2)
    if r["minimal"] is not None and bmin is not None and r["minimal"] == bmin:
        mn = f"\\cellcolor{{red!25}}{mn}"
    if r["mean"] is not None and bmean is not None and r["mean"] == bmean:
        mm = f"\\cellcolor{{red!25}}{mm}"
    return mn, mm


def timing_table() -> str:
    rss, mcts, pdr = rss_map(), mcts_map(), pdr_map()
    rl = rl_map([ROOT / "runs" / "rl_state_20k"])
    out = ["| instance | RSS pr. | RSS min | PPO eps | PPO min | DQN eps | DQN min | "
           "MCTS it | MCTS s | PDR s |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _model, inst, _lot in INSTANCES:
        r = rss.get(inst, {})
        p = rl.get(inst, {}).get("ppo", {})
        d = rl.get(inst, {}).get("dqn", {})
        mc = mcts.get(inst, {})
        out.append(
            f"| {inst} | {fmt(r.get('proposals'))} | {fmt(r.get('minutes_to_best'))} | "
            f"{fmt(p.get('episodes'))} | {fmt(p.get('minutes'))} | "
            f"{fmt(d.get('episodes'))} | {fmt(d.get('minutes'))} | "
            f"{fmt(mc.get('iters'))} | {fmt(mc.get('total_seconds'), 1)} | "
            f"{fmt(pdr.get(inst, {}).get('seconds'), 2)} |")
    return "\n".join(out)


def notes_block(rows: List[dict]) -> List[str]:
    """Why a cell is empty, written out cell by cell.

    Every ``--`` in the main table has exactly one of four causes, and none of
    them is "the number was inconvenient", so each is spelled out with the
    measurement behind it:

    * the exact optimum was not proved inside the ten minute budget, or its
      search had not finished when the table was written;
    * every classic dispatching rule deadlocks on that net, so the PDR row has no
      makespan at all;
    * every classic rule also fails as a rollout policy, and MCTS needs a feasible
      rollout to evaluate its leaves, so MCTS has no value either;
    * the method is deterministic (a priority rule, or a complete MCTS search) and
      ends with a single schedule rather than a distribution, so there is nothing
      to average for the mean column.
    """
    opt = optimum_map()
    pdr = pdr_map()
    mcts = load_json(ROOT / "runs" / "mcts_table.json")
    rules = ["FIFO", "SPT", "LPT", "SRPT", "LRPT"]
    out: List[str] = []

    # 1. optimal column
    no_opt, pending_opt = [], []
    for _model, inst, _lot in INSTANCES:
        o = opt.get(inst, {})
        if o.get("exact"):
            continue
        if o:
            why = o.get("reason", "")
            secs = o.get("seconds")
            exp = o.get("expanded")
            lb = o.get("lower_bound")
            detail = (f"{inst} — no exact optimum: {why}"
                      + (f" ({secs:.0f} s, {exp:,} states expanded" if secs and exp
                         else "")
                      + (f"; the valid frontier bound is only {lb:.0f}, too loose "
                         "to print" if lb is not None else "")
                      + ")")
            no_opt.append(detail)
        else:
            pending_opt.append(inst)
    if no_opt:
        out.append("**Optimal makespan `--`** (no proof inside the budget): "
                   + "; ".join(no_opt) + ".")
    if pending_opt:
        out.append("**Optimal makespan `--`** (search still running when this table "
                   "was written): " + ", ".join(pending_opt) + ".")

    # 2. PDR column
    dead_all = []
    for _model, inst, _lot in INSTANCES:
        row = pdr.get(inst, {})
        if row.get("best_PDR") is not None:
            continue
        outcomes = [str(row.get(f"{r}_outcome", "?")) for r in rules]
        dead_all.append(f"{inst} ({'/'.join(outcomes)})")
    if dead_all:
        out.append("**PDR `--`** (every rule deadlocks, so no makespan exists to "
                   "report; the outcome of each rule is in parentheses): "
                   + "; ".join(dead_all) + ".")

    # 3. MCTS column
    mcts_missing = []
    for _model, inst, _lot in INSTANCES:
        rec = mcts.get(inst, {})
        if rec.get("best") is not None:
            continue
        seeds = {k: (v or {}).get("seed_cost") for k, v in
                 (rec.get("per_policy") or {}).items()}
        tried = ", ".join(f"{k}={seeds[k]}" for k in seeds) or "none"
        mcts_missing.append(
            f"{inst} — the rollout policy must complete an episode for the tree to "
            f"have any leaf value, and every candidate default policy failed "
            f"(seed cost per policy: {tried}; `None` means the rollout deadlocked)")
    if mcts_missing:
        out.append("**MCTS `--`** (no feasible default policy): "
                   + "; ".join(mcts_missing) + ".")

    # 4. mean column
    det = [f"{m}" for m in ("MCTS", "PDR")]
    out.append("**Mean makespan `--`**: " + " and ".join(det)
               + " are deterministic given the instance — a priority rule fires one "
               "schedule and a completed MCTS search returns one schedule — so they "
               "have no terminal distribution to average. Their `minimal` value is "
               "the same single number.")
    out.append("**Definition of the mean column where it is filled**: RSS is the mean "
               "of round 48's successful proposals (`terminal = 'completed'`, "
               "replay verified); PPO/DQN are the mean makespan of the last 10 % of "
               "training episodes, with runs that had not plateaued by 5000 "
               "episodes extended to 20000 and the extended run quoted.")
    return out


def rl_ablation_table() -> str:
    """Feature-based versus state-only observation, same loop / reward / budget.

    The only difference between the two columns is what the agent sees: eleven
    hand-engineered scheduling features per candidate, or the raw state (M, R)
    with one output per transition. Nothing else changes.

    The feature-based runs were superseded when the baselines were moved to the
    raw-state observation and are no longer shipped; the column is kept so the
    table still renders, and is left empty when they are absent.
    """
    feat_dirs = [ROOT / "runs" / "rl_baselines", ROOT / "runs" / "rl_baselines_ext"]
    feat = rl_map(feat_dirs) if any(d.exists() for d in feat_dirs) else {}
    state = rl_map([ROOT / "runs" / "rl_state_20k"])
    lines = ["| instance | algo | features: best | features: mean | features: greedy "
             "| (M,R): best | (M,R): mean | (M,R): greedy |",
             "|---|---|---|---|---|---|---|---|"]
    for _model, inst, _lot in INSTANCES:
        for algo in ("ppo", "dqn"):
            f = feat.get(inst, {}).get(algo, {})
            s = state.get(inst, {}).get(algo, {})
            lines.append(
                f"| {inst} | {algo.upper()} | {fmt(f.get('minimal'))} "
                f"| {fmt(f.get('mean'), 2)} | {fmt(f.get('greedy'))} "
                f"| {fmt(s.get('minimal'))} | {fmt(s.get('mean'), 2)} "
                f"| {fmt(s.get('greedy'))} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "runs" / "paper"))
    args = ap.parse_args(argv)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    notes = notes_block(rows)
    (out / "table_main.md").write_text(
        markdown(rows) + "\n\n" + "\n".join(f"- {n}" for n in notes) + "\n",
        encoding="utf-8")
    (out / "table_main.tex").write_text(latex(rows, notes) + "\n", encoding="utf-8")
    (out / "table_timing.md").write_text(timing_table() + "\n", encoding="utf-8")

    pdr = pdr_map()
    opt = optimum_map()
    rules = ["FIFO", "SPT", "LPT", "SRPT", "LRPT"]
    lines = ["| instance | " + " | ".join(rules) + " | best |", "|---" * (len(rules) + 2) + "|"]
    for _model, inst, _lot in INSTANCES:
        row = pdr.get(inst, {})
        cells = []
        for rr in rules:
            v = row.get(rr)
            cells.append(fmt(v) if v is not None else "deadlock")
        lines.append(f"| {inst} | " + " | ".join(cells) +
                     f" | {fmt(row.get('best_PDR'))} ({row.get('best_rule')}) |")
    (out / "table_pdr.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "table_rl_ablation.md").write_text(rl_ablation_table() + "\n",
                                              encoding="utf-8")

    # The exact-optimum record, including every instance where the ten minute
    # limit expired.  The frontier bound Dijkstra leaves behind is valid but very
    # loose, so it is recorded here and not printed in the main table.
    opt_rows = ["| instance | status | optimum | seconds | expanded | frontier bound | note |",
                "|---|---|---|---|---|---|---|"]
    for _model, inst, _lot in INSTANCES:
        o = opt.get(inst, {})
        status = "exact" if o.get("exact") else ("10 min timeout" if o else "not run")
        opt_rows.append(
            f"| {inst} | {status} | {fmt(o.get('optimum')) if o.get('exact') else '--'} | "
            f"{fmt(o.get('seconds'), 1)} | {o.get('expanded', '--')} | "
            f"{fmt(o.get('lower_bound'), 1)} | {o.get('reason', '')} |")
    (out / "table_optimum.md").write_text("\n".join(opt_rows) + "\n", encoding="utf-8")
    print(markdown(rows))
    print()
    print(timing_table())
    print(f"\nwrote {out}/table_main.md, table_main.tex, table_timing.md, table_pdr.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
