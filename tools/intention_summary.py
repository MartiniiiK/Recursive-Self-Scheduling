"""Summarise one or more finished runs, with the intention arm's own numbers.

Reads only committed tables, so a number here can always be traced to a row.  For each run
directory it prints the delivery chain, the per-round contrast statistics and the relation
posterior, and it appends one row per run to ``<dir>/intention_summary.csv``.

    python tools/intention_summary.py runs/fleet_2026_12_01/Chen2011Big_11112__intention_on

The distinction the summary keeps: Δ is what the two channels measured this round, f is the
realisation rate, and w is what the system now believes.  They are not interchangeable, and a
table that merged them would hide which one moved.
"""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import sys
from statistics import mean, median


def _one(path: str) -> dict:
    db = os.path.join(path, "record.sqlite")
    con = sqlite3.connect(db)
    cfg = {}
    cfg_path = os.path.join(path, "record_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
    rounds = list(con.execute(
        "select round_id, metrics_json, incumbent_before, incumbent_after from round "
        "order by round_id"))
    metrics = [json.loads(r[1]) for r in rounds if r[1]]
    first = next((m for m in metrics if m), {})
    summary = {
        "dir": path,
        "instance": cfg.get("instance"),
        "arm": cfg.get("intention") or "off",
        "replay": cfg.get("replay") or "routes",
        "seed": cfg.get("seed"),
        "rounds": len(rounds),
        "B0": (rounds[0][2] if rounds else None),
        "final": (rounds[-1][3] if rounds else None),
        "improvements": sum(1 for m in metrics if m.get("improved")),
        "best_round": None,
        "record_R": first.get("round"),
    }
    best = None
    for r, m in zip(rounds, metrics):
        after = r[3]
        if after is not None and (best is None or after < best[0]):
            best = (after, r[0])
    if best:
        summary["best_round"] = best[1]

    try:
        irows = list(con.execute(
            "select round_id, kind, n_relations, guided, open, subgroups, delta, applicable,"
            " fulfilled, f, f_old, z, evaluable, applied, updated from intention_round "
            "order by round_id"))
    except sqlite3.OperationalError:
        irows = []
    if irows:
        applied = [r for r in irows if r[13]]
        evaluable = [r for r in irows if r[12]]
        deltas = [r[6] for r in evaluable if r[6] is not None]
        fvals = [r[9] for r in evaluable if r[9] is not None]
        folds = [r[10] for r in evaluable if r[10] is not None]
        summary.update({
            "intention_rounds": len(irows),
            "applied": len(applied),
            "evaluable": len(evaluable),
            "mean_delta": (mean(deltas) if deltas else None),
            "median_delta": (median(deltas) if deltas else None),
            "delta_pos": sum(1 for d in deltas if d > 0),
            "delta_neg": sum(1 for d in deltas if d < 0),
            "mean_f": (mean(fvals) if fvals else None),
            "mean_f_old": (mean(folds) if folds else None),
            "updates": sum(int(r[14] or 0) for r in irows),
        })
        try:
            rels = list(con.execute(
                "select key, alpha, beta, n_applicable, score from relation_stat "
                "order by abs(score) desc"))
        except sqlite3.OperationalError:
            rels = []
        summary["relations"] = rels
    con.close()
    return summary


def _print(s: dict) -> None:
    print(f"\n=== {os.path.basename(s['dir'])} ===")
    print(f"实例 {s['instance']}｜意图臂 {s['arm']}｜回放 {s['replay']}｜种子 {s['seed']}"
          f"｜轮数 {s['rounds']}")
    print(f"B0 {s['B0']} → 最终 {s['final']}（严格下降 {s['improvements']} 次，"
          f"最好出现在第 {s['best_round']} 轮）")
    if "intention_rounds" not in s:
        print("（本次运行没有意图表：对照臂）")
        return
    print(f"意图：注入 {s['applied']}/{s['intention_rounds']} 轮，"
          f"可评估 {s['evaluable']} 轮，后验更新 {s['updates']} 条关系")
    if s.get("mean_delta") is not None:
        print(f"Δ（U 单位）：均值 {s['mean_delta']:+.4f}，中位 {s['median_delta']:+.4f}，"
              f"正 {s['delta_pos']} 轮 / 负 {s['delta_neg']} 轮")
        print(f"f：新分母 {s['mean_f']:.3f}｜旧分母 {s['mean_f_old']:.3f}"
              f"（差 {(s['mean_f'] - s['mean_f_old']):+.3f}）")
    rels = s.get("relations") or []
    if rels:
        print("关系后验（按 |w| 排序）：")
        print("| 关系 | α | β | 观测轮数 | w |")
        print("|---|---:|---:|---:|---:|")
        for key, a, b, n, w in rels[:10]:
            print(f"| `{key}` | {a:.3f} | {b:.3f} | {n} | {w:+.3f} |")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    rows = []
    for path in sys.argv[1:]:
        if not os.path.isdir(path):
            print(f"[skip] {path}: not a directory")
            continue
        s = _one(path)
        _print(s)
        flat = {k: v for k, v in s.items() if not isinstance(v, list)}
        rows.append(flat)
        out = os.path.join(path, "intention_summary.csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(flat))
            w.writeheader()
            w.writerow(flat)
        print(f"写出 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
