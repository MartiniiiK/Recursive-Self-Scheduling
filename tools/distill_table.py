#!/usr/bin/env python3
"""Print the selection-rule table, one block per replicate plus a pooled block.

Columns match the summary used in the discussion: training-set size, how many
instances improved / got worse / tied on the best makespan, the mean change in the
best makespan with its relative percentage, and the mean change in the typical
(median) makespan.

All numbers come from ``distill/distill_selection_comparison.csv``, which already
compares the base model and the adapter on the same number of draws.  Nothing is
recomputed from a different protocol here.

Definitions:
* an instance "improves" when the distilled model's best makespan is smaller;
* the mean change in best is the arithmetic mean over instances of
  (distilled best - base best), so negative is better;
* the typical change is the same arithmetic mean applied to the per-instance
  medians over that instance's draws;
* the pooled block treats every (seed, instance) pair as one data point, so its
  counts are out of 20 x number of seeds.

Usage::

    python tools/distill_table.py                # every seed present in the CSV
    python tools/distill_table.py --out distill/distill_selection_table.md
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["top48", "half", "div"]
LABEL = {"top48": "按完工时间取前 48 条", "half": "去重后取较快一半",
         "div": "限制开头重复"}


def rows_by_rule(rows, seed=None):
    out = {}
    for r in rows:
        if seed is not None and r["seed"] != str(seed):
            continue
        out.setdefault(r["rule"], []).append(r)
    return out


def stats(sel):
    db = [float(r["delta_best"]) for r in sel if r["delta_best"] != ""]
    dm = [float(r["delta_median"]) for r in sel if r["delta_median"] != ""]
    rel = [100 * (float(r["distilled_best"]) - float(r["base_best"]))
           / float(r["base_best"])
           for r in sel if r["base_best"] not in ("", "0.0")]
    ex = [int(r["examples_used"]) for r in sel if r["examples_used"] != ""]
    return {
        "n": len(db),
        "examples": sum(ex) if len(set(r["seed"] for r in sel)) == 1 else None,
        "improved": sum(1 for x in db if x < 0),
        "worse": sum(1 for x in db if x > 0),
        "tied": sum(1 for x in db if x == 0),
        "d_best": st.mean(db) if db else None,
        "rel": st.mean(rel) if rel else None,
        "d_med": st.mean(dm) if dm else None,
    }


def fmt_table(blocks, title):
    lines = [f"**{title}**", "",
             "| 挑法 | 训练样本数 | 最好成绩改善 | 变差 | 持平 | 最好成绩平均变化 "
             "| 典型成绩平均变化 |",
             "|---|---|---|---|---|---|---|"]
    for rule in ORDER:
        s = blocks.get(rule)
        if not s:
            continue
        ex = str(s["examples"]) if s["examples"] is not None else \
            str(sum(int(r["examples_used"]) for r in rows_by_rule(CACHE, None)[rule]
                    if r["examples_used"] != ""))
        lines.append(f"| {LABEL[rule]} | {ex} | {s['improved']} | {s['worse']} "
                     f"| {s['tied']} | {s['d_best']:+.1f}（{s['rel']:+.1f}%） "
                     f"| {s['d_med']:+.1f} |")
    return lines


CACHE = []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="distill/distill_selection_comparison.csv")
    ap.add_argument("--out", default="distill/distill_selection_table.md")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(ROOT / args.csv)))
    CACHE.clear()
    CACHE.extend(rows)
    seeds = sorted({int(r["seed"]) for r in rows})
    out = ["# 蒸馏挑选方式对比（基础模型与蒸馏后同采样次数）", ""]
    print(f"seeds present: {seeds}")
    for seed in seeds:
        blocks = {rule: stats(sel) for rule, sel in rows_by_rule(rows, seed).items()}
        out += fmt_table(blocks, f"种子 {seed}（每个算例 20 个，共 20 行）") + [""]
        for rule in ORDER:
            s = blocks.get(rule)
            if s:
                print(f"  seed {seed} {rule:6s} n={s['n']:2d} improved {s['improved']:2d} "
                      f"worse {s['worse']:2d} tied {s['tied']:2d} "
                      f"d(best) {s['d_best']:+.2f} ({s['rel']:+.2f}%) "
                      f"d(med) {s['d_med']:+.2f}")
    if len(seeds) > 1:
        blocks = {rule: stats(sel) for rule, sel in rows_by_rule(rows, None).items()}
        out += fmt_table(blocks, f"三个种子合并（每个算例 {len(seeds)} 次，共 "
                                 f"{20 * len(seeds)} 行）") + [""]
        for rule in ORDER:
            s = blocks.get(rule)
            if s:
                print(f"  pooled {rule:6s} n={s['n']:3d} improved {s['improved']:3d} "
                      f"worse {s['worse']:2d} tied {s['tied']:2d} "
                      f"d(best) {s['d_best']:+.2f} ({s['rel']:+.2f}%) "
                      f"d(med) {s['d_med']:+.2f}")
    p = ROOT / args.out
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
