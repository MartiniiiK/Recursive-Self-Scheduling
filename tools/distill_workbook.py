#!/usr/bin/env python3
"""Build the multi-sheet workbook that holds every distillation result.

Sheets, in the order a reader needs them:

``说明``            what was held fixed, what changed, and how each column is defined.
``汇总_种子<k>``    the selection-rule table for one replicate (20 instances).
``汇总_三个种子合并`` the same table with every (seed, instance) pair as one row.
``明细_种子<k>``    one row per (rule, instance) for that replicate: training size,
                   best and median makespan before and after, the changes, and the
                   completion rates.
``采样_种子<k>``    the raw draws that replicate sampled: one row per draw, with the
                   instance, draw index, makespan, outcome, repair count and the
                   emitted plan.  Within a seed the three selection rules share these
                   draws, so there is one sampling sheet per seed, not per rule.

The base model and the adapter are always compared on the same number of draws; the
base figures are recomputed from the saved pools for that purpose.  Evaluation draws
are stored by the pipeline as aggregates (best and median per instance), so the raw
evaluation rows are not part of this workbook; the sampling sheets are the raw side.

Usage::

    python tools/distill_workbook.py
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["top48", "half", "div"]
LABEL = {"top48": "按完工时间取前 48 条", "half": "去重后取较快一半",
         "div": "限制开头重复"}
STAMP = {"top48": "d001_topk", "half": "d003_half", "div": "d002_div"}


def stamp_of(rule: str, seed: int) -> str:
    return STAMP[rule] if seed == 0 else f"{STAMP[rule]}_s{seed}"


def rule_stats(sel: list, examples_by_seed: bool) -> dict:
    db = [float(r["delta_best"]) for r in sel if r["delta_best"] != ""]
    dm = [float(r["delta_median"]) for r in sel if r["delta_median"] != ""]
    rel = [100 * (float(r["distilled_best"]) - float(r["base_best"]))
           / float(r["base_best"]) for r in sel if r["base_best"] not in ("", "0.0")]
    ex = [int(r["examples_used"]) for r in sel if r["examples_used"] != ""]
    return {"n": len(db),
            "examples": (ex[0] if (not examples_by_seed and ex) else None),
            "examples_total": sum(ex),
            "improved": sum(1 for x in db if x < 0),
            "worse": sum(1 for x in db if x > 0),
            "tied": sum(1 for x in db if x == 0),
            "d_best": st.mean(db) if db else None,
            "rel": st.mean(rel) if rel else None,
            "d_med": st.mean(dm) if dm else None}


def write_table(ws, rows, title, pooled: bool, examples_total: dict):
    ws.append([title])
    ws["A1"].font = Font(bold=True, size=12)
    ws.append([])
    head = ["挑法", "训练样本数", "最好成绩改善", "变差", "持平",
            "最好成绩平均变化", "最好成绩相对变化(%)", "典型成绩平均变化"]
    ws.append(head)
    for c in range(1, len(head) + 1):
        ws.cell(row=3, column=c).font = Font(bold=True)
        ws.cell(row=3, column=c).alignment = Alignment(horizontal="center")
    for rule in ORDER:
        sel = [r for r in rows if r["rule"] == rule]
        if not sel:
            continue
        s = rule_stats(sel, examples_by_seed=pooled)
        n_ex = examples_total.get(rule) if pooled else s["examples"]
        ws.append([LABEL[rule], n_ex, s["improved"], s["worse"], s["tied"],
                   round(s["d_best"], 2), round(s["rel"], 2),
                   round(s["d_med"], 2)])
    ws.append([])
    ws.append([f"行数 {len(rows)}；负值表示蒸馏后更短。"])
    for i, w in enumerate([22, 12, 14, 8, 8, 18, 20, 18], start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


DETAIL_HEAD = ["rule", "rule_definition", "seed", "arm", "instance", "H",
               "pool_draws", "base_draws_used", "examples_used",
               "draws_evaluated", "base_best", "distilled_best", "delta_best",
               "base_median", "distilled_median", "delta_median",
               "base_valid_rate", "distilled_valid_rate", "base_best_full_pool"]


def write_detail(ws, rows):
    ws.append(["每个算例的蒸馏前后对比（基础模型与蒸馏后模型采样次数相同）"])
    ws["A1"].font = Font(bold=True, size=12)
    ws.append([])
    ws.append(DETAIL_HEAD)
    for c in range(1, len(DETAIL_HEAD) + 1):
        ws.cell(row=3, column=c).font = Font(bold=True)
    for r in rows:
        ws.append([(float(r[k]) if r[k] not in ("", None) and k not in
                    ("rule", "rule_definition", "arm", "instance") else r[k])
                   for k in DETAIL_HEAD])
    ws.freeze_panes = "A4"
    ws.auto_filter.ref = f"A3:{get_column_letter(len(DETAIL_HEAD))}{3 + len(rows)}"
    for i, w in enumerate([9, 46, 6, 16, 22, 6, 11, 14, 12, 13, 10, 14, 11,
                           12, 15, 12, 13, 15, 15], start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


DRAW_HEAD = ["instance", "draw", "J", "outcome", "repairs", "plan_length", "plan"]


def write_draws(ws, pools: Path, instances):
    ws.append(["该种子采样的全部原始排法（每个算例 512 次；三种挑法共用这批采样）"])
    ws["A1"].font = Font(bold=True, size=12)
    ws.append([])
    ws.append(DRAW_HEAD)
    for c in range(1, len(DRAW_HEAD) + 1):
        ws.cell(row=3, column=c).font = Font(bold=True)
    n = 0
    for inst in instances:
        p = pools / f"{inst}.jsonl"
        if not p.exists():
            continue
        for i, line in enumerate(p.read_text().splitlines()):
            if not line.strip():
                continue
            d = json.loads(line)
            plan = d.get("plan") or []
            ws.append([inst, i, d.get("J"), d.get("outcome"),
                       int(d.get("repairs", 0)), len(plan),
                       " ".join(str(int(x)) for x in plan)])
            n += 1
    ws.freeze_panes = "A4"
    for i, w in enumerate([22, 7, 9, 12, 9, 11, 90], start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    return n


NOTES = [
    "这份工作簿记录 RSS 第一阶段（自蒸馏）的样本挑选方式对比。",
    "",
    "被固定的条件：基础模型 Qwen3-4B-Instruct-2507（不带适配器）；每个算例采 512 次完整排程；",
    "同一段提示词、同一温度 0.9、同一个受保护执行器解码校验；微调超参与预算相同（LoRA r=16、",
    "3 个 epoch、学习率 1e-4、按算例分块更新）；评测时每个算例再采 128 次。",
    "",
    "被改变的条件只有一个：从这 512 次采样的合格结果里怎么挑训练样本。",
    "  按完工时间取前 48 条：取最短的 48 条。",
    "  去重后取较快一半：先去掉重复排法，再在不重复的排法里取较快的一半。",
    "  限制开头重复：取最短的 48 条，但开头 4 步完全相同的排法最多留 2 条。",
    "",
    "三个种子是三次独立运行，每次重新采样并重新微调；同一个种子内部的三种挑法共用同一批采样，",
    "所以种子内部三者可以逐个算例配对比较。",
    "",
    "口径说明：",
    "  最好成绩 = 该算例 128 次采样里最短的完工时间；基础模型那一侧也从同一批采样里只取前 128 次，",
    "  两边采样次数相同，避免给基础模型四倍的抽签机会。",
    "  典型成绩 = 该算例 128 次采样的完工时间中位数。",
    "  最好成绩平均变化 = 20 个算例上（蒸馏后 − 蒸馏前）的算术平均，负值表示蒸馏后更短。",
    "  典型成绩平均变化 = 同样的平均值，只是取值换成每个算例内部的中位数。",
    "  可行性两侧都是 1.0，因为执行器会挡掉走进死胡同的动作，这一列没有区分度。",
    "",
    "局限：",
    "  Chen2011Big_22222 在多数挑法下没有改善，原因更可能是该算例规模过大、512 次采样里挑不出",
    "  足够好的样本，而非挑法本身；它需要单独提高采样次数。",
    "  去重取半这一规则下各算例贡献的样本数差别很大（7 到 53 条不等），因为基础模型在部分算例上",
    "  给出的排法极其单调。",
    "  评测阶段的 128 次采样只以汇总形式保存（每个算例的最好与中位数），没有逐条原始记录；",
    "  采样表里的原始记录来自训练前的 512 次采样。",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="distill/distill_selection_comparison.csv")
    ap.add_argument("--root", default="distill")
    ap.add_argument("--out", default="distill/distill_selection_results.xlsx")
    args = ap.parse_args()
    root = ROOT / args.root
    rows = list(csv.DictReader(open(ROOT / args.csv)))
    seeds = sorted({int(r["seed"]) for r in rows})
    instances = sorted({r["instance"] for r in rows})

    wb = Workbook()
    ws = wb.active
    ws.title = "说明"
    for line in NOTES:
        ws.append([line])
    ws["A1"].font = Font(bold=True, size=12)
    ws.column_dimensions["A"].width = 110

    total_ex = {}
    for rule in ORDER:
        total_ex[rule] = sum(int(r["examples_used"]) for r in rows
                             if r["rule"] == rule and r["examples_used"] != "")

    for seed in seeds:
        sub = [r for r in rows if r["seed"] == str(seed)]
        write_table(wb.create_sheet(f"汇总_种子{seed}"), sub,
                    f"种子 {seed}：三种挑法的汇总", pooled=False,
                    examples_total=total_ex)
    if len(seeds) > 1:
        name = {2: "汇总_两种子合并", 3: "汇总_三个种子合并"}.get(
            len(seeds), f"汇总_{len(seeds)}种子合并")
        write_table(wb.create_sheet(name), rows,
                    f"{len(seeds)} 个种子合并：每个（种子，算例）算一行，共 "
                    f"{len(rows)} 行", pooled=True, examples_total=total_ex)

    for seed in seeds:
        sub = [r for r in rows if r["seed"] == str(seed)]
        write_detail(wb.create_sheet(f"明细_种子{seed}"), sub)

    for seed in seeds:
        pools = root / stamp_of("top48", seed) / "pools"
        n = write_draws(wb.create_sheet(f"采样_种子{seed}"), pools, instances)
        print(f"[book] 采样_种子{seed}: {n} draws")

    out = ROOT / args.out
    wb.save(out)
    print(f"[book] sheets: {wb.sheetnames}")
    print(f"[book] wrote {out} ({out.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
