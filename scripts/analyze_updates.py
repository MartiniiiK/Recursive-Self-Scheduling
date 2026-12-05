"""Answer two questions about an in-loop-learning run, from its own JSON.

1. Attribution.  An update at the end of round ``r`` can only influence round ``r+1``
   and later, so every candidate is tagged with the number of updates that had been
   applied *before* its round ran.  An improvement produced in the same round that
   supplied the training batch therefore carries the old version and cannot be
   credited to that update.

2. Signal category.  A group with one success and seven failures teaches "finish";
   the standardised advantage of that single success is identical whether it took 79
   or 150, so the group carries no comparison between two feasible schedules.  Only a
   group with at least two distinct feasible makespans carries that comparison.  The
   two kinds are counted separately per round.

It also checks the batching confound directly: two runs that share a seed, the batch
composition and the instance order must produce identical executed action sequences
until the first *applied* update.  The first round where they differ is printed, so
"the trajectories were the same before learning started" is verified, not assumed.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def applied_rounds(d: dict) -> List[int]:
    """Rounds whose update actually changed the weights."""
    out = []
    for rec in d.get("updates") or []:
        if rec and rec.get("updated") and not rec.get("rolled_back"):
            out.append(int(rec["round"]))
    return out


def version_before(d: dict, r: int) -> int:
    return sum(1 for x in applied_rounds(d) if x < r)


def batches(d: dict) -> Dict[Tuple[int, str], List[Tuple[bool, float]]]:
    out: Dict[Tuple[int, str], List[Tuple[bool, float]]] = defaultdict(list)
    for c in d.get("candidates") or []:
        if "success" not in c:
            continue
        out[(int(c["round"]), c["instance"])].append((bool(c["success"]), c.get("J")))
    return out


def classify(rows: List[Tuple[bool, float]]) -> Tuple[str, List[float]]:
    js = sorted({round(float(j), 6) for ok, j in rows if ok and j is not None})
    n_ok = sum(1 for ok, _ in rows if ok)
    if n_ok == 0:
        return "全失败（不更新）", js
    if len(js) >= 2:
        return "可比工期", js
    return "仅可行性", js


def signal_table(d: dict) -> List[str]:
    b = batches(d)
    if not b:
        return []
    lines = ["| 轮 | 实例 | 成功 / 样本 | 不同可行工期 | 信号类别 | 该轮所用版本 |",
             "|---:|---|---:|---:|---|---:|"]
    for (r, inst) in sorted(b):
        rows = b[(r, inst)]
        kind, js = classify(rows)
        n_ok = sum(1 for ok, _ in rows if ok)
        lines.append(f"| {r} | {inst} | {n_ok} / {len(rows)} | {len(js)} | {kind} "
                     f"| v{version_before(d, r)} |")
    return lines


def attribution(d: dict) -> List[str]:
    """Every strict improvement, with the policy version that produced it."""
    b = batches(d)
    lines = ["| 实例 | 轮 | 产出候选 J | 所用版本 | 该版本由哪一轮更新得到 |",
             "|---|---:|---:|---:|---|"]
    applied = applied_rounds(d)
    for row in d.get("instances") or []:
        inst = row["instance"]
        best = float("inf") if row.get("begin_J") is None else float(row["begin_J"])
        if row.get("first_feasible_J") is not None and row["first_feasible_J"] < best:
            best = float(row["first_feasible_J"])
        rounds = sorted({r for (r, i) in b if i == inst})
        for r in rounds:
            js = [float(j) for ok, j in b[(r, inst)] if ok and j is not None]
            if not js:
                continue
            cj = min(js)
            if cj < best - 1e-9:
                v = version_before(d, r)
                src = (f"第 {applied[v - 1]} 轮更新之后" if v > 0 else "SFT 之后未更新")
                lines.append(f"| {inst} | {r} | {cj:g} | v{v} | {src} |")
                best = cj
    return lines if len(lines) > 2 else []


def sequences(d: dict) -> Dict[int, Tuple]:
    out: Dict[int, Tuple] = {}
    per: Dict[int, List[Tuple[str, str, Tuple[int, ...]]]] = defaultdict(list)
    for c in d.get("candidates") or []:
        if "success" not in c:
            continue
        per[int(c["round"])].append((c["instance"], c.get("source", ""),
                                     tuple(c.get("executed_actions") or ())))
    for r, v in per.items():
        out[r] = tuple(v)
    return out


def first_divergence(a: dict, b: dict) -> int | None:
    sa, sb = sequences(a), sequences(b)
    for r in sorted(set(sa) | set(sb)):
        if sa.get(r) != sb.get(r):
            return r
    return None


def main(paths: List[str]) -> None:
    runs = {}
    for p in paths:
        try:
            runs[os.path.basename(os.path.dirname(p))] = load(p)
        except Exception as exc:            # noqa: BLE001 - report and continue
            print(f"!! cannot read {p}: {exc}")
    for name, d in runs.items():
        cost = d.get("global_cost") or {}
        applied = applied_rounds(d)
        print(f"\n########## {name}  applied_updates={applied} "
              f"candidates={cost.get('candidates')} sec={cost.get('seconds')}")
        for row in d.get("instances") or []:
            print(f"  {row['instance']}: start={row.get('begin_J')} "
                  f"ff={row.get('first_feasible_J')}@{row.get('first_feasible_round')} "
                  f"final={row.get('final_J')}")
        t = signal_table(d)
        if t:
            print("\n".join(["  " + x for x in t]))
        a = attribution(d)
        if a:
            print("\n".join(["  " + x for x in a]))

    # batching confound: same seed, different level -> identical until first update
    groups: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for name, d in runs.items():
        parts = name.split("_")
        if len(parts) >= 3 and parts[0] in ("sweep", "s2"):
            seed = parts[-1]
            lvl = "_".join(parts[1:-1])
            groups[seed][lvl] = d
        elif name.startswith("s2_") or name.startswith("sweep_"):
            pass
    print("\n########## 同种子跨水平：首次分歧轮（早于首次生效更新即为一致）")
    for seed, lv in sorted(groups.items()):
        if "off" not in lv:
            continue
        base = lv["off"]
        for other in ("weak", "strong"):
            if other not in lv:
                continue
            div = first_divergence(base, lv[other])
            first = min(applied_rounds(lv[other]) or [10 ** 6])
            ok = (div is None) or (div > first)
            print(f"  seed {seed}: off vs {other} 首次分歧轮={div} "
                  f"首次生效更新=第 {first} 轮 -> {'一致' if ok else '早于更新就不同'}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = [os.path.join(ROOT, "runs/lab", d, "rounds_tree_s0.json")
                for d in sorted(os.listdir(os.path.join(ROOT, "runs/lab")))
                if os.path.exists(os.path.join(ROOT, "runs/lab", d,
                                               "rounds_tree_s0.json"))]
    main(args)
