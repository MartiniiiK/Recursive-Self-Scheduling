"""Paired comparison of two finished runs (same instance set, same seed).

    python tools/lab_compare.py --a runs/lab/rounds_s0/rounds_frozen_s0.json \
        --b runs/lab/rounds_s0/rounds_tree_s0.json --la frozen --lb tree \
        --out runs/lab/compare_frozen_tree_s0.md

Handles both round-level results (``instances`` with ``final_J``) and ablation
results (``baseline`` + last ``eval``), so the same paired table is used for the
main contrast and for the H1/H2/H3 arms.

The comparison reports, per instance: both final values, the paired difference,
the first round with a strict improvement, and whether an instance was solved by
only one arm.  Pooling an average across instances is deliberately left out: the
design forbids using another instance's makespan as an improvement baseline.
"""

from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, "/home/kyle/RSS")

from lab.report import paired_table


def _rows_from_rounds(res: dict) -> dict:
    return {r["instance"]: {"J": r.get("final_J"),
                            "first": (r.get("improved_rounds") or [None])[0]}
            for r in res.get("instances", [])}


def _rows_from_ablation(res: dict) -> dict:
    last = None
    for it in res.get("iters", []):
        if "eval" in it:
            last = it["eval"]
    out = {}
    base = res.get("baseline", {}).get("held", {}).get("per_instance", {})
    if last is not None:
        rows = last.get("held", {}).get("per_instance", {})
        for name, v in rows.items():
            out[name] = {"J": v.get("best_of_k"),
                         "first": None,
                         "sft_J": base.get(name, {}).get("best_of_k"),
                         "sft_succ": base.get(name, {}).get("succ"),
                         "succ": v.get("succ")}
    return out


def load(path: str) -> dict:
    with open(path) as f:
        res = json.load(f)
    if "instances" in res:
        return {"kind": "rounds", "rows": _rows_from_rounds(res), "raw": res}
    return {"kind": "ablation", "rows": _rows_from_ablation(res), "raw": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--la", default="A")
    ap.add_argument("--lb", default="B")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    A, B = load(args.a), load(args.b)
    names = sorted(set(A["rows"]) | set(B["rows"]))
    rows = []
    for n in names:
        a, b = A["rows"].get(n, {}), B["rows"].get(n, {})
        ja, jb = a.get("J"), b.get("J")
        rows.append({"instance": n, "a_J": ja, "b_J": jb,
                     "delta": None if ja is None or jb is None else jb - ja,
                     "a_first": a.get("first") if a.get("first") is not None else "—",
                     "b_first": b.get("first") if b.get("first") is not None else "—",
                     "only_a": "yes" if ja is not None and jb is None else "",
                     "only_b": "yes" if jb is not None and ja is None else ""})
    md = [f"# 配对比较：{args.la} vs {args.lb}", "",
          f"- A = `{args.a}` ({A['kind']})", f"- B = `{args.b}` ({B['kind']})", "",
          paired_table(rows, args.la, args.lb), "",
          "口径：只比较同一实例的配对值；Δ 为 B−A，负值表示 B 更短。"
          "“首次改进轮”仅轮级运行有值。", ""]
    text = "\n".join(md)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
