#!/usr/bin/env python3
"""Export every distillation replicate as one CSV, one row per (rule, seed, instance).

The comparison holds the base model, the sampling protocol and the SFT budget fixed
and varies only how the training set is chosen.  Two things are recorded per row:
what the model produces before distillation and what it produces after, measured
with the **same number of draws on both sides**.  The base measurement is recomputed
from the saved pools rather than read from ``base_eval.json``, because that file
summarises all 512 pooled draws while the adapter is evaluated on 128; comparing
best-of-512 with best-of-128 would credit the base model with four times the luck.

A replicate re-samples and re-trains; the three rules inside one replicate share the
same draws, so within a seed the rules are paired.

Usage::

    python tools/distill_export.py                    # seeds 0 1 2 if present
    python tools/distill_export.py --seeds 0
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: rule name -> (definition, stamp for seed 0, stamp pattern for later seeds)
RULES = {
    "top48": ("keep the 48 verified plans with the smallest makespan",
              "d001_topk", "d001_topk_s{seed}"),
    "half": ("deduplicate the verified plans then keep the faster half",
             "d003_half", "d003_half_s{seed}"),
    "div": ("keep the 48 best plans; at most 2 may share their first 4 firings",
            "d002_div", "d002_div_s{seed}"),
}

COLUMNS = [
    "rule", "rule_definition", "seed", "arm", "instance", "H",
    "pool_draws", "base_draws_used", "examples_used", "draws_evaluated",
    "base_best", "distilled_best", "delta_best",
    "base_median", "distilled_median", "delta_median",
    "base_valid_rate", "distilled_valid_rate",
    "base_best_full_pool", "base_model", "note",
]


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else {}


def stamp_name(rule: str, seed: int) -> str:
    _d, s0, pat = RULES[rule]
    return s0 if seed == 0 else pat.format(seed=seed)


def pool_dir(root: Path, stamp: str) -> Path:
    """Where this arm's draws live: its own directory, or the one it borrowed."""
    cfg = load(root / stamp / "config.json")
    src = cfg.get("pools_from") or ""
    return (root / src / "pools") if src else (root / stamp / "pools")


def base_stats(pool_file: Path, n: int) -> dict:
    """Base-model statistics over the first ``n`` draws of a saved pool."""
    if not pool_file.exists():
        return {}
    rows = [json.loads(l) for l in pool_file.read_text().splitlines() if l.strip()]
    used = rows[:int(n)]
    js = [r["J"] for r in used
          if r.get("outcome") == "completed" and r.get("J") is not None]
    alljs = [r["J"] for r in rows
             if r.get("outcome") == "completed" and r.get("J") is not None]
    return {
        "pool_draws": len(rows), "used": len(used), "completed": len(js),
        "valid_rate": round(len(js) / max(1, len(used)), 4),
        "best": min(js) if js else None,
        "median": float(sorted(js)[len(js) // 2]) if js else None,
        "best_full": min(alljs) if alljs else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="distill")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="distill/distill_selection_comparison.csv")
    ap.add_argument("--md", default="distill/distill_selection_comparison.md")
    args = ap.parse_args()
    root = ROOT / args.root
    base_model = "Qwen3-4B-Instruct-2507 (no adapter)"

    rows, md = [], []
    for seed in args.seeds:
        for rule, (definition, _s0, _pat) in RULES.items():
            stamp = stamp_name(rule, seed)
            d = root / stamp
            new = load(d / "eval.json")
            if not new:
                continue
            ds = load(d / "dataset_summary.json")
            pd = pool_dir(root, stamp)
            n_eval = next(iter(new.values())).get("draws")
            dbs, dms = [], []
            for inst in sorted(new, key=lambda x: -(new[x].get("J_best") or 0)):
                n = new[inst]
                b = base_stats(pd / f"{inst}.jsonl", n_eval)
                bj, nj = b.get("best"), n.get("J_best")
                bm, nm = b.get("median"), n.get("J_median")
                db = round(nj - bj, 2) if (bj is not None and nj is not None) else None
                dm = round(nm - bm, 2) if (bm is not None and nm is not None) else None
                if db is not None:
                    dbs.append(db)
                if dm is not None:
                    dms.append(dm)
                rows.append({
                    "rule": rule, "rule_definition": definition, "seed": seed,
                    "arm": stamp, "instance": inst, "H": n.get("H"),
                    "pool_draws": b.get("pool_draws"),
                    "base_draws_used": b.get("used"),
                    "examples_used": (ds.get(inst) or {}).get("kept"),
                    "draws_evaluated": n_eval,
                    "base_best": bj, "distilled_best": nj, "delta_best": db,
                    "base_median": bm, "distilled_median": nm, "delta_median": dm,
                    "base_valid_rate": b.get("valid_rate"),
                    "distilled_valid_rate": n.get("valid_rate"),
                    "base_best_full_pool": b.get("best_full"),
                    "base_model": base_model,
                    "note": "negative delta means the distilled model is shorter",
                })
            md.append((seed, rule, stamp, len(dbs),
                       (round(sum(dbs) / len(dbs), 2) if dbs else None),
                       (round(sum(dms) / len(dms), 2) if dms else None)))

    if not rows:
        raise SystemExit("no runs with eval.json yet")
    out = ROOT / args.out
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS})

    lines = ["# Distillation replicates: base model versus adapter", "",
             f"Base model: {base_model}.  Every row compares the same number of "
             f"draws on both sides (base recomputed from the saved pools).  Within "
             f"one seed the three rules share their draws; across seeds the plans "
             f"are resampled.", "",
             "| seed | rule | arm | instances | mean d(best) | mean d(median) |",
             "|---|---|---|---|---|---|"]
    for seed, rule, stamp, n, mb, mm in md:
        lines.append(f"| {seed} | {rule} | {stamp} | {n} | "
                     f"{'--' if mb is None else f'{mb:+.2f}'} | "
                     f"{'--' if mm is None else f'{mm:+.2f}'} |")
    (ROOT / args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[export] {len(rows)} instance rows -> {out}")
    for seed, rule, stamp, n, mb, mm in md:
        print(f"[export] seed {seed} {rule:6s} {stamp:16s} instances {n:2d} "
              f"mean d(best) {mb} mean d(median) {mm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
