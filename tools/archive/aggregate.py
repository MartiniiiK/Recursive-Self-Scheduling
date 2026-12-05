"""Aggregate several RSI report.json files into the tables used in the write-up."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List


def load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", default=[], help="report.json paths from single-pass runs")
    ap.add_argument("--recursion", default=None, help="report.json from the multi-pass run")
    ap.add_argument("--old", default=None, help="json with {instance: {baseline, best}} from the old reflector")
    args = ap.parse_args()

    # ---------------------------------------------------------------- seeds table
    per_inst: Dict[str, List[dict]] = defaultdict(list)
    for p in args.seeds:
        rep = load(p)
        for r in rep["results"]:
            per_inst[r["instance"]].append(r)

    if per_inst:
        print("## Makespan: frozen greedy policy vs RSI (mean over seeds)\n")
        print("| instance | baseline | RSI mean | RSI best | gain % (mean) | improved in |")
        print("|---|---|---|---|---|---|")
        tb = to_mean = 0.0
        to_best = 0.0
        n_imp = 0
        for inst, rows in per_inst.items():
            b = sum(r["baseline"] for r in rows) / len(rows)
            m = sum(r["best"] for r in rows) / len(rows)
            best = min(r["best"] for r in rows)
            k = sum(1 for r in rows if r["best"] < r["baseline"] - 1e-9)
            tb += b
            to_mean += m
            to_best += best
            n_imp += k
            print(f"| {inst} | {b:.1f} | {m:.1f} | {best:.1f} | "
                  f"{100.0*(b-m)/max(b,1e-9):+.2f} | {k}/{len(rows)} |")
        print(f"| **TOTAL** | **{tb:.1f}** | **{to_mean:.1f}** | **{to_best:.1f}** | "
              f"**{100.0*(tb-to_mean)/max(tb,1e-9):+.2f}** | **{n_imp} cases** |\n")

    # ------------------------------------------------------------ recursion table
    if args.recursion:
        rep = load(args.recursion)
        print("## Recursion check: the improver gets better across passes\n")
        print("| pass | baseline sum | RSI sum | gain % | evals | gain per eval | improved instances |")
        print("|---|---|---|---|---|---|---|")
        by_pass: Dict[int, List[dict]] = defaultdict(list)
        for r in rep["results"]:
            by_pass[r.get("pass", 1)].append(r)
        for p in sorted(by_pass):
            rows = by_pass[p]
            tb = sum(r["baseline"] for r in rows)
            to = sum(r["best"] for r in rows)
            te = sum(r["evals"] for r in rows)
            k = sum(1 for r in rows if r["best"] < r["baseline"] - 1e-9)
            print(f"| {p} | {tb:.0f} | {to:.0f} | {100.0*(tb-to)/max(tb,1e-9):+.2f} | {te} | "
                  f"{(tb-to)/max(te,1):.4f} | {k}/{len(rows)} |")
        print()
        print("operators learned (final prior): "
              + ", ".join(f"{k}={v:.2f}" for k, v in
                          sorted(rep.get("operator_prior_final", {}).items(), key=lambda kv: -kv[1])) + "\n")

    # --------------------------------------------------------- old reflector check
    if args.old and os.path.exists(args.old):
        old = load(args.old)
        print("## Old reflector vs RSI\n")
        print("| instance | baseline | old reflector | RSI |")
        print("|---|---|---|---|")
        for inst, d in old.items():
            rsi = min((r["best"] for r in per_inst.get(inst, [])), default=None)
            rsi_s = f"{rsi:.0f}" if rsi is not None else "-"
            print(f"| {inst} | {d['baseline']:.0f} | {d['best']:.0f} | {rsi_s} |")
        print()


if __name__ == "__main__":
    main()
