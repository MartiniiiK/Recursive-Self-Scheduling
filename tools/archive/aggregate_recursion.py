"""Aggregate several multi-pass RSI reports to test whether the improver improves.

Each report is one independent run of the same instance sequence.  For every pass we
report the total makespan reduction and the reduction per programme evaluation, i.e.
the unit-cost efficiency of the improver.  The recursion claim requires this efficiency
to rise with the pass index.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from typing import Dict, List


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    args = ap.parse_args()

    per_pass: Dict[int, List[dict]] = defaultdict(list)  # pass -> per-run summaries
    n_inst = 0
    for path in args.reports:
        with open(path) as f:
            rep = json.load(f)
        groups: Dict[int, List[dict]] = defaultdict(list)
        for r in rep["results"]:
            groups[r.get("pass", 1)].append(r)
        n_inst = len(groups[1])
        for p, rows in groups.items():
            tb = sum(r["baseline"] for r in rows)
            to = sum(r["best"] for r in rows)
            te = sum(r["evals"] for r in rows)
            per_pass[p].append({
                "baseline": tb,
                "rsi": to,
                "evals": te,
                "gain_pct": 100.0 * (tb - to) / max(tb, 1e-9),
                "gain_per_eval": (tb - to) / max(te, 1),
                "improved": sum(1 for r in rows if r["best"] < r["baseline"] - 1e-9),
            })

    print("## Recursion check: gain per programme evaluation, across passes\n")
    print(f"{n_inst} instances per pass, {len(args.reports)} independent runs\n")
    print("| pass | runs | baseline sum | RSI sum | gain % (mean ± sd) | evals | gain/eval (mean ± sd) | improved |")
    print("|---|---|---|---|---|---|---|---|")
    for p in sorted(per_pass):
        rows = per_pass[p]
        g = [r["gain_pct"] for r in rows]
        e = [r["gain_per_eval"] for r in rows]
        print(f"| {p} | {len(rows)} | {st.mean([r['baseline'] for r in rows]):.0f} | "
              f"{st.mean([r['rsi'] for r in rows]):.0f} | "
              f"{st.mean(g):+.2f} ± {(st.stdev(g) if len(g) > 1 else 0.0):.2f} | "
              f"{st.mean([r['evals'] for r in rows]):.0f} | "
              f"{st.mean(e):.4f} ± {(st.stdev(e) if len(e) > 1 else 0.0):.4f} | "
              f"{st.mean([r['improved'] for r in rows]):.1f}/{n_inst} |")
    print()


if __name__ == "__main__":
    main()
