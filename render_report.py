"""Render a human-readable markdown summary from an RSI report.json."""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List


def render(report: dict) -> str:
    rows: List[dict] = report["results"]
    lines: List[str] = []
    lines.append(f"# RSI report — proposer `{report['proposer']}`, budget {report['budget']}/instance, seed {report['seed']}\n")

    passes = sorted({r.get("pass", 1) for r in rows})
    for p in passes:
        sub = [r for r in rows if r.get("pass", 1) == p]
        tb = sum(r["baseline"] for r in sub)
        to = sum(r["best"] for r in sub)
        lines.append(f"## Pass {p}\n")
        lines.append("| instance | baseline makespan | RSI makespan | gain | evals | sec |")
        lines.append("|---|---|---|---|---|---|")
        for r in sub:
            lines.append(f"| {r['instance']} | {r['baseline']:.0f} | {r['best']:.0f} | "
                         f"{r['gain_pct']:+.2f}% | {r['evals']} | {r['seconds']:.1f} |")
        lines.append(f"| **TOTAL** | **{tb:.0f}** | **{to:.0f}** | "
                     f"**{100.0 * (tb - to) / max(tb, 1e-9):+.2f}%** | | |\n")

    if len(passes) > 1:
        lines.append("## Recursion check (gain per programme evaluation)\n")
        lines.append("| pass | total baseline | total RSI | gain % | evals | gain / eval |")
        lines.append("|---|---|---|---|---|---|")
        for p in passes:
            sub = [r for r in rows if r.get("pass", 1) == p]
            tb = sum(r["baseline"] for r in sub)
            to = sum(r["best"] for r in sub)
            te = sum(r["evals"] for r in sub)
            lines.append(f"| {p} | {tb:.0f} | {to:.0f} | {100.0*(tb-to)/max(tb,1e-9):+.2f}% | "
                         f"{te} | {(tb-to)/max(te,1):.4f} |")
        lines.append("")

    if report.get("operator_prior_final"):
        lines.append("## Learned operator prior\n")
        for k, v in sorted(report["operator_prior_final"].items(), key=lambda kv: -kv[1]):
            lines.append(f"- `{k}`: {v:.3f}")
        lines.append("")

    if report.get("insights"):
        lines.append("## Insights retained by the improver\n")
        for i in report["insights"][:12]:
            lines.append(f"- {i}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    with open(args.report) as f:
        rep = json.load(f)
    md = render(rep)
    out = args.out or os.path.join(os.path.dirname(args.report), "report.md")
    with open(out, "w") as f:
        f.write(md)
    print(md)
    print(f"\n[report] -> {out}")


if __name__ == "__main__":
    main()
