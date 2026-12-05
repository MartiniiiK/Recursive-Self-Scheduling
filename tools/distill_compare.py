#!/usr/bin/env python3
"""Compare the base model with a distilled adapter, instance by instance.

Each distillation run measures the same two things with the same prompt,
temperature and draw budget: the base model's draws (``base_eval.json``) and the
adapter's draws (``eval.json``).  Because the two measurements differ only in the
model, the per-instance difference is a paired comparison and can be read directly.

Reports, per instance: best makespan before and after, the median before and after,
the share of draws that completed, and the change in the best.  The aggregate line
separates instances that improved from those that got worse, because a mean over
20 instances hides a distillation that trades one group for another.

Usage::

    python tools/distill_compare.py                     # every stamp with eval.json
    python tools/distill_compare.py --stamps d001_topk d003_half
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def compare(stamp: Path, base_stamp: Path | None = None) -> dict:
    """Compare one run with the base measurement its draws belong to.

    Arms that reuse another run's draws did not resample the base model, so their
    own directory has no ``base_eval.json``; the shared base measurement lives in
    the run that produced the pools.
    """
    base = load(stamp / "base_eval.json")
    if not base and base_stamp is not None:
        base = load(base_stamp / "base_eval.json")
    new = load(stamp / "eval.json")
    rows = []
    for inst in sorted(new, key=lambda x: (-(new[x].get("J_best") or 0), x)):
        b, n = base.get(inst, {}), new[inst]
        bj, nj = b.get("J_best"), n.get("J_best")
        bm, nm = b.get("J_median"), n.get("J_median")
        rows.append({
            "instance": inst, "H": n.get("H"),
            "base_best": bj, "new_best": nj,
            "d_best": (round(nj - bj, 1) if (bj is not None and nj is not None) else None),
            "rel": (round(100 * (nj - bj) / bj, 1) if (bj and nj is not None) else None),
            "base_med": bm, "new_med": nm,
            "d_med": (round(nm - bm, 1) if (bm is not None and nm is not None) else None),
            "base_valid": b.get("valid_rate"), "new_valid": n.get("valid_rate"),
            "draws": n.get("draws"),
        })
    deltas = [r["d_best"] for r in rows if r["d_best"] is not None]
    rels = [r["rel"] for r in rows if r["rel"] is not None]
    dmed = [r["d_med"] for r in rows if r["d_med"] is not None]
    return {
        "stamp": stamp.name, "rows": rows,
        "n": len(deltas),
        "improved": sum(1 for d in deltas if d < 0),
        "worse": sum(1 for d in deltas if d > 0),
        "tied": sum(1 for d in deltas if d == 0),
        "mean_d_best": (sum(deltas) / len(deltas)) if deltas else None,
        "mean_rel": (sum(rels) / len(rels)) if rels else None,
        "mean_d_med": (sum(dmed) / len(dmed)) if dmed else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="distill")
    ap.add_argument("--stamps", nargs="*", default=None)
    ap.add_argument("--out", default="distill/comparison.md")
    ap.add_argument("--base", default="d001_topk",
                    help="stamp holding the shared base measurement")
    args = ap.parse_args()
    root = ROOT / args.root
    stamps = ([root / s for s in args.stamps] if args.stamps
              else sorted(p.parent for p in root.glob("*/eval.json")))
    if not stamps:
        raise SystemExit("no runs with eval.json yet")

    lines = ["# Distillation: base model versus adapter", ""]
    summary = {}
    for st in stamps:
        c = compare(st, root / args.base)
        summary[st.name] = {k: v for k, v in c.items() if k != "rows"}
        if c["n"]:
            head = (f"Instances {c['n']}, improved {c['improved']}, worse "
                    f"{c['worse']}, tied {c['tied']}; mean change in best "
                    f"{c['mean_d_best']:+.1f} makespan ({c['mean_rel']:+.1f}%), "
                    f"mean change in median {c['mean_d_med']:+.1f}.")
        else:
            head = "No paired data."
        lines += [f"## {st.name}", "", head,
                  "",
                  "| instance | H | best before | best after | change | % | median before | median after | valid before | valid after |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in c["rows"]:
            f = lambda v: "--" if v is None else (f"{v:.1f}" if isinstance(v, float) else str(v))
            lines.append(f"| {r['instance']} | {f(r['H'])} | {f(r['base_best'])} "
                         f"| {f(r['new_best'])} | {f(r['d_best'])} | {f(r['rel'])} "
                         f"| {f(r['base_med'])} | {f(r['new_med'])} "
                         f"| {f(r['base_valid'])} | {f(r['new_valid'])} |")
        lines.append("")
        s = summary[st.name]
        if s["n"]:
            print(f"[cmp] {st.name}: {s['n']} instances, improved {s['improved']}, "
                  f"worse {s['worse']}, tied {s['tied']}, mean d_best "
                  f"{s['mean_d_best']:+.1f} ({s['mean_rel']:+.1f}%), mean d_med "
                  f"{s['mean_d_med']:+.1f}")
        else:
            print(f"[cmp] {st.name}: no paired data")
    out = ROOT / args.out
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / args.root / "comparison.json").write_text(json.dumps(summary, indent=1))
    print(f"[cmp] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
