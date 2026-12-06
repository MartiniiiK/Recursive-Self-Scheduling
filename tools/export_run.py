"""Export one run directory to a small, reviewable artifact set.

``runs/`` is gitignored because a 48-round record is 70 MB of sqlite.  What a reader needs
is the report, the figure, and the per-round table the figure is drawn from; all of it is
derived here from committed rows, so the numbers can be checked against the database by
anyone who has it.

Run: ``python tools/export_run.py --run runs/aepo_4444_mix --out docs/results/aepo_4444_mix``
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sqlite3
import statistics as st


def _connect(db: str) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10.0)
    con.row_factory = sqlite3.Row
    return con


def _q(con, sql, args=()):
    try:
        return [dict(r) for r in con.execute(sql, args)]
    except Exception:                                   # noqa: BLE001
        return []


def _json(v, default=None):
    try:
        return json.loads(v) if v else default
    except Exception:                                   # noqa: BLE001
        return default


def build(run: str) -> tuple[list[dict], dict]:
    """Per-round rows plus the run-level summary."""
    con = _connect(os.path.join(run, "record.sqlite"))
    rounds = _q(con, "select round_id, incumbent_before, incumbent_after, seconds, "
                     "metrics_json, update_json from round order by round_id")
    draws = _q(con, "select round_id, lane, training_protocol, J, parent_j, exact "
                    "from draw where J is not null")
    records = _q(con, "select round_id, source, old_J, new_J from record order by seq")
    rows: list[dict] = []
    for r in rounds:
        rnd = int(r["round_id"])
        metrics = _json(r["metrics_json"], {}) or {}
        update = _json(r["update_json"], {}) or {}
        mine = [d for d in draws if int(d["round_id"]) == rnd]
        gen = [d["J"] for d in mine if d["training_protocol"] == "plan_tokens"]
        edit = [d["J"] for d in mine if d["training_protocol"] == "anchor_suffix"]
        rec = [d["J"] for d in mine if d["lane"] == "recombine"]
        rows.append({
            "round": rnd,
            "incumbent_before": r["incumbent_before"],
            "incumbent_after": r["incumbent_after"],
            "round_best": metrics.get("round_best"),
            "best_whole_plan": min(gen) if gen else "",
            "median_whole_plan": round(st.median(gen), 1) if gen else "",
            "best_edit": min(edit) if edit else "",
            "best_recombine": min(rec) if rec else "",
            "exact": metrics.get("n_exact"),
            "plans": metrics.get("n_plans"),
            "beats_parent": metrics.get("n_beats_parent"),
            "positives": update.get("positives"),
            "updated": int(bool(update.get("updated"))),
            "update_reason": update.get("reason") or "",
            "seconds": round(float(r["seconds"] or 0.0), 1),
        })
    plan = [d["J"] for d in draws if d["training_protocol"] == "plan_tokens"]
    edit = [d for d in draws if d["training_protocol"] == "anchor_suffix"]
    rec = [d for d in draws if d["lane"] == "recombine"]
    upd = [_json(r["update_json"], {}) or {} for r in rounds]
    summary = {
        "rounds": len(rounds),
        "records": records,
        "incumbents": sorted({r["incumbent_after"] for r in rounds
                              if r["incumbent_after"] is not None}),
        "updates_run": sum(1 for u in upd if u.get("updated")),
        "positives_total": sum(int(u.get("positives") or 0) for u in upd),
        "positives_median": (st.median([int(u.get("positives") or 0) for u in upd])
                             if upd else None),
        "singletons": sorted({int(u.get("singletons") or 0) for u in upd}),
        "group_sizes": sorted({tuple(u.get("group_sizes") or []) for u in upd}),
        "whole_plan": {"n": len(plan),
                       "best": min(plan) if plan else None,
                       "median": round(st.median(plan), 1) if plan else None},
        "anchored": {"n": len(edit),
                     "best": min((d["J"] for d in edit), default=None),
                     "beats_parent": sum(1 for d in edit
                                         if d["parent_j"] is not None
                                         and d["J"] < d["parent_j"])},
        "recombine": {"n": len(rec),
                      "best": min((d["J"] for d in rec), default=None),
                      "beats_sources": sum(1 for d in rec
                                           if d["parent_j"] is not None
                                           and d["J"] < d["parent_j"])},
    }
    con.close()
    return rows, summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    rows, summary = build(args.run)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "rounds.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["round"])
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for name in ("report.md", "live.png", "live.json", "bootstrap.json",
                 "record_config.json"):
        src = os.path.join(args.run, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(args.out, name))

    lines = [f"# {args.title or os.path.basename(args.run)}", "",
             f"- rounds: **{summary['rounds']}**, gradient steps: **{summary['updates_run']}**",
             f"- incumbent path: {', '.join(f'{j:g}' for j in summary['incumbents'])}",
             f"- positive-advantage samples: {summary['positives_total']} total, "
             f"median {summary['positives_median']} per round",
             f"- whole-plan: {summary['whole_plan']}",
             f"- anchored edits: {summary['anchored']}",
             f"- recombination: {summary['recombine']}", ""]
    if summary["records"]:
        lines.append("Records:")
        for r in summary["records"]:
            lines.append(f"- round {r['round_id']}: {r['old_J']} -> {r['new_J']} "
                         f"({r['source']})")
    else:
        lines.append("No record: the model never beat the seeded best in this run.")
    lines += ["", "`rounds.csv` is the per-round table; `report.md` is the run's own "
                  "report; `live.png` is the figure as it stood at the last round."]
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"exported {summary['rounds']} rounds to {args.out} "
          f"(updates {summary['updates_run']}, records {len(summary['records'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
