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
    records = _q(con, "select round_id, draw_id, source, old_J, new_J from record "
                      "order by seq")
    rows: list[dict] = []
    for r in rounds:
        rnd = int(r["round_id"])
        metrics = _json(r["metrics_json"], {}) or {}
        update = _json(r["update_json"], {}) or {}
        mine = [d for d in draws if int(d["round_id"]) == rnd]
        gen = [d["J"] for d in mine if d["training_protocol"] == "plan_tokens"]
        edit = [d["J"] for d in mine if d["training_protocol"] == "anchor_suffix"]
        rec = [d["J"] for d in mine if d["lane"] == "recombine"]
        system = (metrics.get("system") or {})
        credit = update.get("decision_credit") or {}
        portfolio = system.get("portfolio") or {}
        rows.append({
            "round": rnd,
            "fresh": system.get("root_slots", system.get("fresh")),
            "repair": system.get("repair_slots"),
            "opening_families": system.get("opening_families"),
            "fresh_coverage": system.get("coverage_slots"),
            "coverage_opening_families": (portfolio.get("coverage") or {}).get("opening_families"),
            "open_opening_families": (portfolio.get("open") or {}).get("opening_families"),
            "early_contention_requested": system.get("early_contention_requested"),
            "early_contention_selected": system.get("early_contention_selected"),
            "replay_groups": system.get("replay_groups"),
            "distinct_branch_groups": system.get("distinct_branch_groups"),
            "replayed_after_win": (system.get("replay_kinds") or {}).get("after_win"),
            "decision_credit_proposals": credit.get("credited_proposals"),
            "decision_credit_tokens": credit.get("credited_tokens"),
            "segments": system.get("segments"),
            "max_reused_prefix": system.get("max_reused_prefix"),
            "comparisons": system.get("comparisons"),
            "comparison_wins": system.get("comparison_wins"),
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
    sysdraw = [d for d in draws if d["training_protocol"] == "system_tokens"]
    prefixes = [s.get("max_reused_prefix") for s in
                [_json(r["metrics_json"], {}) or {} for r in rounds]
                for s in [(s or {}).get("system") if isinstance(s, dict) else None]
                if isinstance(s, dict) and s.get("max_reused_prefix") is not None]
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
        "system": {"n": len(sysdraw),
                   "best": min((d["J"] for d in sysdraw), default=None),
                   "from_initial_state": sum(1 for d in sysdraw
                                             if d["parent_j"] is None),
                   "prefix_reuse_max": max(prefixes) if prefixes else None},
    }
    # evolve-only tables: opening archive, evidence and per-decision outcomes
    tables = {r[0] for r in con.execute(
        "select name from sqlite_master where type='table'")}
    if "system_opening" in tables:
        openings = _q(con, "select opening, draw_id, round_id, J from system_opening "
                           "order by J")
        ev = _q(con, "select gain from system_evidence")
        outs = _q(con, "select draw_id, cut, J, reference_J, local_gain, global_gain "
                       "from system_outcome where round_id>0")
        cuts = {r["draw_id"]: r["cut"] for r in outs}
        rec_cuts = [(r["new_J"], cuts.get(r["draw_id"])) for r in summary["records"]]
        summary["system"].update({
            "openings": len(openings),
            "openings_best": openings[0]["J"] if openings else None,
            "openings_worst": openings[-1]["J"] if openings else None,
            "comparisons": len(ev),
            "comparison_wins": sum(1 for e in ev if (e["gain"] or 0) > 0),
            "comparison_losses": sum(1 for e in ev if (e["gain"] or 0) < 0),
            "record_cuts": rec_cuts,
            "record_cuts_early": sum(1 for _, c in rec_cuts
                                     if c is not None and c <= 8),
        })
        if rows and rows[-1]["opening_families"] is not None:
            summary["system"].update({
                "opening_families": rows[-1]["opening_families"],
                "replay_groups": sum(row["replay_groups"] or 0 for row in rows),
                "distinct_branch_groups": sum(row["distinct_branch_groups"] or 0 for row in rows),
                "decision_credit_proposals": sum(row["decision_credit_proposals"] or 0
                                                 for row in rows if row["updated"]),
            })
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
    for name in ("report.md", "prompt_samples.md", "turn_absorption.csv", "live.png", "live.json", "bootstrap.json",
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
             f"- recombination: {summary['recombine']}"]
    system = summary.get("system") or {}
    if system.get("openings"):
        lines.append(f"- system channel: {system['n']} proposals, best {system['best']}, "
                     f"{system['from_initial_state']} from the initial marking, "
                     f"max reused prefix {system['prefix_reuse_max']} firings")
        lines.append(f"- opening archive: {system['openings']} retained, best "
                     f"{system['openings_best']}, worst {system['openings_worst']}")
        if "opening_families" in system:
            lines.append(f"- resource opening families: {system['opening_families']}; "
                         f"{system['distinct_branch_groups']}/{system['replay_groups']} replay "
                         f"groups completed multiple distinct branches; "
                         f"{system['decision_credit_proposals']} proposals received local "
                         "decision credit in accepted updates")
        lines.append(f"- evidence: {system['comparisons']} comparisons, "
                     f"{system['comparison_wins']} won, "
                     f"{system['comparison_losses']} lost")
        lines.append(f"- record cuts (firings kept before the rewritten action): "
                     f"{system['record_cuts']}")
    lines.append("")
    if summary["records"]:
        lines.append("Records:")
        for r in summary["records"]:
            lines.append(f"- round {r['round_id']}: {r['old_J']} -> {r['new_J']} "
                         f"({r['source']})")
    else:
        lines.append("No record: the model never beat the seeded best in this run.")
    lines += ["", "`rounds.csv` contains per-round data. See [the run report](report.md) and "
                  "the last round's figure in `live.png`."]
    if os.path.isfile(os.path.join(args.out, "prompt_samples.md")):
        lines.append("[Prompt samples](prompt_samples.md) show one input per stage and wave.")
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"exported {summary['rounds']} rounds to {args.out} "
          f"(updates {summary['updates_run']}, records {len(summary['records'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
