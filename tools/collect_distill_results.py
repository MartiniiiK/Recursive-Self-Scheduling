"""Collect distillation evaluations into a per-instance CSV.

    python tools/collect_distill_results.py --stamps d001_topk_s1 d003_half_s1 d002_div_s1 \
        --out distill/distill_results_s1.csv --wait

Waiting mode polls until every requested stamp has both `eval.json` and
`base_eval.json`, so it can be started now and fires by itself when the runs end.

Rows are per instance, and every row carries its system and lot size, because the
instance is exactly one (system, lot size) pair and no makespan may be pooled across
them.  Two numbers per instance are written side by side: `base_J_best` from the
foundation model and `distilled_J_best` from the distilled adapter, plus their
difference.  `J_median` is included as well since a best-of-draws number is a tail
statistic and can move while the median does not.

The CSV holds no averages.  Averages hide which instance moved, and with draws this
small the per-instance row is the only unit that can be checked afterwards.  The
per-system and per-lot-size rollups are written to a second file, computed from the
per-instance rows rather than from already-averaged numbers.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Tuple


def split_name(name: str) -> Tuple[str, str]:
    system, _, lot = name.rpartition("_")
    return (system or name), (lot or "-")


def load(path: str) -> Dict[str, dict]:
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return json.load(fh)


def ready(stamp: str) -> bool:
    d = os.path.join("distill", stamp)
    return (os.path.exists(os.path.join(d, "eval.json"))
            and os.path.exists(os.path.join(d, "base_eval.json")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamps", nargs="+", required=True)
    ap.add_argument("--out", default="distill/distill_results.csv")
    ap.add_argument("--wait", action="store_true",
                    help="poll until every stamp has finished evaluating")
    ap.add_argument("--poll", type=int, default=60, help="seconds between polls")
    ap.add_argument("--timeout", type=int, default=6 * 3600)
    args = ap.parse_args()

    if args.wait:
        t0 = time.time()
        while True:
            missing = [s for s in args.stamps if not ready(s)]
            if not missing:
                break
            if time.time() - t0 > args.timeout:
                print(f"timeout after {args.timeout}s; still missing {missing}",
                      flush=True)
                break
            print(f"[wait] {time.strftime('%H:%M:%S')} pending {missing}", flush=True)
            time.sleep(args.poll)

    rows: List[dict] = []
    for stamp in args.stamps:
        d = os.path.join("distill", stamp)
        ev = load(os.path.join(d, "eval.json"))
        base = load(os.path.join(d, "base_eval.json"))
        if not ev:
            print(f"[skip] {stamp}: no eval.json", flush=True)
            continue
        for inst in sorted(ev):
            system, lot = split_name(inst)
            e = ev[inst]
            b = base.get(inst, {})
            jb, jm = e.get("J_best"), e.get("J_median")
            bb, bm = b.get("J_best"), b.get("J_median")
            rows.append({
                "arm": stamp,
                "system": system,
                "lotsize": lot,
                "instance": inst,
                "base_J_best": bb,
                "distilled_J_best": jb,
                "delta_J_best": (None if (jb is None or bb is None) else jb - bb),
                "base_J_median": bm,
                "distilled_J_median": jm,
                "delta_J_median": (None if (jm is None or bm is None) else jm - bm),
                "valid_rate": e.get("valid_rate"),
                "completed": e.get("completed"),
                "draws": e.get("draws"),
                "base_draws": b.get("draws"),
            })

    if not rows:
        raise SystemExit("nothing to write: no evaluation finished yet")

    cols = ["arm", "system", "lotsize", "instance", "base_J_best", "distilled_J_best",
            "delta_J_best", "base_J_median", "distilled_J_median", "delta_J_median",
            "valid_rate", "completed", "draws", "base_draws"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["arm"], x["system"], x["lotsize"])):
            w.writerow(r)
    print(f"wrote {args.out} ({len(rows)} rows)", flush=True)

    # --- per-system and per-lot-size rollups, from the per-instance rows
    by_sys: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    by_lot: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for r in rows:
        if r["delta_J_best"] is None:
            continue
        by_sys[(r["arm"], r["system"])].append(r["delta_J_best"])
        by_lot[(r["arm"], r["lotsize"])].append(r["delta_J_best"])

    roll = os.path.splitext(args.out)[0] + "_by_system.csv"
    with open(roll, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "system", "n_instances", "mean_delta_J_best",
                    "better", "worse", "tie"])
        for (arm, system) in sorted(by_sys):
            v = by_sys[(arm, system)]
            w.writerow([arm, system, len(v), round(sum(v) / len(v), 3),
                        sum(1 for x in v if x < 0), sum(1 for x in v if x > 0),
                        sum(1 for x in v if x == 0)])
    print(f"wrote {roll}", flush=True)

    roll2 = os.path.splitext(args.out)[0] + "_by_lotsize.csv"
    with open(roll2, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "lotsize", "n_instances", "mean_delta_J_best"])
        for (arm, lot) in sorted(by_lot):
            v = by_lot[(arm, lot)]
            w.writerow([arm, lot, len(v), round(sum(v) / len(v), 3)])
    print(f"wrote {roll2}", flush=True)

    # --- console summary, counts only, no pooled makespan
    for stamp in args.stamps:
        sub = [r for r in rows if r["arm"] == stamp and r["delta_J_best"] is not None]
        if not sub:
            continue
        better = sum(1 for r in sub if r["delta_J_best"] < 0)
        worse = sum(1 for r in sub if r["delta_J_best"] > 0)
        tie = len(sub) - better - worse
        print(f"{stamp}: n={len(sub)} better={better} worse={worse} tie={tie}",
              flush=True)


if __name__ == "__main__":
    main()
