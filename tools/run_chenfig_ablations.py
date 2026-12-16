"""Paired Full RSS and three single-factor ablations on the main-table ChenFig cases."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
INSTANCES = [f"ChenFig5_{str(i) * 2}" for i in range(1, 6)] + [
    f"ChenFig6_{str(i) * 3}" for i in range(1, 5)]
ARMS = ("full", "no_distillation", "no_trajectory_reuse", "no_online_update")
ROUNDS, SLOTS = 48, 16


def command(instance, seed, arm, model, out, *, rounds=ROUNDS, checkpoint_every=0):
    return [
        sys.executable, "-u", "-m", "rss", "--instance", instance,
        "--search-policy", "evolve", "--index-mode", "none", "--model", model,
        "--rounds", str(rounds), "--slots", str(SLOTS), "--seed", str(seed),
        "--sample-batch", "4", "--micro-batch", "4", "--bootstrap-pool", "384",
        "--bootstrap-keep", "48", "--bootstrap-fraction", "0.5",
        "--bootstrap-epochs", "0" if arm == "no_distillation" else "3",
        "--trajectory-reuse", "off" if arm == "no_trajectory_reuse" else "on",
        "--update-every", "0" if arm == "no_online_update" else "1",
        "--checkpoint-every", str(checkpoint_every), "--out", str(out),
    ]


def summarize(run, instance, seed, arm):
    # The denominator includes failed attempts and excludes round-zero bootstrap draws.
    with sqlite3.connect((run / "record.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""
            select round_id, count(*), count(distinct slot),
                   sum(case when terminal='completed' and exact=1 and replay_ok=1
                        and rss_proposed=1 and J is not null then 1 else 0 end),
                   min(case when terminal='completed' and exact=1 and replay_ok=1
                        and rss_proposed=1 then J end)
            from draw where round_id>0 and lane='system'
            group by round_id order by round_id
        """).fetchall()
    if [(r, n, distinct) for r, n, distinct, _, _ in rows] != [
            (r, SLOTS, SLOTS) for r in range(1, ROUNDS + 1)]:
        raise RuntimeError(f"Incomplete online proposal budget in {run}")
    completed = sum(row[3] for row in rows)
    costs = [row[4] for row in rows if row[4] is not None]
    bootstrap = json.loads((run / "bootstrap.json").read_text(encoding="utf-8"))
    return dict(instance=instance, seed=seed, arm=arm, B0=bootstrap["B0"],
                online_best=min(costs, default=None), completed=completed,
                online_proposals=ROUNDS * SLOTS, feasible_rate=completed / (ROUNDS * SLOTS),
                run_dir=str(run))


def write_summary(out):
    records = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted(out.glob("ChenFig*/*/*/result.json"))]
    if records:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=out, delete=False) as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        Path(f.name).replace(out / "comparison.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", nargs="+", choices=INSTANCES, default=["ChenFig6_111"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/chenfig_ablations")
    args = parser.parse_args()
    if any(seed < 0 for seed in args.seeds):
        parser.error("paired runs require explicit nonnegative seeds")
    out = args.out.resolve()
    model = os.environ.get("RSS_MODEL") or "/home/kyle/models/Qwen3-4B-Instruct-2507"
    simulator = Path(os.environ.get("RSS_PN_ROOT", "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL")).resolve()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    instances = list(dict.fromkeys(args.instances))
    out.mkdir(parents=True, exist_ok=True)
    for instance in instances:
        signature = dict(commit=commit, model=model, simulator=str(simulator))
        for suffix in ("init", "matrix"):
            p = simulator / "PNfiles" / f"{instance}_{suffix}.txt"
            signature[suffix] = hashlib.sha256(p.read_bytes()).hexdigest()
        directory = out / instance
        directory.mkdir(exist_ok=True)
        manifest = directory / "inputs.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != signature:
                sys.exit(f"Different inputs or code for {instance}. Select another --out directory.")
        else:
            manifest.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    write_summary(out)
    for seed in dict.fromkeys(args.seeds):
        for instance in instances:
            for arm in dict.fromkeys(args.arms):
                cell = out / instance / f"seed-{seed}" / arm
                cell.mkdir(parents=True, exist_ok=True)
                result = cell / "result.json"
                if result.exists():
                    print(f"Already complete: {cell}", flush=True)
                    continue
                run = Path(tempfile.mkdtemp(prefix="attempt-", dir=cell))
                print(f"Running {instance} seed={seed} arm={arm} in {run}", flush=True)
                subprocess.run(command(instance, seed, arm, model, run), cwd=ROOT, check=True)
                row = summarize(run, instance, seed, arm)
                tmp = result.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, indent=2), encoding="utf-8")
                tmp.replace(result)
                write_summary(out)
    print(f"Results: {out / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
