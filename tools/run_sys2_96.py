"""Run Full RSS on Sys2, largest lot first, with a within-run 48 vs 96 comparison."""
import argparse
from contextlib import closing
import hashlib
import os
from pathlib import Path
import shlex
import sqlite3
from statistics import median
import subprocess
import tempfile
from uuid import uuid4

from collect_results import dump, read
from run_chenfig_ablations import ROOT, ROUNDS, SLOTS, command
from run_table_ablations import SEED, checked_rounds, csv_rows, emit_csv


INSTANCES = tuple(f"ChenFig6_{lot}" for lot in ("444", "333", "222", "111"))
TOTAL = 2 * ROUNDS
ARCHIVE = ROOT / "result/ablation"


def summarize(run, name):
    """Both windows come from the same ledger. Never count the offline graph pass."""
    config = read(run / "record_config.json")
    expected = dict(instance=name, seed=SEED, rounds=TOTAL, slots=SLOTS, search_policy="evolve",
                    bootstrap_pool=384, bootstrap_epochs=3, trajectory_reuse=True, update_every=1)
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Run settings disagree with Full RSS in {run}")
    boot = read(run / "bootstrap.json")["B0"]
    with closing(sqlite3.connect((run / "record.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        draws = db.execute("""
            select round_id, slot, draw_id, json_extract(anchor_json,'$.system.root'),
                   case when terminal='completed' and exact=1 and replay_ok=1 and rss_proposed=1 then J end
            from draw where round_id>0 and lane='system' order by round_id,slot""").fetchall()
        rounds = db.execute("""
            select r.round_id,r.incumbent_after,b.status,r.seconds from round r
            left join block b on b.block_id=r.round_id where r.round_id>0 order by r.round_id""").fetchall()
    if ([r[0] for r in rounds] != list(range(1, TOTAL + 1))
            or any(r[2] not in ("done", "skipped") for r in rounds)
            or len(draws) != TOTAL * SLOTS or any(d[3] not in (0, 1) for d in draws)):
        raise ValueError(f"Incomplete round, update or draw ledger in {run}")

    incumbent = boot
    online = None
    windows = []
    first_quartile = {}
    for offset in (0, ROUNDS):
        batch = [d for d in draws if offset < d[0] <= offset + ROUNDS]
        # Use the same verification and slot checks as the published 48-round table.
        verified = checked_rounds((r - offset, slot, cost) for r, slot, _, _, cost in batch)
        for row in verified:
            cost = row["round_best"]
            if cost is not None:
                online = cost if online is None else min(online, cost)
                incumbent = cost if incumbent is None else min(incumbent, cost)
            if rounds[offset + row["round"] - 1][1] != incumbent:
                raise ValueError(f"Incumbent disagrees with verified proposals in {run}")
        if not offset:
            best48, online48 = incumbent, online
        for fresh in (True, False):
            group = [d for d in batch if d[3] == fresh]
            costs = sorted(d[4] for d in group if d[4] is not None)
            hits = sum(j <= best48 for j in costs) if best48 is not None else None
            p25 = costs[(len(costs) - 1) // 4] if costs else None
            # A record reached by replay can be out of reach for all fresh draws.
            # Fix a second, source-specific comparison before reading the second half.
            threshold = first_quartile.setdefault(fresh, p25)
            fast = sum(j <= threshold for j in costs) if threshold is not None else None
            windows.append(dict(instance=name, start=offset + 1, end=offset + ROUNDS,
                                source="fresh" if fresh else "replay", proposals=len(group),
                                completed=len(costs), best=min(costs, default=None), p25=p25,
                                median=median(costs) if costs else None, at_or_below_48=hits,
                                hit_rate=hits / len(group) if group and hits is not None else None,
                                first_half_p25=threshold, at_or_below_first_p25=fast,
                                fast_rate=fast / len(group) if group and fast is not None else None))

    gain = best48 - incumbent if best48 is not None else None
    winner = next((d for d in draws if d[4] is not None and d[4] == online), None)
    summary = dict(instance=name, B0=boot, online_48=online48, online_96=online,
                   best_48=best48, best_96=incumbent, saved=gain,
                   saved_pct=100 * gain / best48 if best48 else None,
                   first_half_round_seconds=sum(r[3] for r in rounds[:ROUNDS]),
                   second_half_round_seconds=sum(r[3] for r in rounds[ROUNDS:]),
                   first_online_best_round=winner[0] if winner else None,
                   first_online_best_draw=winner[2] if winner else None,
                   first_online_best_source=("fresh" if winner[3] else "replay") if winner else None,
                   run=str(run))
    return summary, windows


def full_command(name, model, run):
    return command(name, SEED, "full", model, run, rounds=TOTAL, checkpoint_every=ROUNDS)


def archived_score(name, inputs):
    if inputs != read(ARCHIVE / "configs.json")["protocol"]["inputs"][name]:
        return None
    return next((row["online_best"] for row in csv_rows(ARCHIVE / "summary.csv")
                 if row["instance"] == name and row["arm"] == "full" and int(row["seed"]) == SEED), None)


def launch(name, area, model, lock_fd):
    # Only resume a checkpoint belonging to this instance and this experiment.
    # Each new RSS process needs an empty output directory, including on resume.
    checkpoints = sorted(area.glob(f"attempt-*/checkpoints/round-{ROUNDS:04d}/checkpoint.json"))
    run = Path(tempfile.mkdtemp(prefix="attempt-", dir=area))
    cmd = full_command(name, model, run)
    if checkpoints:
        cmd.extend(["--resume-from", str(checkpoints[-1].parent)])
    print(shlex.join(cmd), flush=True)
    log = area / (run.name + ".log")
    options = {"pass_fds": (lock_fd,)} if lock_fd is not None else {}
    with log.open("w", encoding="utf-8") as output:
        with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", **options) as proc:
            for line in proc.stdout:
                output.write(line)
                output.flush()
                print(line, end="", flush=True)
        if proc.returncode:
            raise RuntimeError(f"{name} exited with {proc.returncode}. See {log}")
    return run


def campaign(out, model, lock_fd, instances=INSTANCES):
    sim = Path(os.environ["RSS_PN_ROOT"])
    if not Path(model).is_dir() or not (sim / "LlamawithLora").is_dir():
        raise ValueError("Check RSS_MODEL and RSS_PN_ROOT before starting the GPU queue")
    inputs = {}
    for name in instances:
        inputs[name] = {}
        for kind in ("init", "matrix"):
            path = sim / "PNfiles" / f"{name}_{kind}.txt"
            inputs[name][kind] = hashlib.sha256(path.read_bytes()).hexdigest()
    tree = subprocess.check_output(["git", "rev-parse", "HEAD:rss"], cwd=ROOT, text=True).strip()
    protocol = dict(rss_tree=tree, model=model, simulator=str(sim), inputs=inputs,
                    rounds=TOTAL, slots=SLOTS, seed=SEED, order=list(instances))
    manifest = out / "protocol.json"
    if manifest.exists() and read(manifest) != protocol:
        raise ValueError("Inputs or settings changed. Use a different --out directory.")
    dump(manifest, protocol)
    summaries, windows = [], []
    for name in instances:
        area = out / name
        area.mkdir(exist_ok=True)
        # A final snapshot is published atomically after the last update. A crash
        # in post-run plotting should not cause another 48 rounds of training.
        finished = sorted(area.glob(f"attempt-*/checkpoints/round-{TOTAL:04d}/checkpoint.json"))
        run = finished[0].parents[2] if finished else launch(name, area, model, lock_fd)
        summary, halves = summarize(run, name)
        # Only read the archived comparison after the live ledger is complete.
        summary["archived_online_48"] = archived_score(name, inputs[name])
        summaries.append(summary)
        windows.extend(halves)
        emit_csv(out / "by_half.csv", windows)
        emit_csv(out / "summary.csv", summaries)
        print(f"{name} verified: 48 -> 96 = {summary['best_48']} -> {summary['best_96']}, "
              f"saved {summary['saved']}. See {out / 'summary.csv'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=INSTANCES, help="run just the specified Sys2 instance")
    parser.add_argument("--from-scratch", action="store_true",
                        help="start a new campaign in an isolated directory, or require an empty --out")
    parser.add_argument("--out", type=Path, help="campaign directory under which to write logs and runs")
    parser.add_argument("--dry-run", action="store_true", help="print the selected launch commands and exit")
    args = parser.parse_args(argv)
    instances = (args.only,) if args.only else INSTANCES
    stem = "sys2_96_s1" + (f"-{args.only}" if args.only else "")
    if args.from_scratch:
        stem += "-" + uuid4().hex[:12]
    out = (args.out or ROOT / "runs" / stem).resolve()
    if args.from_scratch and out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"--from-scratch needs an empty or new directory. Existing output left intact at {out}")
    model = str(Path(os.environ.get("RSS_MODEL") or "/home/kyle/models/Qwen3-4B-Instruct-2507").resolve())
    os.environ["RSS_PN_ROOT"] = str(Path(os.environ.get("RSS_PN_ROOT") or
                                         "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL").resolve())
    if args.dry_run:
        for name in instances:
            print(shlex.join(full_command(name, model, out / name / "attempt-example")))
        return
    print(f"Campaign directory: {out}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also prevents two fresh launches from claiming the same --out.
    with (out / "queue.lock").open("x" if args.from_scratch else "a") as lock:
        lock_fd = None
        if os.name == "posix":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_fd = lock.fileno()
        campaign(out, model, lock_fd, instances)


if __name__ == "__main__":
    main()
