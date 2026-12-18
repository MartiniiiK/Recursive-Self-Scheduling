"""Run Full RSS on Sys2 and compare the two halves of each run."""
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
ROUND_COUNTS = (ROUNDS, 2 * ROUNDS)
ARCHIVE = ROOT / "result/ablation"


def summarize(run, name, total=None):
    """Both windows come from the same ledger. Never count the offline graph pass."""
    config = read(run / "record_config.json")
    if total is None:
        total = config["rounds"]
    if total not in ROUND_COUNTS:
        raise ValueError(f"Unsupported round count {total} in {run}")
    half = total // 2
    expected = dict(instance=name, seed=SEED, rounds=total, slots=SLOTS, search_policy="evolve",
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
    if ([r[0] for r in rounds] != list(range(1, total + 1))
            or any(r[2] not in ("done", "skipped") for r in rounds)
            or len(draws) != total * SLOTS or any(d[3] not in (0, 1) for d in draws)):
        raise ValueError(f"Incomplete round, update or draw ledger in {run}")

    # The shared table validator consumes blocks of 48 rounds. The comparison
    # windows are independent of this validation block size.
    verified = []
    for offset in range(0, total, ROUNDS):
        verified.extend(checked_rounds(
            (r - offset, slot, cost) for r, slot, _, _, cost in draws if offset < r <= offset + ROUNDS))
    incumbent = boot
    online = None
    windows = []
    first_quartile = {}
    for offset in (0, half):
        batch = [d for d in draws if offset < d[0] <= offset + half]
        for index, row in enumerate(verified[offset:offset + half], start=offset):
            cost = row["round_best"]
            if cost is not None:
                online = cost if online is None else min(online, cost)
                incumbent = cost if incumbent is None else min(incumbent, cost)
            if rounds[index][1] != incumbent:
                raise ValueError(f"Incumbent disagrees with verified proposals in {run}")
        if not offset:
            midpoint_best, midpoint_online = incumbent, online
        for fresh in (True, False):
            group = [d for d in batch if d[3] == fresh]
            costs = sorted(d[4] for d in group if d[4] is not None)
            hits = sum(j <= midpoint_best for j in costs) if midpoint_best is not None else None
            p25 = costs[(len(costs) - 1) // 4] if costs else None
            # A record reached by replay can be out of reach for all fresh draws.
            # Fix a second, source-specific comparison before reading the second half.
            threshold = first_quartile.setdefault(fresh, p25)
            fast = sum(j <= threshold for j in costs) if threshold is not None else None
            windows.append(dict(instance=name, start=offset + 1, end=offset + half,
                                source="fresh" if fresh else "replay", proposals=len(group),
                                completed=len(costs), best=min(costs, default=None), p25=p25,
                                median=median(costs) if costs else None, **{f"at_or_below_{half}": hits},
                                hit_rate=hits / len(group) if group and hits is not None else None,
                                first_half_p25=threshold, at_or_below_first_p25=fast,
                                fast_rate=fast / len(group) if group and fast is not None else None))

    gain = midpoint_best - incumbent if midpoint_best is not None else None
    winner = next((d for d in draws if d[4] is not None and d[4] == online), None)
    summary = dict(instance=name, B0=boot,
                   **{f"online_{half}": midpoint_online, f"online_{total}": online,
                      f"best_{half}": midpoint_best, f"best_{total}": incumbent},
                   saved=gain, saved_pct=100 * gain / midpoint_best if midpoint_best else None,
                   first_half_round_seconds=sum(r[3] for r in rounds[:half]),
                   second_half_round_seconds=sum(r[3] for r in rounds[half:]),
                   first_online_best_round=winner[0] if winner else None,
                   first_online_best_draw=winner[2] if winner else None,
                   first_online_best_source=("fresh" if winner[3] else "replay") if winner else None,
                   run=str(run))
    return summary, windows


def full_command(name, model, run, total=ROUNDS):
    return command(name, SEED, "full", model, run, rounds=total, checkpoint_every=total // 2)


def archived_score(name, inputs):
    if inputs != read(ARCHIVE / "configs.json")["protocol"]["inputs"][name]:
        return None
    return next((row["online_best"] for row in csv_rows(ARCHIVE / "summary.csv")
                 if row["instance"] == name and row["arm"] == "full" and int(row["seed"]) == SEED), None)


def launch(name, area, model, lock_fd, total):
    # Only resume a checkpoint belonging to this instance and this experiment.
    # Each new RSS process needs an empty output directory, including on resume.
    checkpoints = sorted(area.glob(f"attempt-*/checkpoints/round-{total // 2:04d}/checkpoint.json"))
    run = Path(tempfile.mkdtemp(prefix="attempt-", dir=area))
    cmd = full_command(name, model, run, total)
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


def campaign(out, model, lock_fd, instances, total):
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
                    rounds=total, slots=SLOTS, seed=SEED, order=list(instances))
    manifest = out / "protocol.json"
    if manifest.exists() and read(manifest) != protocol:
        raise ValueError("Inputs or settings changed. Use a different --out directory.")
    dump(manifest, protocol)
    summaries, windows = [], []
    for name in instances:
        area = out / name
        area.mkdir(exist_ok=True)
        # A final snapshot is published atomically after the last update. A crash
        # in post-run plotting should not cause another run of the second half.
        finished = sorted(area.glob(f"attempt-*/checkpoints/round-{total:04d}/checkpoint.json"))
        run = finished[0].parents[2] if finished else launch(name, area, model, lock_fd, total)
        summary, halves = summarize(run, name, total)
        # Only read the archived comparison after the live ledger is complete.
        summary["archived_online_48"] = archived_score(name, inputs[name])
        summaries.append(summary)
        windows.extend(halves)
        emit_csv(out / "by_half.csv", windows)
        emit_csv(out / "summary.csv", summaries)
        half = total // 2
        print(f"{name} verified: {half} -> {total} = {summary[f'best_{half}']} -> {summary[f'best_{total}']}, "
              f"saved {summary['saved']}. See {out / 'summary.csv'}", flush=True)


def main(argv=None, *, default_rounds=ROUNDS):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, choices=ROUND_COUNTS, default=default_rounds,
                        help="online rounds per instance (default %(default)s)")
    parser.add_argument("--only", choices=INSTANCES, help="run just the specified Sys2 instance")
    parser.add_argument("--from-scratch", action="store_true",
                        help="start a new campaign in an isolated directory, or require an empty --out")
    parser.add_argument("--out", type=Path, help="campaign directory under which to write logs and runs")
    parser.add_argument("--dry-run", action="store_true", help="print the selected launch commands and exit")
    args = parser.parse_args(argv)
    instances = (args.only,) if args.only else INSTANCES
    stem = f"sys2_{args.rounds}_s{SEED}" + (f"-{args.only}" if args.only else "")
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
            print(shlex.join(full_command(name, model, out / name / "attempt-example", args.rounds)))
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
        campaign(out, model, lock_fd, instances, args.rounds)


if __name__ == "__main__":
    main()
