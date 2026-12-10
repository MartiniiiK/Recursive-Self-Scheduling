"""Remote job queue for existing Huang RSS results, target baselines and the ChenFig6 pilot."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.target_baseline import digest, store
from tools.handoff_sources import archived_checkpoint, configure
from tools.handoff_tables import STAGES, snapshot
from tools.main_table_classical import BLOCKING_HUANG as HUANG, INSTANCES

PILOT = "ChenFig6_111"
ARMS = {"full": "Full RSS", "no_distillation": "w/o Self-Distillation",
        "no_trajectory_reuse": "w/o Trajectory Reuse", "no_online_update": "w/o Policy Update"}


def pilot_table(records, dest):
    rows = {arm: {} for arm in ARMS}
    for r in records:
        if r["instance"] == PILOT and r["arm"] in rows:
            seed = int(r["seed"])
            if seed in rows[r["arm"]] or int(r["online_proposals"]) != 768:
                raise ValueError("Duplicate seed or incomplete online budget")
            rows[r["arm"]][seed] = r
    lines = []
    for arm, seeds in rows.items():
        if set(seeds) != {1}:
            raise ValueError(f"Incomplete pilot: {arm}")
        costs = [float(r["online_best"]) for r in seeds.values() if r["online_best"]]
        cost = f"{statistics.mean(costs):.1f}" if costs else r"\textemdash"
        rate = sum(int(r["completed"]) for r in seeds.values()) * 100 / 768
        lines.append(f"    {ARMS[arm]} & {cost} & {rate:.1f}" + r" \\")
    dest.write_text("\n".join([
        r"\begin{table}[t]", r"  \centering\small",
        r"  \caption{Ablations on ChenFig6 (1, 1, 1) with seed 1. "
        r"Best online makespan of the run; a dash indicates an unsolved run. "
        r"Feasible proposals are pooled over 768 online attempts.}",
        r"  \label{tab:chenfig6_111_ablation}", r"  \begin{tabular}{lrr}", r"    \toprule",
        r"    Variant & Makespan $\downarrow$ & Feasible (\%) $\uparrow$ \\", r"    \midrule",
        *lines, r"    \bottomrule", r"  \end{tabular}", r"\end{table}", "" ]), encoding="utf-8")


def progress(work, message):
    line = time.strftime("%Y-%m-%d %H:%M:%S %z") + " " + message
    print(line, flush=True)
    with (work / "progress.log").open("a", encoding="utf-8") as f:
        print(line, file=f)


def tail(path):
    if not path.exists() or not path.stat().st_size:
        return "waiting for output"
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size-2000))
        lines = f.read().decode("utf-8", "replace").strip().splitlines()
    return lines[-1][-220:] if lines else "waiting for output"


def job(cmd, work, directory, label, *, pass_fds=()):
    directory.mkdir(parents=True, exist_ok=True)
    progress(work, f"Starting {label} in {directory}")
    with (directory / "process.log").open("ab") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, pass_fds=pass_fds)
        while True:
            try:
                code = proc.wait(timeout=60)
                break
            except subprocess.TimeoutExpired:
                progress(work, f"{label}: {tail(directory / 'process.log')}")
    if code:
        raise RuntimeError(f"{label} exit={code}; {directory / 'process.log'}: {tail(directory/'process.log')}")


def wait_existing(loc, work):
    if not loc.is_dir():
        raise ValueError(f"Existing Huang run directory missing: {loc}")
    reference = json.loads((ROOT / "benchmarks" / "Huang2012Fig1RevisedBlocking" /
                            "pdr_reference.json").read_text())
    from rss.baselines.classical import verify
    from rss.core.sim import PN
    for name in HUANG:
        pn = PN(name)
        for row in reference[name].values():
            verify(pn, row["actions"], row["outcome"], row["makespan"])
    last = None
    last_notice = time.monotonic()
    while True:
        csv_path = loc / "comparison.csv"
        rows = []
        if csv_path.is_file():
            with csv_path.open(newline="", encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if r.get("result")]
        done = {r["instance"] for r in rows}
        if not done.issubset(HUANG) or len(rows) != len(done):
            raise ValueError("Wrong Huang results directory or duplicate instance")
        for r in rows:
            for rule, ref in reference[r["instance"]].items():
                val = r[rule]
                if (ref["makespan"] is None and val != "deadlock") or (
                        ref["makespan"] is not None and float(val) != ref["makespan"]):
                    raise ValueError(f"PDR mismatch for {r['instance']} {rule}")
            live = json.loads((loc / r["instance"] / "live.json").read_text())
            best = min(v["makespan"] for v in reference[r["instance"]].values() if v["makespan"] is not None)
            rss = float(r["rss_best"]) if r["rss_best"] else None
            verdict = "no_feasible_rss" if rss is None else "win" if rss < best else "tie" if rss == best else "loss"
            if (live["rounds"] != 48 or live["rss_best"] != rss or float(r["best_pdr"]) != best
                    or r["result"] != verdict):
                raise ValueError(f"Inconsistent final RSS/PDR record for {r['instance']}")
        status = []
        for n in HUANG:
            live = loc / n / "live.json"
            try:
                rounds = json.loads(live.read_text())["rounds"]
            except (FileNotFoundError, json.JSONDecodeError):
                rounds = "?"
            status.append(f"{n[-4:]}={'done' if n in done else str(rounds)+'/48'}")
        if status != last:
            progress(work, "Existing Huang RSS: " + ", ".join(status))
            last = status
            last_notice = time.monotonic()
        elif time.monotonic() - last_notice >= 1800:
            progress(work, "No new Huang round visible for 30 minutes; check original job log/process. "
                     "Observer remains read-only.")
            last_notice = time.monotonic()
        if len(done) == 4:
            store(work / "existing_huang.json", rows)
            return
        time.sleep(60)


def attempt_dir(cell, name, tag):
    """Name each run after its cell so the tree is readable without lookups."""
    stamp = time.strftime("%Y%m%d-%H%M")
    return Path(tempfile.mkdtemp(prefix=f"attempt-{name}-{tag}-{stamp}-", dir=cell))


def learned(name, method, work, *, pass_fds=()):
    archives = configure(method, work)
    cell = work / "baselines" / name / method
    cell.mkdir(parents=True, exist_ok=True)
    # Resume from a published final checkpoint or complete greedy trace. A partial
    # training run has no final weights and stays on disk for diagnosis.
    attempts = sorted(cell.glob("attempt-*"), key=lambda p:p.stat().st_mtime, reverse=True)
    if method == "p3o":
        checkpoint = Path(os.environ["P3O_CHECKPOINT"]).resolve()
        pin = work / "p3o_checkpoint.json"
        sha = digest(checkpoint)
        if not pin.exists():
            store(pin, {"sha256": sha})
        if sha != json.loads(pin.read_text())["sha256"]:
            raise ValueError("The archived P3O checkpoint changed during the queue")
        run = next((p for p in attempts if (p / "greedy.json").is_file()), None)
    else:
        checkpoints = [p for p in attempts if (p / "model_ep5000.pth").is_file()]
        run = next((p for p in checkpoints if (p / "result.json").is_file()),
                   next(iter(checkpoints), None))
    if run is None:
        run = attempt_dir(cell, name, f"{method}-s42")
    if method != "p3o":
        checkpoint = run / "model_ep5000.pth"
        if not checkpoint.exists() and archives:
            inputs = Path(os.environ["RSS_PN_ROOT"])/"PNfiles"
            expected = dict(method=method, instance=name, episodes=5000, seed=42,
                            initialization="random", train_mode="single_instance", action_mask="enabled",
                            pn_sha256={k:digest(inputs/f"{name}_{k}.txt") for k in ("init","matrix")})
            src = archived_checkpoint(archives, expected)
            if src:
                tmp = checkpoint.with_suffix(".tmp")
                shutil.copyfile(src, tmp)
                store(run/"checkpoint_source.json", {"file":str(src), "sha256":digest(tmp)})
                tmp.replace(checkpoint)
            else:
                progress(work, f"{name} {method}: no matching target checkpoint in {archives}; training from scratch")
    cmd = [sys.executable, "-u", str(ROOT / "tools/target_baseline.py")]
    args = [method, name, str(run), "--episodes", "5000", "--seed", "42"]
    for stage, file in [("train", "model_ep5000.pth"), ("eval", "greedy.json"), ("verify", "result.json")]:
        if method == "p3o" and stage == "train":
            continue
        if not (run / file).exists():
            job(cmd+[stage]+args, work, run, f"{name} {method} {stage}", pass_fds=pass_fds)
    row = json.loads((run / "result.json").read_text())
    pn_files = Path(os.environ["RSS_PN_ROOT"]) / "PNfiles"
    hashes = {k: digest(pn_files / f"{name}_{k}.txt") for k in ("init", "matrix")}
    if (not row["replay_verified"] or row["instance"] != name or row["method"] != method
            or row["seed"] != 42 or row["episodes"] != 5000 or row["pn_sha256"] != hashes
            or row["checkpoint_sha256"] != digest(checkpoint)):
        raise ValueError(f"Invalid verified result in {run}")
    return row, run


def race(name, work):
    configure("race", work)
    cell = work / "baselines" / name / "race"
    cell.mkdir(parents=True, exist_ok=True)
    result = next(cell.glob("attempt-*/output/race.json"), None)
    if result is None:
        run = attempt_dir(cell, name, "race-s7")
        entry = Path(os.environ["RACE_REPRO"]) / "run_pn.py"
        job([sys.executable, "-u", str(entry), "race", "--instance", name,
             "--rss-root", str(ROOT), "--pn-files", str(Path(os.environ["RSS_PN_ROOT"])/"PNfiles"),
             "--action-mask", "enabled", "--seed", "7", "--trace", "--race-sync-interval", "8",
             "--model-dir", os.environ["RSS_MODEL"], "--output", str(run / "output")],
            work, run, f"{name} RACE")
        result = run / "output/race.json"
    row = json.loads(result.read_text())
    inputs = Path(os.environ["RSS_PN_ROOT"])/"PNfiles"
    if (not row["replay_verified"] or row["instance"] != name or row["action_mask"] != "enabled"
            or row["method"] != "race" or row["seed"] != 7 or row["backend"] != "transformers"
            or row["pn_sha256"] != {k:digest(inputs/f"{name}_{k}.txt") for k in ("init","matrix")}):
        raise ValueError(f"Invalid RACE record: {result}")
    return row, result.parent


def huang_report(work):
    from rss.baselines.classical import shortest_schedule, verify
    from rss.core.sim import PN
    prior = json.loads((work / "existing_huang.json").read_text())
    known = {r["instance"]:r for r in prior}
    all_results = work / "baseline_results.json"
    baselines = {(r["instance"],r["method"]):r for r in json.loads(all_results.read_text())} if all_results.exists() else {}
    lines = ["| Lot | Opt (600 s) | FIFO | SPT | LPT | DAN | IDDQN | PPO-OC | HMPSAC | P3O | RACE | RSS |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in HUANG:
        path = work / f"opt_{name}.json"
        if not path.exists():
            progress(work, f"{name} Opt: 600-second certification budget")
            pn = PN(name)
            opt = shortest_schedule(pn, max_seconds=600)
            if opt["status"] == "optimal":
                verify(pn, opt["optimal_actions"], "completed", opt["optimum"])
            store(path, opt)
        opt = json.loads(path.read_text())
        original = known[name]
        cells = [name[-4:], opt["optimum"] if opt["optimum"] is not None else opt["status"],
                 *(original[m] for m in ("FIFO","SPT","LPT"))]
        for method in ("dan","iddqn","ppo-oc","hmpsac","p3o","race"):
            r = baselines.get((name, method))
            cells.append("pending" if r is None else (r["makespan"] if r["makespan"] is not None else r["status"]))
        cells.append(original["rss_best"] or "no feasible online proposal")
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    (work/"huang_results.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def export_stage(work, stage, names, huang_run):
    """Export a stage once. A delivered stage keeps the package that was pushed."""
    receipt = work / "published" / (stage + ".json")
    if receipt.is_file() and (work / "outbox" / stage).is_dir():
        commit = json.loads(receipt.read_text()).get("commit")
        progress(work, f"Stage {stage} already delivered as {commit}; keeping its verified export")
        return
    snapshot(work, stage, names, huang_run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--huang-run", type=Path, required=True, help="existing four-case RSS batch directory")
    parser.add_argument("--work", type=Path, default=ROOT / "runs/target_handoff")
    args = parser.parse_args()
    work = args.work.resolve()
    if args.huang_run.resolve() in (work, *work.parents):
        parser.error("the work directory must be outside the existing Huang run")
    work.mkdir(parents=True, exist_ok=True)
    import fcntl  # Ubuntu GPU host; freed by the OS on exit
    lock = (work / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        signature = dict(huang_run=str(args.huang_run.resolve()),
                         rss_revision=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip())
        manifest = work / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != signature:
            raise ValueError("Working directory belongs to another code revision or Huang run")
        store(manifest, signature)
        wait_existing(args.huang_run.resolve(), work)
        export_stage(work, STAGES[0], HUANG, args.huang_run)
        progress(work, f"Verified stage ready for publication: {STAGES[0]}")
        pilot = work / "pilot"
        job([sys.executable, "-u", str(ROOT / "tools/run_chenfig_ablations.py"),
             "--instances", PILOT, "--seeds", "1", "--out", str(pilot)],
            work, pilot, "ChenFig6_111 ablations")
        with (pilot / "comparison.csv").open() as f:
            pilot_table(csv.DictReader(f), work / "chenfig6_111.tex")
        export_stage(work, STAGES[1], [PILOT], args.huang_run)
        progress(work, "Pilot ready: chenfig6_111.tex; ablation scope closed pending author decision.")
        huang_report(work)
        summary = work / "baseline_results.json"
        results = {(r["instance"],r["method"]):r for r in json.loads(summary.read_text())
                   if r["instance"] in INSTANCES} if summary.exists() else {}
        for name in sorted(INSTANCES, key=lambda name: name not in HUANG):
            methods = ("dan","iddqn","ppo-oc","hmpsac","p3o","race") if name in HUANG else ("dan","iddqn","ppo-oc")
            for method in methods:
                row, source = race(name,work) if method == "race" else learned(name,method,work)
                results[name,method] = dict(instance=name, method=method, status=row["outcome"],
                                            makespan=row["makespan"], directory=str(source))
                store(summary, list(results.values()))
                if name in HUANG:
                    huang_report(work)
                progress(work, f"{name} {method}: {row['outcome']} {row['makespan']}")
            if name == HUANG[-1]:
                export_stage(work, STAGES[2], HUANG, args.huang_run)
                progress(work, f"Verified stage ready for publication: {STAGES[2]}")
        export_stage(work, STAGES[3], [n for n in INSTANCES if n not in HUANG], args.huang_run)
        progress(work, f"Completed {len(results)} baseline cells. See huang_results.md, baseline_results.json and chenfig6_111.tex.")
    except Exception as err:
        progress(work, f"BLOCKED: {err}")
        raise


if __name__ == "__main__":
    main()
