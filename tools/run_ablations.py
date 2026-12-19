"""Run the paired 96-round RSS ablations or collect a previously recorded queue."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.main_table_classical import INSTANCES
from rss.evolve.ablations import ARMS

ROUNDS, SLOTS = 96, 16
# Settings not covered by the ledger/arm validation. Check the reference *before*
# allocating the GPU queue, including resumes that reuse a previous --rss-root.
PAIRED_DEFAULTS = dict(
    temperature=0.9, sample_batch=4, micro_batch=4, token_budget=2600, segment_cap=8,
    max_segments=24, max_choices=32, mask_mode="physical", profile="agent_proposal_v2",
    protocol="agent_proposal/v2.2", subgroup_size=2, lr=5e-5, sft_lr=2e-4, kl_coef=0.02,
    kl_ref="record", kl_mode="on_policy", clip=0.2, denom_mode="behaviour",
    target_kl_per_token=0.01, max_shrinks=2, fb_window=4, replay_page=8,
    replay_budget_cap=8, replay_max_reuse=4, replay_node_budget=20000,
    replay_allow_cross_prefix=True, intention="off")


def command(instance, seed, arm, model, out, checkpoint_every=48, checkpoint=None):
    cmd = [
        sys.executable, "-u", "-m", "rss", "--instance", instance,
        "--ablation", arm, "--search-policy", "evolve", "--index-mode", "none",
        "--model", str(model), "--rounds", str(ROUNDS), "--slots", str(SLOTS),
        "--seed", str(seed), "--sample-batch", "4", "--micro-batch", "4",
        "--bootstrap-pool", "384", "--bootstrap-keep", "48", "--bootstrap-fraction", "0.5",
        "--bootstrap-epochs", "0" if arm == "no_sd" else "5", "--update-every", "1",
        "--checkpoint-every", str(checkpoint_every), "--out", str(out),
    ]
    if checkpoint:
        cmd.extend(["--resume-from", str(checkpoint)])
    return cmd


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(out, manifest):
    temp = out / (".manifest-" + uuid4().hex)
    temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temp.replace(out / "manifest.json")


def _check(run, instance, seed, arm):
    from tools.ablation_metrics import check_run
    return check_run(run, instance, seed, arm, rounds=ROUNDS, draws=SLOTS)


def external_runs(root, pairs):
    """Read original RSS runs in place. Never rank multiple replicates by their scores."""
    found = {key: [] for key in pairs}
    problems = []
    for path in sorted(root.rglob("record_config.json")):
        try:
            cfg = _read(path)
        except (OSError, ValueError) as exc:
            problems.append(f"{path}: {exc}")
            continue
        key = cfg.get("instance"), cfg.get("seed")
        if key not in found or cfg.get("ablation", "rss") != "rss":
            continue
        issues = _check(path.parent, *key, "rss")
        if issues:
            problems.append(f"{path.parent}: {issues}")
        else:
            found[key].append(path.parent.resolve())
    bad = {key: runs for key, runs in found.items() if len(runs) != 1}
    if bad:
        raise ValueError(f"Expected exactly one compatible RSS run per pair: {bad}. "
                         f"Rejected candidates: {problems[:5]}")
    return {key: paths[0] for key, paths in found.items()}


def _key(row):
    return row["instance"], row["seed"], row["arm"]


def _register(args, manifest):
    """Keep the original queue on resume, including any externally supplied RSS rows."""
    runs = manifest["runs"]
    existing = {_key(row): row for row in runs}
    if len(existing) != len(runs):
        raise ValueError("Duplicate queue entries")
    if any(name not in INSTANCES or arm not in ARMS or not isinstance(seed, int)
           for name, seed, arm in existing):
        raise ValueError("Invalid queue entries")
    names = args.instances or list(dict.fromkeys(k[0] for k in existing)) or INSTANCES
    seeds = args.seeds or list(dict.fromkeys(k[1] for k in existing)) or [1]
    pairs = list(dict.fromkeys((i, s) for s in seeds for i in names))
    if existing and not args.instances and not args.seeds:
        pairs = list(dict.fromkeys(k[:2] for k in existing))
    external = external_runs(args.rss_root, pairs) if args.rss_root else {}
    if args.collect_only:
        arms = []
    elif args.arms:
        arms = args.arms
    elif existing:
        arms = None  # Iterate only the registered cells, even for a sparse queue.
    else:
        arms = ARMS[1:]
    selected = []
    for pair in pairs:
        choices = arms if arms is not None else ([k[2] for k in existing if k[:2] == pair] or ARMS[1:])
        for arm in dict.fromkeys((["rss"] if external else []) + list(choices)):
            key = (*pair, arm)
            row = existing.get(key)
            reference = external.get(pair) if arm == "rss" else None
            if row and reference and Path(row["run_dir"]) != reference:
                raise ValueError(f"Refusing to replace the registered RSS run for {pair}")
            if not row:
                directory = reference or args.out / pair[0] / f"s{pair[1]}" / arm
                row = dict(instance=pair[0], seed=pair[1], arm=arm, run_dir=str(directory),
                           source="external" if reference else "queue",
                           status="complete" if reference else "planned")
                runs.append(row)
            if row["source"] == "queue":
                selected.append(row)
    return selected


def _inputs(model, simulator, names):
    if not model.is_dir() or not (simulator / "LlamawithLora").is_dir():
        raise ValueError("Check RSS_MODEL and RSS_PN_ROOT before launching the queue")
    tree = hashlib.sha256()
    for src in sorted((ROOT / "rss").rglob("*.py")):
        tree.update(src.relative_to(ROOT).as_posix().encode())
        tree.update(hashlib.sha256(src.read_bytes()).digest())
    return dict(model=str(model), simulator=str(simulator), rss_sha256=tree.hexdigest(),
                pn_sha256={name: {part: hashlib.sha256(
                    (simulator / "PNfiles" / f"{name}_{part}.txt").read_bytes()).hexdigest()
                    for part in ("matrix", "init")} for name in sorted(names)})


def _validate_references(args, manifest, model):
    expected = dict(PAIRED_DEFAULTS, model=str(model))
    for ref in manifest["runs"]:
        if ref["source"] != "external":
            continue
        run = Path(ref["run_dir"])
        cfg = _read(run / "record_config.json")
        issues = [f"{k}={cfg.get(k)!r} expected {v!r}" for k, v in expected.items()
                  if cfg.get(k) != v]
        if not args.rss_root:  # Newly imported candidates already passed check_run.
            issues += _check(run, *_key(ref))
        if issues:
            raise ValueError(f"Incompatible RSS reference {run}: {issues}")


def _checkpoint(row, model):
    from rss.evolve.checkpoint import checkpoint_manifest
    # A previous continuation may have failed before it reached its first checkpoint.
    for attempt in [row["run_dir"], *reversed(row.get("previous", []))]:
        for path in sorted((Path(attempt) / "checkpoints").glob("round-*/checkpoint.json"),
                           reverse=True):
            if not path.resolve().is_relative_to(Path(attempt)):
                raise ValueError(f"Untrusted checkpoint path: {path}")
            saved = checkpoint_manifest(path.parent)
            cfg = saved["config"]
            expected = dict(instance=row["instance"], seed=row["seed"], ablation=row["arm"],
                            rounds=ROUNDS, slots=SLOTS, model=str(model), search_policy="evolve",
                            bootstrap_epochs=0 if row["arm"] == "no_sd" else 5,
                            bootstrap_pool=384, bootstrap_keep=48, bootstrap_fraction=0.5,
                            trajectory_reuse=row["arm"] != "no_replay", update_every=1)
            if (saved["no_model"] or saved["index_mode"] != "none" or
                    any(cfg.get(k) != v for k, v in expected.items())):
                raise ValueError(f"Incompatible checkpoint: {path}")
            if not 0 < saved["round"] < ROUNDS:
                raise ValueError(f"Final checkpoint exists but run did not pass validation: {path}")
            return path.parent
    return None


def _launch(cmd, run, lock_fd):
    # The RSS CLI needs an empty --out even for continuation from a checkpoint.
    run.parent.mkdir(parents=True, exist_ok=True)
    log = run.with_name(run.name + ".log")
    options = {"pass_fds": (lock_fd,)} if lock_fd is not None else {}
    with log.open("x", encoding="utf-8") as output:
        with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", **options) as proc:
            for line in proc.stdout:
                output.write(line)
                output.flush()
                print(line, end="", flush=True)
        if proc.returncode:
            raise RuntimeError(f"RSS exited with {proc.returncode}. See {log}")
    log.rename(run / "terminal.log")


def collect(manifest, out):
    from tools.ablation_metrics import analyze_runs
    from tools.ablation_plots import plot_runs
    result = analyze_runs(manifest, out)
    if not result["valid"]:
        raise ValueError(f"Run audit failed: {result['errors']}")
    if any(row["status"] == "complete" for row in manifest["runs"]):
        plot_runs(out)
    print(f"Collected {out} (all six arms paired: {result['complete']})", flush=True)


def campaign(args, lock_fd=None):
    out = args.out
    path = out / "manifest.json"
    if args.resume or args.collect_only:
        manifest = _read(path)
        if manifest.get("version") != 1:
            raise ValueError("Unsupported queue manifest")
    else:
        manifest = dict(version=1, rounds=ROUNDS, slots=SLOTS, runs=[])
        try:
            manifest["commit"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            manifest["commit"] = None  # The actual source hash is also recorded.
    rows = _register(args, manifest)
    model = Path(os.environ.get("RSS_MODEL") or "/home/kyle/models/Qwen3-4B-Instruct-2507").resolve()
    sim = Path(os.environ.get("RSS_PN_ROOT") or "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL").resolve()
    if rows and not args.dry_run:
        _validate_references(args, manifest, model)
        inputs = _inputs(model, sim, {r["instance"] for r in manifest["runs"]})
        old = manifest.get("inputs", inputs)
        old_pairs = {name: inputs["pn_sha256"].get(name) for name in old["pn_sha256"]}
        if old != dict(inputs, pn_sha256=old_pairs):
            raise ValueError("Model, code or benchmark inputs changed. Use another --out.")
        manifest["inputs"] = inputs
        os.environ["RSS_PN_ROOT"] = str(sim)
    if not args.dry_run:
        _save(out, manifest)
    for row in rows:
        instance, seed, arm = _key(row)
        run = Path(row["run_dir"])
        parent = out / instance / f"s{seed}"
        if (not parent.resolve().is_relative_to(out) or
                any(Path(p).resolve().parent != parent for p in [run, *row.get("previous", [])])):
            raise ValueError(f"Expected queue-owned run below {parent}: {run}")
        checkpoint = None
        if run.exists() or row["status"] == "complete" or run.with_name(run.name + ".log").exists():
            if not args.resume:
                raise ValueError(f"Existing output: {run}")
            issues = _check(run, instance, seed, arm) if run.is_dir() else ["no output"]
            if not issues:
                print(f"Already verified: {run}", flush=True)
                row["status"] = "complete"
                continue
            if row["status"] == "complete":
                raise ValueError(f"Previously completed run failed validation: {run}: {issues}")
            checkpoint = _checkpoint(row, model)
            if not checkpoint:
                print(f"No committed checkpoint. Restarting {run} in a new folder.", flush=True)
            row.setdefault("previous", []).append(str(run))
            run = parent / f"{arm}.resume-{uuid4().hex[:12]}"
            row.update(run_dir=str(run), resume_from=str(checkpoint) if checkpoint else None)
        elif row.get("resume_from"):
            checkpoint = _checkpoint(row, model)
            if not checkpoint:
                raise ValueError(f"Continuation lost its checkpoint: {run}")
        cmd = command(instance, seed, arm, model, run, args.checkpoint_every, checkpoint)
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            _save(out, manifest)
            _launch(cmd, run, lock_fd)
            issues = _check(run, instance, seed, arm)
            if issues:
                raise ValueError(f"Incomplete run {run}: {issues}")
            row["status"] = "complete"
            _save(out, manifest)
    if not args.dry_run:
        if args.collect_only:
            for row in manifest["runs"]:
                if row["status"] == "planned" and not _check(Path(row["run_dir"]), *_key(row)):
                    row["status"] = "complete"
        _save(out, manifest)
        collect(manifest, out)


@contextmanager
def _lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "queue.lock").open("a") as lock:
        if os.name == "posix":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield lock.fileno()
        else:
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            yield None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/ablations_96")
    parser.add_argument("--instances", nargs="+", choices=INSTANCES, help="default: all 16")
    parser.add_argument("--arms", nargs="+", choices=ARMS, help="default: all five variants")
    parser.add_argument("--seeds", nargs="+", type=int, help="default: 1")
    parser.add_argument("--rss-root", type=Path, help="include existing RSS runs by reference")
    parser.add_argument("--checkpoint-every", type=int, default=48)
    parser.add_argument("--dry-run", action="store_true", help="preview commands without writing")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="validate and continue the registered queue")
    mode.add_argument("--collect-only", action="store_true", help="rebuild summaries without training")
    args = parser.parse_args(argv)
    if args.checkpoint_every < 0 or any(not 0 <= s < 2**32 for s in args.seeds or []):
        parser.error("checkpoint interval must be nonnegative and seeds must fit uint32")
    args.out = args.out.resolve()
    if args.rss_root:
        args.rss_root = args.rss_root.resolve()
    if args.resume or args.collect_only:
        if not (args.out / "manifest.json").is_file():
            raise ValueError(f"Missing queue manifest in {args.out}")
    elif args.out.exists() and any(p.name != "queue.lock" for p in args.out.iterdir()):
        raise ValueError("Use a new --out or --resume for a registered queue")
    if args.dry_run:
        return campaign(args)
    with _lock(args.out) as fd:
        if not (args.collect_only or args.resume) and (args.out / "manifest.json").exists():
            raise ValueError("Another process registered this queue")
        campaign(args, fd)


if __name__ == "__main__":
    main()
