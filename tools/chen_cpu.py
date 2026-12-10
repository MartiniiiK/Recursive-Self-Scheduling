"""Share the 36 target-trained Chen cells with an already running RSS-V2 queue (Linux)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.main_table_classical import BLOCKING_HUANG, INSTANCES
from tools.handoff_tables import STAGES

NAMES = tuple(n for n in INSTANCES if n not in BLOCKING_HUANG)
METHODS = ("dan", "iddqn", "ppo-oc")
PILOT = ("ChenFig6_111", "dan")
BASE = "5c57d41fe64547005ea48b95186433702ac1a2bf"
ENTRY = Path(__file__).resolve()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic(path, data, mode=0o644):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        tmp.chmod(mode)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def lock(path, nonblocking=False):
    import fcntl
    with path.open("a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        yield f.fileno()
        # Closing, rather than explicit unlock, keeps orphaned training children protected.


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def registration(work):
    cfg = read(work/"chen_cpu/coordinator.json")
    if cfg["entry"] != str(ENTRY) or Path(cfg["queue_code"]) == ROOT:
        raise ValueError("Use the registered side checkout (separate from the live queue)")
    return cfg


def pilot_open(work):
    return (work/"outbox"/STAGES[0]).is_dir() and not (work/"outbox"/STAGES[1]).exists()


def active_queue(code, expected_work=None):
    matches = []
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = os.fsdecode(cmdline.read_bytes()).split("\0")
            scripts = [a for a in argv if Path(a).name == "experiment_handoff.py"]
            if len(scripts) != 1 or "--work" not in argv:
                continue
            cwd = (cmdline.parent/"cwd").resolve(strict=True)
            if (cwd/scripts[0]).resolve() != code/"tools/experiment_handoff.py":
                continue
            work = (cwd/argv[argv.index("--work")+1]).resolve()
            if expected_work is None or work == expected_work:
                matches.append((cmdline.parent,work))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    if len(matches) != 1:
        raise ValueError(f"Expected one running experiment_handoff.py in {code}, found {len(matches)}")
    return matches[0]


def install(work, code):
    state = work/"chen_cpu"
    state.mkdir(exist_ok=True)
    with lock(state/"install.lock"):
        if code == ROOT or read(work/"protocol.json")["rss_revision"] != BASE:
            raise ValueError("Expected a separate side checkout and the live 5c57d41 workspace")
        if git(code,"rev-parse","HEAD").decode().strip() != BASE:
            raise ValueError("Queue checkout does not match the running protocol")
        if not pilot_open(work):
            raise ValueError("Stage 02 has ended or stage 01 is incomplete; leave the queue in control")
        # Verify the actual active queue owns this workspace before changing an entry point.
        try:
            with lock(work/"queue.lock", nonblocking=True):
                raise ValueError("No active queue owns this work directory")
        except BlockingIOError:
            pass
        proc, _ = active_queue(code,work)
        inherit = {"RSS_PN_ROOT","RACE_REPRO","RSS_UPSTREAM_DAN","RSS_GITHUB",
                   "RACE_WEIGHTS_DIR","RACE_WEIGHTS_LIVE_DIR"}
        sources = {}
        for item in os.fsdecode((proc/"environ").read_bytes()).split("\0"):
            key, sep, value = item.partition("=")
            if sep and key in inherit:
                sources[key] = value
        rel = "tools/target_baseline.py"
        dst = code/rel
        src = git(ROOT,"show","HEAD:"+rel)
        cfg = dict(entry=str(ENTRY), queue_code=str(code), sources=sources,
                   revision=git(ROOT,"rev-parse","HEAD").decode().strip())
        registry = state/"coordinator.json"
        if registry.exists() and read(registry) != cfg:
            raise ValueError("Workspace already registered to a different coordinator")
        if dst.read_bytes() not in (src, git(code,"show",BASE+":"+rel)):
            raise ValueError(f"Refusing to replace local changes in {dst}")
        if (ROOT/rel).read_bytes() != src:
            raise ValueError("Side checkout has a modified baseline entry")
        if dst.read_bytes() != src:
            atomic(dst, src, dst.stat().st_mode & 0o777)
        atomic(registry, json.dumps(cfg,indent=2).encode())
        print(f"Registered {ENTRY} for {work}; live revision remains {BASE}", flush=True)


def cpu_environment():
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", GIT_ALLOW_PROTOCOL="file",
                      GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", WANDB_MODE="offline")


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def deliver(source, attempt):
    # The old parent may have allocated another attempt before waiting on our lock.
    # All attempts are siblings. Install immutable files atomically, result last.
    if attempt == source:
        return
    for filename in ("training.jsonl","checkpoint_source.json","model_ep5000.pth","greedy.json","result.json"):
        src, dst = source/filename, attempt/filename
        if filename in ("training.jsonl","checkpoint_source.json") and not src.exists():
            continue
        if dst.exists():
            if not src.samefile(dst) and file_hash(src) != file_hash(dst):
                raise ValueError(f"Conflicting artifact in existing attempt: {dst}")
        else:
            os.link(src,dst)


def ensure(work, name, method, attempt=None):
    from tools.experiment_handoff import learned
    if name not in NAMES or method not in METHODS:
        raise ValueError(f"Outside the Chen 36 cells: {name} {method}")
    cell = work/"baselines"/name/method
    if attempt is not None and (attempt.parent != cell or not attempt.name.startswith("attempt-") or not attempt.is_dir()):
        raise ValueError(f"Unexpected legacy attempt: {attempt}")
    cell.mkdir(parents=True, exist_ok=True)
    with lock(cell/".chen-cpu.lock") as fd:
        if attempt is None and not pilot_open(work):
            return False
        row, source = learned(name, method, work, pass_fds=(fd,))
        if (row.get("train_mode"),row.get("initialization"),row.get("action_mask")) != ("single_instance","random","enabled"):
            raise ValueError(f"Wrong training/evaluation protocol in {source}")
        if attempt is not None:
            deliver(source, attempt)
        receipt = work/"chen_cpu"/f"{name}.{method}.json"
        atomic(receipt,json.dumps(dict(instance=name,method=method,attempt=str(source),
               checkpoint_sha256=row["checkpoint_sha256"],outcome=row["outcome"],makespan=row["makespan"]),
               indent=2).encode())
        print(f"VERIFIED {name} {method}: {row['outcome']} {row['makespan']} {source}",flush=True)
    return True


def lane(work, method):
    cpu_environment()
    for name in NAMES:
        if not ensure(work,name,method):
            print(f"{method}: stage 02 closed; remaining cells belong to the main queue",flush=True)
            break


def report(work):
    for method in METHODS:
        count = sum((work/"chen_cpu"/f"{n}.{method}.json").is_file() for n in NAMES)
        print(f"{method}: {count}/{len(NAMES)} verified by the shared runner",flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    cmds = ap.add_subparsers(dest="command",required=True)
    cmds.add_parser("locate").add_argument("--queue-code",type=Path,required=True)
    for cmd in ("install","run","join","status"):
        p = cmds.add_parser(cmd)
        p.add_argument("--work", type=Path, required=True)
        if cmd == "install":
            p.add_argument("--queue-code",type=Path,required=True)
        elif cmd == "run":
            p.add_argument("--pilot-only",action="store_true")
            p.add_argument("--workers",type=int,choices=(1,2,3),default=3)
        elif cmd == "join":
            p.add_argument("--attempt",type=Path,required=True)
    args = ap.parse_args()
    if args.command == "locate":
        print(active_queue(args.queue_code.resolve(strict=True))[1])
        return
    work = args.work.resolve(strict=True)
    if args.command == "install":
        install(work,args.queue_code.resolve(strict=True))
        return
    cfg = registration(work)
    if args.command == "status":
        report(work)
        return
    os.environ.update(cfg.get("sources", {}))
    cpu_environment()
    if args.command == "join":
        attempt = args.attempt.resolve(strict=True)
        ensure(work,attempt.parent.parent.name,attempt.parent.name,attempt)
        return
    # Refuse side dispatch if the live queue would bypass the compatibility entry.
    if (Path(cfg["queue_code"])/"tools/target_baseline.py").read_bytes() != (ROOT/"tools/target_baseline.py").read_bytes():
        raise ValueError("Live Chen entry is not registered; side dispatch disabled")
    with lock(work/"chen_cpu/dispatcher.lock",nonblocking=True):
        if not ensure(work,*PILOT):
            print("Stage 02 is closed; stage 04 owns the remaining Chen cells.",flush=True)
            report(work)
            return
        if args.pilot_only:
            report(work)
            return
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(lane,work,m) for m in METHODS]
            for future in futures:
                future.result()
        report(work)


if __name__ == "__main__":
    main()
