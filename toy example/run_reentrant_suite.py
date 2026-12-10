"""Run the matched reentrant-shop experiment, then render the figures."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ADAPTER_REV = "9d5676ce397a6415d4cd59f8b0334a128b565fa6"
METHODS = ("rss", "fifo", "spt", "lpt", "dan", "iddqn", "ppo-oc", "hmpsac", "race")
LEARNED = ("iddqn", "ppo-oc", "hmpsac")


def python(*args):
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def prepare_adapters(args):
    if args.baseline_dir:
        base = args.baseline_dir.resolve()
    else:
        checkout = REPO.parent / "rss-race"
        if not checkout.exists():
            subprocess.run(["git", "clone", "--single-branch", "--branch", "repro/race-sched",
                            "https://github.com/MartiniiiK/Recursive-Self-Scheduling.git", checkout], check=True)
            subprocess.run(["git", "-C", checkout, "checkout", "--detach", ADAPTER_REV], check=True)
        head = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
        if head != ADAPTER_REV:
            raise ValueError(f"Expected {ADAPTER_REV} in {checkout}. Pass --baseline-dir to use another adapter.")
        base = checkout / "race_sched_reproduction"
    if not (base/"run_pn.py").is_file():
        raise FileNotFoundError(base/"run_pn.py")
    if args.install_deps:
        python("-m", "pip", "install", "-r", HERE/"requirements.txt", "-r", base/"requirements.txt")
    if set(args.methods) & {"race","dan"}:
        python(base/"upstream.py")
    for method in LEARNED:
        if method not in args.methods or (args.checkpoint_dir/(method+".pt")).is_file():
            continue
        train = Path(tempfile.mkdtemp(prefix=f"train-{method}-", dir=args.out))
        python(base/"run_pn.py", method, "--rss-root", REPO, "--sim-dir", HERE/"runtime/env",
               "--pn-files", base/"pn_instances", "--train-instances", "ChenFig5_11", "ChenFig5_33",
               "--instance", "ChenFig5_22", "--train-episodes", args.train_episodes,
               "--checkpoint-dir", args.checkpoint_dir, "--seed", args.seed, "--output", train/"run")
    return base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scenario", choices=("reentrant","reentrant-buffered"), default="reentrant-buffered")
    p.add_argument("--model", default=os.environ.get("RSS_MODEL", "/home/kyle/models/Qwen3-4B-Instruct-2507"))
    p.add_argument("--init-ckpt", default="")
    p.add_argument("--baseline-dir", type=Path)
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--train-episodes", type=int, default=100)
    p.add_argument("--install-deps", action="store_true")
    p.add_argument("--methods", nargs="+", choices=(*METHODS,"rss-pilot"), default=list(METHODS))
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--slots", type=int, default=16)
    p.add_argument("--bootstrap-pool", type=int, default=64)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--race-sync-interval", type=int, default=0)
    args = p.parse_args()
    if len(set(args.methods)) != len(args.methods) or args.train_episodes < 1:
        p.error("Use distinct methods and a positive training budget")
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=True, parents=True)
    args.checkpoint_dir = (args.checkpoint_dir or args.out/"baseline-weights").resolve()
    # Freeze the suite before launching any training or reading evaluation outcomes.
    protocol = dict(action_mask="enabled", event=50, deadline=150, window=30,
                    **{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k!="install_deps"})
    manifest = args.out/"suite.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != protocol:
            p.error("Existing suite has different parameters. Use a new output directory.")
    else:
        manifest.write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    extra = []
    if set(args.methods) & {"dan","race",*LEARNED}:
        base = prepare_adapters(args)
        extra = ["--baseline-dir", base, "--checkpoint-dir", args.checkpoint_dir]
    elif args.install_deps:
        python("-m", "pip", "install", "-r", HERE/"requirements.txt")
    records = []
    for method in args.methods:
        method_dir = args.out/method
        method_dir.mkdir(exist_ok=True)
        completed = sorted(method_dir.glob("attempt-*/run/throughput.json"))
        if completed:
            records.append(completed[0])
            continue
        attempt = Path(tempfile.mkdtemp(prefix="attempt-",dir=method_dir))/"run"
        python(HERE/"run_throughput.py", "--scenario", args.scenario, "--method", method,
               "--out", attempt, "--event-time", protocol["event"], "--seed", args.seed,
               "--rounds", args.rounds, "--slots", args.slots, "--bootstrap-pool",args.bootstrap_pool,
               "--micro-batch",args.micro_batch, "--model",args.model, "--init-ckpt",args.init_ckpt,
               "--race-sync-interval",args.race_sync_interval, *extra)
        records.append(attempt/"throughput.json")
    python(HERE/"plot_throughput.py", *records, "--window",protocol["window"],
           "--deadline",protocol["deadline"], "--out",args.out/"figure")
    print(f"Figures and production.csv: {args.out/'figure'}")


if __name__ == "__main__":
    main()
