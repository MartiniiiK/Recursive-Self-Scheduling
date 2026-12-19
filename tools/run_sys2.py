"""Start one isolated Sys2 run. Defaults to ChenFig6_444, 48 rounds, 16 proposals, seed 1."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
ROUNDS, SLOTS = 48, 16


def command(instance, seed, model, out, *, rounds, checkpoint_every=0):
    """Ordinary standalone RSS runs retain the original bootstrap protocol."""
    return [
        sys.executable, "-u", "-m", "rss", "--instance", instance,
        "--search-policy", "evolve", "--index-mode", "none", "--model", model,
        "--rounds", str(rounds), "--slots", str(SLOTS), "--seed", str(seed),
        "--sample-batch", "4", "--micro-batch", "4", "--bootstrap-pool", "384",
        "--bootstrap-keep", "48", "--bootstrap-fraction", "0.5",
        "--bootstrap-epochs", "3", "--update-every", "1",
        "--checkpoint-every", str(checkpoint_every), "--out", str(out),
    ]


INSTANCES = tuple(f"ChenFig6_{lot}" for lot in ("444", "333", "222", "111"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=INSTANCES, default=INSTANCES[0])
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, help="new or empty directory (otherwise a fresh runs/ folder)")
    parser.add_argument("--from-scratch", action="store_true", help="already the default for this launcher")
    parser.add_argument("--dry-run", action="store_true", help="print the command without creating files")
    args = parser.parse_args(argv)
    if args.rounds < 1 or args.seed < 0:
        parser.error("use a positive round count and a non-negative seed")
    stem = f"turn_{args.rounds}_s{args.seed}-{args.only}-{uuid4().hex[:12]}"
    out = (args.out or ROOT / "runs" / stem).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"refusing to reuse a non-empty output directory: {out}")
    run = out / "run"
    model = Path(os.environ.get("RSS_MODEL") or "/home/kyle/models/Qwen3-4B-Instruct-2507").resolve()
    sim = Path(os.environ.get("RSS_PN_ROOT") or "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL").resolve()
    cmd = command(args.only, args.seed, str(model), run,
                  rounds=args.rounds, checkpoint_every=args.rounds) + ["--live-plot", "on"]
    print(shlex.join(cmd), flush=True)
    print(f"Live monitor after startup distillation: {run / 'live.html'}", flush=True)
    if args.dry_run:
        return

    if not model.is_dir() or not (sim / "LlamawithLora").is_dir():
        parser.error("check RSS_MODEL and RSS_PN_ROOT")
    files = {k: sim / "PNfiles" / f"{args.only}_{k}.txt" for k in ("init", "matrix")}
    for path in files.values():
        if not path.is_file():
            parser.error(f"missing simulator input: {path}")
    # Fail before starting an expensive GPU job if this interpreter cannot render.
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: F401

    hashes = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in files.items()}
    protocol = dict(instance=args.only, rounds=args.rounds, slots=SLOTS, seed=args.seed,
                    model=str(model), simulator=str(sim), command=cmd, inputs={args.only: hashes})
    if (ROOT / ".git").exists():
        commit, tree = subprocess.check_output(
            ["git", "rev-parse", "HEAD", "HEAD:rss"], cwd=ROOT, text=True).splitlines()
        protocol.update(commit=commit, rss_tree=tree)
    out.mkdir(parents=True, exist_ok=True)
    # Exclusive creation claims this directory even with simultaneous launches.
    with (out / "protocol.json").open("x", encoding="utf-8") as f:
        json.dump(protocol, f, indent=2)
    with (out / "terminal.log").open("x", encoding="utf-8") as log:
        with subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, RSS_PN_ROOT=str(sim)),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace") as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
    if proc.returncode:
        raise SystemExit(f"RSS exited with {proc.returncode}. See {out / 'terminal.log'}")
    live = json.loads((run / "live.json").read_text(encoding="utf-8"))
    if [(r["round"], r["proposals"]) for r in live["series"]] != [
            (r, SLOTS) for r in range(1, args.rounds + 1)]:
        raise RuntimeError(f"Incomplete online ledger. See {run / 'record.sqlite'}")
    print(f"Best makespan after {args.rounds} rounds: {live['incumbent']}. See {run}", flush=True)


if __name__ == "__main__":
    main()
