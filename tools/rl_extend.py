#!/usr/bin/env python3
"""Extend the learning baselines that did not plateau within 5000 episodes.

The paper claims the learning baselines are trained to a converged point, so a run
that is still moving at the end of its budget cannot be reported as converged.  A
plateau here means the terminal policy stopped improving: the mean makespan of the
last tenth of the run agrees with the tenth before it to within 1 %, and the
success rate agrees to within 1 %.  Runs that fail that test are retrained with a
larger budget and written to a separate directory, so the 5000-episode protocol
stays intact and the extension is visible rather than silent.

Usage::

    python tools/rl_extend.py                    # list what needs extending
    python tools/rl_extend.py --launch --episodes 20000 --parallel 8
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.paper_table import _plateau                              # noqa: E402

BASE = ROOT / "runs" / "rl_baselines"
EXT = ROOT / "runs" / "rl_baselines_ext"


def pending(src: Path = BASE, dst: Path = EXT) -> list[tuple[str, str]]:
    out = []
    for summ in sorted(src.glob("*/*/summary.json")):
        algo = summ.parent.name
        inst = summ.parents[1].name
        if _plateau(summ.parent / "train_log.jsonl"):
            continue
        if (dst / inst / algo / "summary.json").exists():
            continue
        out.append((inst, algo))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20000)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--src", default="runs/rl_baselines")
    ap.add_argument("--dst", default="runs/rl_baselines_ext")
    ap.add_argument("--trainer", default="tools/train_rl.py")
    args = ap.parse_args(argv)

    src, dst = ROOT / args.src, ROOT / args.dst
    todo = pending(src, dst)
    print(f"{len(todo)} runs did not plateau at 5000 episodes:")
    for inst, algo in todo:
        print(f"  {inst:22s} {algo}")
    if not args.launch or not todo:
        return 0

    procs = []
    running = []
    for inst, algo in todo:
        while len(running) >= args.parallel:
            running = [p for p in running if p.poll() is None]
            if len(running) >= args.parallel:
                import time
                time.sleep(2)
        out = dst / inst / algo
        out.mkdir(parents=True, exist_ok=True)
        log = (dst / f"{inst}__{algo}.log").open("w")
        cmd = [sys.executable, str(ROOT / args.trainer),
               "--instance", inst, "--algo", algo,
               "--episodes", str(args.episodes), "--episodes-per-iter", "32",
               "--warmup", "64", "--seed", "0", "--device", "cpu",
               "--threads", "1", "--eval-greedy", "4", "--out", str(out)]
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        procs.append(p)
        running.append(p)
        print(f"[ext] started {inst}/{algo} (pid {p.pid})", flush=True)
    for p in procs:
        p.wait()
    print("[ext] all done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
