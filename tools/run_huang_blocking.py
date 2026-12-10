"""Run the four blocking instances with the original Huang main-table RSS budget."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rss.baselines.classical import dispatch, verify
from rss.core.sim import Config, PN


def main():
    family = "Huang2012Fig1RevisedBlocking"
    inputs = ROOT / "benchmarks" / family
    pn_files = Path(Config.PN_FILES_DIR)
    lots = ("1111", "2222", "3333", "4444")
    for lot in lots:
        for suffix in ("init", "matrix"):
            filename = f"{family}_{lot}_{suffix}.txt"
            target = pn_files / filename
            source = inputs / filename
            if target.exists():
                if not np.array_equal(np.loadtxt(target, dtype=int), np.loadtxt(source, dtype=int)):
                    sys.exit(f"Instance differs from the benchmark: {target}")
            else:
                with target.open("xb") as file:
                    file.write(source.read_bytes())

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="huang-blocking-", dir=runs))
    print(f"Writing to {out}", flush=True)
    model = os.environ.get("RSS_MODEL") or "/home/kyle/models/Qwen3-4B-Instruct-2507"
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["instance", "FIFO", "SPT", "LPT", "best_pdr", "rss_best", "result"])
        file.flush()
        for lot in lots:
            name = f"{family}_{lot}"
            pn = PN(name)
            scores = []
            for rule in ("FIFO", "SPT", "LPT"):
                row = dispatch(pn, rule)
                verify(pn, row["actions"], row["outcome"], row["makespan"])
                scores.append(row["makespan"])
            best = min(score for score in scores if score is not None)
            run = out / name
            subprocess.run([
                sys.executable, "-u", "-m", "rss", "--search-policy", "evolve",
                "--instance", name, "--index-mode", "none", "--model", model,
                "--rounds", "48", "--slots", "16", "--seed", "1",
                "--update-every", "1", "--sample-batch", "4", "--micro-batch", "4",
                "--bootstrap-pool", "384", "--bootstrap-keep", "48",
                "--bootstrap-epochs", "3", "--bootstrap-fraction", "0.5",
                "--checkpoint-every", "0", "--out", str(run),
            ], cwd=ROOT, check=True)
            live = json.loads((run / "live.json").read_text(encoding="utf-8"))
            if live["rounds"] != 48:
                raise RuntimeError(f"Incomplete 48-round result: {run}")
            rss = live["rss_best"]
            if rss is None:
                outcome = "no_feasible_rss"
            elif rss < best:
                outcome = "win"
            elif rss == best:
                outcome = "tie"
            else:
                outcome = "loss"
            writer.writerow([name, *(x if x is not None else "deadlock" for x in scores),
                             best, rss, outcome])
            file.flush()
            print(f"{name}: RSS {rss}, best PDR {best:g}, {outcome}", flush=True)


if __name__ == "__main__":
    main()
