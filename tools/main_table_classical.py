"""Run the four classical columns of docs/results/MAIN_TABLE.md (CPU only)."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rss.baselines.classical import dispatch, shortest_schedule, verify
from rss.core.sim import Config, PN


INSTANCES = [
    "ChenFig5_11", "ChenFig5_22", "ChenFig5_33", "ChenFig5_44", "ChenFig5_55",
    "ChenFig6_111", "ChenFig6_222", "ChenFig6_333", "ChenFig6_444",
    "Huang2012Fig1Revised_1111", "Huang2012Fig1Revised_2222",
    "Huang2012Fig1Revised_3333", "Huang2012Fig1Revised_4444",
    "Chen2011Big_11112", "Chen2011Big_22222", "Chen2011Big_33333",
]
RULES = ("FIFO", "SPT", "LPT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    blocking = [f"Huang2012Fig1RevisedBlocking_{str(lot) * 4}" for lot in range(1, 5)]
    parser.add_argument("--instances", nargs="+", choices=INSTANCES + blocking, default=INSTANCES)
    parser.add_argument("--seconds", type=float, default=600, help="Opt search seconds per instance")
    parser.add_argument("--pn-files", type=Path, default=Path(Config.PN_FILES_DIR))
    parser.add_argument("--out", type=Path, help="new output directory (default: a new runs/classical-* folder)")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    Config.PN_FILES_DIR = str(args.pn_files.resolve())
    for name in args.instances:
        for suffix in ("init", "matrix"):
            path = args.pn_files / f"{name}_{suffix}.txt"
            if not path.is_file():
                parser.error(f"missing instance file: {path}")
    if args.out is None:
        runs = ROOT / "runs"
        runs.mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="classical-", dir=runs))
    else:
        out = args.out
        out.mkdir(parents=True, exist_ok=False)
    print(f"Writing to {out.resolve()}", flush=True)
    print("instance", "Opt", *RULES, sep="\t", flush=True)
    with (out / "table.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["instance", "Opt", *RULES])
        file.flush()
        for name in dict.fromkeys(args.instances):
            pn = PN(name)
            hashes = {suffix: hashlib.sha256((args.pn_files / f"{name}_{suffix}.txt").read_bytes()).hexdigest()
                      for suffix in ("init", "matrix")}
            record = dict(instance=name, pn_sha256=hashes, opt_budget_seconds=args.seconds)
            for rule in RULES:
                row = dispatch(pn, rule)
                verify(pn, row["actions"], row["outcome"], row["makespan"])
                record[rule] = row
            opt = shortest_schedule(pn, max_seconds=args.seconds)
            if opt["status"] == "optimal":
                verify(pn, opt["optimal_actions"], opt["status"], opt["optimum"])
                for rule in RULES:
                    cost = record[rule]["makespan"]
                    if cost is not None and cost < opt["optimum"]:
                        raise RuntimeError(f"{name}: {rule} beat the certified optimum")
            record["Opt"] = opt
            target = out / f"{name}.json"
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            tmp.replace(target)
            cells = [name, opt["optimum"] if opt["status"] == "optimal" else opt["status"]]
            cells.extend(record[rule]["makespan"] if record[rule]["outcome"] == "completed" else
                         record[rule]["outcome"] for rule in RULES)
            writer.writerow(cells)
            file.flush()
            print(*cells, sep="\t", flush=True)


if __name__ == "__main__":
    main()
