#!/usr/bin/env python3
"""The PDR baseline table: naive and deadlock-free, exact rule definitions.

Writes ``runs/pdr_table.json`` with, per instance, both variants of all four
rules plus the outcome of each run.  The numbers differ from
``tools/baseline_table.py`` on purpose: the rules there were scored on the
critical path and fired the first enabling transition, and here they are scored on
the quantities they are named after (see :mod:`lab.pdr_exact`).

Usage::

    python tools/pdr_table.py --instances ChenFig5_11 ChenFig6_444 ...
    python tools/pdr_table.py --all-rss          # the fleet's instance list
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")

FLEET_INSTANCES = [
    "ChenFig5_11", "ChenFig5_22", "ChenFig5_33", "ChenFig5_44", "ChenFig5_55",
    "ChenFig6_111", "ChenFig6_222", "ChenFig6_333", "ChenFig6_444",
    "Chen2011Big_11112", "Chen2011Big_22222",
    "new4x3_1111", "new4x3_2111", "new4x3_2211", "new4x3_2221", "new4x3_2222",
    "xiong98_1111", "xiong98_1212", "xiong98_2121", "xiong98_2222",
]

# Instances whose marking graph exceeds the default enumeration cap.
BIG = {"Chen2011Big_22222": 20_000_000}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="*", default=None)
    ap.add_argument("--all-rss", action="store_true")
    ap.add_argument("--safe", action="store_true",
                    help="also run the live-set-restricted variant (appendix only)")
    ap.add_argument("--out", default=str(ROOT / "runs" / "pdr_table.json"))
    args = ap.parse_args(argv)

    import rss                                                       # noqa: F401
    from rss.core.full_schedule import Net, build_index
    from rss.baselines.rules import RULES, reference_rules
    from rss.core.rollout import Roller

    names = args.instances or (FLEET_INSTANCES if args.all_rss else [])
    if not names:
        raise SystemExit("give --instances ... or --all-rss")
    out_path = Path(args.out)
    rows = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name in names:
        t0 = time.time()
        net = Net.read(name)
        roller = Roller(name)
        # Deadlock is a property of greedy dispatching, not a defect: the reported
        # rules are the plain ones.  Shielding them would silently replace the
        # baseline with a different method.
        naive = reference_rules(name, safe=False, net=net, roller=roller)
        row = {"naive": naive, "H": net.H,
               "seconds": round(time.time() - t0, 2)}
        if args.safe:
            cap = BIG.get(name, 2_000_000)
            index = build_index(net, cap=cap)
            row["safe"] = reference_rules(name, safe=True, index=index, net=net,
                                         roller=roller)
            row["markings"] = index.stats["markings"]
        rows[name] = row
        cells = " ".join(f"{r}={naive[r]}" for r in RULES)
        outs = " ".join(f"{r}:{naive.get(r + '_outcome', '?')[:4]}" for r in RULES)
        print(f"{name:22s} {cells}  best={naive['best_PDR']} "
              f"({naive['best_rule']}) | {outs} [{row['seconds']}s]", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
