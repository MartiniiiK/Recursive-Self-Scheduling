"""Watch a running experiment: rewrite ``live.png`` from its committed rows.

The run itself rewrites the figure after every round (``--live-plot on``).  This tool is
the side channel: point it at a run directory and it keeps the same figure current without
touching the training process, so a second terminal can watch a run that started before the
plot existed.

Run: ``python tools/live_plot.py --run runs/aepo_4444_abc --every 10``
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rss.report.live import collect, render  # noqa: E402


def _connect(db: str) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10.0)
    con.execute("pragma busy_timeout=5000")
    return con


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory (holds record.sqlite)")
    ap.add_argument("--every", type=float, default=10.0, help="poll interval in seconds")
    ap.add_argument("--once", action="store_true", help="render one frame and exit")
    ap.add_argument("--name", default="live.png")
    ap.add_argument("--instance", default="", help="label for the title")
    args = ap.parse_args()

    db = os.path.join(args.run, "record.sqlite")
    if not os.path.exists(db):
        print(f"[live] no database at {db}", file=sys.stderr)
        return 2
    out = os.path.join(args.run, args.name)
    last_round, last_mtime = -1, 0.0
    while True:
        try:
            con = _connect(db)
            try:
                store = types.SimpleNamespace(con=con)
                data = collect(store)
            finally:
                con.close()
            rounds = data["rounds"]
            stamp = int(rounds[-1]) if rounds else 0
            fresh = stamp > last_round or time.time() - last_mtime > 60
            if fresh:
                render(data, out, net_name=args.instance or os.path.basename(
                    os.path.abspath(args.run)))
                last_round, last_mtime = stamp, time.time()
                print(f"[live] {out} (round {stamp})", flush=True)
        except Exception as exc:                       # noqa: BLE001 - a watcher must survive
            print(f"[live] {exc!r}", file=sys.stderr, flush=True)
        if args.once:
            return 0
        time.sleep(max(1.0, float(args.every)))


if __name__ == "__main__":
    raise SystemExit(main())
