#!/usr/bin/env python3
"""Progress summary of an RSS v2.2 fleet written by tools/fleet_2026_12_01.sh.

Each run directory holds ``record.sqlite``; the ``round`` table carries the
per-round incumbent, the wall time and the policy update.  One line per run:

    instance            r37/48  40.0 -> 38.0  ( 21.3 min)  kl_coef=0.02  U4 kl=...

The ``kl`` and ``|g|`` columns are read from the most recent *updated* block,
which is what shows whether the KL anchor has taken over the update direction:
in the archived run02 the gradient norm tracked 1.9 + 0.28 * KL.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path


def summarise(run_dir: Path) -> str:
    cfg = {}
    cfg_path = run_dir / "record_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
    db = run_dir / "record.sqlite"
    if not db.exists():
        return f"{run_dir.name:28s} (no record.sqlite yet)"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = list(con.execute(
            "select round_id, incumbent_after, seconds, update_json "
            "from round order by round_id"))
    finally:
        con.close()
    inc = [r[1] for r in rows if r[1] is not None]
    best = min(inc) if inc else None
    first = inc[0] if inc else None
    secs = sum(r[2] or 0 for r in rows)
    ups = []
    for r in rows:
        if not r[3]:
            continue
        try:
            u = json.loads(r[3])
        except json.JSONDecodeError:
            continue
        if u.get("updated"):
            ups.append(u)
    tail = ""
    if ups:
        u = ups[-1]
        n = max(1, u.get("samples") or 1)
        per_plan = (u.get("tokens") or 0) / n
        kl = u.get("kl") or 0.0
        tail = (f"U{len(ups)} kl={kl:7.2f} ({kl / per_plan:5.3f}/tok) "
                f"pg={u.get('pg_loss', 0):+.4f} |g|={u.get('grad_norm', 0):5.2f}")
    return (f"{run_dir.name:28s} r{len(rows):02d}/{cfg.get('rounds', 48)}  "
            f"{first} -> {best}  ({secs / 60:5.1f} min)  "
            f"kl_coef={cfg.get('kl_coef')}  {tail}")


def main(argv: list[str]) -> int:
    root = Path(argv[1] if len(argv) > 1 else "runs/fleet_2026_12_01")
    if not root.exists():
        print(f"no such directory: {root}")
        return 1
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            print(summarise(d))
        except Exception as exc:                                  # noqa: BLE001
            print(f"{d.name:28s} -- {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
