#!/usr/bin/env python3
"""Assemble the comparison table: exact optimum, minimal and mean makespan.

Three sources are joined per instance.

**Optimal makespan** comes from ``runs/forge/optimum.json``, which is written by
``tools/optimum.py`` (a label-setting Dijkstra over the timed reachable graph).
A missing entry means nobody has proven the optimum for that instance yet; the
table prints ``-`` rather than a guess.

**RSS** is read from a v2.2 run directory: the *minimal* makespan is the best
value the loop reached in any round, and the *mean* is the average over the
successful proposals of the **last round** only, which is what the paper's column
means (a policy's terminal quality, not its history).

**PDR** runs four classic dispatching rules through the simulator
(``lab.pdr.reference_table``); the best of the four is the PDR row.

Usage::

    python tools/baseline_table.py                       # every fleet run
    python tools/baseline_table.py --json out/tab.json
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")

FLEET = ROOT / "runs" / "fleet_2026_12_01"


def optimum_table() -> Dict[str, dict]:
    path = ROOT / "runs" / "forge" / "optimum.json"
    if not path.exists():
        return {}
    return {r["instance"]: r for r in json.loads(path.read_text())}


def pdr_table(instance: str) -> Dict[str, Optional[float]]:
    from lab.pdr import reference_table
    try:
        t = reference_table(instance, include_ppo=False)
    except Exception as exc:                                       # noqa: BLE001
        return {"error": str(exc)[:60]}
    return {k: t.get(k) for k in ("SPT", "SRPT", "LRPT", "FIFO", "best_PDR")}


def _completed(row) -> bool:
    """A proposal counts as a schedule only if it finished and replayed exactly.

    ``terminal`` holds the string ``'completed'`` or ``'rejected'``; a rejected
    proposal has no ``J`` at all, and ``replay_ok`` is 0 for the same rows.
    """
    j, terminal, replay_ok = row[3], row[4], row[5]
    if j is None:
        return False
    if isinstance(terminal, str) and terminal.lower() not in ("completed", "1", "true"):
        return False
    return str(replay_ok) not in ("0", "False", "false")


def rss_table(run: Path) -> Dict[str, object]:
    """Best makespan over all rounds, and the last round's successful mean."""
    db = run / "record.sqlite"
    if not db.exists():
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = list(con.execute(
            "select round_id, slot, draw_id, J, terminal, replay_ok, duplicate_of "
            "from draw order by round_id, slot"))
        rounds = [r[0] for r in con.execute(
            "select round_id from round order by round_id")]
    finally:
        con.close()
    ok = [r for r in rows if _completed(r)]
    uniq = [r for r in ok if not r[6]]
    last = max(rounds) if rounds else None
    last_ok = [r for r in ok if r[0] == last]
    last_uniq = [r for r in uniq if r[0] == last]
    js = [r[3] for r in ok]
    return {
        "rounds": len(rounds),
        "last_round": last,
        "best": min(js) if js else None,
        "last_n": len(last_ok),
        "last_mean": (sum(r[3] for r in last_ok) / len(last_ok)) if last_ok else None,
        "last_min": min((r[3] for r in last_ok), default=None),
        "last_max": max((r[3] for r in last_ok), default=None),
        "last_n_uniq": len(last_uniq),
        "last_mean_uniq": ((sum(r[3] for r in last_uniq) / len(last_uniq))
                           if last_uniq else None),
        "n_success": len(ok),
        "n_draws": len(rows),
    }


def collect(fleet: Path) -> List[dict]:
    opt = optimum_table()
    out = []
    for run in sorted(p for p in fleet.iterdir() if p.is_dir()):
        if "__kl" in run.name:
            continue
        cfg_path = run / "record_config.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        inst = cfg.get("instance") or run.name
        row = {
            "instance": inst,
            "run": run.name,
            "H": None,
            "optimum": (opt.get(inst) or {}).get("optimum"),
            "optimum_exact": (opt.get(inst) or {}).get("exact"),
            "pdr": pdr_table(inst),
            "rss": rss_table(run),
        }
        try:
            import lab                                            # noqa: F401
            from lab.full_schedule import Net
            row["H"] = Net.read(inst).H
        except Exception:                                          # noqa: BLE001
            pass
        out.append(row)
    return out


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet", default=str(FLEET))
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv[1:])
    rows = collect(Path(args.fleet))

    print(f"{'instance':22s} {'H':>4} {'opt':>5} {'PDR':>5} {'RSSmin':>6} "
          f"{'RSSmean':>7} {'n':>3} {'mean_uniq':>9}")
    for r in rows:
        rs = r["rss"]
        print(f"{r['instance']:22s} {str(r['H']):>4} "
              f"{_f(r['optimum'], 0):>5} {_f(r['pdr'].get('best_PDR'), 0):>5} "
              f"{_f(rs.get('best'), 0):>6} {_f(rs.get('last_mean'), 2):>7} "
              f"{str(rs.get('last_n', '-')):>3} {_f(rs.get('last_mean_uniq'), 2):>9}")
    print("\nPDR breakdown")
    print(f"{'instance':22s} {'SPT':>5} {'SRPT':>5} {'LRPT':>5} {'FIFO':>5}")
    for r in rows:
        p = r["pdr"]
        print(f"{r['instance']:22s} {_f(p.get('SPT'), 0):>5} {_f(p.get('SRPT'), 0):>5} "
              f"{_f(p.get('LRPT'), 0):>5} {_f(p.get('FIFO'), 0):>5}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


def _f(v, nd=1):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
