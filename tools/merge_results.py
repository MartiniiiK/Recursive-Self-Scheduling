#!/usr/bin/env python3
"""One CSV that holds every surviving result, one row per (instance, method).

The paper's tables are per-panel views of five different storages: the RSS fleet's
SQLite records, the PPO/DQN training summaries, the MCTS JSON, the dispatching-rule
JSON and the exact-optimum JSON.  This tool flattens all of them into a single file
so that any cross-method question ("what is the best makespan anyone reached on
this instance, and at what budget?") can be answered without opening five formats.

Rows:

* ``RSS``      -- best over the initialisation and 48 rounds x 16 slots, and the
                  round-48 mean over those 16 slots;
* ``PPO``/``DQN`` -- best over the training budget and the terminal-window mean,
                  at the 20000- and 1000-episode budgets;
* ``MCTS``     -- best over the five seeded rollout policies, 300 iterations and
                  300 s per policy;
* ``PDR``      -- best of the five dispatching rules, with the winning rule name;
* ``OPT``      -- the exact optimum where the labeling search finished in 600 s.

``valid`` is successful/total for the runs that have such a notion; ``budget`` says
what the makespan was attained within, because a best-of-20000 statistic and a
best-of-768 statistic are not the same measurement.

Usage::

    python tools/merge_results.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.paper_table import INSTANCES, optimum_map, pdr_map, rss_map  # noqa: E402

COLUMNS = ["instance", "model", "lot", "H", "method", "best", "mean", "valid",
           "budget", "wall_seconds", "detail", "source"]

RL_BUDGETS = [("rl_state_20k", 20000), ("rl_state_1k", 1000)]


def h_map() -> dict:
    p = ROOT / "runs" / "pdr_table.json"
    if not p.exists():
        return {}
    return {k: v.get("H") for k, v in json.loads(p.read_text()).items()}


def main() -> int:
    h = h_map()
    opt, pdr, rss = optimum_map(), pdr_map(), rss_map()
    rows = []

    mcts_p = ROOT / "runs" / "mcts_table.json"
    mcts = json.loads(mcts_p.read_text()) if mcts_p.exists() else {}

    for model, inst, lot in INSTANCES:
        base = {"instance": inst, "model": model, "lot": lot, "H": h.get(inst)}

        o = opt.get(inst, {})
        if o.get("optimum") is not None:
            rows.append({**base, "method": "OPT", "best": o.get("optimum"),
                         "budget": "labeling search, 600 s cap",
                         "wall_seconds": o.get("seconds"),
                         "detail": "exact" if o.get("exact") else "bound",
                         "source": "runs/forge/optimum_capped.json"})

        r = rss.get(inst, {})
        if r:
            rows.append({**base, "method": "RSS", "best": r.get("minimal"),
                         "mean": r.get("mean"),
                         "valid": (f"{r.get('n_last')}/16"
                                   if r.get("n_last") is not None else ""),
                         "budget": "48 rounds x 16 slots (768 proposals)",
                         "wall_seconds": (round(60 * r["minutes"], 2)
                                          if r.get("minutes") else None),
                         "detail": (f"{r.get('proposals')} proposals, best at "
                                    f"round {r.get('round_to_best')}"),
                         "source": "runs/fleet_2026_12_01"})

        mc = mcts.get(inst, {})
        if mc.get("best") is not None:
            secs = sum((p or {}).get("seconds") or 0
                       for p in (mc.get("per_policy") or {}).values())
            rows.append({**base, "method": "MCTS", "best": mc.get("best"),
                         "budget": "300 iterations x 300 s per rule",
                         "wall_seconds": round(secs, 2),
                         "detail": f"seed rule {mc.get('seed_rule')}",
                         "source": "runs/mcts_table.json"})

        p = pdr.get(inst, {})
        if p:
            best = p.get("best_PDR", p.get("best"))
            rows.append({**base, "method": "PDR", "best": best,
                         "budget": "one pass per rule, five rules",
                         "wall_seconds": p.get("seconds"),
                         "detail": (f"rule {p.get('best_rule', p.get('rule'))}"
                                    if best is not None else
                                    "all five rules deadlocked"),
                         "source": "runs/pdr_table.json"})

        for sub, eps in RL_BUDGETS:
            for algo in ("ppo", "dqn"):
                f = ROOT / "runs" / sub / inst / algo / "summary.json"
                if not f.exists():
                    continue
                d = json.loads(f.read_text())
                term = d.get("terminal_window") or {}
                last = d.get("last10") or {}
                greedy = d.get("greedy") or {}
                rows.append({
                    **base, "method": algo.upper(),
                    "best": d.get("best_over_all"),
                    "mean": term.get("mean", last.get("ms_mean")),
                    "valid": (f"{term.get('valid', d.get('last10_valid'))}/"
                              f"{term.get('episodes', d.get('last10_episodes'))}"),
                    "budget": f"{eps} episodes",
                    "wall_seconds": d.get("wall_seconds"),
                    "detail": (f"greedy {greedy.get('ms_mean')}; "
                               f"{d.get('valid_episodes')}/{d.get('episodes')} "
                               f"valid overall"),
                    "source": f"runs/{sub}/{inst}/{algo}/summary.json"})

    out = ROOT / "runs" / "paper" / "all_results.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS})
    print(f"[merge] {len(rows)} rows -> {out}")
    counts = {}
    for r in rows:
        counts[r["method"]] = counts.get(r["method"], 0) + 1
    print("[merge] rows per method:",
          ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
