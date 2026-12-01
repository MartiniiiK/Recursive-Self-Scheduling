"""Measure what the observed-graph recombination is worth, offline.

The graph is a deterministic function of the draws a run already produced, so its value can
be measured without sampling noise: at every round r, compare

    graph_best(r)  =  the exact shortest route over the observed subgraph after rounds 1..r
    draw_best(r)   =  the best single completed draw among rounds 1..r

``graph_best(r) < draw_best(r)`` means recombination beat every plan the model had proposed
by that point.  Conversely ``graph_best(r) == draw_best(r)`` means the observed subgraph's
optimum is attained by an observed route, i.e. recombination added nothing (yet).

Requires only committed artefacts, so it runs on a CPU with no model:

    python tools/graph_gain.py runs/multi5/Chen2011Big_11112/run
    python tools/graph_gain.py runs/**/run --json out.json

Every candidate route is replayed from the initial marking by ``ObservedGraph._verify``; a
failure raises rather than being silently skipped, because an unverifiable "improvement" is
exactly the thing this measurement must not report.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab  # noqa: E402  (simulator import order)
from lab.observed_graph import ObservedGraph  # noqa: E402
from rsi.rollout import Roller  # noqa: E402


def load_instance(container: Path) -> str:
    cfg = container / "record_config.json"
    if cfg.exists():
        return json.loads(cfg.read_text(encoding="utf-8"))["instance"]
    man = container / "manifest.json"
    if man.exists():
        return json.loads(man.read_text(encoding="utf-8"))["instance"]
    raise SystemExit(f"cannot find the instance name under {container}")


def rounds_of(container: Path, include_bootstrap: bool = True):
    """Yield (round_id, [(draw_id, witness dict), ...]) in commit order.

    Bootstrap observations live at round 0 and are part of the graph the run actually used,
    so they are included by default.
    """
    db = container / "record.sqlite"
    uri = db.resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as con:
        cur = con.execute(
            "select round_id, draw_id, witness_json from draw where replay_ok=1 and "
            "terminal='completed' and J is not null and round_id >= ? "
            "order by round_id, slot", (0 if include_bootstrap else 1,))
        for rr, rows in itertools.groupby(cur, key=lambda r: r[0]):
            yield rr, [(tid, json.loads(payload)) for _, tid, payload in rows]


def measure(container: Path, include_bootstrap: bool = True,
            save_best: str = "") -> dict:
    net = load_instance(container)
    graph = ObservedGraph(Roller(net).pn)
    per_round = []
    best_draw = None
    for rr, rows in rounds_of(container, include_bootstrap):
        for tid, w in rows:
            graph.add(SimpleNamespace(trace_id=tid, **w))
            J = w.get("J")
            if J is not None:
                best_draw = J if best_draw is None else min(best_draw, J)
        snapshot, menu = graph.publish(rr)          # index only; no shortest path here
        shortest = graph.solve()                    # the DP is the offline measurement
        per_round.append({"round": rr,
                          "graph_best": (shortest["J"] if shortest else None),
                          "draw_best": best_draw,
                          "new_edges": snapshot.get("new_edges"),
                          "routes": snapshot.get("routes"),
                          "menu": [m["kind"] for m in menu],
                          "discovery": bool(shortest and graph.best == shortest["J"]
                                            and snapshot["new_edges"])})
    if save_best and graph.path:
        payload = {"instance": net, "source": "observed_graph_offline",
                   "J": graph.best, "replay_ok": True,
                   "actions": [e.action for _, e in graph.path],
                   "deltas": [e.delta for _, e in graph.path],
                   "edge_sources": [[e.draw, e.step] for _, e in graph.path],
                   "origin_run": str(container)}
        Path(save_best).parent.mkdir(parents=True, exist_ok=True)
        Path(save_best).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return {"container": str(container), "instance": net, "per_round": per_round,
            "graph_best": graph.best, "nodes": len(graph.states),
            "edges": graph.edge_count}


def summarise(res: dict) -> dict:
    formal = [r for r in res["per_round"] if r["round"] >= 1]
    better = [r for r in formal
              if r["graph_best"] is not None and r["draw_best"] is not None
              and r["graph_best"] < r["draw_best"]]
    gaps = [r["draw_best"] - r["graph_best"] for r in better]
    equal = [r for r in formal
             if r["graph_best"] is not None and r["draw_best"] is not None
             and r["graph_best"] == r["draw_best"]]
    worse = [r for r in formal
             if r["graph_best"] is not None and r["draw_best"] is not None
             and r["graph_best"] > r["draw_best"]]
    final_draw = formal[-1]["draw_best"] if formal else None
    first_opt = next((r["round"] for r in formal if r["graph_best"] == final_draw), None)
    first_draw_opt = next((r["round"] for r in formal if r["draw_best"] == final_draw), None)
    return {"instance": res["instance"], "rounds": len(formal),
            "graph_better_rounds": len(better), "graph_equal_rounds": len(equal),
            "graph_worse_rounds": len(worse),
            "max_gap": (max(gaps) if gaps else 0),
            "final_graph_best": res["graph_best"], "final_draw_best": final_draw,
            "graph_reached_final_at": first_opt, "draw_reached_final_at": first_draw_opt,
            "nodes": res["nodes"], "edges": res["edges"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--formal-only", action="store_true", help="exclude round zero")
    ap.add_argument("--json", default="", help="write the detailed measurements here")
    ap.add_argument("--save-best", default="",
                    help="directory: write <instance>.best_graph_trace.json for each run")
    args = ap.parse_args()

    details, rows = [], []
    for run in args.runs:
        target = (str(Path(args.save_best) / f"{run.parent.name}.best_graph_trace.json")
                  if args.save_best else "")
        res = measure(run, include_bootstrap=not args.formal_only, save_best=target)
        details.append(res)
        rows.append(summarise(res))

    head = ("| 实例 | 轮数 | 图优于当轮最好 | 持平 | 最差差 | 图最好 | 模型最好 | 图达到最终值 | 模型达到最终值 |")
    print(head)
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| `{r['instance']}` | {r['rounds']} | {r['graph_better_rounds']} | "
              f"{r['graph_equal_rounds']} | {r['graph_worse_rounds']} | "
              f"{r['max_gap']} | {r['final_graph_best']} | {r['final_draw_best']} | "
              f"{r['graph_reached_final_at']} | {r['draw_reached_final_at']} |")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"summary": rows, "details": details}, f, indent=1)
        print(f"\n[graph_gain] wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
