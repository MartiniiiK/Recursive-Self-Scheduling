"""Replay a previous record_search database chronologically on CPU, without a language model."""
import argparse
import itertools
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab  # establish simulator import order
from lab.observed_graph import ObservedGraph
from rsi.rollout import Roller


def replay(run, include_bootstrap=True):
    instance = json.loads((run / "record_config.json").read_text(encoding="utf-8"))["instance"]
    graph = ObservedGraph(Roller(instance).pn)
    uri = (run / "record.sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as con:
        cursor = con.execute(
            "select round_id,draw_id,witness_json from draw where replay_ok=1 "
            "and terminal='completed' and J is not null and round_id>=? order by round_id,slot",
            (0 if include_bootstrap else 1,))
        for rr, rows in itertools.groupby(cursor, key=lambda row: row[0]):
            for _, tid, payload in rows:
                w = json.loads(payload)
                graph.add(SimpleNamespace(trace_id=tid, **w))
            snapshot, menu = graph.publish(rr)
            shortest = graph.solve()
            snapshot = dict(snapshot)
            snapshot["best_J"] = (shortest["J"] if shortest else None)
            snapshot["discovery"] = bool(shortest and snapshot.get("new_edges"))
            yield snapshot, menu


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--formal-only", action="store_true",
                        help="Use only the formal proposals, excluding round zero.")
    args = parser.parse_args()
    for snapshot, menu in replay(args.run, not args.formal_only):
        print(json.dumps({"round": snapshot["round"], "best_J": snapshot["best_J"],
                          "replayed_new_best": bool(snapshot["discovery"]),
                          "query_options": [o["kind"] for o in menu]}))
