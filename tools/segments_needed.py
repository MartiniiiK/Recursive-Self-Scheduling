"""How many named segments would the offline optimum need?

The observed graph's shortest route is a path over edges that each come from some recorded
route.  If consecutive edges belong to the same route and to consecutive steps of it, they
form one segment the agent could name in one pointer choice; every switch needs a new segment.
This script counts that number for a finished run, so a gap between "what the history could
produce" and "what the agent specified" can be attributed to the segment budget rather than
guessed at.

    python tools/segments_needed.py runs/agent_proposal/Chen2011Big_11112/run02
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab  # noqa: E402
from lab.observed_graph import ObservedGraph  # noqa: E402
from rsi.rollout import Roller  # noqa: E402
from tools.graph_gain import load_instance  # noqa: E402


def segments_of(path):
    """Group path edges into runs of consecutive steps of one recorded route."""
    out = []
    for node, edge in path:
        if out and out[-1]["draw"] == edge.draw and out[-1]["hi"] == edge.step:
            out[-1]["hi"] = edge.step + 1
        else:
            out.append({"draw": edge.draw, "lo": edge.step, "hi": edge.step + 1})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    net = load_instance(args.run)
    graph = ObservedGraph(Roller(net).pn)
    db = args.run / "record.sqlite"
    uri = db.resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as con:
        rows = list(con.execute(
            "select round_id, draw_id, witness_json from draw where replay_ok=1 and "
            "terminal='completed' and J is not null order by round_id, slot"))
    for _, tid, payload in rows:
        graph.add(SimpleNamespace(trace_id=tid, **json.loads(payload)))
    shortest = graph.solve()
    if not shortest:
        print("no observed route")
        return 1
    segs = segments_of(graph.path)
    print(json.dumps({"run": str(args.run), "observed_best_J": shortest["J"],
                      "firings": len(graph.path), "recorded_routes": len(graph.routes),
                      "segments_needed": len(segs),
                      "segments": segs}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
