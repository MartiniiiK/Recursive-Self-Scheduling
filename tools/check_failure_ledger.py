"""Audit executed failures and accepted completion credits in an evolve run (read-only)."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rss
from rss.core.full_schedule import Net


def check(ledger, instance):
    import numpy as np

    net = Net.read(instance)
    counts = Counter()
    with sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for anchor, actual, score, exact in db.execute(
            "select anchor_json,actual_json,J,exact from draw where lane='system'"
        ):
            anchor, actual = json.loads(anchor), json.loads(actual)
            info = anchor["system"]
            if not info.get("physical_deadlock"):
                continue
            assert not exact and score is None
            counts["fresh_deadlocks" if info["root"] else "replay_deadlocks"] += 1
            m = np.asarray(anchor["marking"])
            clock = anchor["clock"]
            prefix = anchor["prefix"]
            assert actual == prefix + [s["action"] for s in info["failed_steps"]]
            for step in info["failed_steps"]:
                assert step["marking"] == m.tolist() and step["clock"] == clock
                assert (
                    step["legal"] == np.flatnonzero(net.enabled(m)).tolist()
                    and step["action"] in step["legal"]
                )
                m = m + net.delta[:, step["action"]]
                clock += step["delta"]
            assert (
                m.tolist() == info["failure_end"]["marking"] and clock == info["failure_end"]["clock"]
            )
            assert not any(net.enabled(m)) and not np.array_equal(m, net.goal)
            # Sampled segments plus copied draft runs must tile the executed suffix.
            # Copied firings are not policy samples, so they carry no segment; they are
            # recorded separately in ``revision.copied``.
            spans = [(s["start"], s["stop"]) for s in info["segments"]]
            spans += [(c["start"], c["stop"])
                      for c in (info.get("revision") or {}).get("copied", ())]
            assert sum(stop - start for start, stop in spans) == len(actual) - len(prefix)
            at = len(prefix)
            for start, stop in sorted(spans):
                assert start == at, (start, at)
                at = stop
            assert at == len(actual)
            if info["failed_segment"]:
                last = info["failed_segment"]
                assert (
                    actual[last["start"] :] == last["sampled"][: last["executed_stop"] - last["start"]]
                )
        for rr, raw in db.execute(
            "select round_id,update_json from round where update_json is not null"
        ):
            update = json.loads(raw)
            if not update.get("updated"):
                continue
            for d in update.get("feasibility_credit", []):
                mark, t, complete = db.execute(
                    "select marking,action,completed from system_feas_visit " "where draw=? and cut=?",
                    (d["draw"], d["cut"]),
                ).fetchone()
                assert mark == d["marking"] and t == d["action"] and t != d["alternate"]
                assert bool(complete) == (d["weight"] > 0)
                assert db.execute(
                    "select 1 from system_feas_visit where draw=? and marking=? "
                    "and action=? and completed=? and rr<=?",
                    (d["source"], mark, d["alternate"], int(not complete), rr),
                ).fetchone()
                counts["positive" if complete else "negative"] += 1
    print(dict(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger", type=Path)
    p.add_argument("instance")
    args = p.parse_args()
    check(args.ledger, args.instance)
