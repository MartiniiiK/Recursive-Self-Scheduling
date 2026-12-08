"""Round-level feedback from comparable, executed continuations."""

from bisect import bisect_right
from collections import defaultdict
from itertools import combinations
import json
from types import SimpleNamespace

from rss.evolve.coordination import EPS, Path, clause_keys, measure
from rss.evolve import retained_intervals
from rss.evolve.fresh_resources import competing_starts


def wave_lessons(rows, experience, *, record_examples_round=None):
    """Compare completed trajectories and persist their observations at the round boundary."""
    rr = record_examples_round
    paths = {}
    fresh = set()
    for row in rows:
        if (
            row.get("exact")
            and row.get("replay_ok")
            and row.get("outcome") == "completed"
            and row.get("witness")
            and row.get("J") is not None
        ):
            d = row["draw_id"]
            paths[d] = Path(experience, d, row["witness"], len(row["anchor"]["prefix"]))
            fresh.add(d)
    current = list(paths.values())
    history = (
        experience._witnesses({key for p in current for key in p.keys[p.start : -1]})
        if rr is not None
        else {}
    )
    best = {key: min(arms.values()) for key, arms in history.items() if arms}
    tasks = set()

    def pair(a, b, i, j):
        if a.draw == b.draw or a.keys[i] != b.keys[j]:
            return
        tasks.add((a.draw, b.draw, i, j) if a.draw < b.draw else (b.draw, a.draw, j, i))

    for a, b in combinations(current, 2):
        for i in range(a.start, len(a.actions)):
            js = b.indices.get(a.keys[i], ())
            pos = bisect_right(js, b.start - 1)
            if pos < len(js) and js[pos] < len(b.actions):
                pair(a, b, i, js[pos])
                break
    # Compare every new historical record to its own prior best, even if the first action agrees.
    for a in current:
        for i in range(a.start, len(a.actions)):
            ref = best.get(a.keys[i])
            if not ref:
                continue
            remaining, draw, j = ref
            if a.clock[-1] - a.clock[i] >= remaining - EPS and i != a.start:
                continue
            if draw not in paths:
                w, _ = experience._segment_witness(draw)
                paths[draw] = Path(experience, draw, SimpleNamespace(**w), 0)
            pair(a, paths[draw], i, j)
    covered = defaultdict(set)
    records, lessons, cards, support, junctions = [], {}, {}, {}, {}
    contests = {}
    for da, db, i, j in sorted(tasks):
        for f in measure(experience, paths[da], paths[db], i, j, covered[da, db]):
            a, b = f["arm"], f["other"]
            ident = (a["draw"], a["cut"], b["draw"], b["cut"])
            ref = best.get(f["state"])
            f["history"] = ref[0] if ref else None
            credit = 0.0
            if (
                ref
                and a["draw"] in fresh
                and b["draw"] == ref[1]
                and b["cut"] == ref[2]
                and not f["terminal"]
                and not f["route"]
                and a["cut"] >= paths[a["draw"]].start
                and any((e["effect"] or 0) > EPS for e in f["effects"])
            ):
                saved = next((gain for k,l,_,_,_,gain in retained_intervals.preserved_intervals(
                    paths[a["draw"]], paths[b["draw"]], a["cut"], b["cut"], set())
                    if (k,l)==(a["cut"],b["cut"])), 0.)
                f["retained"] = saved
                credit = max(0.0, min(saved, ref[0] - a["remaining"]))
            good = [e for e in f["effects"] if (e["effect"] or 0) > EPS]
            if f["route"]:
                good = []
            if good:
                if (
                    a["draw"] in fresh
                    and a["cut"] >= paths[a["draw"]].start
                    and f["lead"] > EPS
                    and f["finish"] > EPS
                ):
                    k = a["draw"], b["draw"]
                    if k not in junctions or a["cut"] < junctions[k][2]:
                        junctions[k] = (
                            rr,
                            a["draw"],
                            a["cut"],
                            b["draw"],
                            f["state"],
                            f["lead"],
                            f["terminal"],
                        )
                card = dict(f, effects=good)
                score = (
                    not f["terminal"],
                    f["lead"] > 0,
                    f["finish"] > 0,
                    max(e["effect"] for e in good),
                )
                if f["state"] not in cards or score > cards[f["state"]][0]:
                    cards[f["state"]] = score, card
                msg = (
                    f"{a['draw']} and {b['draw']} reached {'completion' if f['terminal'] else 'the next shared state'} "
                    f"in {a['join']-a['arrival']:g} and {b['join']-b['arrival']:g}; "
                    f"whole remaining {a['remaining']:g} and {b['remaining']:g}. "
                    "Several operations can contribute."
                )
                slow, fast = (b, a) if f["lead"] > 0 else (a, b)
                lessons.setdefault(
                    f["state"], (f["state"], "coordination", slow["draw"], fast["draw"], abs(f["lead"]), msg)
                )
            if rr is None:
                continue
            if not f["route"] and f["join_state"]:
                if f["state"] not in contests:
                    path, cut = paths[a["draw"]], a["cut"]
                    mark = path.mark[cut]
                    legal = [t for t, ok in enumerate(experience.net.enabled(mark)) if ok]
                    contests[f["state"]] = list(competing_starts(experience, mark, path.timers[cut], legal))
                f["competing_starts"] = [c for c in contests[f["state"]]
                                         if c["first"]==a["action"] and c["waiter"]==b["action"]]
            records.append((rr, *ident, f["state"], f["lead"], f["finish"], credit, json.dumps(f)))
            if f["route"] or a["draw"] not in fresh or a["cut"] < paths[a["draw"]].start:
                continue
            for e in f["effects"]:
                success = (e["effect"] or 0) > EPS and min(f["lead"], f["finish"]) > EPS
                why = (
                    "comparable starts were not observed"
                    if e["effect"] is None
                    else f"local effect {e['effect']:+g}, endpoint lead {f['lead']:+g}, finish lead {f['finish']:+g}"
                )
                if e["lost_ready_start"]:
                    why = "another ready start lost capacity; " + why
                for clause in clause_keys(e):
                    key = (" ".join(clause), f["state"])
                    flags = support.setdefault(key, [False, False, None])
                    flags[0] |= success
                    if not success:
                        flags[1] = True
                        flags[2] = f"{a['draw']} at cut {a['cut']} against {b['draw']}: {why}."
    if rr is None:
        return list(lessons.values())[:16]
    retained_intervals.observe(experience, rr, current, paths, best)
    for row in rows:
        if row["draw_id"] in fresh:
            retained_intervals.observe_revision(experience, rr, row, paths)
            retained_intervals.observe_replay_loss(experience, rr, row, paths)
    experience.con.executemany(
        "insert or replace into system_coordination_junction values (?,?,?,?,?,?,?)", junctions.values()
    )
    experience.con.executemany(
        "insert or replace into system_resource_contrast values (?,?,?)",
        [(rr, key, json.dumps(card)) for key, (_, card) in cards.items()],
    )
    experience.con.executemany(
        "insert or replace into system_coordination_support values (?,?,?,?,?,?)",
        [(rr, *key, *values) for key, values in support.items()],
    )
    experience.con.executemany(
        "insert or replace into system_coordination values (?,?,?,?,?,?,?,?,?,?)", records
    )
    return list(lessons.values())[:16]
