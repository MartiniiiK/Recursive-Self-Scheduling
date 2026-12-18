"""Read-only audit of the published 93ae8f9 ledger. No sampling or training.

Rebuild off-draft prompts at the recorded segment boundaries. Use the real
Qwen tokenizer to check the actual text and budget, never infer exposure
from a pre-compression list. The archived actions are an input to the audit,
not predictions under the new prompts.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.check_reference_ledger import open_archive, runner_for
from rss.core.full_schedule import State, remaining_bound
from rss.evolve.agent_archive import _read_case
from rss.evolve.briefing import system_status_topology
from rss.evolve.plan_experience import chosen_rule
from rss.evolve.system_rollout import (
    _BranchCohort,
    _Episode,
    _messages,
    _resource_topology,
    _round_feedback,
    token_digest,
)
from rss.intention.dispatch_experience import dispatch_state_key
from rss.intention.system_experience import SystemTarget


def episode_at(case, name, slot, anchor, cut):
    info = anchor["system"]
    live = case(name)
    parent = case(info["parent_draw"])
    revision = info.get("revision") or {}
    prefix = tuple(anchor["prefix"])
    edits = [e for e in revision.get("sampled_edits", []) if e["start"] <= cut]
    target = SystemTarget(
        prefix,
        parent.draw,
        info["baseline"],
        info["historical_action"],
        anchor["clock"],
        info["target_finish_bound"],
        "",
        info["state_key"],
        tuple(info["target_actions"]),
        info["reference_draw"],
        info["reference_cut"],
    )
    mark, timers, clock, _ = live.steps[cut]
    ep = _Episode(
        slot,
        prefix,
        State(tuple(mark), tuple(timers), clock),
        anchor,
        target,
        branch=_BranchCohort(info["branch_group"], info["start_group"]),
        portfolio="replay",
        actions=live.actions[:cut],
        segments=[x for x in info["segments"] if x["start"] < cut],
        cases=tuple(case(k) for k in info["archive_cases"]),
        draft=parent if revision else None,
        edit_cuts=tuple(revision.get("cuts", ())),
        draft_cursor=edits[-1]["source_cut"] if edits else len(prefix),
        plan=info["scheduling_plan"],
        example=info.get("plan_example"),
        references=info["selected_evidence"],
        contrast=info.get("archive_contrast", ""),
    )
    ep.fired_steps = [
        dict(action=live.actions[k], clock=live.steps[k][2], delta=live.steps[k][3])
        for k in range(len(prefix), cut)
    ]
    if ep.example:
        _, own = chosen_rule(info["plan_choice"], ep.example, name)
        if own:
            ep.rules = [own]
    return ep


def expected_overlap(net, topo, source, k):
    """Use witness clocks and Petri-net arcs, independently of the prompt renderer."""
    t = source.actions[k]
    if t not in topo.moves:
        return None
    dest = topo.moves[t][1]
    duration = float(net.op_time[dest])
    if not duration:
        return ()
    m, residual, _, wait = source.steps[k]
    timers = np.asarray(residual).reshape(len(m), -1)
    return tuple(
        (int(p), int(dest), float(min(duration, max(0, clock - wait))))
        for p in net.job_places
        if net.op_time[p] > 0
        for clock in timers[p, : int(m[p] - net.minus[p, t])]
        if clock > 0
    )


def verify_rows(net, topo, ep, manifest, text, live, draft, legal, old, stats):
    events = {(x["draw"], x["transition"]): x for x in manifest["progress"]}
    assert len(events) == len(manifest["progress"]) == len(ep.cases) * len(legal)
    assert not manifest["omitted_progress"]
    assert manifest["legal"] == sorted(manifest["offered"]) == legal
    assert "Offered first choices" in text and "Clock " in text
    compact = "T#next count" in text
    matched = prev = 0
    for c in ep.cases:
        for t in legal:
            item = events[c.draw, t]
            # Index the archived actions independently, including any prefix.
            places = [i for i, a in enumerate(c.actions) if a == t]
            occurrence = live.actions[: len(ep.actions)].count(t) + 1
            assert item["occurrence"] == occurrence
            m = ep.state.marking
            timers = np.asarray(ep.state.residual).reshape(len(m), -1)
            wait_now = max(
                (
                    timers[p, m[p] - 1]
                    for p in net.job_places
                    if net.minus[p, t] and net.op_time[p] and m[p] <= timers.shape[1]
                ),
                default=0.0,
            )
            assert item["live_wait"] == wait_now
            k = places[occurrence - 1] if occurrence <= len(places) else None
            assert item["cut"] == k
            tag = f"T{t}#{occurrence}"
            alias = item["alias"]
            lines = [
                line
                for line in text.splitlines()
                if line.startswith(tag + " " if compact else alias + " " + tag + " ")
            ]
            assert len(lines) == 1, (c.draw, tag, lines)
            if k not in c.steps:
                status = "unmeasured" if k is not None else "unobserved" if c.cost is None else "absent"
                assert item["status"] == status and "source_time" not in item
                assert status in lines[0]
                stats[status] += 1
                if c.draw == draft.draw:
                    stats["absent_draft"] += 1
                continue
            _, _, clock, wait = c.steps[k]
            assert item["status"] == "measured"
            assert (item["source_time"], item["source_wait"]) == (clock + wait, wait)
            if "overlap_then" in item:
                assert item["overlap_then"] == expected_overlap(net, topo, c, k)
                stats["historical_windows_checked"] += 1
                if compact and item["overlap_then"]:
                    times = ",".join(f"p{p}={value:g}" for p, _, value in item["overlap_then"])
                    assert f"[{times}]" in lines[0]
            expected = (
                f"{alias}@{k}={clock+wait:g}/{wait:g}"
                if compact
                else f"@{k} {clock+wait:g} w{wait:g}/{item['live_wait']:g}"
            )
            assert expected in lines[0], (c.draw, expected, lines)
            if c.draw == draft.draw:
                matched += 1
                prev += int((draft.draw, k) in old)
    stats["matched_draft"] += matched
    stats["old_matched_draft"] += prev
    stats["new_covered"] += bool(matched)
    stats["old_covered"] += bool(prev)
    stats["legal"] += len(legal)


def audit(r):
    db = r.store.con
    topology = _resource_topology(r.net)
    physical = system_status_topology(r.net)
    case = lru_cache(maxsize=256)(lambda name: _read_case(r, name))
    costs = dict(db.execute("select draw_id,J from draw"))
    rounds = dict(db.execute("select draw_id,round_id from draw"))
    feedback = lru_cache(None)(lambda rr: _round_feedback(r, rr))
    # A final state-witness cache can have overwritten the earlier observation.
    # Reconstruct the round-frozen per-action durations from published visits.
    visits = defaultdict(list)
    for rr, key, action, remaining, name, cut in db.execute(
        "select round_id,state_key,action,remaining,draw_id,cut from system_visit"
    ):
        visits[key].append((rr, action, remaining, name, cut))
    wave_one = {
        rr: (best, n)
        for rr, best, n in db.execute(
            """select round_id,min(J),count(J) from draw where exact and replay_ok
           and json_extract(anchor_json,'$.system.wave')=1 group by round_id"""
        )
    }
    stats, levels, draws = Counter(), Counter(), set()
    for rr, slot, name, raw, best in db.execute(
        """
            select d.round_id,d.slot,d.draw_id,d.anchor_json,r.incumbent_before
            from draw d join round r using(round_id)
            where d.round_id>0 and d.J is not null order by d.round_id,d.slot"""
    ):
        anchor = json.loads(raw)
        s = anchor["system"]
        if s["root"] or costs[s["parent_draw"]] is None:
            continue
        live, draft = case(name), case(s["parent_draw"])
        assert all(rounds[k] < rr for k in s["archive_cases"])
        r.ledger = NS(best_J=best)
        reports = feedback(rr)
        if s["wave"] == 2 and rr in wave_one:
            winner, n = wave_one[rr]
            if n:
                reports += f" First wave this round: best verified {winner:g} across {n} completions."
        for seg in s["segments"]:
            cut = seg["start"]
            if live.actions[:cut] == draft.actions[:cut] or len(seg["offered_menus"][0]) < 2:
                continue
            key = dispatch_state_key(*live.steps[cut][:2])
            if key in draft.cuts_by_state:
                continue
            # Check that this tokenizer reproduces what was delivered before
            # using it to measure a different prompt for the same live state.
            sha = seg["prompt_sha"]
            original = json.loads(r.store.prompt_text(sha))
            assert r.policy.encode_schedule_prompt_full(original) == r.store.prompt_ids(sha)
            ep = episode_at(case, name, slot, anchor, cut)
            seen = {}
            for when, t, cost, source, k in visits[key]:
                if when < rr and (t not in seen or cost < seen[t][0]):
                    seen[t] = cost, source, k
            ep.observations = NS(states={key: seen})
            legal = list(map(int, np.flatnonzero(r.net.enabled(np.asarray(ep.state.marking)))))
            assert legal == seg["offered_menus"][0]
            before = r.roller.steps_simulated
            budget = min(20, remaining_bound(r.net, ep.state.marking), r.net.H_bound - cut)
            if cut < 24 and sum(bool(x.get("refresh_event")) for x in ep.segments) < 2:
                budget = min(8, budget)
            snapshot = (ep.state, ep.draft_cursor, ep.edit_cuts, tuple(ep.actions))
            msgs = _messages(r, ep, rr, budget, None, topology, physical, reports, None)
            assert snapshot == (ep.state, ep.draft_cursor, ep.edit_cuts, tuple(ep.actions))
            assert ep.rejoin is None and not ep.copied
            assert r.roller.steps_simulated - before == len(legal)
            manifest = ep.reference_manifest
            ids = r.policy.encode_schedule_prompt_full(msgs)
            assert token_digest(ids) == manifest["token_digest"]
            assert len(ids) == manifest["n_tokens"] <= 2600
            assert manifest["state"] == key and manifest["reference_J"] == s["baseline"]
            old = {(x["draw"], x["cut"]) for x in seg["reference_manifest"]["events"]}
            text = msgs[-1]["content"]
            verify_rows(r.net, physical, ep, manifest, text, live, draft, legal, old, stats)
            stats["elided_sources"] += int(manifest["shown_ids"] != manifest["selected_ids"])
            levels[manifest["level"]] += 1
            stats["max_tokens"] = max(stats["max_tokens"], len(ids))
            stats["copied_before"] += any(c["stop"] <= cut for c in s.get("revision", {}).get("copied", []))
            stats["free"] += ep.draft is None
            draws.add(name)
            if name == "r82-system-7":
                printed = [(x["transition"], x["occurrence"], x["cut"]) for x in manifest["progress"]]
                print(name, cut, "(transition, occurrence, absolute cut)", printed, flush=True)
                assert sorted(printed) == {51: [(5, 3, 54), (19, 4, 57)], 59: [(5, 4, 58), (12, 3, 53)]}[cut]
    print("draws", len(draws), "levels", dict(levels), "checks", dict(stats))
    assert (len(draws), sum(levels.values()), stats["legal"]) == (412, 1301, 4830)
    assert not stats["elided_sources"] and not levels["minimal"]
    assert stats["historical_windows_checked"] == 8331
    assert (stats["matched_draft"], stats["absent_draft"], stats["new_covered"]) == (4645, 185, 1301)
    assert (stats["old_matched_draft"], stats["old_covered"]) == (393, 350)
    assert (stats["copied_before"], stats["free"]) == (128, 190)
    assert not r.roller.rollouts and not r.cost["model_calls"] and not db.total_changes
    print("check_progress_ledger OK, 0 model calls, 0 rollouts, 0 archive writes")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        type=Path,
        default=ROOT / "docs/results/RSS_93ae8f9_ChenFig6_444_96r_s1/ChenFig6_444/record.sqlite.xz",
    )
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    with ExitStack() as stack:
        audit(runner_for(open_archive(stack, args.db), args.tokenizer))
