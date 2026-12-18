"""Read-only wave-2 audit against an archived RSS-RL v2.1 record.sqlite[.xz].

The archive predates the new sampler. Check exact statements about recorded
histories, reconstruct the old P0/P1 ledger, and exercise the new grammar
and Turn reader on the portions that remain supported. No policy is loaded.
Temporary normalized logits are fixtures, never estimates of Qwen's logits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from check_turn_samples import history_runner  # imports rss before torch
import numpy as np

from rss.core.siphon import MASK_MODE, siphon_guard
from rss.evolve.agent_archive import _first_screen
from rss.evolve.system_rollout import OpeningGrammar
from rss.evolve.system_training import turn_samples
from rss.evolve.turn_objective import turn_block
from rss.evolve.wave_experience import observe


def independent_certificate(net):
    """Literal decreasing empty set, independent of the production queue."""
    arcs = [(set(np.flatnonzero(i)), set(np.flatnonzero(o)))
            for i, o in zip(net.minus.T, net.plus.T)]
    goal = set(np.flatnonzero(net.goal))

    @lru_cache(maxsize=32768)
    def proof(marking):
        empty = {i for i, n in enumerate(marking) if n == 0}
        while True:
            old = empty.copy()
            for inputs, outputs in arcs:
                if inputs.isdisjoint(old):
                    empty.difference_update(outputs)
            if empty == old:
                return tuple(sorted(empty)) if empty & goal else ()

    return proof


def check_credit(runner, draws, rr, counts):
    """Legacy ledgers must keep their original (unfiltered) conditional law."""
    r = rr["round"]
    archived = rr["update"]
    version, = {d["policy_id"] for d in draws}
    samples, restored = turn_block(runner, draws, r, r, version, [])
    runner.block_log.append(dict(rounds=[r], **restored))
    assert len(archived["turn_credit"]) == len(restored["turn_credit"]) == len(draws)
    matched = 0
    for draw, old, actual in zip(draws, archived["turn_credit"], restored["turn_credit"]):
        assert draw["draw_id"] == old["draw_id"] == actual["draw_id"]
        assert old["outcome"] == actual["outcome"]
        assert old["delivery_gain"] == actual["delivery_gain"]
        assert len(old["turns"]) == len(actual["turns"])
        for before, after in zip(old["turns"], actual["turns"]):
            for key in ("index", "prompt_sha", "action_indices", "pre_features"):
                assert before[key] == after[key]
            assert math.isclose(before["advantage"], after["advantage"], abs_tol=1e-8)
            if old["outcome"] == "physical_deadlock":
                assert after["advantage"] <= 0
            counts["P1_turns"] += 1
            obs = before["absorption"]
            if obs["actions"] is None:
                continue
            assert [a["index"] for a in obs["actions"]] == after["action_indices"]
            for a in obs["actions"]:
                assert a["transition"] == draw["actual"][a["index"]]
                assert a["label_id"] == runner.labels[a["transition"]]
            change = math.fsum(a["logp_after"] - a["logp_before"] for a in obs["actions"])
            assert math.isclose(change * after["advantage"], obs["M_PG"], abs_tol=1e-8)
            counts["P0_actions"] += len(obs["actions"])
            matched += 1
    assert matched == archived["turn_absorption"]["measured_turns"]
    counts["P0_turns"] += matched
    assert len(samples) == sum(len(d["turns"]) for d in restored["turn_credit"])


def check_markings(net, draw, proof, counter):
    """Check every sampled, inherited and copied firing, including deadlocks."""
    system = draw["anchor"]["system"]
    actions = draw["actual"]
    depth = len(draw["anchor"]["prefix"])
    guard = siphon_guard(net)
    markings = [tuple(net.start)]
    first = None
    menus = []
    for k, action in enumerate(actions):
        m = markings[-1]
        physical = tuple(map(int, np.flatnonzero(net.enabled(m))))
        assert action in physical
        alternatives = {a: proof(net.fire(m, a)) for a in physical}
        expected = {a: cert for a, cert in alternatives.items() if cert}
        allowed = tuple(a for a in physical if a not in expected) or physical
        assert guard.menu(m, physical) == (allowed, expected)
        menus.append((physical, allowed))
        counter["physical_choices_checked"] += len(physical)
        counter["steps"] += 1
        if allowed != physical:
            counter["mixed_menus"] += 1
        after = net.fire(m, action)
        if draw["J"] is not None:
            assert list(after) == draw["witness"]["states"][k]
            assert action not in expected, (draw["draw_id"], k)
        elif k >= depth:
            step = system["failed_steps"][k-depth]
            assert step["marking"] == list(m) and step["action"] == action
            assert step["legal"] == list(physical)
        if action in expected and first is None:
            first = k
        markings.append(after)
    if draw["J"] is None:
        assert system["physical_deadlock"]
        assert system["failure_end"]["marking"] == list(markings[-1])
        counter["deadlocks"] += 1
    else:
        assert markings[-1] == tuple(net.goal)
        counter["completed_preserved"] += 1
    if first is not None:
        counter["proof_before_stop"] += int(first + 1 < len(actions))
        if first < depth:
            counter["inherited_proof"] += 1
        else:
            segment, = [s for s in system["segments"] if s["start"] <= first < s["stop"]]
            counter["segment_start_proof" if first == segment["start"] else "inside_segment_proof"] += 1
            counter["proof_with_alternative"] += int(actions[first] not in menus[first][1])
    return markings, menus, first


def check_grammar(runner, draw, menus, first, counts, cache):
    """Compare production grammar with the independent mask at each token."""
    system = draw["anchor"]["system"]
    wave = system["wave"]
    guard = siphon_guard(runner.net) if wave == 2 else None
    projected = deepcopy(draw) if guard and first is None else None
    positions = set()
    for i, seg in enumerate(system["segments"]):
        start = seg["start"]
        plan = draw["actual"][start:seg["stop"]]
        base = runner._grammar(seg["marking"], physical=True)
        grammar = OpeningGrammar(base, guard=guard, marking=seg["marking"])
        offered, checks = [], []
        for offset, t in enumerate(plan):
            k = start + offset
            physical, filtered = menus[k]
            assert tuple(seg["offered_menus"][offset]) == physical
            menu = list(filtered if guard else physical)
            # This is pointwise at recorded prefixes. Some are unreachable
            # under the new sampler and must never be used as new samples.
            assert list(grammar(plan[:offset])) == menu
            assert grammar.permits(plan[:offset], t) == (t in menu)
            counts["sampled_menus_checked"] += 1
            offered.append(menu)
            if projected:
                checks.append(grammar.siphon_check(plan[:offset]))
                if len(menu) > 1:
                    assert k not in positions
                    positions.add(k)
        if projected:
            # The old run did not store every sibling logit. Exercise the
            # support and forced-token accounting with an explicit test law.
            new = projected["anchor"]["system"]["segments"][i]
            lp = [-math.log(len(m)) for m in offered]
            new.update(mask_mode=MASK_MODE, siphon_checks=checks, offered_menus=offered,
                       step_logps=lp, logq=math.fsum(lp))
    if projected:
        segments = projected["anchor"]["system"]["segments"]
        projected["logq"] = projected["logq_old"] = math.fsum(seg["logq"] for seg in segments)
        parts = turn_samples(runner, projected, draw["policy_id"], cache)
        recovered = []
        for part in parts:
            active = part["token_mask"] or [1] * len(part["plan"])
            for offset, free in enumerate(active):
                k = part["start"] + offset
                assert tuple(part["allowed"](part["plan"][:offset])) == menus[k][1]
                if free:
                    recovered.append(k)
        assert sorted(positions) == recovered, draw["draw_id"]
        counts["projected_free_tokens"] += len(recovered)
        counts["projected_draws"] += 1


def check_experience(runner, draw, markings, first, counts):
    """Integrate capacity using recorded durations, including partial cases."""
    net = runner.net
    s = draw["anchor"]["system"]
    e = observe(net, {**draw, "system": s}, runner._roll().R0)
    assert e.draw == draw["draw_id"] and e.J == draw["J"]
    assert e.certificate == (first + 1 if first is not None else None)
    assert e.deadlock == (e.J is None)
    if e.J is not None:
        start = 0
        clock = 0.
        delta = draw["witness"]["deltas"]
        residual = [runner._roll().R0, *draw["witness"]["rs"][:-1]]
    else:
        start = len(draw["anchor"]["prefix"])
        clock = draw["anchor"]["clock"]
        delta = [x["delta"] for x in s["failed_steps"]]
        residual = [x["residual"] for x in s["failed_steps"]]
    assert start == e.start and clock == e.begin
    assert len(e.events) == len(delta) == len(draw["actual"])-start
    assert math.isclose(e.end - clock, math.fsum(delta), abs_tol=1e-6)
    for p in net.resource_places:
        idle = math.fsum(d * m[p] for d, m in zip(delta, markings[start:]))
        area = net.start[p] * math.fsum(delta)
        assert math.isclose(e.free[p], idle, abs_tol=1e-6)
        assert math.isclose(e.occupancy[p], area - idle, abs_tol=1e-6)
    routes = {int(t) for p in net.job_places if np.count_nonzero(net.minus[p]) > 1
              for t in np.flatnonzero(net.minus[p])}
    actual = Counter(draw["actual"][start:])
    assert e.routes == {a: actual[a] for a in routes}
    for k, (event, dt, timers) in enumerate(zip(e.events, delta, residual), start):
        m = markings[k]
        assert event.index == k+1 and event.action == draw["actual"][k]
        assert event.marking == m and math.isclose(event.at, clock, abs_tol=1e-6)
        clock += dt
        assert math.isclose(event.until, clock, abs_tol=1e-6)
        for p in net.resource_places:
            assert m[p]-event.taken.count(p)+event.released.count(p) == markings[k+1][p]
        # Two or more jobs are being processed until the second-longest
        # current remaining duration expires, or this event fires.
        timers = np.asarray(timers).reshape(runner._roll().R0.shape)
        assert event.processing == tuple(p for p in net.job_places
                                         if net.op_time[p] > 0 and np.any(timers[p, :m[p]] > 0))
        # Independently count ready tokens and physical resource deficits.
        blocked = []
        for t in range(net.n_t):
            inputs = [p for p in net.job_places if net.minus[p, t]]
            if not inputs or any(
                    m[p] < net.minus[p, t] or (net.op_time[p] > 0 and (
                        m[p] > timers.shape[1]
                        or np.count_nonzero(timers[p, :m[p]] == 0) < net.minus[p, t]))
                    for p in inputs):
                continue
            missing = [f"p{p}" for p in net.resource_places if m[p] < net.minus[p, t]]
            if missing:
                blocked.append(f"T{t} needs " + ",".join(missing))
        assert event.blocked == tuple(blocked)
        counts["ready_blocked_observations"] += len(blocked)
        active = [v for p in net.job_places if net.op_time[p] > 0 for v in timers[p, :m[p]] if v > 0]
        overlap = min(dt, sorted(active)[-2]) if len(active) >= 2 else 0.
        assert math.isclose(sum(b-a for a, b, _ in event.overlap), overlap, abs_tol=1e-6)
        counts["observed_steps"] += 1
    assert e.draw in e.summary() and e.draw in e.at(net.start, runner._roll().R0, 0.)
    return e


def check_screen(evidence, groups, cfg, r):
    """Pass real wave-one rows through the production common navigation screen.

    The old run contains no such choices. Use a deterministic, uneven law
    for the mask, deliberate single-token stand-ins and a memory-only store.
    """
    n = len(groups)
    if n < 2 or len(set(groups.values())) != 1 or len(evidence) + 3 > 52:
        return 0
    calls, saved = [], []

    def capture(kind, text, count, ids):
        saved.append(text)
        return hashlib.sha256((kind + "\x00" + text).encode()).hexdigest()

    def distribution(ids, allowed, size, *, temperature, label_ids):
        calls.append(len(ids))
        assert temperature == cfg.temperature and allowed == list(range(size))
        assert label_ids == list(range(size))
        weights = np.arange(1, size+1, dtype=float)
        return (weights / weights.sum()).tolist()

    stub = SimpleNamespace(policy_choice_labels=lambda size: list(range(size)),
                           encode_intent_prompt=lambda msgs: [1], choice_distribution=distribution)
    runner = SimpleNamespace(policy=stub, store=SimpleNamespace(put_prompt=capture),
                             cfg=cfg, cost=Counter())
    menu = [("None", None), ("Incumbent", "incumbent"), ("Browse", "history")]
    logs = [[] for _ in groups]
    choices = _first_screen(runner, [menu]*n, ["Study observations"]*n, logs,
                            evidence, list(groups.values()), r, "fixture")
    assert len(calls) == len(saved) == runner.cost["model_calls"] == 1
    rows = [log[0] for log in logs]
    assert all(len(log) == 1 for log in logs)
    assert len({x["prompt_sha"] for x in rows}) == 1
    events = {e.draw: e for e in evidence}
    keys = rows[0]["options"]
    assert set(keys) == set(events) | {key for _, key in menu}
    assert all(key in saved[0] for key in events)
    assert sorted(x["stratum"] for x in rows) == list(range(n))
    p = np.arange(1, len(keys)+1, dtype=float)
    p /= p.sum()
    edges = np.r_[0., np.cumsum(p)]
    edges[-1] = 1.
    for key, x in zip(choices, rows):
        u, s, a = x["u"], x["stratum"], x["choice"]
        assert x["options"] == keys and key == keys[a]
        assert s/n <= u < (s+1)/n and edges[a] <= u < edges[a+1]
        np.testing.assert_allclose(x["probabilities"], p, rtol=1e-12)
        assert math.isclose(x["marginal_logp"], math.log(p[a]))

    # Exact interval lengths verify the law after random assignment.
    # Conditional hit indicators below are a mathematical fixture only.
    strata = np.arange(n, dtype=float)[:, None]
    by_stratum = n * np.maximum(0., np.minimum((strata+1)/n, edges[1:])
                               - np.maximum(strata/n, edges[:-1]))
    np.testing.assert_allclose(by_stratum.mean(axis=0), p, atol=1e-12)
    for z in {e.J for e in evidence if e.J is not None}:
        hits = np.array([float(k in events and events[k].J is not None and events[k].J <= z)
                         for k in keys])
        assert np.prod(1 - by_stratum @ hits) <= (1 - p @ hits)**n + 1e-12
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="v2.1 result directory or record.sqlite[.xz]")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so all assertions are enabled")
    counts = Counter()
    waves = {1: Counter(), 2: Counter()}
    with history_runner(args.record) as runner:
        runner.block_log = []
        proof = independent_certificate(runner.net)
        for rr in runner.store.rounds():
            r = rr["round"]
            draws = runner.store.draws(since=r, upto=r)
            assert len(draws) == runner.cfg.slots
            split = 2*((len(draws)+3)//4)
            check_credit(runner, draws, rr, counts)
            evidence, groups, cache = [], Counter(), {}
            for slot, d in enumerate(draws):
                s = d["anchor"]["system"]
                w = s["wave"]
                assert w == 1 + (slot >= split)
                assert not any(seg.get("mask_mode") for seg in s["segments"]), "use a pre-guard archive"
                markings, menus, first = check_markings(runner.net, d, proof, waves[w])
                check_grammar(runner, d, menus, first, waves[w], cache)
                if w == 1:
                    evidence.append(check_experience(runner, d, markings, first, waves[w]))
                else:
                    groups[s["start_group"]] += 1
            strata = check_screen(evidence, groups, runner.cfg, r)
            counts["fixture_screens"] += int(strata > 0)
            counts["fixture_strata"] += strata
            counts["rounds"] += 1
        assert counts["rounds"] > 0
        assert runner._roll().rollouts == runner._roll().steps_simulated == 0
        print(json.dumps(dict(instance=runner.net.name, record=str(args.record), waves=waves,
                              **counts), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
