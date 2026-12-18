"""Check real archive menu rendering and pre-round timing evidence without training."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rss.core.full_schedule import tail_time
from rss.evolve.agent_archive import _read_case, _timed_observations, choose_agendas
from rss.evolve.replay_timing import CutTimes, Observation
from rss.intention.dispatch_experience import dispatch_state_key
from tools.check_reference_ledger import open_archive, runner_for


def verify(r):
    """The fixture supplies examples, never policy rules. Only committed rows are read."""
    db, net = r.store.con, r.net
    initial_key = dispatch_state_key(net.start, r.roller.R0.ravel())
    case = lru_cache(maxsize=96)(lambda name: _read_case(r, name))
    costs, rounds, by_state, groups = {}, {}, defaultdict(list), defaultdict(list)
    for rr, name, slot, cost, raw in db.execute(
        "select round_id,draw_id,slot,J,anchor_json from draw order by round_id,slot"
    ):
        costs[name], rounds[name] = cost, rr
        if cost is not None:
            by_state[initial_key].append(Observation(name, 0, 0.0, cost))
        if rr:
            anchor = json.loads(raw)
            system = anchor["system"]
            if slot == system["start_group"] and not system["root"]:
                groups[rr].append(
                    (system["parent_draw"], len(anchor["prefix"]), system["state_key"], system["baseline"])
                )
    for key, name, n, arrival, remaining in db.execute(
        "select state_key,draw_id,cut,arrival,remaining from system_visit"
    ):
        by_state[key].append(Observation(name, n, arrival, remaining))

    def actual(name, cut):
        mark, residual, arrival, _ = case(name).steps[cut]
        remaining = None if costs[name] is None else costs[name] - arrival
        return dispatch_state_key(mark, residual), Observation(name, cut, arrival, remaining)

    def compare(rr, key, early, short):
        prior = [v for v in by_state[key] if rounds[v.draw] < rr]
        if not prior:
            assert early is short is None
            return
        assert early in prior and short in prior
        assert early.arrival == min(v.arrival for v in prior)
        assert short.remaining == min(v.remaining for v in prior)
        for visit in (early, short):
            assert actual(visit.draw, visit.cut) == (key, visit)

    counts = Counter()
    for rr, chosen in groups.items():
        keys = {row[2] for row in chosen}
        past = {name: j for name, j in costs.items() if rounds[name] < rr}
        found = _timed_observations(db, keys, rr, past, initial_key)
        for name, cut, key, baseline in chosen:
            actual_key, own = actual(name, cut)
            assert key == actual_key
            early, short = found.get(key, (None, None))
            compare(rr, key, early, short)
            # Check the original frozen score independently of the display code.
            assert baseline == (own.arrival + short.remaining if short else None)
            counts["groups"] += 1
            if own.remaining is not None and cut:
                counts["interior"] += 1
                counts["earlier"] += early.arrival < own.arrival

    # A deterministic menu reader reopens the incumbent by name and navigates
    # its pages. No proposal is sampled, simulated, assembled or written back.
    system = r._system
    system.tail = tail_time(net)
    system.job_output = {t: tuple(p for p in net.job_places if net.plus[p, t]) for t in range(net.n_t)}
    encoder = r.policy.encode_intent_prompt_full
    seen, by_sha = {}, {}

    def remember(kind, text, n, ids):
        assert kind == "archive_choice" and n == len(ids) <= 2600
        assert ids == encoder(json.loads(text))
        sha = hashlib.sha256(text.encode()).hexdigest()
        by_sha[sha] = seen[tuple(ids)] = json.loads(text)[-1]["content"]
        return sha

    def choose(prompts, masks, steps, size, *, label_ids, **kwargs):
        assert len(prompts) == steps == 1
        lines = seen[tuple(prompts[0])].splitlines()[1:-1]
        preference = (
            "Read incumbent",
            "No additional case",
            "Nominated cut",
            "Generate the entire remaining suffix freely",
        )
        idx = next((i for term in preference for i, line in enumerate(lines) if term in line), None)
        if idx is None:
            for i, line in enumerate(lines):
                positions = [int(k) for k in re.findall(re.escape(draft) + r"@(\d+) clock", line)]
                if positions and positions[0] <= point <= positions[-1]:
                    idx = i
                    break
        assert idx is not None, lines
        return [dict(plan=[idx], label_ids=[label_ids[idx]], choice_logq=-1.0)]

    runner = NS(
        net=net,
        _system=system,
        _roll=lambda: r.roller,
        _instance_line=lambda: "Fixture",
        store=NS(con=db, put_prompt=remember),
        cost=Counter(),
        cfg=NS(seed=1, slots=16, token_budget=2600, temperature=0.9, sample_batch=4),
        policy=NS(
            encode_intent_prompt_full=encoder, policy_choice_labels=range, sample_schedule_batch=choose
        ),
    )
    examples = [
        (41, "r26-system-0", 38, "r40-system-13"),
        (83, "r82-system-7", 6, "r31-system-0"),
        (83, "r82-system-7", 7, "r31-system-0"),
    ]
    for rr, draft, point, earlier_name in examples:
        targets, agendas = choose_agendas(runner, rr, [0, 1], 1, "", "fixture")
        assert targets[0].parent_draw == draft and len(targets[0].prefix) == point
        for decision in agendas[0].audit:
            prompt = by_sha[decision["prompt_sha"]]
            lines = prompt.splitlines()[1:-1]
            for row in decision.get("timing_rows", ()):
                key, own = actual(row["draw"], row["cut"])
                assert row["arrival"] == own.arrival and row["remaining"] == own.remaining
                early, short = (Observation(**row[k]) if row[k] else None for k in ("earliest", "shortest"))
                compare(rr, key, early, short)
                assert CutTimes(own, early, short).text() in lines[row["option"]]
                counts["rows"] += 1
                counts["rows_on_folded_screens"] += decision["partial_menu"]
            if decision.get("kind") == "start":
                (shown,) = [t for t in decision["timing_rows"] if t["option"] == decision["choice"]]
                assert shown["draw"] == draft and shown["cut"] == point
                assert shown["earliest"]["draw"] == earlier_name
                assert shown["shortest"]["draw"] == draft
                assert targets[0].reference_j == costs[draft]
                expected = (
                    f"{draft}@{point} clock 48/44 E={earlier_name}@{point} 46/53 S=own"
                    if rr == 41
                    else f"{draft}@{point} clock 9/74 E={earlier_name}@{point} 6/106 S=own"
                )
                assert expected in lines[decision["choice"]]
                print(f"R{rr}: {lines[decision['choice']][:165]}")
                counts["final_starts"] += 1
    assert (counts["groups"], counts["interior"], counts["earlier"]) == (450, 388, 82)
    assert counts["final_starts"] == len(examples)
    assert r.roller.steps_simulated == r.roller.rollouts == db.total_changes == 0
    print(dict(counts))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable the checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        type=Path,
        default=ROOT / "docs/results/RSS_93ae8f9_ChenFig6_444_96r_s1/ChenFig6_444/record.sqlite.xz",
    )
    parser.add_argument("--tokenizer", type=Path, help="Local Qwen tokenizer, no weights required")
    args = parser.parse_args()
    with ExitStack() as stack:
        print("Checking 2600", "chat tokens" if args.tokenizer else "UTF-8 bytes (content only)")
        verify(runner_for(open_archive(stack, args.db), args.tokenizer))
