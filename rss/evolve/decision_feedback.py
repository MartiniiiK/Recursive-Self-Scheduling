"""Measured contrasts between different model choices at an identical timed state."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from rss.intention.dispatch_experience import dispatch_state_key
from rss.evolve.plan_experience import remember_examples


@dataclass(frozen=True)
class Observation:
    draw: str
    cut: int
    action: int
    remaining: float
    wait: float
    window: tuple
    elapsed: float
    largest_wait: tuple
    end: str


def wave_lessons(rows, experience, *, record_examples_round=None):
    """Compare only new decisions. The elapsed short window and terminal cost are separate."""
    by_state = defaultdict(dict)
    for row in rows:
        witness = row.get("witness")
        if not (witness and row.get("exact") and row.get("replay_ok")
                and row.get("outcome") == "completed" and row.get("J") is not None):
            continue
        start = len(row["anchor"]["prefix"])
        for cut in range(start, len(witness.actions)):
            marking = witness.states[cut - 1] if cut else experience.net.start
            residual = witness.rs[cut - 1] if cut else experience.initial_residual
            now = witness.g[cut - 1] if cut else 0.0
            key = dispatch_state_key(marking, residual)
            action = witness.actions[cut]
            remaining = row["J"] - now
            previous = by_state[key].get(action)
            if previous and previous[0].remaining <= remaining:
                continue
            stop = min(cut + 4, len(witness.actions))
            latest_wait = max(range(cut, stop), key=lambda step: witness.deltas[step])
            obs = Observation(row["draw_id"], cut, action, remaining, witness.deltas[cut],
                              tuple(witness.actions[cut:stop]), witness.g[stop - 1] - now,
                              (witness.actions[latest_wait], witness.deltas[latest_wait]),
                              dispatch_state_key(witness.states[stop - 1], witness.rs[stop - 1]))
            by_state[key][action] = obs, marking, residual
    lessons = []
    for key, arms in by_state.items():
        for left, right in combinations(arms.values(), 2):
            (fast, marking, residual), (slow, _, _) = sorted((left, right), key=lambda arm: arm[0].remaining)
            gap = slow.remaining - fast.remaining
            if gap <= 1e-9 or (slow.end == fast.end and abs(slow.elapsed - fast.elapsed) <= 1e-9):
                continue
            m = np.asarray(marking)
            clocks = np.asarray(residual).reshape(experience.shape)
            phase = max(0, experience.net.phi(m) - experience.initial_level)
            pattern = experience._rivals(slow.action, m, clocks, (slow.action, fast.action), phase).get(fast.action)
            if not pattern:
                continue
            def describe(o):
                order = " ".join(f"T{t}" for t in o.window)
                wait_action, duration = o.largest_wait
                releases = ",".join(f"p{p}" for p in experience.releases[wait_action])
                effect = f" releases {releases}" if releases else ""
                return (f"{o.draw}@{o.cut} [{order}]: first wait {o.wait:g}, "
                        f"window elapsed {o.elapsed:g} (largest wait T{wait_action} "
                        f"+{duration:g}{effect}), full remaining {o.remaining:g}")
            fact = f"Slower {describe(slow)}. Faster {describe(fast)}. Observed completion gap {gap:g}."
            lessons.append((max(slow.cut, fast.cut), (key, pattern, slow.draw, fast.draw, gap, fact),
                            slow, fast))
    # Keep the earliest informative divergence for each pair of trajectories.
    selected = {}
    for _, lesson, slow, fast in sorted(lessons, key=lambda item: item[:2]):
        pair = tuple(sorted(lesson[2:4]))
        selected.setdefault(pair, (lesson, slow, fast))
    best = sorted(selected.values(), key=lambda item: -item[0][4])[:16]
    if record_examples_round is not None:
        remember_examples(experience.con, experience.net, record_examples_round,
                          [(lesson[0], slow, fast) for lesson, slow, fast in best],
                          {r["draw_id"]: r.get("witness") for r in rows})
    return [lesson for lesson, _, _ in best]
