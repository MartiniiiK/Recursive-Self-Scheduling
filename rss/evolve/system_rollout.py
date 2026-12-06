"""Generate complete schedules in state-conditioned, model-written segments."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from rss.core.full_schedule import State, feasible_deltas, remaining_bound
from rss.evolve.briefing import resource_block
from rss.intention.dispatch_experience import dispatch_state_key
from rss.policy.llm import choice_label


SYSTEM_LANE = "system"
SYSTEM_PROTOCOL = "system_tokens"
_SEGMENT_LENGTH = 20
_VIEWS = (
    "Track competing uses of each resource and where a job releases it.",
    "Look across machines for work that can proceed concurrently.",
    "Think ahead about the queues a firing will open up for downstream work.",
    "Consider different routes and resource orders before settling the opening.",
)


class OpeningGrammar:
    """Record a non-singleton restriction on the first firing of a segment."""

    def __init__(self, base, first_actions=None):
        self.base = base
        self.first_actions = (tuple(int(action) for action in first_actions)
                              if first_actions is not None else None)
        if self.first_actions is not None and len(set(self.first_actions)) < 2:
            raise ValueError("the opening restriction must leave a model choice")

    def __call__(self, prefix):
        if not prefix and self.first_actions is not None:
            return self.first_actions
        return self.base(prefix)


@dataclass
class _Episode:
    slot: int
    prefix: tuple[int, ...]
    state: State
    anchor: dict
    target: object
    actions: list[int] = field(default_factory=list)
    segments: list[dict] = field(default_factory=list)
    completed: bool = False
    failure: str = ""


def _resource_topology(net):
    machines = ", ".join(f"p{p} capacity {int(net.start[p])}" for p in net.resource_places)
    lines = []
    for t in range(net.n_t):
        incoming = ",".join(f"p{p}" for p in net.job_places if net.minus[p, t]) or "-"
        outgoing = ",".join(f"p{p}({int(net.op_time[p])})" for p in net.job_places
                            if net.plus[p, t]) or "-"
        take = ",".join(f"p{p}×{int(net.minus[p, t])}" for p in net.resource_places
                        if net.minus[p, t]) or "-"
        release = ",".join(f"p{p}×{int(net.plus[p, t])}" for p in net.resource_places
                           if net.plus[p, t]) or "-"
        lines.append(f"{choice_label(t)}=T{t} {incoming}→{outgoing}, "
                     f"acquire {take}, release {release}")
    lines.insert(0, "Numbers after job places are processing durations.")
    return machines, "\n".join(lines)


def _opening_subset(actions, group, slot, rng):
    """Spread sibling strata over alternatives while keeping each policy choice free."""
    if len(actions) <= 2 or len(group) < 2:
        return tuple(actions)
    options = list(actions)
    rng.shuffle(options)
    size = max(2, len(options) // 2)
    start = (group.index(slot) * size) % len(options)
    return tuple((options + options)[start:start + size])


def _messages(runner, episode, round_id, budget, opening, topology, context):
    state = episode.state
    roller = runner._roll()
    machines, links = topology
    M = np.asarray(state.marking, dtype=np.int64)
    R = np.asarray(state.residual, dtype=float).reshape(roller.R0.shape)
    legal = dict(feasible_deltas(runner.net, M, R, roller))
    runner.cost["sim_firings"] += len(legal)
    offered = list(opening) if opening is not None else list(legal)
    rng = np.random.default_rng([int(runner.cfg.seed or 0) % (2**32), round_id,
                                 episode.slot, len(episode.segments)])
    rng.shuffle(offered)
    now = "  ".join(f"{choice_label(t)} advances clock by {legal[t]:g}" for t in offered)
    active = " ".join(f"p{p}:[{','.join(f'{x:g}' for x in R[p, :int(M[p])])}]"
                      for p in runner.net.job_places if M[p])
    focus = _VIEWS[(episode.slot + round_id - 1) % len(_VIEWS)]
    required = (f"{runner._instance_line()} Resources: {machines}. "
                f"Clock {state.clock:g}; completed firings {len(episode.actions)}. "
                "Minimize the final completion time.\n"
                f"Current job tokens (remaining times): {active or '-'}\n"
                f"First legal choices (current wait): {now}\n"
                f"Scheduling lens {focus} Compare firing an independently ready job "
                "with advancing the clock to wait for another. Anticipate releases "
                "that expose work on other machines.")
    record = runner.ledger.best_J
    objective = (f"# Objective\nBest schedule verified by this run: {record:g}."
                 if record is not None else "")
    target_context = (getattr(episode.target, "evidence", "") if not episode.segments else "")
    prior = " ".join(choice_label(t) for t in episode.actions[-10:])
    tail = (f"Emit the next {budget} firing labels from this state, one label per firing. "
            f"At a finished marking use {choice_label(runner.stop_label)} to stop. "
            "The simulator will then return an updated clock and queues.")
    sections = [
        required, objective,
        f"# Recent actual firings\n{prior}" if prior else "",
        f"# Evidence from this run's schedules\n{context}" if context else "",
        f"# Evidence at this opening\n{target_context}" if target_context else "",
        resource_block(runner.net, state, top=6),
        "# Transition labels\n" + links,
        tail,
    ]
    return [{"role": "system", "content": "You construct schedules on a timed Petri net."},
            {"role": "user", "content": "\n\n".join(s for s in sections if s)}]


def _apply_segment(runner, episode, draw, first_actions):
    labels = draw["label_ids"]
    actions = draw["raw_suffix"]
    logq = draw["logq"]
    if not labels or len(actions) != len(labels) or logq is None or not math.isfinite(logq):
        episode.failure = "invalid or empty model segment"
        return
    initial = episode.state
    if first_actions is not None and actions[0] not in first_actions:
        episode.failure = "first action outside the sampled mask"
        return
    roller = runner._roll()
    M = np.asarray(initial.marking, dtype=np.int64)
    R = np.asarray(initial.residual, dtype=float).reshape(roller.R0.shape)
    clock = initial.clock
    for i, action in enumerate(actions):
        if (not 0 <= action < runner.net.n_t or labels[i] != runner.labels[action]
                or not runner.net.enabled(M)[action]):
            episode.failure = "illegal action in model segment"
            return
        delta, done, success, M, R = roller.step_at(M, R, action)
        runner.cost["sim_firings"] += 1
        if not math.isfinite(delta) or delta < 0:
            episode.failure = "invalid simulated clock advance"
            return
        clock += delta
        if done and (not success or i + 1 != len(actions)):
            episode.failure = "segment does not end at a successful terminal state"
            return
        if done:
            episode.completed = True
    start = len(episode.actions)
    episode.actions.extend(actions)
    episode.segments.append({"prompt_sha": draw["prompt_sha"], "label_ids": list(labels),
                             "logq": float(logq), "start": start, "stop": len(episode.actions),
                             "marking": list(initial.marking),
                             "first_actions": list(first_actions) if first_actions is not None else None})
    episode.state = State(tuple(int(x) for x in M.ravel()),
                          tuple(float(x) for x in R.ravel()), clock)


def _finish(runner, episode, r, behaviour_version):
    target = episode.target
    system = {"root": target is None, "segments": episode.segments,
              "state_key": getattr(target, "state_key", None),
              "parent_draw": getattr(target, "parent_draw", None),
              "historical_action": getattr(target, "historical_action", None),
              "target_actions": list(target.actions) if target is not None else [],
              "target_finish_bound": getattr(target, "lower_bound", None),
              "target_evidence": getattr(target, "evidence", ""),
              "first_action": (episode.actions[len(episode.prefix)]
                               if len(episode.actions) > len(episode.prefix) else None),
              "baseline": getattr(target, "reference_j", None),
              "temperature": float(runner.cfg.temperature)}
    anchor = dict(episode.anchor, system=system)
    draw = {"slot": episode.slot, "lane": SYSTEM_LANE, "mode": "generate",
            "draw_id": f"r{r:02d}-{SYSTEM_LANE}-{episode.slot}", "plan": episode.actions,
            "anchor": anchor, "training_protocol": SYSTEM_PROTOCOL,
            "policy_id": behaviour_version, "system": system, "parents": [], "group_id": None,
            "label_ids": [token for seg in episode.segments for token in seg["label_ids"]],
            "logq": sum(seg["logq"] for seg in episode.segments),
            "context_sha": episode.segments[0]["prompt_sha"] if episode.segments else "",
            "origin_reason": "whole system" if target is None else "early system restructuring",
            "parent_J": system["baseline"], "parent_draw": system["parent_draw"],
            "position": len(episode.prefix) if target is not None else None,
            "heuristic": SYSTEM_LANE}
    if episode.completed and not episode.failure:
        row = runner._evaluate_plan(draw, r)
        if (row.get("exact") and row.get("replay_ok") and row.get("J") is not None
                and math.isclose(float(row["J"]), episode.state.clock, abs_tol=1e-6,
                                 rel_tol=0.0)):
            return row
        episode.failure = "full replay did not match the completed segments"
    # A partial model trace remains a failed proposal; the decoder cannot
    # fill in missing decisions to turn it into a completed schedule.
    return {**draw, "J": None, "outcome": "rejected", "replay_ok": False,
            "replay_problems": [], "moved": 0, "inserted": 0, "actual": episode.actions,
            "witness": None, "trace": None, "exact": False, "duplicate_of": None,
            "relation": None, "improved": False,
            "fail_reason": episode.failure or "model did not reach the goal"}


def sample_system_rollouts(runner, r: int, slots, targets, behaviour_version: str,
                           *, context: str = "") -> list[dict]:
    """Fill each slot with a fresh or early-start policy-generated trajectory."""
    if not slots:
        return []
    topology = _resource_topology(runner.net)
    episodes = []
    for slot in sorted(slots):
        target = targets.get(slot)
        prefix = tuple(target.prefix) if target is not None else ()
        address = f"system:{getattr(target, 'state_key', 'initial')}"
        spec = runner.replay_anchor_spec(address, prefix)
        state = spec["state"]
        anchor = spec["anchor_metadata"]
        if target is not None:
            if (dispatch_state_key(state.marking, state.residual) != target.state_key
                    or not math.isclose(state.clock, target.arrival, rel_tol=0.0, abs_tol=1e-6)):
                raise ValueError(f"system prefix does not reproduce its timed state at {address}")
            anchor.update(J=float(target.reference_j), parent_draw=target.parent_draw)
        episodes.append(_Episode(int(slot), prefix, state, anchor, target, actions=list(prefix)))
    masks = {}
    while True:
        active = [ep for ep in episodes if not ep.completed and not ep.failure]
        if not active:
            break
        siblings = defaultdict(list)
        for ep in active:
            if ep.target is None and len(ep.actions) <= runner.net.H_bound // 3:
                siblings[ep.state.marking, ep.state.residual].append(ep.slot)
        specs, openings = {}, {}
        for ep in active:
            budget = min(_SEGMENT_LENGTH, remaining_bound(runner.net, ep.state.marking),
                         runner.net.H_bound - len(ep.actions))
            legal = tuple(map(int, np.flatnonzero(runner.net.enabled(ep.state.marking))))
            if not legal or budget <= 0:
                ep.failure = "exhausted legal firings before completion"
                continue
            opening = None
            group = siblings.get((ep.state.marking, ep.state.residual), ())
            if len(group) > 1:
                state_seed = int(dispatch_state_key(ep.state.marking, ep.state.residual)[:8], 16)
                rng = np.random.default_rng([int(runner.cfg.seed or 0) % (2**32), r, state_seed])
                if len(legal) >= 2:
                    opening = _opening_subset(legal, group, ep.slot, rng)
                else:
                    # Reobserve early when siblings have yet to reach their first choice.
                    budget = min(budget, 4)
            elif ep.target is not None and not ep.segments:
                proposed = tuple(t for t in ep.target.actions if t in legal
                                 and t != ep.target.historical_action)
                if len(set(proposed)) >= 2:
                    opening = tuple(dict.fromkeys(proposed))
            key = ep.state.marking, opening
            if key not in masks:
                masks[key] = OpeningGrammar(runner._grammar(ep.state.marking), opening)
            messages = _messages(runner, ep, r, budget, opening, topology, context)
            ids, sha = runner._encode(messages, "system_segment")
            specs[ep.slot] = runner._anchor_spec(ep.anchor["address"], ep.actions, ep.state,
                                                budget, SYSTEM_LANE)
            specs[ep.slot].update(allowed=masks[key], prompt_ids=ids, prompt_sha=sha)
            openings[ep.slot] = opening
        if not specs:
            continue
        ordered = list(specs)
        sampled = runner.sample_plans([specs[s]["prompt_ids"] for s in ordered],
                                      [SYSTEM_LANE] * len(ordered), ordered, r, anchor_specs=specs)
        by_slot = {draw["slot"]: draw for draw in sampled}
        for ep in active:
            if ep.slot in specs:
                _apply_segment(runner, ep, by_slot[ep.slot], openings[ep.slot])
    return [_finish(runner, ep, r, behaviour_version) for ep in episodes]
