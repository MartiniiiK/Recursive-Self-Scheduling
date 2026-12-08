"""Generate complete schedules in state-conditioned, model-written segments."""

from __future__ import annotations

import json
import math
from contextlib import nullcontext
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from rss.core.full_schedule import State, remaining_bound
from rss.evolve.decision_feedback import wave_lessons
from rss.evolve.fresh_quality import fresh_references
from rss.evolve.plan_experience import (_evidence, describe, matching_rule, past_rules, planning_examples,
                                        proposal_instruction, record_trial, chosen_rule, clause_text,
                                        proposal_menu, select_programs)
from rss.evolve.briefing import system_status_block, system_status_topology
from rss.intention.dispatch_experience import dispatch_state_key
from rss.policy.llm import choice_label


SYSTEM_LANE = "system"
SYSTEM_PROTOCOL = "system_tokens"
_SEGMENT_LENGTH = 20
_BRANCH_LENGTH = 4
_OPENING_HORIZON = 8
_VIEWS = (
    "Follow a job through its next resource handoff; avoid holding a finished operation "
    "while its successor is blocked.",
    "Look across job families for a pipeline that keeps independent machines working together.",
    "Consider whether an alternate process route can relieve the loaded downstream machine.",
    "Watch the longest unfinished route and leave capacity for work that can start in parallel.",
)


class OpeningGrammar:
    """Reproduce optional opening strata and short draws without replacement."""

    def __init__(self, base, first_actions=None, branch_blocks=None):
        self.base = base
        self.first_actions = (tuple(int(action) for action in first_actions)
                              if first_actions is not None else None)
        if self.first_actions is not None and len(set(self.first_actions)) < 2:
            raise ValueError("the opening restriction must leave a model choice")
        self.branch_blocks = {tuple(block["prefix"]): frozenset(block["actions"])
                              for block in branch_blocks or ()}

    def __call__(self, prefix):
        menu = self.first_actions if not prefix and self.first_actions is not None else self.base(prefix)
        blocked = self.branch_blocks.get(tuple(prefix))
        return [action for action in menu if action not in blocked] if blocked else menu

    def permits(self, prefix, action):
        if not prefix and self.first_actions is not None and action not in self.first_actions:
            return False
        return action not in self.branch_blocks.get(tuple(prefix), ())


def _without_previous_windows(base, previous, budget, stop_label):
    """Return local exclusions for exactly the previously drawn windows.

    Forbidding the last label of a previous window is enough until all choices
    at that prefix have been used. In that case its parent must forbid entering
    that prefix. An exhausted grammar returns None so a duplicate can still be
    documented without passing an empty menu to the model.
    """
    forbidden = defaultdict(set)
    prefixes = set()
    for actions in previous:
        seq = actions if len(actions) == budget else (*actions, stop_label)
        forbidden[seq[:-1]].add(seq[-1])
        prefixes.update(seq[:i] for i in range(len(seq)))
    for prefix in sorted(prefixes, key=len, reverse=True):
        if prefix not in forbidden or set(base(prefix)) - forbidden[prefix]:
            continue
        if not prefix:
            return None
        forbidden[prefix[:-1]].add(prefix[-1])
        del forbidden[prefix]
    return tuple((prefix, tuple(sorted(actions))) for prefix, actions in sorted(forbidden.items()))


@dataclass
class _BranchCohort:
    group_id: str
    prompt_slot: int
    plans: list[tuple[int, ...]] = field(default_factory=list)
    prompt: tuple = ()


@dataclass
class _Episode:
    slot: int
    prefix: tuple[int, ...]
    state: State
    anchor: dict
    target: object
    branch: _BranchCohort | None = None
    portfolio: str = "open"
    actions: list[int] = field(default_factory=list)
    segments: list[dict] = field(default_factory=list)
    branch_distinct: bool = False
    branch_exhausted: bool = False
    completed: bool = False
    failure: str = ""
    failed_segment: dict | None = None
    fired_steps: list = field(default_factory=list)
    physical_deadlock: bool = False
    plan_choice: int | None = None
    executed_suffix: list = field(default_factory=list)
    plan: str = ""
    example: dict | None = None
    rules: list = field(default_factory=list)
    rule_evidence: dict = field(default_factory=dict)
    prompt_rule: dict | None = None
    wave: int = 1


def _resource_topology(net):
    machines = ", ".join(f"p{p} capacity {int(net.start[p])}" for p in net.resource_places)
    lines = []
    groups = {}
    for t in range(net.n_t):
        incoming = ",".join(f"p{p}" for p in net.job_places if net.minus[p, t]) or "-"
        outgoing = ",".join(f"p{p}({int(net.op_time[p])})" for p in net.job_places
                            if net.plus[p, t]) or "-"
        take = ",".join(f"p{p}×{int(net.minus[p, t])}" for p in net.resource_places
                        if net.minus[p, t]) or "-"
        release = ",".join(f"p{p}×{int(net.plus[p, t])}" for p in net.resource_places
                           if net.plus[p, t]) or "-"
        groups[t] = take, release
        lines.append(f"{choice_label(t)}=T{t} {incoming}→{outgoing}, "
                     f"acquire {take}, release {release}")
    lines.insert(0, "Numbers after job places are processing durations.")
    return machines, "\n".join(lines), groups


def _coverage_menu(legal, attempts, resource_groups, slot, rng):
    """Rotate coverage proposals over less explored, physically different opportunities."""
    ranked = list(legal)
    rng.shuffle(ranked)
    ranked.sort(key=lambda t: attempts.get(t, 0))
    # Keep two model choices, with the earlier rotation visiting the least used actions.
    pool = ranked
    first = pool[slot % len(pool)]
    partner = min((t for t in pool if t != first),
                  key=lambda t: (resource_groups[t] == resource_groups[first],
                                 attempts.get(t, 0)))
    return first, partner


def _round_feedback(runner, r):
    row = runner.store.con.execute(
        "select round_id, incumbent_after, metrics_json from round where round_id<? "
        "order by round_id desc limit 1", (r,)).fetchone()
    if not row or row[1] is None:
        return f"Round {r} of {runner.cfg.rounds}. No completed schedule has been verified yet."
    last, best, result = row
    system = (json.loads(result) or {}).get("system") or {}
    last_record = runner.store.con.execute(
        "select max(round_id) from record where round_id<?", (r,)).fetchone()[0]
    comparisons = [f"{label} {system[key]:g}" for label, key in
                   (("initial-state best", "root_best"), ("replayed-state best", "repair_best"))
                   if system.get(key) is not None]
    recent = (f" Round {last} produced {', '.join(comparisons)}." if comparisons else "")
    elapsed = (f" The record was last improved {last - last_record} rounds ago."
               if last_record is not None else "")
    families = system.get("opening_families")
    coverage = f" The verified archive represents {families} opening families." if families else ""
    return (f"Round {r} of {runner.cfg.rounds}. Best verified schedule in this run {best:g}."
            f"{recent}{elapsed}{coverage}")


def _branch_grammar(base, previous, budget, stop_label, opening):
    if opening is not None:
        tried = {actions[0] for actions in previous if actions}
        if set(opening) - tried:
            # Pair alternatives at the actual contention before diversifying the rest of the window.
            reused = tuple(t for t in opening if t in tried)
            return (((), reused),) if reused else ()
        base = OpeningGrammar(base, opening)
    return _without_previous_windows(base, previous, budget, stop_label)


def _messages(runner, episode, round_id, budget, opening, topology, status_topology,
              feedback, context, branch, *, planning=False):
    state = episode.state
    roller = runner._roll()
    machines, links, _ = topology
    M = np.asarray(state.marking, dtype=np.int64)
    R = np.asarray(state.residual, dtype=float).reshape(roller.R0.shape)
    net = runner.net
    enabled = set(map(int, np.flatnonzero(net.enabled(M))))
    legal, effects = {}, {}
    def labels(seq):
        return ",".join(f"T{a}" for a in sorted(seq)[:4]) or "-"
    for t in sorted(enabled):
        wait, _, _, after, timers = roller.step_at(M, R, t)
        legal[t] = float(wait)
        following = set(map(int, np.flatnonzero(net.enabled(after))))
        ready = [a for a in enabled & following if a != t and runner._system._wait(a, after, timers) == 0]
        effects[t] = (f"{choice_label(t)}=T{t} +{wait:g}: no longer enabled {labels(enabled - following - {t})}, "
                      f"newly enabled {labels(following - enabled)}, other ready after {labels(ready)}")
    runner.cost["sim_firings"] += len(legal)
    offered = list(opening) if opening is not None else list(legal)
    prompt_slot = episode.slot if episode.branch is None else episode.branch.prompt_slot
    rng = np.random.default_rng([int(runner.cfg.seed or 0) % (2**32), round_id,
                                prompt_slot, len(episode.segments)])
    rng.shuffle(offered)
    now = "  ".join(f"{choice_label(t)} advances clock by {legal[t]:g}" for t in offered)
    focus = _VIEWS[(prompt_slot + round_id - 1) % len(_VIEWS)]
    intent = {
        "replay": "Reconstruct the rest of a verified self-generated opening.",
        "coverage": "Explore a legal opening or route not well represented in this run.",
        "open": "Build a complete schedule from the initial marking."
    }[episode.portfolio]
    required = (f"{runner._instance_line()} Resources: {machines}.\n"
                f"Clock {state.clock:g}; executed firings {len(episode.actions)}; "
                f"inherited firings {len(episode.prefix)}.\n"
                f"Goal: minimize the completion time of all jobs. {intent}\n"
                f"Offered first choices before sibling exclusions (current wait): {now}\n"
                f"{focus}")
    if opening is not None and branch is not None:
        required += "\nThe group compares these actual competing first operations."
    target_context = (getattr(episode.target, "evidence", "") if not episode.segments else "")
    key = dispatch_state_key(state.marking, state.residual)
    retained = runner._system.retained_prompt(key, round_id, offered)
    timing_target = target_context and getattr(episode.target, "replay_kind", "") == "retained_interval"
    if timing_target:
        retained = target_context
    feasibility = runner._system.feasibility.prompt(M, offered)
    comparison = retained if timing_target else feasibility or retained
    comparison = (comparison or runner._system.failures.prompt(round_id, key)
                  or target_context)
    if not comparison:
        comparison = context(round_id, state) if callable(context) else context
    prior = " ".join(choice_label(t) for t in episode.actions[-10:])
    tail = (f"Emit the next {budget} firing labels from this state, one label per firing. "
            f"At a finished marking use {choice_label(runner.stop_label)} to stop. "
            "The simulator will then return an updated clock and queues.")
    if branch is not None:
        tail = ("Use these firings to decide the order of competing operations and start "
                "compatible work on other machines. " + tail)
    status = system_status_block(runner.net, state, legal, topology=status_topology)
    choices = "# Immediate effects of offered choices\n" + "\n".join(effects[t] for t in offered)
    episode.prompt_rule = None
    instruction = "Give one short plan for the current queues and legal order." if planning else tail
    if planning and episode.example:
        instruction = proposal_instruction(episode.example)
    elif not planning and not feasibility and not retained and branch is None and episode.rules:
        # Siblings share the first prompt despite their different first-action masks.
        rule = matching_rule(episode.rules, key, runner._system, M, R, offered, episode.rule_evidence)
        if rule:
            episode.prompt_rule = dict(rule, live_state=key)
            scope = ("Only the complete coordination episode rejoined at finish." if rule["terminal"]
                     else f"Source lead at the intermediate rejoin {rule['lead']:+g}.")
            abort = ("Abandon if the ready waiter cannot start on the released capacity." if
                     rule["guard"] == "READY_WAITER" else "Abandon if the other work ends before overlap.")
            if rule["abort"] == "READY_START_LOST":
                abort = "Abandon if another ready start loses capacity."
            failure = f" Contrary observation: {rule['failure']}" if rule["failure"] else ""
            condition = f"Matched condition {rule['condition']}. " if rule["condition"] else ""
            instruction = (condition + f"Observed option {choice_label(rule['first'])}: {describe(rule)}. "
                           f"Source local effect {rule['measured']:+g}. {scope} {abort}{failure}\n" + tail)
    # Lowest priority first. Apply the same budget to planning and action generation.
    background = "\n".join(part for part in (feedback, f"Recent firings: {prior}" if prior else "",
                                           f"Previous plan: {episode.plan}" if episode.plan and not episode.example
                                           else "") if part)
    optional = [background,
                "# Transition labels\n" + links,
                "# Historical comparison\n" + comparison if comparison and not episode.prompt_rule and
                not (planning and episode.example) else ""]
    optional = [part for part in optional if part]
    model_cap = getattr(getattr(runner.policy, "cfg", None), "max_prompt_tokens", None)
    prompt_budget = min(runner.cfg.token_budget, model_cap - 1) if model_cap else runner.cfg.token_budget
    while True:
        content = "\n\n".join([*optional, status, required, choices, instruction])
        messages = [{"role": "system", "content": "You construct schedules on a timed Petri net."},
                    {"role": "user", "content": content}]
        if len(runner.policy.encode_schedule_prompt(messages)) <= prompt_budget:
            return messages
        if optional and not (len(optional)==1 and retained and comparison==retained
                             and optional[0].startswith("# Historical comparison")):
            optional.pop(0)
            continue
        # For large nets even the detailed state can exceed the configured budget.
        # Keep the observed marking, clocks and complete physical menu in the compact form.
        occupied = ", ".join(f"p{p}={int(M[p])}" for p in np.flatnonzero(M))
        timers = ", ".join(f"p{p}={list(row[row > 0])}" for p, row in enumerate(R) if np.any(row > 0))
        menu = " ".join(f"{choice_label(t)}=T{t}(+{wait:g})" for t, wait in legal.items())
        messages[-1]["content"] = (f"# Timed manufacturing state\nClock {state.clock:g}, marking {occupied}, "
                                   f"active timers {timers or 'none'}.\n\n"
                                   f"# Immediate effects of offered choices\nLegal: {menu}. Offered: {now}.\n\n"
                                   + instruction)
        if retained and comparison == retained and not (planning and episode.example):
            compact = messages[-1]["content"]
            messages[-1]["content"] = compact.removesuffix(instruction) + retained + "\n" + instruction
            if len(runner.policy.encode_schedule_prompt(messages)) > prompt_budget:
                messages[-1]["content"] = compact
        if planning and episode.example and len(runner.policy.encode_schedule_prompt(messages)) > prompt_budget:
            # No trial is attributed to an example the planner could not read.
            episode.example = None
            messages[-1]["content"] = messages[-1]["content"].removesuffix(instruction) + (
                "Give one short plan for the current queues and work to overlap.")
        elif episode.prompt_rule and len(runner.policy.encode_schedule_prompt(messages)) > prompt_budget:
            episode.prompt_rule = None
            messages[-1]["content"] = messages[-1]["content"].removesuffix(instruction) + tail
        return messages


def _apply_segment(runner, episode, draw, grammar, blocked):
    labels = draw["label_ids"]
    actions = draw["raw_suffix"]
    logq = draw["logq"]
    if not labels or len(actions) != len(labels) or logq is None or not math.isfinite(logq):
        episode.failure = "invalid or empty model segment"
        return
    initial = episode.state
    roller = runner._roll()
    M = np.asarray(initial.marking, dtype=np.int64)
    R = np.asarray(initial.residual, dtype=float).reshape(roller.R0.shape)
    clock = initial.clock
    event = ""
    branch_window = episode.branch is not None and not episode.segments
    watch_release = (not branch_window and sum(bool(s.get("refresh_event")) for s in episode.segments) < 2)
    minimum = 3 if len(episode.actions) < 24 else 8
    consumed = 0
    offered_menus = []
    for i, action in enumerate(actions):
        enabled = runner.net.enabled(M)
        if (not 0 <= action < runner.net.n_t or labels[i] != runner.labels[action]
                or not enabled[action] or not grammar.permits(actions[:i], action)):
            episode.failure = "illegal action in model segment"
            break
        old_marking = M
        old_residual = R
        offered = [int(t) for t in np.flatnonzero(enabled) if grammar.permits(actions[:i], t)]
        delta, done, success, M, R = roller.step_at(M, R, action)
        runner.cost["sim_firings"] += 1
        if not math.isfinite(delta) or delta < 0:
            episode.failure = "invalid simulated clock advance"
            break
        episode.fired_steps.append(dict(marking=old_marking.tolist(), residual=old_residual.ravel().tolist(),
                                        clock=float(clock), action=int(action), delta=float(delta),
                                        legal=np.flatnonzero(enabled).tolist()))
        consumed += 1
        offered_menus.append(offered)
        clock += delta
        episode.executed_suffix.append((int(action), float(delta)))
        if done and (not success or i + 1 != len(actions)):
            episode.physical_deadlock = not success and not np.any(runner.net.enabled(M))
            episode.failure = "physical deadlock" if episode.physical_deadlock else "unexpected simulator terminal"
            break
        if done:
            episode.completed = True
        # Keep the sampled first-branch window comparable. At later releases
        # re-observe before committing more labels and score only the executed prefix.
        if watch_release and minimum <= i + 1 < len(actions):
            released = runner._system.releases[action]
            unlocked = np.logical_and(runner.net.enabled(M), np.logical_not(runner.net.enabled(old_marking)))
            if released and np.any(unlocked):
                event = f"T{action} released capacity and enabled new operations"
        if event:
            break
    if not consumed:
        return
    actions, labels = actions[:consumed], labels[:consumed]
    step_logps = draw["step_logps"][:consumed]
    logq = sum(step_logps)
    start = len(episode.actions)
    episode.actions.extend(actions)
    segment = {"prompt_sha": draw["prompt_sha"], "label_ids": list(labels),
               "logq": float(logq), "step_logps": step_logps, "start": start, "stop": len(episode.actions),
               "marking": list(initial.marking), "offered_menus": offered_menus,
               "first_actions": (list(grammar.first_actions)
                                 if grammar.first_actions is not None else None)}
    if episode.prompt_rule:
        segment["resource_rule"] = episode.prompt_rule
    if event:
        segment["refresh_event"] = event
    if blocked:
        segment["branch_blocks"] = [{"prefix": list(prefix), "actions": list(actions)}
                                    for prefix, actions in blocked]
    if episode.branch is not None and not episode.segments:
        window = tuple(actions)
        episode.branch_distinct = window not in episode.branch.plans
        episode.branch.plans.append(window)
    episode.segments.append(segment)
    episode.state = State(tuple(int(x) for x in M.ravel()),
                          tuple(float(x) for x in R.ravel()), clock)


def _finish(runner, episode, r, behaviour_version):
    target = episode.target
    branch_length = 0
    if episode.branch is not None and episode.segments:
        first = episode.segments[0]
        branch_length = first["stop"] - first["start"]
    branch_start = len(episode.prefix)
    system = {"root": target is None, "segments": episode.segments,
              "wave": episode.wave, "scheduling_plan": episode.plan,
              "portfolio": episode.portfolio,
              "state_key": getattr(target, "state_key", None),
              "parent_draw": getattr(target, "parent_draw", None),
              "historical_action": getattr(target, "historical_action", None),
              "target_actions": list(target.actions) if target is not None else [],
              "target_finish_bound": getattr(target, "lower_bound", None),
              "target_evidence": getattr(target, "evidence", ""),
              "reference_draw": getattr(target, "reference_draw", None),
              "reference_cut": getattr(target, "reference_cut", None),
              "segment_timings": getattr(target, "segment_timings", None),
              "family": getattr(target, "family", None),
              "replay_kind": getattr(target, "replay_kind", None),
              "contention_kind": getattr(target, "contention_kind", None),
              "contention_actions": list(getattr(target, "contention_actions", ())),
              "branch_group": episode.branch.group_id if episode.branch is not None else None,
              "branch_actions": episode.actions[branch_start:branch_start + branch_length],
              "branch_length": branch_length,
              "branch_distinct": episode.branch_distinct,
              "branch_exhausted": episode.branch_exhausted,
              "first_action": (episode.actions[len(episode.prefix)]
                               if len(episode.actions) > len(episode.prefix) else None),
              "baseline": getattr(target, "reference_j", None),
              "temperature": float(runner.cfg.temperature)}
    if episode.example:
        system["plan_example"] = episode.example
        system["plan_choice"] = episode.plan_choice
    anchor = dict(episode.anchor, system=system)
    draw = {"slot": episode.slot, "lane": SYSTEM_LANE, "mode": "generate",
            "draw_id": f"r{r:02d}-{SYSTEM_LANE}-{episode.slot}", "plan": episode.actions,
            "anchor": anchor, "training_protocol": SYSTEM_PROTOCOL,
            "policy_id": behaviour_version, "system": system, "parents": [],
            "group_id": system["branch_group"],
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
    system["failure"] = episode.failure or "model did not reach the goal"
    system["partial_suffix"] = episode.executed_suffix
    system["failed_steps"] = episode.fired_steps
    system["physical_deadlock"] = bool(episode.physical_deadlock)
    system["failed_segment"] = episode.failed_segment
    system["failure_end"] = dict(marking=list(episode.state.marking), residual=list(episode.state.residual),
                                 clock=float(episode.state.clock))
    return {**draw, "J": None, "outcome": "rejected", "replay_ok": False,
            "replay_problems": [], "moved": 0, "inserted": 0, "actual": episode.actions,
            "witness": None, "trace": None, "exact": False, "duplicate_of": None,
            "relation": None, "improved": False,
            "fail_reason": episode.failure or "model did not reach the goal"}


def sample_system_rollouts(runner, r: int, slots, targets, behaviour_version: str,
                           *, context="") -> list[dict]:
    """Fill each slot with a fresh or early-start policy-generated trajectory."""
    if not slots:
        return []
    references = fresh_references(runner.store.con, r)
    # Preserve whole sibling cohorts, and leave fresh starts in both waves.
    roots = [s for s in slots if s not in targets]
    grouped = defaultdict(list)
    for s in slots:
        if s in targets:
            target = targets[s]
            grouped[target.state_key, target.parent_draw, tuple(target.prefix)].append(s)
    split = (len(roots) + 1) // 2
    waves = [roots[:split], roots[split:]]
    for i, group in enumerate(grouped.values()):
        waves[i % 2].extend(group)
    rows = []
    recent = []
    for wave, assigned in enumerate(waves, 1):
        if not assigned:
            continue
        wave_context = context
        if recent:
            def wave_context(rr, state):
                return runner._system.context(rr, state, recent)
        completed = _sample_wave(runner, r, assigned, targets, behaviour_version, wave,
                                 wave_context, rows)
        rows.extend(completed)
        if wave == 1:
            recent = wave_lessons(completed, runner._system)
    lessons = wave_lessons(rows, runner._system, record_examples_round=r)
    runner.store.con.executemany("insert or replace into system_lesson values (?,?,?,?,?,?,?)",
                                 [(r, *lesson) for lesson in [*recent, *lessons]])
    for row in rows:
        if row["system"]["root"]:
            row["system"]["fresh_references"] = references
        record_trial(runner.store.con, r, row)
    return rows


def _sample_wave(runner, r, slots, targets, behaviour_version, wave, context, earlier):
    topology = _resource_topology(runner.net)
    status_topology = system_status_topology(runner.net)
    feedback = _round_feedback(runner, r)
    scores = [row["J"] for row in earlier if row.get("exact") and row.get("replay_ok") and row["J"] is not None]
    if scores:
        feedback += f" First wave this round: best verified {min(scores):g} across {len(scores)} completions."
    episodes = []
    cohorts = {}
    for slot in sorted(slots):
        target = targets.get(slot)
        prefix = tuple(target.prefix) if target is not None else ()
        address = f"system:{getattr(target, 'state_key', 'initial')}"
        spec = runner.replay_anchor_spec(address, prefix)
        state = spec["state"]
        anchor = spec["anchor_metadata"]
        branch = None
        if target is not None:
            if (dispatch_state_key(state.marking, state.residual) != target.state_key
                    or not math.isclose(state.clock, target.arrival, rel_tol=0.0, abs_tol=1e-6)):
                raise ValueError(f"system prefix does not reproduce its timed state at {address}")
            anchor.update(J=float(target.reference_j), parent_draw=target.parent_draw)
            key = target.state_key, target.parent_draw, prefix
            if key not in cohorts:
                cohorts[key] = _BranchCohort(f"r{r:02d}-system-branch-{slot}", int(slot))
            branch = cohorts[key]
        portfolio = "replay" if target is not None else ("coverage" if slot % 2 else "open")
        episodes.append(_Episode(int(slot), prefix, state, anchor, target, branch,
                                 portfolio, actions=list(prefix), wave=wave))
    # Siblings share their plan and first prompt. Only the firing labels receive PG credit.
    leaders = [ep for ep in episodes if ep.branch is None or ep.slot == ep.branch.prompt_slot]
    action_attempts = {}

    def coverage_options(ep, legal):
        state_key = dispatch_state_key(ep.state.marking, ep.state.residual)
        if state_key not in action_attempts:
            action_attempts[state_key] = dict(runner.store.con.execute(
                "select action,n from system_state_action where state_key=?", (state_key,)))
        rng = np.random.default_rng([int(runner.cfg.seed or 0) % (2**32), r, int(state_key[:8], 16)])
        return _coverage_menu(legal, action_attempts[state_key], topology[2], ep.slot // 2, rng)

    prompts = []
    cards = planning_examples(runner.store.con, r)
    evidence = _evidence(runner.store.con, r)
    historical_rules = past_rules(runner.store.con, r)
    for ep in leaders:
        if ep.target is None and cards:
            ep.example = cards[(ep.slot + r) % len(cards)]
        menu = getattr(ep.target, "contention_actions", ()) or None
        if ep.portfolio == "coverage":
            legal = tuple(map(int, np.flatnonzero(runner.net.enabled(ep.state.marking))))
            if len(legal) > 2:
                menu = coverage_options(ep, legal)
        messages = _messages(runner, ep, r, 0, menu, topology, status_topology,
                             feedback, context, ep.branch, planning=True)
        prompts.append(messages)
    mode = getattr(runner.policy, "base_text_mode", None)
    with mode() if mode else nullcontext():
        batch = max(1, int(runner.cfg.sample_batch))
        by_slot = {}
        free = [(ep,msg) for ep,msg in zip(leaders,prompts) if ep.example is None]
        if free:
            plans = runner.policy.generate([runner.policy.render(msg) for _,msg in free],
                                           temperature=runner.cfg.temperature,max_new_tokens=48,micro_batch=batch)
            if len(plans)!=len(free):
                raise RuntimeError("missing scheduling plan")
            by_slot.update((ep.slot," ".join(p.split())[:480]) for (ep,_),p in zip(free,plans))
        constrained = [(ep,msg) for ep,msg in zip(leaders,prompts) if ep.example is not None]
        if constrained:
            menus = [proposal_menu(ep.example) for ep,_ in constrained]
            ids = [runner.policy.encode_intent_prompt(msg) for _,msg in constrained]
            selections = select_programs(runner.policy,ids,menus,runner.cfg.temperature,batch)
            for (ep,_),menu,idx in zip(constrained,menus,selections):
                ep.plan_choice = idx
                by_slot[ep.slot] = clause_text(menu[idx])
    runner.cost["model_calls"] += sum((n+batch-1)//batch for n in (len(free),len(constrained)))
    for ep in episodes:
        ep.plan = by_slot[ep.branch.prompt_slot if ep.branch else ep.slot]
        ep.rule_evidence = evidence
        ep.rules = historical_rules
        if ep.example:
            _, own = chosen_rule(ep.plan_choice, ep.example, f"r{r:02d}-{SYSTEM_LANE}-{ep.slot}")
            if own:
                ep.rules = [own, *historical_rules]
    masks = {}
    base_grammars = {}
    while True:
        active = [ep for ep in episodes if not ep.completed and not ep.failure]
        if not active:
            break
        specs, grammars, branches_started = {}, {}, set()
        for ep in active:
            branch = ep.branch if not ep.segments else None
            if branch is not None:
                if branch.group_id in branches_started:
                    continue
                branches_started.add(branch.group_id)
            budget = min(_SEGMENT_LENGTH, remaining_bound(runner.net, ep.state.marking),
                         runner.net.H_bound - len(ep.actions))
            legal = tuple(map(int, np.flatnonzero(runner.net.enabled(ep.state.marking))))
            if not legal or budget <= 0:
                ep.physical_deadlock = not legal and tuple(ep.state.marking) != tuple(runner.net.goal)
                ep.failure = "physical deadlock" if ep.physical_deadlock else "exhausted legal firings before completion"
                continue
            opening = None
            blocked = ()
            marking = ep.state.marking
            if marking not in base_grammars:
                base_grammars[marking] = runner._grammar(marking, physical=True)
            base = base_grammars[marking]
            if (len(ep.actions) < 24 and branch is None
                    and sum(bool(s.get("refresh_event")) for s in ep.segments) < 2):
                budget = min(budget, _OPENING_HORIZON)
            if branch is not None:
                budget = min(budget, _BRANCH_LENGTH)
                contention = tuple(t for t in getattr(ep.target, "contention_actions", ()) if t in legal)
                if len(contention) >= 2:
                    opening = contention
                blocked = _branch_grammar(base, branch.plans, budget, runner.stop_label, opening)
                ep.branch_exhausted = blocked is None
                blocked = blocked or ()
            elif ep.target is None and len(ep.actions) < _OPENING_HORIZON:
                budget = min(budget, _OPENING_HORIZON - len(ep.actions))
                if ep.portfolio == "coverage":
                    budget = min(budget, _BRANCH_LENGTH)
                    if len(legal) > 2:
                        opening = coverage_options(ep, legal)
            key = marking, opening, blocked
            if key not in masks:
                branch_blocks = [{"prefix": prefix, "actions": actions} for prefix, actions in blocked]
                masks[key] = OpeningGrammar(base, opening, branch_blocks)
            if branch is not None and branch.prompt:
                ids, sha = branch.prompt
            else:
                messages = _messages(runner, ep, r, budget, opening, topology, status_topology,
                                     feedback, context, branch)
                ids, sha = runner._encode(messages, "system_segment")
                if branch is not None:
                    branch.prompt = ids, sha
            specs[ep.slot] = runner._anchor_spec(ep.anchor["address"], ep.actions, ep.state,
                                                budget, SYSTEM_LANE)
            specs[ep.slot].update(allowed=masks[key], prompt_ids=ids, prompt_sha=sha)
            grammars[ep.slot] = masks[key], blocked
        if not specs:
            continue
        ordered = list(specs)
        sampled = runner.sample_plans([specs[s]["prompt_ids"] for s in ordered],
                                      [SYSTEM_LANE] * len(ordered), ordered, r, anchor_specs=specs)
        by_slot = {draw["slot"]: draw for draw in sampled}
        for ep in active:
            if ep.slot in specs:
                sampled_segment = by_slot[ep.slot]
                start, initial = len(ep.actions), ep.state
                grammar, exclusions = grammars[ep.slot]
                _apply_segment(runner, ep, sampled_segment, grammar, exclusions)
                if ep.failure:
                    ep.failed_segment = dict(start=start, executed_stop=len(ep.actions),
                                             prompt_sha=sampled_segment["prompt_sha"],
                                             sampled=list(sampled_segment["raw_suffix"]),
                                             labels=list(sampled_segment["label_ids"]),
                                             step_logps=sampled_segment.get("step_logps"),
                                             marking=list(initial.marking), residual=list(initial.residual),
                                             clock=initial.clock, first_actions=grammar.first_actions,
                                             branch_blocks=list(exclusions))
    return [_finish(runner, ep, r, behaviour_version) for ep in episodes]
