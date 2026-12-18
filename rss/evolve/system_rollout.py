"""Generate complete schedules in state-conditioned, model-written segments."""

from __future__ import annotations

import json
import math
from contextlib import nullcontext
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from rss.core.full_schedule import State, remaining_bound
from rss.core.siphon import MASK_MODE, siphon_guard
from rss.evolve.agent_archive import choose_agendas
from rss.evolve.wave_experience import observe
from rss.report.prompt_samples import remember_plan
from rss.evolve.decision_feedback import wave_lessons
from rss.evolve.fresh_handoff import audit_handoffs
from rss.evolve.fresh_opportunity import FreshHistory, opportunity_text
from rss.evolve.fresh_resources import resource_text
from rss.evolve.fresh_quality import fresh_references
from rss.evolve.plan_experience import (_evidence, describe, matching_rule,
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


class OpeningGrammar:
    """One shared conditional law for generation, execution and rescoring."""

    def __init__(self, base, first_actions=None, branch_blocks=None, *, guard=None, marking=None):
        self.base = base
        self.first_actions = (tuple(int(action) for action in first_actions)
                              if first_actions is not None else None)
        if self.first_actions is not None and len(set(self.first_actions)) < 2:
            raise ValueError("the opening restriction must leave a model choice")
        self.branch_blocks = {tuple(block["prefix"]): frozenset(block["actions"])
                              for block in branch_blocks or ()}
        self.guard = guard
        self._marking = marking
        self._decisions = {}
        if guard is not None and (marking is None or self.first_actions is not None or self.branch_blocks):
            raise ValueError("the siphon guard requires an unrestricted physical grammar and start marking")

    def physical_menu(self, prefix):
        """Return the original physical mask, including stop at a terminal."""
        return list(self.base(prefix))

    def _guarded(self, prefix):
        key = tuple(prefix)
        if key not in self._decisions:
            full = self.physical_menu(prefix)
            if full == [self.guard.n_t]:
                offered, proofs = tuple(full), {}
            else:
                m = self.guard.after(self._marking, prefix)
                offered, proofs = self.guard.menu(m, full)
            row = dict(physical=full,
                       certificates=[dict(action=t, places=list(proof)) for t, proof in proofs.items()],
                       all_certified=bool(full) and len(proofs) == len(full))
            self._decisions[key] = offered, row
        return self._decisions[key]

    def siphon_check(self, prefix):
        return self._guarded(prefix)[1]

    def __call__(self, prefix):
        if self.guard is not None:
            return list(self._guarded(prefix)[0])
        menu = self.first_actions if not prefix and self.first_actions is not None else self.base(prefix)
        blocked = self.branch_blocks.get(tuple(prefix))
        return [action for action in menu if action not in blocked] if blocked else menu

    def permits(self, prefix, action):
        if self.guard is not None:
            return action in self._guarded(prefix)[0]
        if not prefix and self.first_actions is not None and action not in self.first_actions:
            return False
        return action not in self.branch_blocks.get(tuple(prefix), ())


@dataclass
class _BranchCohort:
    group_id: str
    prompt_slot: int
    plans: list[tuple[int, ...]] = field(default_factory=list)
    prompt: tuple = ()
    display: str = ""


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
    contrast: str = ""
    contrast_state: str = ""
    cases: tuple = ()
    archive_choices: tuple = ()
    start_group: int = 0
    lineage: str = ""
    wave: int = 1
    draft: object = None
    edit_cuts: tuple = ()
    draft_cursor: int = 0
    rejoin: int | None = None
    copied: list = field(default_factory=list)
    edit_starts: list = field(default_factory=list)
    history: FreshHistory | None = None
    prompt_handoff: dict | None = None
    prompt_opportunity: dict | None = None
    resource_cards: list = field(default_factory=list)
    observed: object = None
    display: str = ""
    plan_prompt_sha: str = ""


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


def _round_feedback(runner, r):
    row = runner.store.con.execute(
        "select round_id, incumbent_after, metrics_json from round where round_id<? "
        "order by round_id desc limit 1", (r,)).fetchone()
    if not row or row[1] is None:
        if runner.ledger.best_J is not None:
            return f"Round {r} of {runner.cfg.rounds}. Best verified startup schedule {runner.ledger.best_J:g}."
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


def _messages(runner, episode, round_id, budget, opening, topology, status_topology,
              feedback, branch, *, planning=False):
    state = episode.state
    roller = runner._roll()
    machines, links = topology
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
    mask_note = ""
    if episode.wave == 2:
        # Common presentation law conditional on the evidence choice.
        prompt_slot = 0
        offered, proofs = siphon_guard(net).menu(M, offered)
        offered = list(offered)
        if proofs and len(proofs) != len(legal):
            mask_note = "\nPhysically enabled but provably unable to finish: " + ",".join(
                f"T{t}" for t in proofs) + ". Only use offered labels."
        elif proofs:
            mask_note = "\nGoal unreachable on all enabled choices. Physical menu retained."
    rng = np.random.default_rng([int(runner.cfg.seed or 0) % (2**32), round_id,
                                prompt_slot, len(episode.segments)])
    rng.shuffle(offered)
    now = "  ".join(f"{choice_label(t)} advances clock by {legal[t]:g}" for t in offered)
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
                f"Decide which resources and alternatives matter here.")
    if episode.wave == 2:
        required = required.replace("Offered first choices before sibling exclusions",
                                    "Offered first choices") + mask_note
    if episode.draft:
        required += (f"\nEditing {episode.draft.draw} (makespan {episode.draft.cost:g}), "
                     f"chosen draft cuts {episode.edit_cuts}. Current edit starts at draft cut "
                     f"{episode.draft_cursor}. Propose any legal order. On reaching a later identical "
                     "timed state the executor keeps the draft up to the next chosen edit or finish.")
    key = dispatch_state_key(state.marking, state.residual)
    comparison = "\n".join(filter(None, [case.at(key) for case in episode.cases]))
    if episode.contrast and (planning or key == episode.contrast_state):
        comparison = episode.contrast + '\n' + comparison
    if planning and episode.cases:
        comparison = "Cases you selected: " + ". ".join(case.describe() for case in episode.cases) + "\n" + comparison
    if episode.history:
        # Case selection is still agent-directed. Fresh action prompts describe
        # live resources and outcomes rather than supplying the case's next labels.
        comparison = episode.contrast if key == episode.contrast_state else ""
        if not episode.segments and not comparison:
            comparison = (("Selected historical contrast (at its recorded state): " + episode.contrast)
                          if episode.contrast else " ".join(case.describe() for case in episode.cases))
    prior = " ".join(choice_label(t) for t in episode.actions[-10:])
    tail = (f"Emit the next {budget} firing labels from this state, one label per firing. "
            f"At a finished marking use {choice_label(runner.stop_label)} to stop. "
            "The simulator will then return an updated clock and queues.")
    status = system_status_block(runner.net, state, legal, topology=status_topology)
    choices = "# Immediate effects of offered choices\n" + "\n".join(effects[t] for t in offered)
    episode.prompt_rule = None
    instruction = "Give one short plan for the current queues and legal order." if planning else tail
    if episode.target is None and not episode.segments:
        instruction = ("Propose a resource allocation by emitting its executable firing labels. "
                       "Use the current queues, capacity and timers to decide what can run together "
                       "and which work can wait. Your order may be new. " + tail)
    if planning and episode.example:
        instruction = proposal_instruction(episode.example)
    elif not planning and episode.rules:
        # Apply only the grounded policy requested for this pair.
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
    direct = episode.history.contrast(key, state.clock, offered) if episode.history else None
    roles = (list(runner._system.resource_memory.matches(runner._system, key, M, R, offered))
             if episode.history else [])
    handoff = episode.history.handoffs.match(episode.cases, key, budget) if episode.history else None
    if direct or handoff or (comparison and episode.contrast):
        roles = []
    elif roles:
        roles = [max(roles, key=lambda item: item["states"])]
    episode.prompt_opportunity = direct
    episode.prompt_handoff = handoff
    episode.resource_cards = roles
    exact = opportunity_text(direct, choice_label)
    evidence = "\n".join(filter(None, (exact, handoff["text"] if handoff else "", resource_text(roles))))
    observed = episode.observed
    episode.display = ""
    wave_text = ""
    if observed:
        note = ("# Selected first-wave observation\n"
                "Reconsider resource allocation, waits and overlap. You may keep or replace any arrangement. "
                "Times describe that run only.\n")
        wave_text = note + observed.at(M, R, state.clock)
        episode.display = "full"
    while True:
        content = "\n\n".join(filter(None, [*optional, status, required, choices, wave_text, evidence, instruction]))
        messages = [{"role": "system", "content": "You construct schedules on a timed Petri net."},
                    {"role": "user", "content": content}]
        if len(runner.policy.encode_schedule_prompt(messages)) <= prompt_budget:
            return messages
        if optional and not (len(optional)==1 and comparison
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
        compact_base = messages[-1]["content"].removesuffix(instruction)
        # Keep a card only if its actual text fits beside the live state and menu.
        # If the pair is too long, either individual comparison can still fit.
        compact = compact_base
        if mask_note:
            compact += mask_note + "\n"
        if observed:
            episode.display = "omitted_budget"
            for mode, line in (("full",wave_text), ("compact",note+observed.at(M,R,state.clock,compact=True)),
                               ("summary",note+observed.summary(True))):
                messages[-1]["content"] = compact + line + "\n" + instruction
                if len(runner.policy.encode_schedule_prompt(messages)) <= prompt_budget:
                    compact += line + "\n"
                    episode.display = mode
                    break
        for field, item in (("prompt_opportunity", exact), ("prompt_handoff", handoff["text"] if handoff else ""),
                            ("resource_cards", resource_text(roles))):
            if not item:
                continue
            messages[-1]["content"] = compact + item + "\n" + instruction
            if len(runner.policy.encode_schedule_prompt(messages)) <= prompt_budget:
                compact += item + "\n"
            else:
                setattr(episode, field, [] if field == "resource_cards" else None)
        messages[-1]["content"] = compact + instruction
        if comparison and not (planning and episode.example):
            compact = messages[-1]["content"]
            messages[-1]["content"] = compact.removesuffix(instruction) + comparison + "\n" + instruction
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
    siphon_checks = []
    opportunities = []
    for i, action in enumerate(actions):
        enabled = runner.net.enabled(M)
        if (not 0 <= action < runner.net.n_t or labels[i] != runner.labels[action]
                or not enabled[action] or not grammar.permits(actions[:i], action)):
            episode.failure = "illegal action in model segment"
            break
        old_marking = M
        old_residual = R
        offered = [int(t) for t in np.flatnonzero(enabled) if grammar.permits(actions[:i], t)]
        if grammar.guard is not None:
            check = grammar.siphon_check(actions[:i])
            if check["physical"] != np.flatnonzero(enabled).tolist() or offered != grammar(actions[:i]):
                raise RuntimeError("siphon grammar differs from the live physical menu")
            siphon_checks.append(check)
        if episode.history:
            key = dispatch_state_key(M.ravel(), R.ravel())
            fact = episode.history.contrast(key, clock, offered)
            if fact:
                shown = i == 0 and episode.prompt_opportunity is not None
                opportunities.append(dict(fact, offset=i, shown=shown, action=int(action)))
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
        if episode.draft and not done:
            key = dispatch_state_key(M.ravel(), R.ravel())
            for cut in episode.draft.cuts_by_state.get(key, ()):
                if cut > episode.draft_cursor:
                    episode.rejoin = cut
                    break
            if episode.rejoin is not None:
                break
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
    if grammar.guard is not None:
        mass = draw.get("excluded_mass")
        if mass is not None and len(mass) < consumed:
            raise RuntimeError("incomplete pre-filter probability ledger")
        segment.update(mask_mode=MASK_MODE, siphon_checks=siphon_checks,
                       excluded_mass=None if mass is None else list(mass[:consumed]))
        if episode.observed:
            segment["wave_observation"] = dict(draw_id=episode.observed.draw, display=episode.display,
                                                clock=initial.clock, chosen=actions[0])
    if episode.history:
        segment["replay_handoff"] = episode.prompt_handoff
        segment["opportunity_card"] = episode.prompt_opportunity
        segment["resource_cards"] = episode.resource_cards
        segment["opportunities"] = [fact for fact in opportunities if fact["offset"] < consumed]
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
    if episode.draft and (not episode.edit_starts or episode.edit_starts[-1]["source_cut"] != episode.draft_cursor):
        episode.edit_starts.append(dict(source_cut=episode.draft_cursor, start=start))
    episode.segments.append(segment)
    episode.state = State(tuple(int(x) for x in M.ravel()),
                          tuple(float(x) for x in R.ravel()), clock)


def _keep_draft(runner, ep):
    """Execute exactly the authorized source span, using the live clock throughout."""
    cut = ep.rejoin
    ep.rejoin = None
    end = next((k for k in ep.edit_cuts if k >= cut), len(ep.draft.actions))
    ep.draft_cursor = end
    start = len(ep.actions)
    roller = runner._roll()
    for k in range(cut, end):
        m = np.asarray(ep.state.marking, dtype=np.int64)
        r = np.asarray(ep.state.residual).reshape(roller.R0.shape)
        expected_m, expected_r, _, expected_delta = ep.draft.steps[k]
        action = ep.draft.actions[k]
        if (not np.array_equal(m, expected_m) or not np.array_equal(r.ravel(), expected_r)
                or not runner.net.enabled(m)[action]):
            raise ValueError("verified draft and live timed state disagree")
        delta, done, success, after, timers = roller.step_at(m, r, action)
        runner.cost["sim_firings"] += 1
        if not math.isclose(delta, expected_delta, abs_tol=1e-6, rel_tol=0.) or (
                done != (k+1 == len(ep.draft.actions)) or (done and not success)):
            raise ValueError("verified draft transition changed")
        ep.fired_steps.append(dict(marking=m.tolist(), residual=r.ravel().tolist(), clock=ep.state.clock,
                                   action=action, delta=float(delta), legal=np.flatnonzero(runner.net.enabled(m)).tolist()))
        ep.executed_suffix.append((action, float(delta)))
        ep.actions.append(action)
        ep.state = State(tuple(map(int, after.ravel())), tuple(map(float, timers.ravel())), ep.state.clock+delta)
        ep.completed = bool(done)
    if end > cut:
        ep.copied.append(dict(start=start, stop=len(ep.actions), source_cut=cut))


def _finish(runner, episode, r, behaviour_version):
    if episode.history:
        audit_handoffs(episode)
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
    if target is None:
        system["proposal_mode"] = "executable_fresh"
    if episode.draft:
        system["revision"] = dict(draft=episode.draft.draw, cuts=list(episode.edit_cuts),
                                  copied=episode.copied, sampled_edits=episode.edit_starts, draft_J=episode.draft.cost)
    system["start_group"] = episode.start_group
    system["lineage"] = episode.lineage or f"r{r:02d}-{SYSTEM_LANE}-{episode.slot}"
    system["archive_contrast"] = episode.contrast
    system["archive_cases"] = [case.draw for case in episode.cases]
    system["archive_choices"] = list(episode.archive_choices)
    if episode.plan_prompt_sha:
        system["plan_prompt_sha"] = episode.plan_prompt_sha
    if episode.observed:
        system["selected_wave_evidence"] = episode.observed.ledger()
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


def sample_system_rollouts(runner, r: int, slots, behaviour_version: str) -> list[dict]:
    """Fill each slot with a fresh or early-start policy-generated trajectory."""
    if not slots:
        return []
    references = fresh_references(runner.store.con, r)
    reuse = runner.cfg.trajectory_reuse
    history = FreshHistory(runner, r) if reuse else None
    if reuse:
        runner._system.resource_memory.refresh(runner.store.con, r)
    # Split between complete pairs so a shared start is sampled only once.
    split = 2 * ((len(slots) + 3) // 4)
    rows = []
    recent = []
    feedback = ""
    for wave, assigned in enumerate((slots[:split], slots[split:]), 1):
        if not assigned:
            continue
        if not reuse:
            rows.extend(_sample_wave(runner, r, assigned, {}, behaviour_version, wave,
                                     None, [], None))
            continue
        observations = ()
        if rows:
            observations = tuple(observe(runner.net, row, runner._system.initial_residual) for row in rows)
            notes = []
            for row, obs in zip(rows, observations):
                info = row["system"]
                notes.append(f"{obs.summary(True)}, from {info['parent_draw'] or 'root'} "
                             f"cut {len(row['anchor']['prefix'])}")
            common = 0
            for actions in zip(*(row["actual"] for row in rows)):
                if len(set(actions)) > 1:
                    break
                common += 1
            n_lineages = len({row["system"]["lineage"] for row in rows})
            feedback = (f"First wave this round: {n_lineages} ancestry lines; "
                        f"all {len(rows)} proposals share their first {common} executed firings. "
                        + " | ".join(notes))
        targets, agendas = choose_agendas(runner, r, assigned, wave, feedback, behaviour_version,
                                         observations=observations)
        completed = _sample_wave(runner, r, assigned, targets, behaviour_version, wave, agendas, rows, history)
        rows.extend(completed)
        if wave == 1:
            recent = wave_lessons(completed, runner._system)
    lessons = wave_lessons(rows, runner._system, record_examples_round=r)
    runner.store.con.executemany("insert or replace into system_lesson values (?,?,?,?,?,?,?)",
                                 [(r, *lesson) for lesson in [*recent, *lessons]])
    for row in rows:
        if row["system"]["root"]:
            row["system"]["fresh_references"] = references
            if history is not None:
                row["system"]["opportunity_target"] = history.target
        record_trial(runner.store.con, r, row)
    return rows


def _sample_wave(runner, r, slots, targets, behaviour_version, wave, agendas, earlier, history):
    topology = _resource_topology(runner.net)
    status_topology = system_status_topology(runner.net)
    feedback = _round_feedback(runner, r) if agendas is not None else ""
    scores = [row["J"] for row in earlier if row.get("exact") and row.get("replay_ok") and row["J"] is not None]
    if scores:
        feedback += f" First wave this round: best verified {min(scores):g} across {len(scores)} completions."
    episodes = []
    cohorts = {}
    ordered_slots = sorted(slots)
    for index, slot in enumerate(ordered_slots):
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
            anchor.update(J=target.reference_j, parent_draw=target.parent_draw)
            key = agendas[slot].group
            if key not in cohorts:
                cohorts[key] = _BranchCohort(f"r{r:02d}-system-branch-{slot}", int(slot))
            branch = cohorts[key]
        if agendas is None:
            # Preserve the sibling groups used for online credit assignment.
            episodes.append(_Episode(int(slot), prefix, state, anchor, target=None,
                                     start_group=int(ordered_slots[index - index % 2]), wave=wave))
            continue
        agenda = agendas[slot]
        episodes.append(_Episode(int(slot), prefix, state, anchor, target, branch,
                                 "replay" if target else "open", actions=list(prefix), wave=wave,
                                 cases=agenda.cases, archive_choices=agenda.audit, draft=agenda.draft,
                                 observed=agenda.observed,
                                 edit_cuts=agenda.edit_cuts, draft_cursor=len(prefix),
                                 start_group=agenda.group, lineage=agenda.lineage, example=agenda.card if target is not None else None, contrast=agenda.contrast,
                                 contrast_state=agenda.contrast_state, history=history if target is None else None))
    # Fresh proposals use the live schedule sampler below. Its first output is
    # executed once, under the same behaviour law used for the LoRA update.
    leaders = [ep for ep in episodes if ep.target is not None and
               (ep.branch is None or ep.slot == ep.branch.prompt_slot)]
    evidence = _evidence(runner.store.con, r) if leaders else {}
    prompts = [_messages(runner, ep, r, 0, None, topology, status_topology,
                         feedback, ep.branch, planning=True) for ep in leaders]
    mode = getattr(runner.policy, "base_text_mode", None)
    with mode() if leaders and mode else nullcontext():
        batch = max(1, int(runner.cfg.sample_batch))
        by_slot = {}
        free = [(ep,msg) for ep,msg in zip(leaders,prompts) if ep.example is None]
        if free:
            plans = runner.policy.generate([runner.policy.render(msg) for _,msg in free],
                                           temperature=runner.cfg.temperature,max_new_tokens=48,micro_batch=batch)
            if len(plans)!=len(free):
                raise RuntimeError("missing scheduling plan")
            by_slot.update((ep.slot," ".join(p.split())[:480]) for (ep,_),p in zip(free,plans))
            for ep,msg in free:
                ep.plan_prompt_sha = remember_plan(runner, r, wave, ep.slot, msg)
        constrained = [(ep,msg) for ep,msg in zip(leaders,prompts) if ep.example is not None]
        if constrained:
            menus = [proposal_menu(ep.example) for ep,_ in constrained]
            ids = [runner.policy.encode_intent_prompt(msg) for _,msg in constrained]
            selections = select_programs(runner.policy,ids,menus,runner.cfg.temperature,batch)
            for (ep,msg),tokens in zip(constrained,ids):
                ep.plan_prompt_sha = remember_plan(runner, r, wave, ep.slot, msg, ids=tokens)
            for (ep,_),menu,idx in zip(constrained,menus,selections):
                ep.plan_choice = idx
                by_slot[ep.slot] = clause_text(menu[idx])
    runner.cost["model_calls"] += sum((n+batch-1)//batch for n in (len(free),len(constrained)))
    for ep in episodes:
        if ep.target is None:
            continue
        ep.plan = by_slot[ep.branch.prompt_slot if ep.branch else ep.slot]
        ep.rule_evidence = evidence
        if ep.branch is not None:
            leader = next(item for item in leaders if item.slot == ep.branch.prompt_slot)
            ep.example, ep.plan_choice = leader.example, leader.plan_choice
            ep.plan_prompt_sha = leader.plan_prompt_sha
        if ep.example:
            _, own = chosen_rule(ep.plan_choice, ep.example, f"r{r:02d}-{SYSTEM_LANE}-{ep.slot}")
            if own:
                ep.rules = [own]
    masks = {}
    base_grammars = {}
    while True:
        active = [ep for ep in episodes if not ep.completed and not ep.failure]
        if not active:
            break
        specs, grammars, branches_started = {}, {}, set()
        for ep in active:
            if ep.rejoin is not None:
                _keep_draft(runner, ep)
                if ep.completed:
                    continue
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
            elif ep.target is None and len(ep.actions) < _OPENING_HORIZON:
                budget = min(budget, _OPENING_HORIZON - len(ep.actions))
            guard = siphon_guard(runner.net) if wave == 2 else None
            key = marking, opening, blocked, guard
            if key not in masks:
                branch_blocks = [{"prefix": prefix, "actions": actions} for prefix, actions in blocked]
                masks[key] = OpeningGrammar(base, opening, branch_blocks, guard=guard, marking=marking)
            if branch is not None and branch.prompt:
                ids, sha = branch.prompt
                ep.display = branch.display
            else:
                messages = _messages(runner, ep, r, budget, opening, topology, status_topology,
                                     feedback, branch)
                ids, sha = runner._encode(messages, "system_segment")
                if branch is not None:
                    branch.prompt = ids, sha
                    branch.display = ep.display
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
                    if ep.history and start == len(ep.actions):
                        ep.failed_segment.update(replay_handoff=ep.prompt_handoff,
                                                 opportunity_card=ep.prompt_opportunity, action=None)
    return [_finish(runner, ep, r, behaviour_version) for ep in episodes]
