"""Generate complete schedules in state-conditioned, model-written segments."""

from __future__ import annotations

import json
import math
import hashlib
from contextlib import nullcontext
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from rss.core.full_schedule import State, remaining_bound, remaining_time_bound
from rss.evolve.agent_archive import choose_agendas, revision_change
from rss.evolve.decision_feedback import wave_lessons
from rss.evolve.fresh_handoff import audit_handoffs
from rss.evolve.fresh_opportunity import FreshHistory, opportunity_text
from rss.evolve.resource_facts import observe_moves, move_text
from rss.evolve.schedule_reference import build_reference, history_text, live_text, compact_links, progress_table
from rss.evolve.fresh_resources import resource_text
from rss.evolve.fresh_quality import fresh_references
from rss.evolve.plan_experience import (hypothesis_observations,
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


def token_digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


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


@dataclass
class _BranchCohort:
    group_id: str
    prompt_slot: int
    plans: list[tuple[int, ...]] = field(default_factory=list)
    prompt: tuple = ()
    prompt_rule: dict | None = None
    reference_manifest: dict = field(default_factory=dict)
    loss_state: str = ""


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
    prompt_rule: dict | None = None
    contrast: str = ""
    contrast_state: str = ""
    cases: tuple = ()
    references: tuple = ()
    planning_manifest: dict = field(default_factory=dict)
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
    observations: FreshHistory | None = None
    prompt_handoffs: tuple = ()
    prompt_opportunity: dict | None = None
    reference_manifest: dict = field(default_factory=dict)
    loss_state: str = ""
    resource_cards: list = field(default_factory=list)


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
    outcomes = {}
    for t in sorted(enabled):
        wait, _, _, after, timers = roller.step_at(M, R, t)
        outcomes[t] = (float(wait), after, timers)
    facts = observe_moves(net, status_topology, state, outcomes)
    legal = {t: fact.wait for t, fact in facts.items()}
    runner.cost["sim_firings"] += len(legal)
    offered = list(opening) if opening is not None else list(legal)
    prompt_slot = episode.slot if episode.branch is None else episode.branch.prompt_slot
    rng = np.random.default_rng([int(runner.cfg.seed or 0) % (2**32), round_id,
                                prompt_slot, len(episode.segments)])
    rng.shuffle(offered)
    now = " ".join(f"{choice_label(t)}={legal[t]:g}" for t in offered)
    intent = {
        "replay": "Decide which past arrangements to retain or change for an earlier finish.",
        "coverage": "Explore a legal opening or route not well represented in this run.",
        "open": "Build a complete schedule from the initial marking."
    }[episode.portfolio]
    required = (f"{runner._instance_line()} Resources: {machines}.\n"
                f"Clock {state.clock:g}; executed firings {len(episode.actions)}; "
                f"inherited firings {len(episode.prefix)}.\n"
                f"Goal: minimize the completion time of all jobs. {intent}\n"
                f"Offered first choices before sibling exclusions (label=wait): {now}")
    if episode.target is not None:
        finish_bound = state.clock + remaining_time_bound(net, M, R, status_topology.tail)
        required += f"\nOptimistic finish bound here {finish_bound:g} (ignores contention)."
        if runner.ledger.best_J is not None:
            required += f" Run best {runner.ledger.best_J:g}."
    if episode.draft:
        required += (f"\nEditing {episode.draft.draw} (makespan {episode.draft.cost:g}), "
                     f"chosen draft cuts {episode.edit_cuts}. Last draft anchor {episode.draft_cursor}. "
                     "Only an exact timed rejoin permits copying to the next edit or finish.")
    key = dispatch_state_key(state.marking, state.residual)
    # A loss belongs to the exact live timed state. A resource analogy below
    # must never transfer another state's reference, outcome or credit.
    loss = ""
    if episode.target is not None:
        failures = runner._system.failures
        if hasattr(failures, "observations"):
            loss = failures.observations(round_id, key, tuple(c.draw for c in episode.cases))
        else:
            loss = failures.prompt(round_id, key)
    episode.loss_state = ""
    view = build_reference(net, status_topology, episode, facts, key)
    prior = " ".join(choice_label(t) for t in episode.actions[-10:])
    tail = (f"Emit the next {budget} firing labels from this state, one label per firing. "
            f"At a finished marking use {choice_label(runner.stop_label)} to stop. "
            "The simulator will then return an updated clock and queues.")
    status = system_status_block(runner.net, state, legal, topology=status_topology,
                                 top=max(net.n_p, net.n_t))
    episode.prompt_rule = None
    instruction = "Give one short plan for the current queues and legal order." if planning else tail
    if episode.target is None and not episode.segments:
        instruction = ("Propose a resource allocation by emitting its executable firing labels. "
                       "Use the current queues, capacity and timers to decide what can run together "
                       "and which work can wait. Your order may be new. " + tail)
    if planning and episode.example:
        instruction = proposal_instruction(episode.example)
    matches = ()
    if not planning and episode.rules:
        # There is one hypothesis, selected by the agent. List all realizations.
        rule, = episode.rules
        matches = hypothesis_observations(rule, facts, offered, M, R, net)
        if matches:
            options = ", ".join(f"T{m['first']} p{m['place']} T{m['waiter']}" for m in matches)
            instruction = "Your hypothesis matches (action, pool, starter) " + options + ". " + tail
            actions = {m["first"] for m in matches}
            if len(actions) == 1:
                episode.prompt_rule = dict(rule, live_state=key, first=next(iter(actions)))
    # The policy selected the cases. Keep every selected event at the same
    # resolution, never choose a winner or bind a draft action to the grammar.
    direct = episode.history.contrast(key, state.clock, offered) if episode.history else None
    handoffs = (episode.history.handoffs.selected(episode.cases, key, budget)
                if episode.history and episode.cases else ())
    # Descriptive cross-state statistics are displayed for every applicable role
    # together, or summarized away together. They never replace selected cases.
    roles = (list(runner._system.resource_memory.matches(runner._system, key, M, R, offered))
             if episode.history and episode.cases else [])
    episode.resource_cards = []
    encoder_name = "encode_intent_prompt" if planning else "encode_schedule_prompt"
    encode = (getattr(runner.policy, encoder_name + "_full", None)
              or getattr(runner.policy, encoder_name, None) or runner.policy.encode_schedule_prompt)
    model_cap = getattr(getattr(runner.policy, "cfg", None), "max_prompt_tokens", None)
    limit = min(runner.cfg.token_budget, model_cap) if model_cap else runner.cfg.token_budget
    refs = episode.references
    selected_ids = [item["id"] for item in refs]
    feedback_lines = [feedback, f"Recent firings: {prior}" if prior else ""]
    previous = f"Your earlier plan: {episode.plan}" if episode.plan and not episode.example else ""
    guide = ("Keep, revise or ignore any example. New orders are allowed. "
             "Overlap measures concurrent processing. Ready means zero wait.")
    evidence = "\n".join(item["text"] for item in refs) or episode.contrast
    options = ("# Immediate effects of offered choices\n"
               + "\n".join(f"{choice_label(t)}={move_text(facts[t])}" for t in offered))
    compact_status = live_text(net, status_topology, state)
    compact = compact_links(net)
    direct_text = opportunity_text(direct, choice_label)
    if episode.target is not None and episode.observations is not None:
        seen = episode.observations.states.get(key, {})
        if seen:
            direct_text = "Same queues and timers, best observed remaining including later choices: " + ", ".join(
                f"T{t}={seen[t][0]:g}" for t in offered if t in seen)
    if not planning and episode.example:
        previous = "Your optional hypothesis: " + episode.plan
    # The agent's original anchors and the event for each live option have
    # distinct semantics. Compress columns uniformly across selected sources.
    for level in ("full", "compact", "summary", "overview", "brief", "focus", "partial", "minimal"):
        full = level == "full"
        rich = full or level == "compact"
        keep = level not in ("partial","minimal")
        tiny = level == "minimal"
        table = view["long_lines"] if rich else view["event_lines"]
        table_text = ""
        if table and not tiny:
            table_text = ("Original anchors (fixed cuts). Wait and overlap values are draft/live; - absent, ? unknown."
                          + (" Capacity free/processing/ready-held then>now." if rich else "")
                          + "\n" + "\n".join(table))
        progress_text, progress = progress_table(view, level)
        legend = compact
        if level in ("focus", "partial"):
            # Retain all action labels. Shorten only the arc descriptions of
            # transitions which are not legal at this decision point.
            legend = compact_links(net, legal)
        selected_text = evidence if keep else ""
        if not keep and (refs or episode.cases):
            selected_text = ("Partial historical detail. "
                             f"{len(refs)} source descriptions omitted, "
                             f"{len(table) if tiny else 0} event rows omitted.")
        parts = [
            required, guide if not tiny else "", status if full else compact_status,
            "# Transition labels\n" + links if full else
            ("Legend input>output(duration) -take +return\n" + legend if not tiny else ""),
            options if not tiny else "", view["header"], progress_text,
            "\n".join(filter(None,feedback_lines)) if rich else "",
            previous if not tiny else "",
            resource_text(roles) if full else "",
            "# Earlier attempt at this timed state\n" + loss if loss and not tiny else "",
            direct_text if not tiny else "", selected_text,
            history_text(view, level) if keep else "", table_text,
            "\n".join(card["text"] for card in handoffs) if rich else "", instruction,
        ]
        content = "\n\n".join(filter(None, parts))
        messages = [{"role":"system","content":"You construct schedules on a timed Petri net."},
                    {"role":"user","content":content}]
        ids = encode(messages)
        if len(ids) > limit:
            continue
        if loss and not tiny:
            episode.loss_state = key
        episode.prompt_opportunity = None if tiny else direct
        episode.prompt_handoffs = handoffs if rich else ()
        episode.resource_cards = roles if full else []
        omitted = []
        if not full:
            omitted.extend(["expanded state and topology", "individual return times"])
            if level not in ("compact","summary"):
                omitted.append("acquisition order and times")
            if roles:
                omitted.append("aggregate role statistics")
        if not rich:
            omitted.extend(["per-event queues and capacities", "round narrative"])
            if handoffs:
                omitted.append("interval details")
        if level in ("focus", "partial", "minimal"):
            omitted.extend(["machine totals", "arcs for unavailable transitions"])
        if not keep:
            omitted.append("source descriptions")
        if view["progress"] and level == "partial":
            omitted.append("progress overlap")
        if tiny:
            omitted.extend(["event rows", "action effects", "same-state history", "previous plan", "progress rows"])
        manifest = dict(level=level, hypothesis_matches=matches, selected_ids=selected_ids, shown_ids=selected_ids if keep else [],
                        progress=progress, omitted_progress=len(view["progress"])-len(progress),
                        events=[] if tiny else [e if rich else {k:v for k,v in e.items() if k != "capacity"}
                                                     for e in view["events"]], missing=view["missing"],
                        omitted_fields=omitted, omitted_events=len(table) if tiny else 0,
                        case_draws=[c.draw for c in episode.cases], reference_J=view["reference_J"],
                        state=key, legal=list(sorted(legal)), offered=offered, n_tokens=len(ids),
                        token_digest=token_digest(ids))
        if planning:
            manifest["prompt_sha"] = runner.store.put_prompt(
                "replay_planning", json.dumps(messages, ensure_ascii=False), len(ids), ids)
            episode.planning_manifest = manifest
        else:
            episode.reference_manifest = manifest
        return messages
    raise ValueError("live state, required menu and selected plan exceed the prompt budget")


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
    if episode.history:
        segment["replay_handoffs"] = episode.prompt_handoffs
        segment["opportunity_card"] = episode.prompt_opportunity
        segment["resource_cards"] = episode.resource_cards
        segment["opportunities"] = [fact for fact in opportunities if fact["offset"] < consumed]
    if episode.prompt_rule:
        segment["resource_rule"] = episode.prompt_rule
    if episode.loss_state:
        segment["loss_state"] = episode.loss_state
    segment["reference_manifest"] = episode.reference_manifest
    segment["executed_actions"] = list(map(int, actions))
    # Keep what really happened separate from the immediate opportunities.
    segment["firing_times"] = [step["clock"] + step["delta"] for step in episode.fired_steps[-consumed:]]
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


def _revision_result(system, draft, witness):
    """Compare actual resource use on two complete, verified schedules."""
    clocks = (clock + wait for _, _, clock, wait in draft.steps.values())
    return revision_change(system, draft.actions, clocks, witness.actions, witness.g)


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
    system["selected_evidence"] = list(episode.references)
    system["planning_manifest"] = episode.planning_manifest
    system["archive_cases"] = [case.draw for case in episode.cases]
    system["archive_choices"] = list(episode.archive_choices)
    system["source_outcomes"] = {c.draw: c.cost for c in episode.cases}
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
            source = next((c for c in episode.cases if c.draw == system["parent_draw"]), episode.draft)
            if source and source.cost is not None:
                change = _revision_result(runner._system, source, row["witness"])
                change["saved_vs_draft"] = source.cost - row["J"]
                if system["baseline"] is not None:
                    change["saved_vs_reference"] = system["baseline"] - row["J"]
                if episode.draft:
                    system["revision"]["verified_change"] = change
                else:
                    system["free_revision"] = change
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
        if rows:
            notes = []
            for row in rows:
                info = row["system"]
                j = row["J"] if row.get("replay_ok") else None
                notes.append(f"{row['draw_id']} ancestry {info['lineage']}, "
                             f"start {info['parent_draw'] or 'root'} cut {len(row['anchor']['prefix'])}, "
                             f"J {j if j is not None else 'incomplete'}, same-state reference {info['baseline']}")
            common = 0
            for actions in zip(*(row["actual"] for row in rows)):
                if len(set(actions)) > 1:
                    break
                common += 1
            n_lineages = len({row["system"]["lineage"] for row in rows})
            feedback = (f"First wave this round: {n_lineages} ancestry lines; "
                        f"all {len(rows)} proposals share their first {common} executed firings. "
                        + " | ".join(notes))
        targets, agendas = choose_agendas(runner, r, assigned, wave, feedback, behaviour_version)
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
                                 cases=agenda.cases, references=agenda.references, archive_choices=agenda.audit, draft=agenda.draft,
                                 edit_cuts=agenda.edit_cuts, draft_cursor=len(prefix),
                                 start_group=agenda.group, lineage=agenda.lineage, example=agenda.card if target is not None else None, contrast=agenda.contrast,
                                 contrast_state=agenda.contrast_state, observations=history, history=history if target is None else None))
    # Fresh proposals use the live schedule sampler below. Its first output is
    # executed once, under the same behaviour law used for the LoRA update.
    leaders = [ep for ep in episodes if ep.target is not None and
               (ep.branch is None or ep.slot == ep.branch.prompt_slot)]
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
        if ep.target is None:
            continue
        ep.plan = by_slot[ep.branch.prompt_slot if ep.branch else ep.slot]
        if ep.branch is not None:
            leader = next(item for item in leaders if item.slot == ep.branch.prompt_slot)
            ep.planning_manifest = leader.planning_manifest
            ep.example, ep.plan_choice = leader.example, leader.plan_choice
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
            key = marking, opening, blocked
            if key not in masks:
                branch_blocks = [{"prefix": prefix, "actions": actions} for prefix, actions in blocked]
                masks[key] = OpeningGrammar(base, opening, branch_blocks)
            if branch is not None and branch.prompt:
                ids, sha = branch.prompt
                ep.reference_manifest = branch.reference_manifest
                ep.prompt_rule = (dict(branch.prompt_rule, author=ep.rules[0]["author"])
                                  if branch.prompt_rule and ep.rules else None)
                ep.loss_state = branch.loss_state
            else:
                messages = _messages(runner, ep, r, budget, opening, topology, status_topology,
                                     feedback, branch)
                ids, sha = runner._encode(messages, "system_segment")
                if ep.reference_manifest["token_digest"] != token_digest(ids):
                    raise ValueError("delivered execution tokens differ from the rendered evidence")
                ep.reference_manifest.update(prompt_sha=sha, n_tokens=len(ids))
                if branch is not None:
                    branch.prompt = ids, sha
                    branch.reference_manifest = ep.reference_manifest
                    branch.prompt_rule = ep.prompt_rule
                    branch.loss_state = ep.loss_state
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
                        ep.failed_segment.update(replay_handoffs=ep.prompt_handoffs,
                                                 opportunity_card=ep.prompt_opportunity, action=None)
                    ep.failed_segment["reference_manifest"] = ep.reference_manifest
    return [_finish(runner, ep, r, behaviour_version) for ep in episodes]
