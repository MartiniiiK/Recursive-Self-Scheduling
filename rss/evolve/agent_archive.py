"""Policy-directed, addressable access to the previous rounds' executed schedules."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
import json
import math

import numpy as np

from rss.evolve.plan_experience import select_programs
from rss.intention.dispatch_experience import dispatch_state_key
from rss.intention.system_experience import SystemTarget
from rss.policy.llm import choice_label


@dataclass
class Case:
    draw: str
    cost: float | None
    actions: list
    # Only measured pre-firing states, indexed by absolute cut in the original schedule.
    steps: dict

    def describe(self):
        outcome = f"finished at {self.cost:g}" if self.cost is not None else "incomplete"
        return f"{self.draw} {outcome}, {len(self.actions)} firings"

    @cached_property
    def cuts_by_state(self):
        cuts = defaultdict(list)
        for cut, (mark, residual, _, _) in self.steps.items():
            cuts[dispatch_state_key(mark, residual)].append(cut)
        return cuts

    def at(self, key):
        rows = []
        for cut in self.cuts_by_state.get(key, ()):
            _, _, clock, wait = self.steps[cut]
            remaining = "" if self.cost is None else f", remaining {self.cost-clock:g}"
            following = " ".join(f"T{t}" for t in self.actions[cut:cut+4])
            rows.append(f"{self.draw} cut {cut}: clock {clock:g}, next {following}, first wait {wait:g}{remaining}.")
        return " ".join(rows)


def _describe_pair(left, right):
    # Show the observed fork, including the following actions. Its cause remains open.
    for cut, (a, b) in enumerate(zip(left.actions, right.actions)):
        if a == b:
            continue
        if cut not in left.steps or cut not in right.steps:
            break
        mark, residual = left.steps[cut][:2]
        key = dispatch_state_key(mark, residual)
        if cut in right.cuts_by_state.get(key, ()):
            return "First differing firing at a shared timed state. " + left.at(key) + " " + right.at(key)
        break
    return ""


def _read_case(runner, draw):
    raw, cost, witness, failed, inherited = runner.store.con.execute("""
        select actual_json,J,witness_json,json_extract(anchor_json,'$.system.failed_steps'),
               json_array_length(anchor_json,'$.prefix') from draw where draw_id=?""", (draw,)).fetchone()
    actions = json.loads(raw)
    steps = {}
    if witness and cost is not None:
        w = json.loads(witness)
        mark, residual, clock = runner.net.start, runner._roll().R0.ravel(), 0.
        for k, end in enumerate(w["g"]):
            steps[k] = (mark, residual, clock, end-clock)
            mark, residual, clock = w["states"][k], w["rs"][k], end
    else:
        cost = None
        for k, step in enumerate(json.loads(failed or "[]"), inherited or 0):
            if k >= len(actions) or actions[k] != step["action"]:
                break
            steps[k] = (step["marking"], step["residual"], step["clock"], step["delta"])
    return Case(draw, cost, actions, steps)


def _browse(runner, menus, questions, audits):
    """Traverse balanced pages. Every row is reachable without a relevance cutoff."""
    answers = [None] * len(menus)
    pending = {i: list(menu) for i, menu in enumerate(menus) if menu}
    batch = max(1, runner.cfg.sample_batch)
    while pending:
        screens, encoded, active = [], [], []
        for i, entries in pending.items():
            if len(entries) == 1:
                answers[i] = entries[0][1]
                continue
            optional = entries[0][1] is None
            items = entries[1:] if optional else entries
            width = math.ceil(len(items) / (9 if optional else 10))
            pages = [[entries[0]]] if optional else []
            pages.extend(items[k:k+width] for k in range(0, len(items), width))
            options = [p[0][0] if len(p)==1 else f"Browse {len(p)} entries: {p[0][0]} ... {p[-1][0]}"
                       for p in pages]
            body = questions[i] + "\n" + "\n".join(
                f"{choice_label(k)} {label}" for k, label in enumerate(options))
            messages = [{"role":"system","content":"You direct the next scheduling proposals. Minimize verified makespan."},
                        {"role":"user","content":body+"\nChoose one letter."}]
            ids = runner.policy.encode_intent_prompt(messages)
            sha = runner.store.put_prompt("archive_choice", json.dumps(messages), len(ids), ids)
            screens.append(pages)
            encoded.append(ids)
            active.append((i, sha))
        pending = {}
        if encoded:
            choices = select_programs(runner.policy, encoded, screens, runner.cfg.temperature, batch)
            runner.cost["model_calls"] += math.ceil(len(encoded)/batch)
            for (i, sha), options, idx in zip(active, screens, choices):
                audits[i].append({"prompt_sha":sha, "choice":idx})
                pending[i] = options[idx]
    return answers


@dataclass
class Agenda:
    cases: list
    audit: list
    group: int
    card: dict | None
    contrast: str


def _measured_pairs(con, rr):
    pairs = defaultdict(list)
    for table, kind, amount in (
        ("system_retained_interval", "retained time", "retained"),
        ("system_coordination", "resource coordination", "lead"),
    ):
        rows = con.execute(f"""select draw_id,cut,rival,json_extract(facts,'$.other.cut'),{amount}
            from {table} where round_id<? order by round_id,draw_id,cut,rival""", (rr,))
        for draw, cut, other, other_cut, gain in rows:
            label = f"{draw}[{cut}] vs {other}[{other_cut}], {kind} {gain:+g}"
            pairs[kind].append((label, (draw, other, label)))
    for bad, cut, good, k, action, other in con.execute("""
        select p.failure,p.cut,p.witness,p.witness_cut,p.rejected,p.completed_action
        from system_feas_pair p join draw a on a.draw_id=p.failure join draw b on b.draw_id=p.witness
        where a.round_id<? and b.round_id<? order by a.round_id,a.slot,p.cut""", (rr, rr)):
        label = f"Same marking: {bad}[{cut}] T{action} deadlocked later; {good}[{k}] T{other} completed"
        pairs["completion/deadlock"].append((label, (bad, good, label)))
    return pairs


def choose_agendas(runner, rr, slots):
    """Each pair selects up to two cases and its starting position. No new rollout."""
    groups = [slots[k:k+2] for k in range(0, len(slots), 2)]
    audits = [[] for _ in groups]
    by_round = defaultdict(list)
    for rnd, draw, cost, raw, reason, parent, cut in runner.store.con.execute("""
        select d.round_id,d.draw_id,o.J,d.actual_json,
               json_extract(d.anchor_json,'$.system.failure'),o.parent_draw,o.cut
        from system_outcome o join draw d using(draw_id)
        where d.round_id<? and (
            (d.round_id=0 and d.lane='bootstrap' and d.training_protocol='self_distillation'
             and o.exact and d.replay_ok)
            or (d.round_id>0 and d.lane='system' and d.training_protocol='system_tokens'
                and ((o.exact and d.rss_proposed and d.replay_ok and d.moved=0 and d.inserted=0)
                     or json_type(d.anchor_json,'$.system.failed_steps')='array')))
        order by d.round_id,d.slot""", (rr,)):
        actions = json.loads(raw or '[]')
        opening = ' '.join(f'T{t}' for t in actions[:4])
        origin = f'{parent} cut {cut}' if parent else 'fresh'
        by_round[rnd].append((draw, cost, len(actions), reason, opening, origin))
    cached = {}
    selected = [[] for _ in groups]
    contrasts = [""] * len(groups)
    measured = _measured_pairs(runner.store.con, rr)

    def load_case(draw):
        if draw not in cached:
            cached[draw] = _read_case(runner, draw)
        return cached[draw]

    for side in range(2):
        round_menus, questions = [], []
        for group, cases in zip(groups, selected):
            question = f"{runner._instance_line()} Round {rr}, slots {group}. "
            if cases:
                question += f"First case: {cases[0].describe()}. Choose a second case for comparison."
            else:
                question += "Choose a previous case to study or start without history."
            questions.append(question)
            opts = [("No additional case", None)]
            if not side:
                opts.extend((f"Browse {len(pairs)} measured {kind} comparisons", kind)
                            for kind, pairs in measured.items() if pairs)
            for rnd, rows in by_round.items():
                costs = [c for _,c,_,_,_,_ in rows if c is not None]
                limits = f", makespan {min(costs):g}..{max(costs):g}" if costs else ""
                label = (f"Round 0 self-distillation: {len(rows)} distinct verified schedules" if rnd == 0
                         else f"Round {rnd}: {len(costs)}/{len(rows)} finished")
                opts.append((label + limits, rnd))
            round_menus.append(opts if not side or len(cases) == 1 else [])
        rounds = _browse(runner, round_menus, questions, audits)
        if not side:
            pair_menus = [[("Skip comparison", None), *measured[rnd]] if rnd in measured else []
                          for rnd in rounds]
            for i, pair in enumerate(_browse(runner, pair_menus, questions, audits)):
                if pair:
                    left, right, contrasts[i] = pair
                    selected[i] = [load_case(left), load_case(right)]
        menus = []
        for rnd, cases in zip(rounds, selected):
            options = [("Skip this case", None)]
            for draw, cost, n, reason, opening, origin in by_round.get(rnd, []):
                if not cases or draw != cases[0].draw:
                    outcome = f"J={cost:g}" if cost is not None else str(reason or "incomplete")[:60]
                    options.append((f"{draw}, {outcome}, {n} firings from {origin}, starts {opening}", draw))
            menus.append(options)
        for cases, draw in zip(selected, _browse(runner, menus, questions, audits)):
            if draw:
                cases.append(load_case(draw))

    menus, questions = [], []
    for i, cases in enumerate(selected):
        if len(cases) == 2 and not contrasts[i]:
            contrasts[i] = _describe_pair(*cases)
        opts = [("Start fresh at the initial marking", None)]
        for case in cases:
            for cut, (mark, residual, clock, wait) in case.steps.items():
                legal = np.flatnonzero(runner.net.enabled(np.asarray(mark)))
                if cut and len(legal) >= 2:
                    menu = ",".join(f"T{t}" for t in legal)
                    held = ",".join(f"p{p}={int(mark[p])}/{int(runner.net.start[p])}"
                                    for p in runner.net.resource_places if mark[p] < runner.net.start[p])
                    opts.append((f"{case.draw} cut {cut} clock {clock:g}, free capacity {held or 'all'}, legal {menu}; "
                                 f"took T{case.actions[cut]} wait {wait:g}", (case, cut)))
        menus.append(opts)
        questions.append("Choose where to schedule from. " + ". ".join(c.describe() for c in cases) + " " + contrasts[i])
    starts = _browse(runner, menus, questions, audits)
    # A resource hypothesis is optional, and must concern the two named histories.
    cards = defaultdict(list)
    for source, key, raw in runner.store.con.execute(
            "select round_id,state_key,facts from system_resource_contrast where round_id<? "
            "and json_type(facts,'$.effects')='array' order by round_id,state_key", (rr,)):
        f = json.loads(raw)
        pair = frozenset((f["arm"]["draw"], f["other"]["draw"]))
        label = f"Study cuts {f['arm']['cut']}/{f['other']['cut']}, measured lead {f['lead']:g}."
        cards[pair].append((label, dict(source=source,state=key,facts=f)))
    requested = _browse(runner, [
        [("Use the selected observations directly", None), *cards.get(frozenset(c.draw for c in cases), ())]
        for cases in selected], ["Choose which measured resource contrast to formulate a policy from."]*len(groups), audits)
    targets, agendas = {}, {}
    for group, cases, start, audit, card, contrast in zip(groups, selected, starts, audits, requested, contrasts):
        target = None
        if start is not None:
            case, cut = start
            mark, residual, clock, _ = case.steps[cut]
            key = dispatch_state_key(mark, residual)
            # The historical best is a frozen scoring reference, independent of what the agent reads.
            best = min(runner._system._witnesses([key])[key].values(), default=None)
            remaining, ref, ref_cut = best if best else (None,None,None)
            target = SystemTarget(tuple(case.actions[:cut]), case.draw,
                                  clock+remaining if remaining is not None else None,
                                  case.actions[cut], clock, None, "", key,
                                  tuple(map(int,np.flatnonzero(runner.net.enabled(np.asarray(mark))))),
                                  ref, ref_cut, replay_kind="agent_selected")
        for slot in group:
            agendas[slot] = Agenda(cases, audit, group[0], card, contrast)
            if target:
                targets[slot] = target
    return targets, agendas
