"""Policy-directed, addressable access to the previous rounds' executed schedules."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from types import SimpleNamespace
import hashlib
import json
import math

import numpy as np

from rss.core.full_schedule import remaining_time_bound
from rss.core.siphon import siphon_guard
from rss.evolve.wave_experience import stratified_choices
from rss.evolve.plan_experience import select_programs
from rss.evolve.coordination import Path
from rss.evolve.retained_intervals import preserved_intervals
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


def _browse(runner, menus, questions, audits, *, stage, final=False, version=None):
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
            # Shuffle rendered positions, preserving the full content of every page.
            seed = hashlib.sha256(f"{runner.cfg.seed}|{questions[i]}|{options}".encode()).digest()
            order = np.random.default_rng(int.from_bytes(seed[:8], "little")).permutation(len(pages))
            pages = [pages[j] for j in order]
            options = [options[j] for j in order]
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
            if final:
                size = max(map(len, screens))
                vocab = runner.policy.policy_choice_labels(size)
                masks = [lambda prefix, n=len(menu): range(n) for menu in screens]
                draws = runner.policy.sample_schedule_batch(
                    encoded, masks, 1, size, temperature=runner.cfg.temperature,
                    batch_size=batch, label_ids=vocab, capture_choice=True)
                if len(draws) != len(screens):
                    raise RuntimeError("missing start decision")
                choices = [draw["plan"][0] for draw in draws]
            else:
                choices = select_programs(runner.policy, encoded, screens, runner.cfg.temperature, batch)
            runner.cost["model_calls"] += math.ceil(len(encoded)/batch)
            for draw_no, ((i, sha), options, idx) in enumerate(zip(active, screens, choices)):
                decision = {"prompt_sha": sha, "choice": idx, "stage": stage}
                if final:
                    # These are concrete commitments only. Navigation is never trained.
                    keys = [p[0][1] for p in options]
                    if any(len(p) != 1 for p in options):
                        raise ValueError("final starts must fit on one screen")
                    draw = draws[draw_no]
                    if (len(draw["plan"]) != 1 or not 0 <= idx < len(keys)
                            or draw["label_ids"] != [vocab[idx]] or not math.isfinite(draw["choice_logq"])):
                        raise RuntimeError("invalid sampled start or behaviour probability")
                    decision.update(kind="start", options=keys, label=vocab[idx], version=version,
                                    logq=draws[draw_no]["choice_logq"], temperature=runner.cfg.temperature)
                audits[i].append(decision)
                pending[i] = options[idx]
    return answers


def _first_screen(runner, menus, questions, audits, records, sizes, rr, version):
    """Substitute one shared softmax for the existing wave-two navigation batch.

    A choice names evidence only. It is never a current-wave replay anchor,
    a reward reference or a commitment to follow the demonstrated sequence.
    """
    n = len(menus)
    policy = runner.policy
    reason = None
    if not records or n < 2 or len(set(sizes)) != 1:
        reason = "no interchangeable cohort"
    elif len(menus[0]) < 2:
        # With no pre-existing navigation decision there is no call to reuse.
        reason = "no original navigation call"
    elif any(q != questions[0] for q in questions) or any(m != menus[0] for m in menus):
        reason = "different contexts"
    elif not callable(getattr(policy, "choice_distribution", None)):
        reason = "no probability interface"
    if reason:
        answers = _browse(runner, menus, questions, audits, stage="evidence")
        for log in audits:
            if log:
                log[0]["independent_reason"] = reason
        return answers

    budget = int(runner.cfg.token_budget)
    cap = getattr(getattr(policy, "cfg", None), "max_prompt_tokens", None)
    if cap:
        budget = min(budget, int(cap)-1)
    # The screen and the random assignment are independent of all slot IDs.
    streams = np.random.SeedSequence([int(runner.cfg.seed or 0) % 2**32, rr, 2]).spawn(2)
    order_rng, sample_rng = map(np.random.default_rng, streams)
    for mode in ("full", "compact", "summary"):
        options = list(menus[0])
        if mode != "summary":
            options.extend(("Read " + e.summary(mode == "compact"), e.draw) for e in records)
        if len(options) > 52:
            continue
        try:
            vocab = policy.policy_choice_labels(len(options))
        except ValueError:
            continue  # A full set of distinct single-token choices must fit.
        if len(vocab) != len(options) or len(vocab) != len(set(vocab)):
            continue
        options = [options[j] for j in order_rng.permutation(len(options))]
        fallback = ""
        if mode == "summary":
            fallback = "\nFirst-wave observations:\n" + "\n".join(e.summary(True) for e in records)
        body = questions[0] + fallback + "\n" + "\n".join(
            f"{choice_label(k)} {label}" for k,(label,_) in enumerate(options))
        messages = [{"role":"system","content":"You direct the next scheduling proposals. Minimize verified makespan."},
                    {"role":"user","content":body+"\nChoose one letter."}]
        ids = policy.encode_intent_prompt(messages)
        if len(ids) > budget:
            continue
        sha = runner.store.put_prompt("archive_choice", json.dumps(messages), len(ids), ids)
        probs = policy.choice_distribution(ids, list(range(len(options))), len(options),
                                           temperature=runner.cfg.temperature, label_ids=vocab)
        runner.cost["model_calls"] += 1
        draws = stratified_choices(probs, n, sample_rng)
        p = np.asarray(probs, dtype=float)
        if len(p) != len(options):
            raise RuntimeError("wrong number of evidence probabilities")
        p /= p.sum()
        keys = [key for _,key in options]
        answers = []
        for log, draw in zip(audits, draws):
            k = draw["choice"]
            log.append(dict(**draw, stage="evidence", kind="wave_stratified", prompt_sha=sha,
                            options=keys, probabilities=p.tolist(), strata=n, mode=mode,
                            version=version, temperature=runner.cfg.temperature,
                            marginal_logp=math.log(p[k]), label=int(vocab[k])))
            answers.append(keys[k])
        return answers
    answers = _browse(runner, menus, questions, audits, stage="evidence")
    for log in audits:
        if log:
            log[0]["independent_reason"] = "single screen does not fit"
    return answers


@dataclass
class Agenda:
    cases: list
    audit: list
    group: int
    card: dict | None
    contrast: str
    lineage: str
    draft: Case | None = None
    edit_cuts: tuple = ()
    contrast_state: str = ""
    observed: object = None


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
    for draw, cut, stop, rival, j, y, elapsed, previous in con.execute("""
        select draw_id,cut,stop,rival,rival_cut,rival_stop,elapsed,previous
        from system_revision_interval where round_id<? order by round_id desc,draw_id,cut""", (rr,)):
        label = (f"{draw}[{cut}:{stop}] took {elapsed:g}; {rival}[{j}:{y}] took {previous:g} "
                 "between identical timed endpoints (local duration only)")
        pairs["locally faster edits"].append((label, (draw, rival, label, (f"{draw}@{cut}", f"{rival}@{j}"))))
    for bad, cut, good, k, action, other in con.execute("""
        select p.failure,p.cut,p.witness,p.witness_cut,p.rejected,p.completed_action
        from system_feas_pair p join draw a on a.draw_id=p.failure join draw b on b.draw_id=p.witness
        where a.round_id<? and b.round_id<? order by a.round_id,a.slot,p.cut""", (rr, rr)):
        label = f"Same marking: {bad}[{cut}] T{action} deadlocked later; {good}[{k}] T{other} completed"
        pairs["completion/deadlock"].append((label, (bad, good, label)))
    return pairs


def choose_agendas(runner, rr, slots, wave, feedback, version, *, observations=()):
    """Each pair selects up to two cases and its starting position. No new rollout."""
    groups = [slots[k:k+2] for k in range(0, len(slots), 2)]
    if observations and wave != 2:
        raise ValueError("only wave two can study wave one")
    live = {e.draw: e for e in observations}
    observed = [None] * len(groups)
    guard = siphon_guard(runner.net) if wave == 2 else None
    audits = [[] for _ in groups]
    by_round = defaultdict(list)
    origins, recent = {}, defaultdict(list)
    best = None
    for rnd, draw, cost, raw, reason, parent, cut, baseline in runner.store.con.execute("""
        select d.round_id,d.draw_id,o.J,d.actual_json,
               json_extract(d.anchor_json,'$.system.failure'),o.parent_draw,o.cut,o.reference_J
        from system_outcome o join draw d using(draw_id)
        where d.round_id<? and (
            (d.round_id=0 and d.lane='bootstrap' and d.training_protocol='self_distillation'
             and o.exact and d.replay_ok)
            or (d.round_id>0 and d.lane='system' and d.training_protocol='system_tokens'
                and ((o.exact and d.rss_proposed and d.replay_ok and d.moved=0 and d.inserted=0)
                     or json_type(d.anchor_json,'$.system.failed_steps')='array')))
        order by d.round_id,d.slot""", (rr,)):
        origins[draw] = origins.get(parent, parent) or draw
        if rnd == rr - 1 and rnd > 0:
            recent[origins[draw]].append((parent, cost, baseline))
        if cost is not None and (best is None or cost < best[0]):
            best = (cost, draw)
        actions = json.loads(raw or '[]')
        opening = ' '.join(f'T{t}' for t in actions[:4])
        origin = f'{parent} cut {cut}' if parent else 'fresh'
        by_round[rnd].append((draw, cost, len(actions), reason, opening, origin))
    cached = {}
    selected = [[] for _ in groups]
    contrasts = [""] * len(groups)
    measured_cuts = {}
    contrast_states = {}
    measured = _measured_pairs(runner.store.con, rr)

    def load_case(draw):
        if draw not in cached:
            cached[draw] = _read_case(runner, draw)
        return cached[draw]

    recent_rows = [entry for lineage in recent.values() for entry in lineage]
    overview = (f"Round {rr} wave {wave}. Best verified: {best or 'none'}. "
               f"Previous round: {sum(not p for p, _, _ in recent_rows)} fresh starts, "
               f"{len(recent)} ancestry lines among {len(recent_rows)} archived proposals. ")
    summary = overview + feedback
    for side in range(2):
        round_menus, questions = [], []
        for i,(group, cases) in enumerate(zip(groups, selected)):
            # The direct options already contain all first-wave records. Do
            # not spend the prompt budget repeating them before the menu.
            context = overview if observations and not side else summary
            question = f"{runner._instance_line()} {context} "
            if wave == 1:
                question += f"Slots {group}. "
            if observed[i] is not None:
                question += observed[i].summary() + ". You can also study a previous case or skip."
            elif cases:
                question += f"First case: {cases[0].describe()}. Choose a second case for comparison."
            elif observations and not side:
                question += ("Select a verified or partial schedule to study, browse history or use no case. "
                             "Wave-one rows give actual route counts and measured resource use. "
                             "You can retain, rethink or ignore these arrangements.")
            else:
                question += "Choose a previous case to study or start without history."
            questions.append(question)
            opts = [("No additional case", None)]
            if not side:
                opts.extend((f"Browse {len(pairs)} measured {kind} comparisons", kind)
                            for kind, pairs in measured.items() if pairs)
            if best and all(c.draw != best[1] for c in cases):
                opts.append((f"Read incumbent {best[1]}, J={best[0]:g}", "incumbent"))
            if by_round:
                opts.append(("Browse all archived rounds and cases", "history"))
            round_menus.append(opts if not side or len(cases) == 1 or observed[i] else [])
        if not side and observations:
            rounds = _first_screen(runner, round_menus, questions, audits, observations,
                                   list(map(len,groups)), rr, version)
            for i, answer in enumerate(rounds):
                if answer in live:
                    observed[i] = live[answer]
                    rounds[i] = None
        else:
            rounds = _browse(runner, round_menus, questions, audits,
                             stage="second_evidence" if side else "evidence")
        history = [(("Round 0 self-distillation" if rnd == 0 else f"Round {rnd}") + f": {len(rows)} cases"
                    + (f", best {min(costs):g}" if costs else ", no completion"), rnd)
                   for rnd, rows in by_round.items()
                   for costs in [[row[1] for row in rows if row[1] is not None]]]
        chosen_rounds = _browse(runner, [history if pick == "history" else [] for pick in rounds],
                                questions, audits, stage="archive_round")
        for i, pick in enumerate(rounds):
            if pick == "incumbent":
                selected[i].append(load_case(best[1]))
            elif pick == "history":
                rounds[i] = chosen_rounds[i]
        if not side:
            pair_menus = [[("Skip comparison", None), *measured[rnd]] if rnd in measured else []
                          for rnd in rounds]
            for i, pair in enumerate(_browse(runner, pair_menus, questions, audits, stage="contrast")):
                if pair:
                    left, right, contrasts[i] = pair[:3]
                    if len(pair) > 3:
                        measured_cuts[i] = pair[3]
                    selected[i] = [load_case(left), load_case(right)]
                    if i in measured_cuts:
                        cut = int(measured_cuts[i][0].rsplit("@", 1)[1])
                        contrast_states[groups[i][0]] = dispatch_state_key(*selected[i][0].steps[cut][:2])
        menus = []
        for rnd, cases in zip(rounds, selected):
            options = [("Skip this case", None)]
            for draw, cost, n, reason, opening, origin in by_round.get(rnd, []):
                if not cases or draw != cases[0].draw:
                    outcome = f"J={cost:g}" if cost is not None else str(reason or "incomplete")[:60]
                    options.append((f"{draw}, {outcome}, {n} firings from {origin}, starts {opening}", draw))
            menus.append(options)
        for cases, draw in zip(selected, _browse(runner, menus, questions, audits, stage="case")):
            if draw:
                cases.append(load_case(draw))

    details, locations, forks = {}, {}, {}
    menus, questions = [], []
    for i, cases in enumerate(selected):
        if len(cases) == 2 and not contrasts[i]:
            contrasts[i] = _describe_pair(*cases)
        opts = []
        for case in cases:
            lineage = recent[origins[case.draw]]
            wins = sum(j is not None and ref is not None and j < ref for _, j, ref in lineage)
            for cut, (mark, residual, clock, wait) in case.steps.items():
                legal = np.flatnonzero(runner.net.enabled(np.asarray(mark)))
                if (not cut and case.cost is None) or len(legal) < 2:
                    continue
                if guard is not None and case.cost is None and guard.certificate(mark):
                    # A dead prefix remains readable even though it cannot be a start.
                    continue
                ident = f"{case.draw}@{cut}"
                if ident not in details:
                    key = dispatch_state_key(mark, residual)
                    fastest = min(runner._system._witnesses([key])[key].values(), default=None)
                    lb = clock + remaining_time_bound(runner.net, mark, residual, runner._system.tail,
                                                      shape=runner._system.shape)
                    text = (f"{ident} clock {clock:g}, finish lower bound {lb:g}, "
                            f"legal {','.join(map(str, legal))}, took T{case.actions[cut]} waited {wait:g}")
                    held = [f"p{p}={int(mark[p])}/{int(runner.net.start[p])}" for p in runner.net.resource_places
                            if mark[p] < runner.net.start[p]]
                    text += "; free capacity " + (", ".join(held) or "all available")
                    if fastest:
                        remaining, ref, ref_cut = fastest
                        arrival = load_case(ref).steps[ref_cut][2]
                        text += (f"; fastest observed tail {remaining:g} at {ref}@{ref_cut} "
                                 f"(arrived {arrival:g}); projected finish {clock+remaining:g}")
                    text += f"; lineage {origins[case.draw]}, previous attempts {len(lineage)}, local wins {wins}"
                    details[ident] = text
                    locations[ident] = (case, cut, lb)
                opts.append((details[ident], ident))
        menus.append(opts)
        chosen = (" " + observed[i].summary()) if observed[i] else ""
        questions.append(summary + chosen + " Nominate a replay point for the final start decision. "
                         + " ".join(c.describe() for c in cases) + " " + contrasts[i])
        if len(cases) == 2 and all(case.cost is not None for case in cases):
            fast, slow = sorted(cases, key=lambda case: case.cost)
            paths = []
            for case in (fast, slow):
                witness, _ = runner._system._segment_witness(case.draw)
                paths.append(Path(runner._system, case.draw, SimpleNamespace(**witness), 0))
            spans = preserved_intervals(*paths, 0, 0, set())
            for cut, _, _, _, _, retained in sorted(spans):
                ident = f"{fast.draw}@{cut}"
                if not cut or ident in locations:
                    forks[i] = (ident if cut else "root", retained)
                    break
    nominees = _browse(runner, menus, questions, audits, stage="cut")
    final_menus, questions = [], []
    for i, cases in enumerate(selected):
        opts = [("Start at the initial marking using the selected evidence", "root")]
        fork, saved = forks.get(i, (None, None))
        if fork == "root":
            opts[0] = (f"Start at the initial divergence (observed retained lead {saved:g})", "root")
        for ident in dict.fromkeys([fork, nominees[i], *measured_cuts.get(i, ())]):
            if ident in locations:
                role = "Compared edit" if ident in measured_cuts.get(i, ()) else "Nominated cut"
                if ident == fork:
                    role = f"Measured divergence (observed retained lead {saved:g})"
                opts.append((role + ": " + details[ident], ident))
        final_menus.append(opts)
        context = f" Slots {groups[i]}." if wave==1 else (" " + observed[i].summary() if observed[i] else "")
        questions.append(summary + context + " Choose the actual start. " + " ".join(c.describe() for c in cases)
                         + " " + contrasts[i])
    starts = _browse(runner, final_menus, questions, audits, final=True, version=version, stage="start")
    # A completed case can serve as an editable draft. The model chooses where
    # to depart again; the executor only follows an explicitly authorized span.
    revisions, revision_questions = [], []
    for i, start in enumerate(starts):
        case, cut, _ = locations.get(start, (None, 0, None))
        opts = []
        if case and case.cost is not None:
            opts = [("Generate the entire remaining suffix freely", None),
                    ("Revise here, then keep the rest of this draft on exact rejoin", (cut,))]
            for later in case.steps:
                ident = f"{case.draw}@{later}"
                if later > cut and ident in details:
                    mark, _, clock, wait = case.steps[later]
                    legal = ",".join(f"T{t}" for t in np.flatnonzero(runner.net.enabled(np.asarray(mark))))
                    opts.append((f"Also edit cut {later}: clock {clock:g}, draft T{case.actions[later]} "
                                 f"wait {wait:g}, legal {legal}",
                                 (cut, later)))
        revisions.append(opts)
        revision_questions.append(f"Choose edits to draft {start}. Replacements may use any legal firing. "
                                  f"{contrasts[i]} {feedback}" + (" " + observed[i].summary() if observed[i] else ""))
    edits = _browse(runner, revisions, revision_questions, audits, stage="revision")
    # Each additional choice advances the draft cursor; stopping is always available.
    pending = [i for i,cuts in enumerate(edits) if cuts and len(cuts)>1]
    while pending:
        menus = [[] for _ in groups]
        questions = list(revision_questions)
        for i in pending:
            last = edits[i][-1]
            menus[i] = [("Finish selecting edits and execute", None)]
            menus[i].extend((label, cuts[-1]) for label,cuts in revisions[i]
                            if cuts and cuts[-1] > last)
            questions[i] += f" Selected cuts {edits[i]}. Add a later edit or execute."
        later = _browse(runner, menus, questions, audits, stage="later_edit")
        pending = [i for i in pending if later[i] is not None]
        for i in pending:
            edits[i] += (later[i],)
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
        if start != "root" else [] for cases, start in zip(selected, starts)],
        ["Choose which measured resource contrast to formulate a policy from."]*len(groups), audits, stage="policy")
    targets, agendas = {}, {}
    for group, cases, start, audit, card, contrast, cuts, obs in zip(
            groups, selected, starts, audits, requested, contrasts, edits, observed):
        target = None
        if start != "root":
            case, cut, lb = locations[start]
            mark, residual, clock, _ = case.steps[cut]
            key = dispatch_state_key(mark, residual)
            # The historical best is a frozen scoring reference, independent of what the agent reads.
            best = min(runner._system._witnesses([key])[key].values(), default=None)
            remaining, ref, ref_cut = best if best else ((case.cost-clock,case.draw,cut) if case.cost is not None else (None,None,None))
            target = SystemTarget(tuple(case.actions[:cut]), case.draw,
                                  clock+remaining if remaining is not None else None,
                                  case.actions[cut], clock, lb, "", key,
                                  tuple(map(int,np.flatnonzero(runner.net.enabled(np.asarray(mark))))),
                                  ref, ref_cut, replay_kind="agent_selected")
        for slot in group:
            agendas[slot] = Agenda(cases, audit, group[0], card, contrast,
                                 origins[target.parent_draw] if target else "", case if cuts else None, cuts or (),
                                 contrast_states.get(group[0], ""), obs)
            if target:
                targets[slot] = target
    return targets, agendas
