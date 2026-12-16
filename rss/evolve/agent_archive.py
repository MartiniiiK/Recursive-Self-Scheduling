"""Policy-directed, addressable access to the previous rounds' executed schedules."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from types import SimpleNamespace
import hashlib
import json
import math
import textwrap

import numpy as np

from rss.core.full_schedule import remaining_time_bound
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


@dataclass
class _Revisions:
    """Count actual child proposals, including failed and unchanged continuations."""
    attempts: int = 0
    incomplete: int = 0
    best: float | None = None
    improved: int = 0
    ties: int = 0
    same_starts: int = 0

    def record(self, cost, parent_cost):
        self.attempts += 1
        if cost is None:
            self.incomplete += 1
            return
        self.best = cost if self.best is None else min(self.best, cost)
        if parent_cost is not None:
            self.improved += int(cost < parent_cost)
            self.ties += int(cost == parent_cost)

    def describe(self, parent_cost):
        if not self.attempts:
            return "no attempts"
        text = f"{self.attempts} attempts, {self.incomplete} incomplete"
        if self.best is not None:
            text += f", best {self.best:g}"
            if parent_cost is not None:
                text += f", {self.improved} beat draft, {self.ties} tied"
                if self.same_starts:
                    text += f" ({self.same_starts} with identical processing starts)"
        return text


def _processing_starts(runner, orders, draws):
    """Use only verified witness clocks. Independent simultaneous firings commute."""
    timed = {t for t, outputs in runner._system.job_output.items()
             if any(runner.net.op_time[p] > 0 for p in outputs)}
    result = {}
    for draw, raw in runner.store.con.execute("""
        select draw_id, json_extract(witness_json,'$.g') from draw
        where draw_id in (select value from json_each(?))""", (json.dumps(sorted(draws)),)):
        ends = json.loads(raw or "[]")
        if len(ends) == len(orders[draw]):
            result[draw] = tuple(sorted((end, action) for end, action in zip(ends, orders[draw])
                                        if action in timed))
    return result


def _opening_cases(openings, incumbent, starts):
    """Expose existing representatives. The full archive remains accessible."""
    families = {}
    seen = {starts.get(incumbent)}
    for draw, family in openings:
        if draw == incumbent or family in families:
            continue
        signature = starts.get(draw)
        if signature and signature in seen:
            continue
        seen.add(signature)
        families[family] = draw
    return list(families.values())


def _opening_difference(runner, starts, original):
    """Report measured acquisition differences, without proposing a correction."""
    if not starts or not original:
        return ""

    def acquisitions(events):
        rows = defaultdict(list)
        for clock, action in events:
            for place in runner._system.takes[action]:
                rows[place].append((clock, action))
        return rows

    current, base = acquisitions(starts), acquisitions(original)
    changes = []
    for place in sorted(current.keys() | base.keys()):
        left, right = current[place], base[place]
        if left == right:
            continue
        index = next((i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]),
                     min(len(left), len(right)))
        events = [f"T{row[index][1]}@{row[index][0]:g}" if index < len(row) else "none"
                  for row in (left, right)]
        changes.append(f"p{place} {events[0]} vs {events[1]}")
    return (", first differing starts vs incumbent (T@time): " + ", ".join(changes[:3])
            if changes else "")


def _encode_screen(runner, question, options):
    # The Qwen encoder left-truncates at the model cap. Fit the same screen
    # before storing it so no labelled option silently disappears.
    budget = runner.cfg.token_budget
    cap = getattr(getattr(runner.policy, "cfg", None), "max_prompt_tokens", None)
    if cap:
        budget = min(budget, cap - 1)
    for width in (None, 240, 120, 60, 36):
        context = textwrap.shorten(question, width * 6) if width else question
        labels = [textwrap.shorten(text, width) for text in options] if width else options
        body = context + "\n" + "\n".join(f"{choice_label(k)} {s}" for k, s in enumerate(labels))
        messages = [{"role":"system","content":"You direct the next scheduling proposals. Minimize verified makespan."},
                    {"role":"user","content":body+"\nChoose one letter."}]
        ids = runner.policy.encode_intent_prompt(messages)
        if len(ids) <= budget:
            return messages, ids
    raise ValueError("prompt budget too small for the archive choice menu")


def _browse(runner, menus, questions, audits, *, final=False, version=None, memory=False):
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
            messages, ids = _encode_screen(runner, questions[i], options)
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
                decision = {"prompt_sha": sha, "choice": idx}
                if memory:
                    # Record the rendered order, not the rotation before shuffling.
                    keys = [page[0][1] for page in options]
                    direct = [key for key in keys if isinstance(key, tuple)]
                    decision.update(kind="memory",
                                    representative_draws=[d for role, d in direct if role == "representative"],
                                    incumbent_draw=next((d for role, d in direct if role == "incumbent"), None),
                                    selected_representative=(keys[idx][1] if isinstance(keys[idx], tuple)
                                                             and keys[idx][0] == "representative" else None))
                if final:
                    # These are concrete commitments. Keep the behaviour probability for audit.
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


def choose_agendas(runner, rr, slots, wave, feedback, version):
    """Each pair selects up to two cases and its starting position. No new rollout."""
    groups = [slots[k:k+2] for k in range(0, len(slots), 2)]
    audits = [[] for _ in groups]
    by_round = defaultdict(list)
    origins, recent = {}, defaultdict(list)
    costs, orders, ties = {}, {}, []
    revisions = defaultdict(_Revisions)

    best = None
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
        origins[draw] = origins.get(parent, parent) or draw
        if rnd == rr - 1 and rnd > 0:
            recent[origins[draw]].append(parent)
        if cost is not None and (best is None or cost < best[0]):
            best = (cost, draw)
        actions = json.loads(raw or '[]')
        costs[draw], orders[draw] = cost, actions
        if parent:
            if cost is not None and cost == costs.get(parent):
                ties.append((parent, cut, draw))
            for scope in (parent, (parent, cut)):
                revisions[scope].record(cost, costs.get(parent))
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

    incumbent = best[1] if best else None
    openings = [(draw, family) for draw, family in runner.store.con.execute(
        "select draw_id, family from system_opening where round_id<? order by J, draw_id", (rr,))
        if costs.get(draw) is not None]
    needed = {draw for draw, _ in openings}
    if incumbent:
        needed.add(incumbent)
    for parent, _, draw in ties:
        needed.update((parent, draw))
    signatures = _processing_starts(runner, orders, needed)
    for parent, cut, draw in ties:
        if signatures.get(draw) and signatures[draw] == signatures.get(parent):
            revisions[parent].same_starts += 1
            revisions[parent, cut].same_starts += 1
    representatives = _opening_cases(openings, incumbent, signatures)
    recent_rows = [entry for lineage in recent.values() for entry in lineage]
    summary = (f"Round {rr} wave {wave}. Best verified: {best or 'none'}. "
               f"Previous round: {sum(not p for p in recent_rows)} fresh starts, "
               f"{len(recent)} ancestry lines among {len(recent_rows)} archived proposals. {feedback}")

    def draft_description(case):
        return case.describe() + ". Direct revisions: " + revisions[case.draw].describe(case.cost) + "."

    for side in range(2):
        round_menus, questions = [], []
        for group, cases in zip(groups, selected):
            question = f"{runner._instance_line()} {summary} Slots {group}. "
            if cases:
                question += f"First case: {draft_description(cases[0])} Choose a second case for comparison."
            else:
                question += "Choose a previous case to study or start without history."
            questions.append(question)
            opts = [("No additional case", None)]
            if not side:
                opts.extend((f"Browse {len(pairs)} measured {kind} comparisons", kind)
                            for kind, pairs in measured.items() if pairs)
            if best and all(c.draw != incumbent for c in cases):
                opts.append((f"Read incumbent {incumbent}, J={best[0]:g}. Direct revisions: "
                             + revisions[incumbent].describe(best[0]), ("incumbent", incumbent)))
            if by_round:
                opts.append(("Browse all archived rounds and cases", "history"))
            if not side and representatives:
                # Rotate only what fits on this existing screen. There is no
                # scheduling quota and no candidate is assigned to a rollout.
                width = min(len(representatives), 10 - len(opts))
                offset = ((rr-1) * ((runner.cfg.slots+1)//2) + group[0]//2) * width
                for k in range(width):
                    draw = representatives[(offset+k) % len(representatives)]
                    label = (f"Read {draw}, J={costs[draw]:g}"
                             + _opening_difference(runner, signatures.get(draw), signatures.get(incumbent))
                             + ". Direct revisions: " + revisions[draw].describe(costs[draw]))
                    opts.append((label, ("representative", draw)))
            round_menus.append(opts if not side or len(cases) == 1 else [])
        rounds = _browse(runner, round_menus, questions, audits, memory=not side)
        history = [(("Round 0 self-distillation" if rnd == 0 else f"Round {rnd}") + f": {len(rows)} cases"
                    + (f", best {min(costs):g}" if costs else ", no completion"), rnd)
                   for rnd, rows in by_round.items()
                   for costs in [[row[1] for row in rows if row[1] is not None]]]
        chosen_rounds = _browse(runner, [history if pick == "history" else [] for pick in rounds],
                                questions, audits)
        for i, pick in enumerate(rounds):
            if isinstance(pick, tuple):
                selected[i].append(load_case(pick[1]))
            elif pick == "history":
                rounds[i] = chosen_rounds[i]
        if not side:
            pair_menus = [[("Skip comparison", None), *measured[rnd]] if rnd in measured else []
                          for rnd in rounds]
            for i, pair in enumerate(_browse(runner, pair_menus, questions, audits)):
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
        for cases, draw in zip(selected, _browse(runner, menus, questions, audits)):
            if draw:
                cases.append(load_case(draw))

    details, locations, forks = {}, {}, {}
    menus, questions = [], []
    for i, cases in enumerate(selected):
        if len(cases) == 2 and not contrasts[i]:
            contrasts[i] = _describe_pair(*cases)
        opts = []
        for case in cases:
            for cut, (mark, residual, clock, wait) in case.steps.items():
                legal = np.flatnonzero(runner.net.enabled(np.asarray(mark)))
                if (not cut and case.cost is None) or len(legal) < 2:
                    continue
                ident = f"{case.draw}@{cut}"
                if ident not in details:
                    key = dispatch_state_key(mark, residual)
                    fastest = min(runner._system._witnesses([key])[key].values(), default=None)
                    lb = clock + remaining_time_bound(runner.net, mark, residual, runner._system.tail,
                                                      shape=runner._system.shape)
                    text = (f"{ident} clock {clock:g}, optimistic finish bound {lb:g}, "
                            f"legal {','.join(map(str, legal))}, took T{case.actions[cut]} waited {wait:g}")
                    held = [f"p{p}={int(mark[p])}/{int(runner.net.start[p])}" for p in runner.net.resource_places
                            if mark[p] < runner.net.start[p]]
                    text += ". Free capacity " + (", ".join(held) or "all available")
                    if fastest:
                        remaining, ref, ref_cut = fastest
                        arrival = load_case(ref).steps[ref_cut][2]
                        text += (f". Same-state best tail {remaining:g} at {ref}@{ref_cut} "
                                 f"(arrived {arrival:g}), finish here {clock+remaining:g}")
                    if best and lb >= best[0]:
                        text += ". This prefix cannot beat the run best"
                    if fastest and lb >= clock + remaining:
                        text += ". No room to beat this tail"
                    text += ". Starts here: " + revisions[case.draw, cut].describe(case.cost)
                    details[ident] = text
                    locations[ident] = (case, cut, lb)
                opts.append((details[ident], ident))
        menus.append(opts)
        questions.append(summary + " Nominate a replay point for the final start decision. "
                         + " ".join(draft_description(c) for c in cases) + " " + contrasts[i])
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
    nominees = _browse(runner, menus, questions, audits)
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
        questions.append(summary + f" Slots {groups[i]}. Choose the actual start. " + " ".join(draft_description(c) for c in cases)
                         + " " + contrasts[i])
    starts = _browse(runner, final_menus, questions, audits, final=True, version=version)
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
                                  f"{contrasts[i]} {feedback}")
    edits = _browse(runner, revisions, revision_questions, audits)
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
        later = _browse(runner, menus, questions, audits)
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
        ["Choose which measured resource contrast to formulate a policy from."]*len(groups), audits)
    targets, agendas = {}, {}
    for group, cases, start, audit, card, contrast, cuts in zip(groups, selected, starts, audits, requested, contrasts, edits):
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
                                 origins[target.parent_draw] if target else "", case if cuts else None, cuts or (), contrast_states.get(group[0], ""))
            if target:
                targets[slot] = target
    return targets, agendas
