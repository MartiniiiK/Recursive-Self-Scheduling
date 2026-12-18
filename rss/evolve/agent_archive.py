"""Policy-directed, addressable access to the previous rounds' executed schedules."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import cached_property
import hashlib
import json
import math
import re

import numpy as np

from rss.core.full_schedule import remaining_time_bound
from rss.evolve.plan_experience import select_programs
from rss.evolve.replay_timing import (
    CutTimes, LEGEND as TIMING_LEGEND, Observation, timed_observations as _timed_observations,
)
from rss.evolve.archive_evidence import (
    case_reference, measured_reference, pair_reference, revision_change,
)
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
    end_state: tuple | None = None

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


def _read_case(runner, draw):
    raw, cost, witness, failed, inherited, failed_end = runner.store.con.execute("""
        select actual_json,J,witness_json,json_extract(anchor_json,'$.system.failed_steps'),
               json_array_length(anchor_json,'$.prefix'),json_extract(anchor_json,'$.system.failure_end')
        from draw where draw_id=?""", (draw,)).fetchone()
    actions = json.loads(raw)
    steps = {}
    end_state = None
    if witness and cost is not None:
        w = json.loads(witness)
        mark, residual, clock = runner.net.start, runner._roll().R0.ravel(), 0.
        for k, end in enumerate(w["g"]):
            steps[k] = (mark, residual, clock, end-clock)
            mark, residual, clock = w["states"][k], w["rs"][k], end
        end_state = (mark, residual)
    else:
        cost = None
        for k, step in enumerate(json.loads(failed or "[]"), inherited or 0):
            if k >= len(actions) or actions[k] != step["action"]:
                break
            steps[k] = (step["marking"], step["residual"], step["clock"], step["delta"])
        if failed_end and len(steps) + (inherited or 0) == len(actions):
            end = json.loads(failed_end)
            if end and "marking" in end and "residual" in end:
                end_state = (end["marking"], end["residual"])
    return Case(draw, cost, actions, steps, end_state)


@dataclass
class _Revisions:
    """Count actual child proposals, including failed and unchanged continuations."""
    attempts: int = 0
    incomplete: int = 0
    best: float | None = None
    improved: int = 0
    compared: int = 0
    beat_reference: int = 0
    ties: int = 0
    same_starts: int = 0

    def record(self, cost, parent_cost, reference_cost=None):
        self.attempts += 1
        if cost is None:
            self.incomplete += 1
            return
        self.best = cost if self.best is None else min(self.best, cost)
        if reference_cost is not None:
            self.compared += 1
            self.beat_reference += int(cost < reference_cost)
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
            if self.compared:
                text += f", {self.beat_reference}/{self.compared} beat frozen reference"
        return text


def _processing_starts(runner, orders, draws, result=None):
    """Use only verified witness clocks. Independent simultaneous firings commute."""
    timed = {t for t, outputs in runner._system.job_output.items()
             if any(runner.net.op_time[p] > 0 for p in outputs)}
    result = {} if result is None else result
    draws = draws - result.keys()
    if not draws:
        return result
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
    return (", first differing starts vs incumbent (T@time): " + ", ".join(changes)
            if changes else "")


def _compact(text, width):
    """Use the same columns on every row, including BOTH ends of a page."""
    if width is None or len(text) <= width:
        return text
    if text.startswith("Browse ") and " ... " in text:
        heading, _, rest = text.partition("entries: ")
        if rest:
            left, _, right = rest.partition(" ... ")
            size = max(12, (width - len(heading) - 6) // 2)
            return heading + _compact(left, size) + " ... " + _compact(right, size)
    # Keep the meaning of the bound, frozen reference and both win counts
    # even when the full legal/capacity columns have to be folded.
    if " clock " in text and "optimistic finish bound" in text:
        line = text.split(", legal ", 1)[0].replace("optimistic finish bound", "bound")
        tail = re.search(r"Same-state best tail (\S+).*?finish here ([\d.eE+-]+)", text)
        if tail:
            line += f" tail {tail[1]} finish {tail[2].rstrip('.')}"
        if "cannot beat" in text:
            line += " no record"
        if "No room" in text:
            line += " no tail gain"
        for label in ("beat draft", "beat frozen reference"):
            count = re.search(r"([\d/]+) " + label, text)
            if count:
                line += f" {count[1]} {label}"
        text = line + " [...]"
    if len(text) <= width:
        return text
    n = max(1, (width - 7) // 2)
    return text[:n].rsplit(" ", 1)[0] + " [...] " + text[-n:].split(" ", 1)[-1]


@dataclass(frozen=True)
class _CutLabel:
    times: CutTimes
    detail: str
    folded: str = ""
    role: str = ""

    def render(self, width=None):
        core = self.role + self.times.text()
        if width is None or len(core) + len(self.detail) <= width:
            return core + self.detail
        # The two measurements belong to one witnessed visit. Never slice
        # through a source ID, drop its partner time or compress away a cut.
        return core + (self.folded if width >= 120 else "") + " [...]"


def _visible_labels(page):
    return (page[0][0],) if len(page) == 1 else (page[0][0], page[-1][0])


def _page_label(page, width=None):
    labels = _visible_labels(page)
    if not any(isinstance(item, _CutLabel) for item in labels):
        text = labels[0] if len(page) == 1 else f"Browse {len(page)} entries: {labels[0]} ... {labels[-1]}"
        return _compact(text, width)
    size = width // len(labels) if width else None
    ends = [item.render(size) if isinstance(item, _CutLabel) else _compact(item, size)
            for item in labels]
    return ends[0] if len(page) == 1 else f"Browse {len(page)} entries: {ends[0]} ... {ends[-1]}"


def _encode_screen(runner, question, options, *, timed_pages=None):
    # The Qwen encoder left-truncates at the model cap. Fit the same screen
    # before storing it so no labelled option silently disappears.
    budget = runner.cfg.token_budget
    cap = getattr(getattr(runner.policy, "cfg", None), "max_prompt_tokens", None)
    if cap:
        budget = min(budget, cap - 1)
    encode = getattr(runner.policy, "encode_intent_prompt_full", None) or runner.policy.encode_intent_prompt
    for width in (None, 360, 240, 120, 60, 36):
        context = _compact(question, width * 6) if width else question
        if timed_pages:
            context += TIMING_LEGEND
            labels = [_page_label(page, width) for page in timed_pages] if width else options
        else:
            labels = [_compact(text, width) for text in options]
        body = context + "\n" + "\n".join(f"{choice_label(k)} {s}" for k, s in enumerate(labels))
        messages = [{"role":"system","content":"You direct the next scheduling proposals. Minimize verified makespan."},
                    {"role":"user","content":body+"\nChoose one letter."}]
        ids = encode(messages)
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
            options = [_page_label(p) for p in pages]
            # Shuffle rendered positions, preserving the full content of every page.
            seed = hashlib.sha256(f"{runner.cfg.seed}|{questions[i]}|{options}".encode()).digest()
            order = np.random.default_rng(int.from_bytes(seed[:8], "little")).permutation(len(pages))
            pages = [pages[j] for j in order]
            options = [options[j] for j in order]
            timing_rows = [dict(option=k, **item.times.audit()) for k, page in enumerate(pages)
                           for item in _visible_labels(page) if isinstance(item, _CutLabel)]
            messages, ids = _encode_screen(runner, questions[i], options,
                                           timed_pages=pages if timing_rows else None)
            sha = runner.store.put_prompt("archive_choice", json.dumps(messages), len(ids), ids)
            screens.append(pages)
            encoded.append(ids)
            active.append((i, sha, "[...]" in messages[-1]["content"], timing_rows))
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
            for draw_no, ((i, sha, compact, timing_rows), options, idx) in enumerate(zip(active, screens, choices)):
                decision = {"prompt_sha": sha, "choice": idx, "partial_menu": compact}
                if timing_rows:
                    decision["timing_rows"] = timing_rows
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
    references: tuple = ()


def _measured_pairs(con, rr):
    pairs = defaultdict(list)
    for table, kind, amount in (
        ("system_retained_interval", "retained time", "retained"),
        ("system_coordination", "resource coordination", "lead"),
    ):
        rows = con.execute(f"""select draw_id,cut,rival,json_extract(facts,'$.other.cut'),{amount},round_id
            from {table} where round_id<? order by round_id,draw_id,cut,rival""", (rr,))
        for draw, cut, other, other_cut, gain, rnd in rows:
            label = f"{draw}[{cut}] vs {other}[{other_cut}], {kind} {gain:+g}"
            entry = dict(kind=kind, cut=cut, rival_cut=other_cut, round_id=rnd, text=label)
            pairs[kind].append((label, (draw, other, entry)))
    for draw, cut, stop, rival, j, y, elapsed, previous, origin, endpoint, rnd in con.execute("""
        select draw_id,cut,stop,rival,rival_cut,rival_stop,elapsed,previous,origin,endpoint,round_id
        from system_revision_interval where round_id<? order by round_id desc,draw_id,cut""", (rr,)):
        label = (f"{draw}[{cut}:{stop}] took {elapsed:g} vs {rival}[{j}:{y}] took {previous:g} "
                 "between identical timed endpoints (local duration only)")
        entry = dict(kind="locally faster edits", cut=cut, rival_cut=j, stop=stop, rival_stop=y,
                     origin=origin, endpoint=endpoint, elapsed=elapsed, previous=previous, round_id=rnd, text=label)
        pairs[entry["kind"]].append((label, (draw, rival, entry)))
    for bad, cut, good, k, action, other, direct in con.execute("""
        select p.failure,p.cut,p.witness,p.witness_cut,p.rejected,p.completed_action,p.direct
        from system_feas_pair p join draw a on a.draw_id=p.failure join draw b on b.draw_id=p.witness
        where a.round_id<? and b.round_id<? order by a.round_id,a.slot,p.cut""", (rr, rr)):
        when = "immediately" if direct else "later"
        label = f"At the same marking, {bad}[{cut}] T{action} deadlocked {when}. {good}[{k}] T{other} completed."
        entry = dict(kind="completion/deadlock", cut=cut, rival_cut=k, text=label,
                     rejected=action, completed_action=other, direct=bool(direct))
        pairs[entry["kind"]].append((label, (bad, good, entry)))
    return pairs


def _chosen_pair(con, pair, cases, sha):
    """Only unpack the full measurements for the pair selected in this menu."""
    a, b, selection = pair
    entry = dict(selection)
    kind = entry["kind"]
    if kind in ("retained time", "resource coordination"):
        table = "system_retained_interval" if kind == "retained time" else "system_coordination"
        raw, = con.execute(f"""select facts from {table}
            where draw_id=? and cut=? and rival=? and round_id=? and json_extract(facts,'$.other.cut')=?""",
            (a, entry["cut"], b, entry["round_id"], entry["rival_cut"])).fetchone()
        entry["facts"] = json.loads(raw)
    elif kind == "locally faster edits":
        entry["terminal"] = entry["stop"] == len(cases[0].actions) or entry["rival_stop"] == len(cases[1].actions)
    return measured_reference(*cases, sha, entry)


@dataclass
class _Archive:
    """Cache only committed draws from this runner and database. Mutable tables
    (witnesses, openings, feasibility pairs) remain fresh across rounds."""
    con: object
    until: int = 0
    rows: list = field(default_factory=list)
    signatures: dict = field(default_factory=dict)
    pairs: dict = field(default_factory=dict)
    cards: dict = field(default_factory=lambda: defaultdict(list))

    def refresh(self, rr):
        if rr == self.until:
            return
        rows = self.con.execute("""
            select d.round_id,d.draw_id,o.J,d.actual_json,
                   json_extract(d.anchor_json,'$.system.failure'),o.parent_draw,o.cut,
                   json_extract(d.anchor_json,'$.system.baseline')
            from system_outcome o join draw d using(draw_id)
            where d.round_id>=? and d.round_id<? and (
                (d.round_id=0 and d.lane='bootstrap' and d.training_protocol='self_distillation'
                 and o.exact and d.replay_ok)
                or (d.round_id>0 and d.lane='system' and d.training_protocol='system_tokens'
                    and ((o.exact and d.rss_proposed and d.replay_ok and d.moved=0 and d.inserted=0)
                         or json_type(d.anchor_json,'$.system.failed_steps')='array')))
            order by d.round_id,d.slot""", (self.until, rr))
        for rnd, draw, cost, raw, failure, parent, cut, ref in rows:
            self.rows.append((rnd, draw, cost, json.loads(raw or '[]'), failure, parent, cut, ref))
        for source, key, raw in self.con.execute(
                "select round_id,state_key,facts from system_resource_contrast where round_id>=? and round_id<? "
                "and json_type(facts,'$.effects')='array' order by round_id,state_key", (self.until, rr)):
            f = json.loads(raw)
            pair = frozenset((f["arm"]["draw"], f["other"]["draw"]))
            label = f"Study cuts {f['arm']['cut']}/{f['other']['cut']}, measured lead {f['lead']:g}."
            self.cards[pair].append((label, dict(source=source,state=key,facts=f)))
        self.pairs = _measured_pairs(self.con, rr)
        self.until = rr


def choose_agendas(runner, rr, slots, wave, feedback, version):
    """Each pair selects up to two cases and its starting position. No new rollout."""
    groups = [slots[k:k+2] for k in range(0, len(slots), 2)]
    audits = [[] for _ in groups]
    by_round = defaultdict(list)
    origins, recent = {}, defaultdict(list)
    costs, orders, ties = {}, {}, []
    revisions = defaultdict(_Revisions)
    archive = getattr(runner, "_agent_archive", None)
    if archive is None or archive.con is not runner.store.con or rr < archive.until:
        archive = runner._agent_archive = _Archive(runner.store.con)
    archive.refresh(rr)

    best = None
    parents = {}
    for rnd, draw, cost, actions, reason, parent, cut, reference in archive.rows:
        origins[draw] = origins.get(parent, parent) or draw
        if rnd == rr - 1 and rnd > 0:
            recent[origins[draw]].append(parent)
        if cost is not None and (best is None or cost < best[0]):
            best = (cost, draw)
        costs[draw], orders[draw] = cost, actions
        if parent:
            parents[draw] = (parent, cut, reason, reference)
            if cost is not None and cost == costs.get(parent):
                ties.append((parent, cut, draw))
            for scope in (parent, (parent, cut)):
                revisions[scope].record(cost, costs.get(parent), reference)
        opening = ' '.join(f'T{t}' for t in actions[:4])
        origin = f'{parent} cut {cut}' if parent else 'fresh'
        by_round[rnd].append((draw, cost, len(actions), reason, opening, origin))
    cached = {}
    selected = [[] for _ in groups]
    contrasts = [""] * len(groups)
    measured_cuts = {}
    contrast_states = {}
    measured = archive.pairs
    refs = [[] for _ in groups]
    selection = [{} for _ in groups]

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
    signatures = _processing_starts(runner, orders, needed, archive.signatures)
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

    def select_case(i, case, role, sha):
        selected[i].append(case)
        selection[i][case.draw] = (role, sha)

    def selected_description(i):
        # The menu and execution refer to the same selected provenance.
        return " ".join([*(draft_description(c) for c in selected[i]),
                         *(ref["text"] for ref in refs[i] if ref["kind"] not in ("case", "incumbent"))])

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
                select_case(i, load_case(pick[1]), pick[0], audits[i][-1]["prompt_sha"])
            elif pick == "history":
                rounds[i] = chosen_rounds[i]
        if not side:
            pair_menus = [[("Skip comparison", None), *measured[rnd]] if rnd in measured else []
                          for rnd in rounds]
            for i, pair in enumerate(_browse(runner, pair_menus, questions, audits)):
                if pair:
                    sha = audits[i][-1]["prompt_sha"]
                    for draw in pair[:2]:
                        select_case(i, load_case(draw), "paired case", sha)
                    refs[i].append(_chosen_pair(runner.store.con, pair, selected[i], sha))
                    contrasts[i] = refs[i][-1]["text"]
        menus = []
        for rnd, cases in zip(rounds, selected):
            options = [("Skip this case", None)]
            for draw, cost, n, reason, opening, origin in by_round.get(rnd, []):
                if not cases or draw != cases[0].draw:
                    outcome = f"J={cost:g}" if cost is not None else str(reason or "incomplete")[:60]
                    options.append((f"{draw}, {outcome}, {n} firings from {origin}, starts {opening}", draw))
            menus.append(options)
        for i, draw in enumerate(_browse(runner, menus, questions, audits)):
            if draw:
                select_case(i, load_case(draw), "case", audits[i][-1]["prompt_sha"])

    details, locations = {}, {}
    menus, questions = [], []
    keys = {dispatch_state_key(*step[:2]) for cases in selected for case in cases for step in case.steps.values()}
    witnesses = runner._system._witnesses(sorted(keys)) if keys else {}
    initial_key = dispatch_state_key(runner.net.start, runner._roll().R0.ravel()) if keys else None
    observations = _timed_observations(runner.store.con, keys, rr, costs, initial_key)
    for i, cases in enumerate(selected):
        if len(cases) == 2 and not contrasts[i]:
            refs[i].append(pair_reference(*cases, selection[i][cases[1].draw][1]))
            contrasts[i] = refs[i][-1]["text"]
        if refs[i]:
            compared = refs[i][0]
            contrast_states[groups[i][0]] = compared.get("origin") or ""
            measured_cuts[i] = tuple(f"{compared[name]}@{compared[k]}" for name, k in
                                     (("draw", "cut"), ("rival", "rival_cut")) if compared[k] is not None)
        opts = []
        for case in cases:
            role, sha = selection[i][case.draw]
            if role != "paired case":
                original = incumbent if role == "representative" else None
                difference = _opening_difference(runner, signatures.get(case.draw), signatures.get(original))
                refs[i].append(case_reference(case, sha, role, difference, original))
            if case.draw in parents:
                parent, source, failure, ref = parents[case.draw]
                meta, = runner.store.con.execute(
                    "select coalesce(json_extract(anchor_json,'$.system.revision.verified_change'), "
                    "json_extract(anchor_json,'$.system.free_revision')) "
                    "from draw where draw_id=?", (case.draw,)).fetchone()
                revision = dict(start=source, failure=failure, reference_J=ref,
                                verified_change=json.loads(meta) if meta else None)
                refs[i].append(pair_reference(case, load_case(parent), sha,
                                              revision=revision, system=runner._system))
            for cut, (mark, residual, clock, wait) in case.steps.items():
                legal = np.flatnonzero(runner.net.enabled(np.asarray(mark)))
                if (not cut and case.cost is None) or len(legal) < 2:
                    continue
                ident = f"{case.draw}@{cut}"
                if ident not in details:
                    key = dispatch_state_key(mark, residual)
                    early, short = observations.get(key, (None, None))
                    # Preserve the scorer's exact witness in a tie. A ledger
                    # opened for retrospective auditing may already have
                    # overwritten that action with a later round's witness.
                    frozen = min((v for v in witnesses.get(key, {}).values()
                                  if costs.get(v[1]) is not None), default=None)
                    if frozen and (not short or frozen[0] <= short.remaining):
                        remaining, ref, ref_cut = frozen
                        short = Observation(ref, ref_cut, costs[ref] - remaining, remaining)
                    own = Observation(case.draw, cut, clock, case.cost-clock if case.cost is not None else None)
                    times = CutTimes(own, early, short)
                    lb = clock + remaining_time_bound(runner.net, mark, residual, runner._system.tail,
                                                      shape=runner._system.shape)
                    text = (f", optimistic finish bound {lb:g}, "
                            f"legal {','.join(map(str, legal))}, took T{case.actions[cut]} waited {wait:g}")
                    held = [f"p{p}={int(mark[p])}/{int(runner.net.start[p])}" for p in runner.net.resource_places
                            if mark[p] < runner.net.start[p]]
                    text += ". Free capacity " + (", ".join(held) or "all available")
                    folded = f" bound {lb:g}"
                    if best and lb >= best[0]:
                        text += ". This prefix cannot beat the run best"
                        folded += " no record"
                    if short and lb >= clock + short.remaining:
                        text += ". No room to beat this tail"
                        folded += " no tail gain"
                    history = revisions[case.draw, cut]
                    text += ". Starts here: " + history.describe(case.cost)
                    if history.compared:
                        folded += f" {history.beat_reference}/{history.compared} beat frozen reference"
                    if history.attempts and case.cost is not None:
                        folded += f" {history.improved} beat draft"
                    details[ident] = _CutLabel(times, text, folded)
                    locations[ident] = (case, cut, lb)
                opts.append((details[ident], ident))
        menus.append(opts)
        questions.append(summary + " Nominate a replay point for the final start decision. "
                         + selected_description(i))
    nominees = _browse(runner, menus, questions, audits)
    final_menus, questions = [], []
    for i, cases in enumerate(selected):
        opts = [("Start at the initial marking using the selected evidence", "root")]
        # No program-nominated winner. Offer the agent's nomination and both
        # sides of its selected comparison in the existing decision.
        for ident in dict.fromkeys([nominees[i], *measured_cuts.get(i, ())]):
            if ident in locations:
                role = "Compared edit" if ident in measured_cuts.get(i, ()) else "Nominated cut"
                opts.append((replace(details[ident], role=role + ": "), ident))
        final_menus.append(opts)
        questions.append(summary + f" Slots {groups[i]}. Choose the actual start. " + selected_description(i))
    starts = _browse(runner, final_menus, questions, audits, final=True, version=version)
    # A completed case can serve as an editable draft. The model chooses where
    # to depart again; the executor only follows an explicitly authorized span.
    revisions, revision_questions = [], []
    for i, start in enumerate(starts):
        case, cut, _ = locations.get(start, (None, 0, None))
        opts = []
        if case and case.cost is not None:
            opts = [("Generate the entire remaining suffix freely", None),
                    (_CutLabel(details[start].times, "",
                               role="Revise here, then keep the rest of this draft on exact rejoin. "), (cut,))]
            for later in case.steps:
                ident = f"{case.draw}@{later}"
                if later > cut and ident in details:
                    mark, _, _, wait = case.steps[later]
                    legal = ",".join(f"T{t}" for t in np.flatnonzero(runner.net.enabled(np.asarray(mark))))
                    description = f", draft T{case.actions[later]} wait {wait:g}, legal {legal}"
                    opts.append((_CutLabel(details[ident].times, description, role="Also edit "),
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
    cards = archive.cards
    requested = _browse(runner, [
        [("Use the selected observations directly", None), *cards.get(frozenset(c.draw for c in cases), ())]
        if start != "root" else [] for cases, start in zip(selected, starts)],
        ["Choose which measured resource contrast to formulate a policy from."]*len(groups), audits)
    targets, agendas = {}, {}
    for group, cases, start, audit, card, contrast, cuts, references in zip(
            groups, selected, starts, audits, requested, contrasts, edits, refs):
        target = None
        if card:
            facts = card["facts"]
            arm, other = facts["arm"], facts["other"]
            label = (f"Resource pair {arm['draw']}@{arm['cut']} vs {other['draw']}@{other['cut']}, "
                     f"observed lead {facts['lead']:+g}")
            entry = dict(kind="resource example", cut=arm["cut"], rival_cut=other["cut"],
                         round_id=card["source"], text=label, facts=facts)
            references.append(measured_reference(load_case(arm["draw"]), load_case(other["draw"]),
                                                 audit[-1]["prompt_sha"], entry))
        if start != "root":
            case, cut, lb = locations[start]
            mark, residual, clock, _ = case.steps[cut]
            key = dispatch_state_key(mark, residual)
            # Keep the frozen scoring reference independent of menu display.
            best = min((v for v in witnesses.get(key, {}).values()
                        if costs.get(v[1]) is not None), default=None)
            remaining, ref, ref_cut = best if best else ((case.cost-clock,case.draw,cut) if case.cost is not None else (None,None,None))
            target = SystemTarget(tuple(case.actions[:cut]), case.draw,
                                  clock+remaining if remaining is not None else None,
                                  case.actions[cut], clock, lb, "", key,
                                  tuple(map(int,np.flatnonzero(runner.net.enabled(np.asarray(mark))))),
                                  ref, ref_cut, replay_kind="agent_selected")
        for slot in group:
            agendas[slot] = Agenda(cases, audit, group[0], card, contrast,
                                   origins[target.parent_draw] if target else "", case if cuts else None,
                                   cuts or (), contrast_states.get(group[0], ""), tuple(references))
            if target:
                targets[slot] = target
    return targets, agendas
