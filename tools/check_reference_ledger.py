"""Read-only semantic checks on the archived 444 schedules, without training or sampling.

Set RSS_PN_ROOT as for a run. Supply --tokenizer /path/to/Qwen3-4B-Instruct-2507
to check the exact chat template and production token budget. No model is loaded.
The default fallback checks content only, without making any token length claim.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, closing, contextmanager
from functools import lru_cache
import json
import gzip
import lzma
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rss.core.full_schedule import Net, State
from rss.core.rollout import Roller
from rss.evolve.agent_archive import _chosen_pair, _measured_pairs, _read_case
from rss.evolve.archive_evidence import case_reference, measured_reference, pair_reference
from rss.evolve.briefing import system_status_topology
from rss.evolve.fresh_opportunity import FreshHistory
from rss.evolve.positions import resource_inputs
from rss.evolve.resource_facts import historical_event
from rss.evolve.runner import AgentProposalV2Runner
from rss.evolve.sampling import Store
from rss.evolve.system_rollout import (
    OpeningGrammar, _Episode, _keep_draft, _messages, _resource_topology, _revision_result, _round_feedback,
)
from rss.evolve.system_training import _verified_prompt, system_samples
from rss.intention.continuation_failures import ContinuationFailures
from rss.intention.system_experience import SystemExperience, SystemTarget
from rss.policy.llm import StepLoRAPolicy


def open_archive(stack, source):
    if source.suffix in (".xz", ".gz"):
        path = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "record.sqlite"
        decompress = lzma.open if source.suffix == ".xz" else gzip.open
        with decompress(source, "rb") as fin, path.open("xb") as fout:
            shutil.copyfileobj(fin, fout)
    else:
        path = source
    con = stack.enter_context(closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)))
    con.row_factory = sqlite3.Row
    return con


class ContentEncoder:
    """Lossless UTF-8 round trip for environments without any tokenizer."""
    def encode_schedule_prompt(self, messages):
        return list(json.dumps(messages, ensure_ascii=False).encode())

    encode_schedule_prompt_full = encode_schedule_prompt
    encode_intent_prompt_full = encode_schedule_prompt


def runner_for(con, tokenizer):
    # Deliberately bypass the training, model, ledger migration and checkpoint constructors.
    r = object.__new__(AgentProposalV2Runner)
    r.net = net = Net.read("ChenFig6_444")
    r.roller = Roller(net.name)
    r.store = object.__new__(Store)
    r.store.con = con
    r.stop_label = net.n_t
    r.prompt_log = []
    r.cost = Counter()
    r.cfg = NS(seed=1, rounds=96, token_budget=2600 if tokenizer else 100_000)
    r.policy = ContentEncoder()
    if tokenizer:
        from transformers import AutoTokenizer
        r.policy = policy = object.__new__(StepLoRAPolicy)
        policy.tok = AutoTokenizer.from_pretrained(str(tokenizer), local_files_only=True)
        policy.cfg = NS(max_prompt_tokens=3072)
        r.labels = policy.schedule_labels(net.n_t + 1)
    r._system = system = object.__new__(SystemExperience)
    system.net, system.con = net, con
    system.takes = resource_inputs(net)
    system.shape = r.roller.R0.shape
    system.timed_inputs = {t: np.flatnonzero((net.minus[:, t] > 0) & (net.op_time > 0))
                           for t in range(net.n_t)}
    system.failures = object.__new__(ContinuationFailures)
    system.failures.con = con
    return r


def read_draw(db, key):
    row = db.execute("select * from draw where draw_id=?", (key,)).fetchone()
    if row is None:
        raise ValueError(f"The historical fixture requires {key} from the original 96-round archive")
    return dict(row, round=row["round_id"], anchor=json.loads(row["anchor_json"]),
                actual=json.loads(row["actual_json"]), plan=json.loads(row["plan_json"]),
                witness=json.loads(row["witness_json"] or "null"), parent_J=row["parent_j"])


def check_revisions(r, case):
    db = r.store.con
    for name, split, before, after in (("r33-system-3", 54, 82, 81), ("r34-system-2", 55, 81, 77)):
        row = read_draw(db, name)
        s = row["anchor"]["system"]
        a, b = case(name), case(s["parent_draw"])
        assert (b.cost, a.cost) == (before, after)
        delta = _revision_result(r._system, b, NS(**row["witness"]))
        assert delta["first_difference"] == split
        assert s["revision"]["cuts"][0] < split
        assert a.actions[:split] == b.actions[:split] and a.actions[split] != b.actions[split]
        pair = pair_reference(a, b, None, revision=dict(start=len(row["anchor"]["prefix"]),
                              reference_J=s["baseline"], verified_change=delta), system=r._system)
        assert pair["cut"] == split and pair["origin"] and pair["rival_cut"] == split
        if name == "r34-system-2":
            assert pair["terminal"] and pair["stop"] == pair["rival_stop"] == 64
            assert (pair["elapsed"], pair["previous"]) == (12, 16)
            assert a.actions[54] == b.actions[54] == 16
            for schedule in (a, b):
                event = historical_event(r.net, system_status_topology(r.net), schedule, 54)
                assert event.firing_clock == 65 and (12, 16, 4) in event.overlap
            # At 57 the marking alone would permit copying, but timers differ.
            assert np.array_equal(a.steps[57][0], b.steps[57][0])
            assert not np.array_equal(a.steps[57][1], b.steps[57][1])
            blocked = _Episode(0, (), State(*a.steps[57][:3]), {}, None, draft=b, rejoin=57)
            sim_count = r.roller.steps_simulated
            try:
                _keep_draft(r, blocked)
            except ValueError as exc:
                assert "timed state" in str(exc)
            else:
                raise AssertionError("copied a draft with different timers")
            assert r.roller.steps_simulated == sim_count and not blocked.copied and not blocked.actions
        print(f"{name} actual divergence @{split}, finish {before}->{after}")
    # The failed sibling must have neither a duration to completion nor a synthetic gain.
    bad = read_draw(db, "r33-system-2")
    s = bad["anchor"]["system"]
    failed = case(bad["draw_id"])
    assert s["physical_deadlock"] and not np.any(r.net.enabled(s["failure_end"]["marking"]))
    assert failed.cost is None and bad["J"] is None and not bad["witness"]
    assert len(failed.steps) == len(s["failed_steps"]) > 0
    assert [v["action"] for v in s["failed_steps"]] == bad["actual"][len(bad["anchor"]["prefix"]):]
    pair = pair_reference(failed, case(s["parent_draw"]), None, revision=dict(
        start=len(bad["anchor"]["prefix"]), failure=s["failure"], reference_J=s["baseline"]), system=r._system)
    assert pair["outcome"] is None and "elapsed" not in pair and "Saved vs" not in pair["text"]
    assert system_samples(r, bad, bad["policy_id"]) == []
    print("r33-system-2 verified deadlock, no completion gain")


def check_training_inputs(r, row):
    """Only reconstruct archived behavior samples with their *original* prompt and logps."""
    segments = row["anchor"]["system"]["segments"]
    for seg in segments:
        sha = seg["prompt_sha"]
        old_ids = r.store.prompt_ids(sha)
        assert old_ids == r.policy.encode_schedule_prompt_full(json.loads(r.store.prompt_text(sha))), sha
    samples = system_samples(r, row, row["policy_id"])
    assert samples, row["draw_id"]
    for sample in samples:
        seg = next(s for s in segments if s["start"] == sample["start"])
        assert sample["prompt_ids"] == r.store.prompt_ids(seg["prompt_sha"])
    return len(samples)


def make_episode(r, case, row, cut):
    anchor = row["anchor"]
    sysinfo = anchor["system"]
    draft = case(sysinfo["parent_draw"])
    prefix = tuple(anchor["prefix"])
    ref = sysinfo["reference_draw"]
    target = SystemTarget(prefix, draft.draw, sysinfo["baseline"], sysinfo["historical_action"],
                          anchor["clock"], sysinfo["target_finish_bound"], "", sysinfo["state_key"],
                          tuple(sysinfo["target_actions"]), ref, sysinfo["reference_cut"])
    seg = next(x for x in sysinfo["segments"] if x["start"] == cut)
    mark, residual, clock, _ = case(row["draw_id"]).steps[cut]
    state = State(tuple(mark), tuple(residual), clock)
    revision = sysinfo["revision"]
    cursor = max((x for x in revision["sampled_edits"] if x["start"] <= cut),
                 key=lambda x: x["start"])["source_cut"]
    cases = tuple(case(key) for key in sysinfo["archive_cases"])
    contrast = sysinfo.get("archive_contrast")
    db = r.store.con
    references = []
    if row["draw_id"] == "r60-system-12":
        # The live feasibility table changed later. Recover this selection from
        # the original stored comparison, then verify it against both witnesses.
        assert all(f"{c.draw}[18] T{c.actions[18]}" in contrast for c in cases)
        assert cases[0].cost is None and cases[1].cost is not None
        assert np.array_equal(cases[0].steps[18][0], cases[1].steps[18][0])
        where = dict(kind="completion/deadlock", cut=18, rival_cut=18, text=contrast)
        references.append(measured_reference(*cases, None, where))
    elif row["draw_id"] == "r14-system-4":
        pairs = _measured_pairs(db, row["round"])["locally faster edits"]
        pair = next(p for _, p in pairs if p[:2] == tuple(c.draw for c in cases) and p[2]["cut"] == 58)
        references.append(_chosen_pair(db, pair, cases, None))
    else:
        assert not contrast
        references.extend(case_reference(c, None, "case") for c in cases)
    for child in cases:
        previous = read_draw(db, child.draw)
        assert previous["round"] < row["round"]
        source = previous["anchor"]["system"]
        if source.get("parent_draw"):
            rev = dict(start=len(previous["anchor"]["prefix"]), reference_J=source["baseline"],
                       failure=source.get("failure"))
            references.append(pair_reference(child, case(source["parent_draw"]), None,
                                             revision=rev, system=r._system))
    ep = _Episode(row["slot"], prefix, state, anchor, target, portfolio="replay",
                  actions=row["actual"][:cut], draft=draft, cases=cases, contrast=contrast,
                  edit_cuts=tuple(revision["cuts"]), draft_cursor=cursor, plan=sysinfo["scheduling_plan"],
                  segments=[x for x in sysinfo["segments"] if x["start"] < cut])
    ep.fired_steps = [dict(action=row["actual"][k], clock=source[2], delta=source[3])
                      for k, source in case(row["draw_id"]).steps.items() if len(prefix) <= k < cut]
    ep.references = tuple(references)
    ep.observations = FreshHistory(r, row["round"])
    return ep, seg


@contextmanager
def scratch_prompts(r):
    """Persist only the new inputs, separate from the original read-only ledger."""
    old = r.store
    try:
        with closing(sqlite3.connect(":memory:")) as scratch:
            scratch.executescript(Store.TABLES)
            r.store = object.__new__(Store)
            r.store.con = scratch
            yield
    finally:
        r.store = old


def encode_and_read(r, episode, messages):
    with scratch_prompts(r):
        ids, sha = r._encode(messages, "system_segment")
        assert ids == r.store.prompt_ids(sha) == r.policy.encode_schedule_prompt_full(messages)
        delivered = json.loads(r.store.prompt_text(sha))
        assert delivered == messages and len(ids) <= r.cfg.token_budget
        segment = dict(prompt_sha=sha, reference_manifest=dict(episode.reference_manifest, prompt_sha=sha))
        assert _verified_prompt(r, segment) == ids
        # Corrupt one ID at constant length. The training reader must reject this.
        r.store.con.execute("update prompt set ids_json=? where sha=?", (json.dumps(ids[:-1] + [-1]), sha))
        try:
            _verified_prompt(r, segment)
        except ValueError as exc:
            assert "prompt" in str(exc)
        else:
            raise AssertionError("training accepted a modified prompt")
        return delivered[-1]["content"], len(ids)


def check_timeline(net, source, stop, text, alias, level):
    """Independently derive each machine's groups from pre-firing clocks and arcs."""
    assert level in ("full", "compact", "summary"), (source.draw, level)
    body = text.split("Acquisitions per machine", 1)[-1] if level != "full" else text.split("Machine events by time", 1)[-1]
    section = body.split("\n" + alias + " ", 1)[1].split("\nLive executed", 1)[0].split("\n\n", 1)[0]
    for p in net.resource_places:
        groups = defaultdict(list)
        returned = 0
        for i, (_, _, arrival, wait) in source.steps.items():
            if i >= stop:
                continue
            t = source.actions[i]
            if net.minus[p, t] or net.plus[p, t]:
                groups[arrival + wait].append(t)
                returned += int(net.plus[p, t])
        if not groups:
            continue
        times = []
        for at, actions in sorted(groups.items()):
            if level == "full":
                entries = []
                for t in sorted(actions):
                    take, give = net.minus[p, t], net.plus[p, t]
                    entries.append(f"T{t}" + (f"-{take}" if take else "") + (f"+{give}" if give else ""))
                times.append(f"{at:g}[" + ",".join(entries) + "]")
            else:
                acquisitions = [str(t) + (f"x{net.minus[p,t]}" if net.minus[p,t] > 1 else "")
                                for t in sorted(actions) if net.minus[p, t]]
                if acquisitions:
                    times.append("+".join(acquisitions) + f"@{at:g}")
        line = (" ".join(times) if level == "full" else (",".join(times) or "-") + f" ret{returned}")
        assert f"p{p} {line}" in section, (source.draw, p, line)


def check_prompt(r, case, row, cut):
    ep, seg = make_episode(r, case, row, cut)
    draft = ep.draft.draw
    legal = list(map(int, np.flatnonzero(r.net.enabled(ep.state.marking))))
    grammar = OpeningGrammar(r._grammar(ep.state.marking, physical=True))
    assert grammar([]) == legal == seg["offered_menus"][0]
    live = (ep.state, ep.draft_cursor, ep.rejoin, tuple(ep.actions), ep.edit_cuts)
    r.ledger = NS(best_J=r.store.con.execute(
        "select incumbent_before from round where round_id=?", (row["round"],)).fetchone()[0])
    before = r.roller.steps_simulated
    feedback = _round_feedback(r, row["round"])
    if row["anchor"]["system"]["wave"] == 2:
        best, count = r.store.con.execute(
            "select min(J), count(J) from draw where round_id=? and exact and replay_ok "
            "and json_extract(anchor_json,'$.system.wave')=1", (row["round"],)).fetchone()
        if count:
            feedback += f" First wave this round: best verified {best:g} across {count} completions."
    params = (r, ep, row["round"], 4 if not ep.segments else 20, None,
              _resource_topology(r.net), system_status_topology(r.net), feedback, None)
    messages = _messages(*params)
    text, size = encode_and_read(r, ep, messages)
    manifest = ep.reference_manifest
    assert size == manifest["n_tokens"]
    assert r.roller.steps_simulated - before == len(legal)
    assert live == (ep.state, ep.draft_cursor, ep.rejoin, tuple(ep.actions), ep.edit_cuts)
    assert manifest["legal"] == legal == sorted(manifest["offered"])
    assert not manifest["missing"] and not manifest["omitted_events"]
    assert manifest["shown_ids"] == [ref["id"] for ref in ep.references]
    assert all(ref["text"] in text for ref in ep.references)
    check_timeline(r.net, ep.draft, len(ep.draft.actions), text, "D", manifest["level"])
    check_timeline(r.net, case(row["draw_id"]), cut, text, "Live executed", manifest["level"])
    selected = {e["cut"]: e for e in manifest["events"] if e["draw"] == draft}
    for k in ep.edit_cuts:
        assert selected[k]["transition"] == ep.draft.actions[k]
        assert f"D@{k} T{ep.draft.actions[k]} " in text
    name = row["draw_id"]
    if name == "r60-system-12":
        assert tuple(ep.edit_cuts) == (1, 29, 51, 55, 56)
        assert selected[29]["transition"] == 5 and 5 not in legal
        assert not selected[29]["enabled_now"] and selected[29]["live_wait"] is None
        assert (9, 1) in selected[29]["missing_jobs"] and "missing inputs p9" in text
        for k, t in ((51, 10), (55, 12)):
            assert t in legal and selected[k]["transition"] == t
            assert selected[k]["enabled_now"] and selected[k]["live_wait"] == 0
    elif name == "r96-system-3":
        event = selected[54]
        assert (event["transition"], event["source_wait"], event["live_wait"]) == (16, 0, 3)
        assert (12, 16, 4) in event["overlap_then"] and (12, 16, 0) in event["overlap_now"]
        assert "p12>p16=4/0" in text
        # The true revision at 55 remains visible alongside the common T16 at 54.
        assert "D@55 T17" in text and "First split @55" in text
        # Removing copy permission must not erase the selected schedule or comparison.
        ep.draft, ep.edit_cuts = None, ()
        free, _ = encode_and_read(r, ep, _messages(*params))
        assert "D@55 T17" in free and "r34-system-2" in free and "First split @55" in free
        assert ep.draft is None and ep.rejoin is None and not ep.copied
    elif name == "r14-system-4":
        assert manifest["reference_J"] == 118 and ep.draft.cost == 138
        assert ep.target.reference_draw == "r06-system-11" and ep.target.reference_cut == 6
        assert "138" in text and "101" in text and "118" in text and "r06-system-11@6" in text
        ep.plan = ""
        with scratch_prompts(r):
            planning = _messages(*params, planning=True)
            sha = ep.planning_manifest["prompt_sha"]
            assert r.store.prompt_ids(sha) == r.policy.encode_intent_prompt_full(planning)
            assert json.loads(r.store.prompt_text(sha)) == planning
            assert ep.planning_manifest["shown_ids"] == manifest["shown_ids"]
            assert "r06-system-11@6" in planning[-1]["content"]
    # The same state with no references gets the same physical action menu at each
    # prefix, including the choices the generating model ultimately did not take.
    ep.references, ep.cases, ep.draft, ep.edit_cuts, ep.target = (), (), None, (), None
    ep.contrast = ""
    before = r.roller.steps_simulated
    _messages(*params)
    assert r.roller.steps_simulated - before == len(legal)
    assert ep.reference_manifest["offered"] == manifest["offered"]
    without = OpeningGrammar(r._grammar(ep.state.marking, physical=True))
    actions = row["actual"][cut:seg["stop"]]
    for k, menu in enumerate(seg["offered_menus"]):
        assert grammar(actions[:k]) == without(actions[:k]) == menu
    print(f"{name}@{cut} {manifest['level']}, {len(manifest['shown_ids'])}/{len(manifest['selected_ids'])} "
          f"references, {len(manifest['events'])} events including {len(selected)} from draft, "
          f"{len(legal)} legal actions, input length {size}")


def main():
    if not __debug__:
        raise RuntimeError("These semantic checks require assertions. Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path,
                        default=ROOT / "docs/results/sys2_96_s1/ChenFig6_444/record.sqlite.xz")
    parser.add_argument("--tokenizer", type=Path, help="Local Qwen model or tokenizer directory")
    args = parser.parse_args()
    with ExitStack() as stack:
        db = open_archive(stack, args.db)
        r = runner_for(db, args.tokenizer)
        case = lru_cache(maxsize=None)(lambda name: _read_case(r, name))
        check_revisions(r, case)
        if args.tokenizer:
            names = ("r33-system-3", "r34-system-2", "r60-system-12", "r96-system-3", "r14-system-4")
            n = sum(check_training_inputs(r, read_draw(db, name)) for name in names)
            print(f"Exact Qwen template and {n} reconstructed original training inputs verified")
        else:
            print("Text only, lengths in UTF-8 bytes. Supply --tokenizer for Qwen budget checks.")
        for name, cut in (("r60-system-12", 12), ("r96-system-3", 42), ("r14-system-4", 6)):
            check_prompt(r, case, read_draw(db, name), cut)
        from tools.check_archive_memory import check_real_menus
        check_real_menus(r)
        assert r.roller.rollouts == 0 and r.cost["model_calls"] == 0 and db.total_changes == 0
        print("check_reference_ledger OK, no model calls or rollouts")


if __name__ == "__main__":
    main()
