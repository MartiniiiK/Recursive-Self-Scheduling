"""Play recorded sibling outputs through _sample_wave, without a model or training.

The deterministic stand-in returns archived actions, not old model probabilities
under the new prompts. Generation/score counters refer to interface calls only.
The source ledger is opened read-only and new prompts live entirely in memory.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from contextlib import ExitStack, closing
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.check_reference_ledger import open_archive, read_draw, runner_for
from rss.evolve.agent_archive import Agenda, _read_case
from rss.evolve.archive_evidence import case_reference, pair_reference
from rss.evolve.fresh_opportunity import FreshHistory
from rss.evolve.fresh_resources import ResourceMemory
from rss.evolve.sampling import Store
from rss.evolve.system_rollout import _sample_wave, token_digest
from rss.evolve.system_training import system_samples
from rss.intention.system_experience import SystemTarget
from rss.replay.witness import WitnessIndex


class RecordedPolicy:
    """Only the model boundary is scripted. The real policy's tokenizer is optional."""
    version = "fixture-only"

    def __init__(self, encoder, records, sequence):
        self.encode_schedule_prompt = encoder.encode_schedule_prompt
        self.encode_schedule_prompt_full = encoder.encode_schedule_prompt_full
        self.encode_intent_prompt_full = encoder.encode_intent_prompt_full
        self.render = getattr(encoder, "render", lambda msg: json.dumps(msg, ensure_ascii=False))
        self.cfg = getattr(encoder, "cfg", None)
        self.records = records
        self.sequence = deque(sequence)
        self.inputs = {}
        self.scores = []
        self.planning = []

    def generate(self, inputs, **kwargs):
        assert len(inputs) == 1 and not self.planning
        self.planning.extend(inputs)
        return [next(iter(self.records.values()))["anchor"]["system"]["scheduling_plan"]]

    def sample_schedule_batch(self, inputs, mask, budget, n_t, *, label_ids, stop_label, **kwargs):
        assert stop_label == n_t
        masks = mask if isinstance(mask, list) else [mask] * len(inputs)
        return [self.script(ids, grammar, budget, label_ids) for ids, grammar in zip(inputs, masks)]

    def script(self, ids, mask, budget, label_ids):
        slot, start = self.sequence.popleft()
        record = self.records[slot]
        self.inputs[slot, start] = list(ids)
        seg = next(s for s in record["anchor"]["system"]["segments"] if s["start"] == start)
        # A resource refresh only occurs when another label would follow.
        # Supply the recorded next label in that case. It must not be credited twice.
        stop = seg["stop"] + int(bool(seg.get("refresh_event")))
        plan = record["actual"][start:stop]
        assert len(plan) < budget
        for i, menu in enumerate(seg["offered_menus"]):
            assert mask(plan[:i]) == menu and plan[i] in menu
        return dict(plan=plan, label_ids=[label_ids[t] for t in plan], prompt_ids=ids)

    def score_schedule_tokens(self, prompts, labels, *args, **kwargs):
        import torch
        self.scores.extend(prompts)
        return [torch.zeros(len(ids)) for ids in labels]


def check_wave(db, prompts, tokenizer, rr, sequence):
    r = runner_for(db, tokenizer)
    lead = sequence[0][0]
    records = {slot: read_draw(db, f"r{rr}-system-{slot}") for slot in (lead, lead+1)}
    anchor = records[lead]["anchor"]
    source = anchor["system"]
    assert not source["archive_contrast"] and len(source["archive_cases"]) == 1
    fresh = source["root"]
    revision = source.get("revision")
    case = lru_cache(None)(lambda key: _read_case(r, key))
    selected = case(source["archive_cases"][0])
    refs = [case_reference(selected, None, "case")]
    previous = read_draw(db, selected.draw)["anchor"]
    info = previous["system"]
    if info["parent_draw"]:
        meta = dict(start=len(previous["prefix"]), reference_J=info["baseline"])
        refs.append(pair_reference(selected, case(info["parent_draw"]), None, revision=meta, system=r._system))
    targets = {}
    if not fresh:
        assert source["parent_draw"] == selected.draw
        target = SystemTarget(tuple(anchor["prefix"]), selected.draw, source["baseline"],
                              source["historical_action"], anchor["clock"], source["target_finish_bound"],
                              "", source["state_key"], tuple(source["target_actions"]),
                              source["reference_draw"], source["reference_cut"], replay_kind="agent_selected")
        targets = dict.fromkeys(records, target)
    cuts = tuple(revision["cuts"]) if revision else ()
    agenda = Agenda([selected], source["archive_choices"], lead, None, "", source["lineage"],
                    draft=selected if revision else None, edit_cuts=cuts, references=tuple(refs))
    # Read old witnesses via the real store connection. Only prompt operations
    # are directed to the scratch store, so no new rows enter the archive.
    r.store.put_prompt = prompts.put_prompt
    r.store.prompt_text = prompts.prompt_text
    r.store.prompt_ids = prompts.prompt_ids
    r._system.releases = {t: tuple(p for p in r.net.resource_places if r.net.plus[p, t])
                          for t in range(r.net.n_t)}
    if fresh:
        r._system.job_input = {t: tuple(p for p in r.net.job_places if r.net.minus[p, t])
                               for t in range(r.net.n_t)}
        r._system.job_output = {t: tuple(p for p in r.net.job_places if r.net.plus[p, t])
                                for t in range(r.net.n_t)}
        r._system.resource_memory = ResourceMemory()
        r._system.resource_memory.refresh(db, rr)
    r.index, r.sigma, r.witness = None, 1., WitnessIndex(r.net)
    r._anchor_allowed = {}
    r.cfg.temperature, r.cfg.sample_batch = source["temperature"], 8
    r.ledger = NS(best_J=db.execute("select incumbent_before from round where round_id=?", (rr,)).fetchone()[0])
    if not tokenizer:
        # No fake Qwen tokenizer. Only the witnessed action labels are needed.
        r.labels = {}
        for record in records.values():
            for segment in record["anchor"]["system"]["segments"]:
                for t, label in zip(record["actual"][segment["start"]:segment["stop"]], segment["label_ids"]):
                    assert r.labels.setdefault(t, label) == label
    policy = r.policy = RecordedPolicy(r.policy, records, sequence)
    output = _sample_wave(r, rr, list(records), targets, policy.version,
                          source["wave"], dict.fromkeys(records, agenda), [], FreshHistory(r, rr))
    assert len(output) == len(records) and not policy.sequence
    assert r.roller.rollouts == 0 and not db.total_changes
    expected = sum(len(rec["anchor"]["system"]["segments"]) for rec in records.values())
    batches = expected // 2 if fresh else expected
    assert r.cost["model_calls"] == batches + int(not fresh)
    assert batches <= r.cost["score_model_calls"] <= expected
    assert list(policy.inputs.values()) == policy.scores and len(policy.inputs) == expected
    a, b = [row["system"] for row in output]
    assert a["planning_manifest"] == b["planning_manifest"]
    if fresh:
        assert not policy.planning and not a["planning_manifest"]
    else:
        planning_sha = a["planning_manifest"]["prompt_sha"]
        planning = json.loads(prompts.prompt_text(planning_sha))
        assert policy.planning == [policy.render(planning)]
        assert prompts.prompt_ids(planning_sha) == policy.encode_intent_prompt_full(planning)
        assert token_digest(prompts.prompt_ids(planning_sha)) == a["planning_manifest"]["token_digest"]
        assert a["segments"][0]["reference_manifest"] == b["segments"][0]["reference_manifest"]
        assert a["segments"][0]["prompt_sha"] == b["segments"][0]["prompt_sha"]

    trainable, levels = [], Counter()
    for row in output:
        slot = row["slot"]
        record = records[slot]
        obs, old = row["system"], record["anchor"]["system"]
        assert row["actual"] == record["actual"] and row["J"] == record["J"]
        assert obs["scheduling_plan"] == old["scheduling_plan"]
        timed = case(row["draw_id"]).steps
        assert ("revision" in obs) == bool(revision)
        for attr in ("cuts", "copied", "sampled_edits") if revision else ():
            assert obs["revision"][attr] == old["revision"][attr]
        assert len(obs["segments"]) == len(old["segments"])
        for seg, prior in zip(obs["segments"], old["segments"]):
            for attr in ("start", "stop", "offered_menus", "label_ids", "refresh_event"):
                assert seg.get(attr) == prior.get(attr), (rr, slot, attr)
            sha = seg["prompt_sha"]
            manifest = seg["reference_manifest"]
            levels[manifest["level"]] += 1
            assert manifest["prompt_sha"] == sha
            assert seg["executed_actions"] == row["actual"][seg["start"]:seg["stop"]]
            assert seg["firing_times"] == [timed[k][2] + timed[k][3]
                                           for k in range(seg["start"], seg["stop"])]
            assert policy.inputs[slot, seg["start"]] == prompts.prompt_ids(sha)
            assert token_digest(prompts.prompt_ids(sha)) == manifest["token_digest"]
            assert prompts.prompt_ids(sha) == policy.encode_schedule_prompt_full(json.loads(prompts.prompt_text(sha)))
            assert sorted(manifest["legal"]) == seg["offered_menus"][0]
            assert {e["cut"] for e in manifest["events"] if e["draw"] == selected.draw} >= set(cuts)
            assert manifest["case_draws"] == [selected.draw]
            content = json.loads(prompts.prompt_text(sha))[-1]["content"]
            assert selected.draw in content and all(ref["text"] in content for ref in refs)
            assert manifest["shown_ids"] == [ref["id"] for ref in refs] and not manifest["omitted_events"]
        if record["J"] is None:
            assert obs["physical_deadlock"] and obs["failure_end"] == old["failure_end"]
            assert "verified_change" not in obs["revision"]
            assert obs["failed_segment"]["reference_manifest"] == obs["segments"][-1]["reference_manifest"]
            assert not system_samples(r, row, policy.version)
            continue
        assert row["exact"] and row["replay_ok"]
        assert row["witness"].g == record["witness"]["g"]
        if fresh:
            assert "free_revision" not in obs and not row["anchor"]["prefix"]
        else:
            change = obs["revision"]["verified_change"] if revision else obs["free_revision"]
            assert change["saved_vs_draft"] == selected.cost - record["J"]
            assert change["saved_vs_reference"] == old["baseline"] - record["J"]
        # Use the same JSON-compatible rows consumed by system_samples. No
        # optimization step is run and fixture probabilities never leave RAM.
        draw = dict(row, round=rr, terminal=row["outcome"], rss_proposed=True,
                    witness=vars(row["witness"]))
        samples = system_samples(r, draw, policy.version)
        assert samples
        for part in samples:
            assert part["prompt_ids"] == policy.inputs[slot, part["start"]]
            trainable.append((slot, part["start"]))
    if revision:
        assert trainable == {33: [(3, 54)], 34: [(2, 55), (3, 60)]}[rr]
    print(f"R{rr} siblings {[row['J'] for row in output]}, planning {len(policy.planning)}, "
          f"scripted segments and scores {expected}, trainable inputs {trainable}, "
          f"levels {dict(levels)}, longest input {max(map(len, policy.scores))}"
          f" {'tokens' if tokenizer else 'bytes'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "docs/results/sys2_96_s1/ChenFig6_444/record.sqlite.xz")
    parser.add_argument("--tokenizer", type=Path, help="Local Qwen tokenizer, no model weights required")
    args = parser.parse_args()
    with ExitStack() as stack:
        db = open_archive(stack, args.db)
        scratch = stack.enter_context(closing(sqlite3.connect(":memory:")))
        scratch.executescript(Store.TABLES)
        prompts = object.__new__(Store)
        prompts.con = scratch
        check_wave(db, prompts, args.tokenizer, 24, [(s, k) for k in (0, 4, 7, 8, 28, 48) for s in (0, 1)])
        check_wave(db, prompts, args.tokenizer, 32, [(10, 37), (10, 41), (11, 37), (10, 49),
                                                   (11, 41), (10, 57), (11, 49), (11, 57)])
        check_wave(db, prompts, args.tokenizer, 33, [(2, 35), (3, 35), (3, 41), (3, 54), (3, 63)])
        check_wave(db, prompts, args.tokenizer, 34, [(2, 46), (2, 55), (3, 46), (3, 55), (3, 57), (3, 60)])
        print("check_reference_wave OK, no model or new proposals")


if __name__ == "__main__":
    main()
