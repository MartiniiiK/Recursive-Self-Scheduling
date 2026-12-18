"""Audit online Turn eligibility against an existing system ledger, without rollouts."""

from __future__ import annotations

import argparse
import json
import lzma
import shutil
import sqlite3
import sys
from collections import Counter
from contextlib import closing, contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rss  # noqa: E402,F401  (must precede torch)
import numpy as np
from rss.core.full_schedule import Net
from rss.evolve.sampling import RecordSearchRunner, Store
from rss.evolve.system_training import turn_samples


@contextmanager
def history_runner(path):
    """Restore the static net, grammar, and action alphabet without loading Qwen."""
    path = Path(path)
    if path.is_dir():
        path = path / ("record.sqlite" if (path / "record.sqlite").is_file() else "record.sqlite.xz")
    folder = path.resolve().parent
    with TemporaryDirectory() as temp:
        if path.suffix == ".xz":
            dest = Path(temp) / "record.sqlite"
            with lzma.open(path) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)
            path = dest
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            # Both production constructors would write to the original run.
            runner = RecordSearchRunner.__new__(RecordSearchRunner)
            runner.store = store = Store.__new__(Store)
            store.con = db
            store.path = str(path)
            store._draw_columns = {row[1] for row in db.execute("pragma table_info(draw)")}
            run = store.run_row() or {}
            config = run.get("config") or {}
            if not config:
                for file in ("record_config.json", "protocol.json"):
                    if (folder / file).is_file():
                        config = json.loads((folder / file).read_text(encoding="utf-8"))
                        break
            runner.cfg = SimpleNamespace(**config)
            store.cfg_temperature = getattr(runner.cfg, "temperature", None)
            runner.net = Net.read(run.get("instance") or config.get("instance") or folder.name)
            runner.roller = None
            runner.stop_label = runner.net.n_t
            # Read the ledger's actual token IDs. Replay checks every later
            # occurrence against this map, regardless of prompt or policy version.
            labels = {}
            for actual, anchor in db.execute(
                    "select actual_json,anchor_json from draw where round_id>0 and lane='system' "
                    "and training_protocol='system_tokens' order by round_id,slot"):
                actions = json.loads(actual)
                for seg in json.loads(anchor)["system"]["segments"]:
                    for action, label in zip(actions[seg["start"]:seg["stop"]], seg["label_ids"]):
                        assert labels.setdefault(action, label) == label
                if len(labels) == runner.net.n_t:
                    break
            assert len(set(labels.values())) == len(labels)
            runner.labels = labels
            yield runner


def check_samples(runner):
    counts = Counter()
    tested = set()
    for r in runner.store.rounds():
        masks = {}
        for d in runner.store.draws(since=r["round"], upto=r["round"]):
            if d["lane"] != "system":
                continue
            anchor = d["anchor"]
            s = anchor["system"]
            version = d["policy_id"]
            parts = turn_samples(runner, d, version, masks)
            if d["J"] is None and not s.get("physical_deadlock"):
                assert not parts
                counts["nonphysical_rejections"] += 1
                continue
            counts["completed" if d["J"] is not None else "physical_deadlock"] += 1
            counts["fresh" if s["root"] else "replay"] += 1
            prefix = len(anchor["prefix"])
            inherited = set(range(prefix))
            for copy in (s.get("revision") or {}).get("copied", []):
                inherited.update(range(copy["start"], copy["stop"]))
            counts["copied"] += len(inherited) - prefix
            counts["prefix"] += prefix
            sampled = set()
            by_index = {p["turn_index"]: p for p in parts}
            assert len(by_index) == len(parts)
            parent = None
            if anchor.get("parent_draw"):
                parent = json.loads(runner.store.con.execute(
                    "select actual_json from draw where draw_id=?", (anchor["parent_draw"],)).fetchone()[0])
                counts["reproduced_parent"] += int(parent == d["actual"])
            for i, seg in enumerate(s["segments"]):
                start, stop = seg["start"], seg["stop"]
                positions = set(range(start, stop))
                assert not (positions & (sampled | inherited))
                sampled.update(positions)
                free = [int(len(m) > 1) for m in seg["offered_menus"]]
                counts["forced"] += len(free) - sum(free)
                part = by_index.get(i)
                assert bool(part) == any(free), (d["draw_id"], i)
                if not part:
                    continue
                assert part["unit"] == d["draw_id"] and part["J"] == d["J"]
                assert part["start"] == start and part["plan"] == d["actual"][start:stop]
                assert (part["token_mask"] or [1] * len(free)) == free
                assert part["step_logps"] == seg["step_logps"]
                assert part["prompt_ids"] == runner.store.prompt_ids(seg["prompt_sha"])
                assert part["temperature"] == s["temperature"]
                if d["J"] is None:
                    pre = s["failed_steps"][start - prefix]
                    clock, timers = pre["clock"], pre["residual"]
                elif start:
                    clock, timers = (d["witness"][k][start - 1] for k in ("g", "rs"))
                else:
                    clock, timers = 0., runner._roll().R0
                timers = np.asarray(timers).reshape(runner._roll().R0.shape)
                busy = sum(int(t > 0) for p in runner.net.job_places for t in timers[p])
                assert part["pre_features"] == (1., start, clock,
                                                 sum(runner.net.enabled(seg["marking"])), busy)
                counts["turns"] += 1
                counts["free"] += sum(free)
                if parent:
                    counts["resampled_matching_parent"] += sum(
                        x for k, x in enumerate(free, start)
                        if d["actual"][:k+1] == parent[:k+1])
            assert sampled | inherited == set(range(len(d["actual"])))
            if parts and d["terminal"] not in tested:
                tested.add(d["terminal"])
                assert not turn_samples(runner, d, "wrong version", masks)
                bad = deepcopy(d)
                bad["anchor"]["system"]["segments"][0]["offered_menus"][0] = []
                assert not turn_samples(runner, bad, version, masks)
                bad = deepcopy(d)
                bad["anchor"]["system"]["segments"][0]["step_logps"][0] = float("nan")
                assert not turn_samples(runner, bad, version, masks)
                bad = deepcopy(d)
                bad["anchor"]["system"]["segments"][0]["prompt_sha"] = "missing"
                bad["context_sha"] = "missing"
                assert not turn_samples(runner, bad, version, masks)
                if d["J"] is None:
                    bad = deepcopy(d)
                    bad["anchor"]["system"]["failure"] = "budget exhausted"
                    assert not turn_samples(runner, bad, version, masks)
                    bad = deepcopy(d)
                    bad["anchor"]["system"]["failure_end"]["marking"] = list(runner.net.start)
                    assert not turn_samples(runner, bad, version, masks)
    assert counts["turns"] and runner._roll().steps_simulated == runner._roll().rollouts == 0
    return dict(counts)


def check_scripted_policy():
    """The CPU test double must exercise the same masked sampling and gradient path."""
    import torch
    from rss.evolve.checkpoint import _POLICY_STATE
    from rss.policy.scripted import ScriptedPolicy

    policy = ScriptedPolicy(n_out=6)
    menus = [[0, 2], [1], [2, 3]]
    prompt = [[113, 115]]
    kwargs = dict(allowed=lambda p: menus[len(p)], n_trans=4, temperature=0.67,
                  label_ids=[20, 21, 22, 23])
    row, = policy.sample_schedule_batch(prompt, n_steps=3, **kwargs)
    assert row["plan"][1] == 1 and row["label_ids"] == [20+t for t in row["plan"]]
    lp, = policy.score_schedule_tokens(prompt, [row["label_ids"]], return_tokens=True, **kwargs)
    ref, = policy.reference_schedule_tokens(prompt, [row["label_ids"]], return_tokens=True, **kwargs)
    assert lp.requires_grad and not ref.requires_grad and torch.equal(lp, ref)
    assert lp[1] == 0 and lp[0] < 0 and lp[2] < 0
    dist = policy.choice_distribution(prompt[0], menus[0], 4, temperature=kwargs["temperature"])
    assert dist[menus[0].index(row["plan"][0])] == float(lp[0].detach().exp())
    assert not torch.autograd.grad(lp[1], policy.bias, retain_graph=True)[0].any()
    grad, = torch.autograd.grad(lp[0], policy.bias)
    assert grad[row["plan"][0]] > 0 and grad.count_nonzero() == 2
    assert not grad[[1, 3, 4, 5]].any()
    with torch.no_grad():
        policy.bias.add_(grad)
    after, = policy.score_schedule_tokens(prompt, [row["label_ids"]], return_tokens=True, **kwargs)
    frozen, = policy.reference_schedule_tokens(prompt, [row["label_ids"]], return_tokens=True, **kwargs)
    assert after[0] > lp[0] and torch.equal(frozen, ref)
    policy.snapshot_reference()
    updated, = policy.reference_schedule_tokens(prompt, [row["label_ids"]], return_tokens=True, **kwargs)
    assert torch.equal(updated, after)

    repeated = prompt * 24
    full = policy.sample_schedule_batch(repeated, n_steps=3, **kwargs)
    assert len({tuple(s["plan"]) for s in full}) > 1
    # Replay the same ordered prompts with an intervening restore and a
    # different batch partition. The RNG stream must not restart or drift.
    policy._scripted_draws -= len(repeated)
    head = policy.sample_schedule_batch(repeated[:7], n_steps=3, **kwargs)
    restored = ScriptedPolicy(n_out=6)
    with torch.no_grad():
        restored.bias.copy_(policy.bias)
    for key in _POLICY_STATE:
        if hasattr(policy, key):
            setattr(restored, key, deepcopy(getattr(policy, key)))
    assert torch.equal(restored._reference_bias, policy._reference_bias)
    assert full == head + restored.sample_schedule_batch(repeated[7:], n_steps=3, **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    check_scripted_policy()
    for record in parser.parse_args().records:
        with history_runner(record) as instance:
            print(json.dumps({"record": str(record), **check_samples(instance)}))
