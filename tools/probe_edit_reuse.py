"""Measure a frozen adapter's proposal quality at fixed, held-out timed prefixes.

Input: {"instance": "...", "cases": [{"id": "...", "parent_actions": [...],
"position": 12, "window": 0}]}. A zero window asks for the complete continuation.
A positive window appends the same parent tail after the edited positions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rss  # noqa: E402,F401  (must precede torch)
import torch  # noqa: E402

from rss.core.full_schedule import Net  # noqa: E402
from rss.evolve.runner import AgentProposalV2Config, AgentProposalV2Runner  # noqa: E402
from rss.replay.composition import content_id, replay_exact  # noqa: E402


def _case_spec(runner, case, default_window, excluded_states):
    name = str(case["id"])
    parent = case["parent_actions"]
    position = case["position"]
    window = case.get("window", default_window)
    if (not isinstance(parent, list) or not parent
            or any(type(t) is not int or not 0 <= t < runner.net.n_t for t in parent)):
        raise ValueError(f"{name}: parent_actions must be a list of transition ids")
    if type(position) is not int or not 0 <= position < len(parent):
        raise ValueError(f"{name}: position must cut before an existing parent firing")
    if type(window) is not int or window < 0:
        raise ValueError(f"{name}: window must be a non-negative integer")

    parent_replay = replay_exact(runner._roll().pn, parent)
    parent_J = parent_replay["J"]
    if parent_J is None:
        raise ValueError(f"{name}: parent_actions failed strict completion replay")
    target_J = case.get("target_J")
    if target_J is not None and (type(target_J) not in (int, float)
                                 or not math.isfinite(target_J) or not 0 <= target_J < parent_J):
        raise ValueError(f"{name}: target_J must be finite and below the parent makespan")
    parent_id = content_id(runner.net.name, parent)
    spec = runner.replay_anchor_spec(f"probe:{parent_id}@{position}", parent[:position])
    state = spec["state"]
    state_id = hashlib.sha256(repr((state.marking, state.residual)).encode()).hexdigest()
    if state_id in excluded_states:
        raise ValueError(f"{name}: timed state {state_id} is present in the replay training set")
    budget = min(window, len(parent) - position) if window else spec["budget"]
    spec["budget"] = budget
    spec["anchor_metadata"].update(J=parent_J, budget=budget, window=budget if window else 0,
                                   parent_suffix=parent[position:position + budget],
                                   tail_after=parent[position + budget:] if window else [])
    runner.ledger.best_J = parent_J
    (ids, sha), _ = runner.encode_replay_anchor_prompts(spec, "", "")
    spec.update(prompt_ids=ids, prompt_sha=sha)
    return name, parent_id, parent_J, target_J, state_id, spec


def _probe_case(runner, round_id, prepared, *, k, seed, batch_size, replayed_routes):
    name, parent_id, parent_J, target_J, state_id, spec = prepared
    case_seed = int.from_bytes(hashlib.sha256(f"{seed}|{name}".encode()).digest()[:8], "little")
    torch.manual_seed(case_seed)

    clock = time.perf_counter()
    cost_before = dict(runner.cost)
    strict_replay_firings = 0
    first_improvement = None
    first_target = None
    strict_candidates = {}
    attempts = []
    for begin in range(0, k, batch_size):
        slots = list(range(begin, min(k, begin + batch_size)))
        draws = runner.sample_plans([spec["prompt_ids"]] * len(slots), ["probe"] * len(slots),
                                   slots, round_id, anchor_specs=dict.fromkeys(slots, spec))
        for draw in draws:
            replay = replay_exact(runner._roll().pn, draw["plan"])
            strict_replay_firings += replay["n_fired"]
            strict_J = replay["J"]
            content = content_id(runner.net.name, replay["actions"]) if strict_J is not None else None
            seen_in_replay = content in replayed_routes
            duplicate = (content is not None
                         and (content == parent_id or content in strict_candidates
                              or seen_in_replay))
            if strict_J is not None and not duplicate:
                strict_candidates[content] = strict_J
                if strict_J < parent_J - 1e-9 and first_improvement is None:
                    first_improvement = 1 + int(draw["slot"])
                if target_J is not None and strict_J <= target_J and first_target is None:
                    first_target = 1 + int(draw["slot"])

            scored = runner._evaluate_plan(draw, round_id)
            attempts.append({"draw": 1 + int(draw["slot"]), "generated": len(draw["label_ids"]),
                             "strict_J": strict_J, "strict_outcome": replay["outcome"],
                             "content_id": content, "matches_parent": content == parent_id,
                             "matches_replay_route": seen_in_replay,
                             "duplicate": duplicate,
                             "decoded_J": scored["J"] if scored["replay_ok"] else None,
                             "window_exact": scored["exact"], "inserted": scored["inserted"],
                             "moved": scored["moved"]})

    best = min(strict_candidates.values(), default=None)
    return {"id": name, "state_id": state_id, "prompt_sha": spec["prompt_sha"],
            "case_seed": case_seed, "parent_id": parent_id, "parent_J": parent_J,
            "target_J": target_J, "first_target_draw": first_target,
            "position": len(spec["prefix"]), "window": spec["anchor_metadata"]["window"],
            "continuation_budget": spec["budget"], "best_strict_novel_J": best,
            "first_improvement_draw": first_improvement,
            "strict_distinct_J": strict_candidates,
            "attempts": attempts, "generation_batches": runner.cost["model_calls"] - cost_before["model_calls"],
            "generated_labels": sum(row["generated"] for row in attempts),
            "decoded_firings": runner.cost["sim_firings"] - cost_before["sim_firings"],
            "strict_replay_firings": strict_replay_firings,
            "seconds": time.perf_counter() - clock}


@torch.no_grad()
def run_probe(policy, net, cases, *, k, seed, window, batch_size, temperature,
              excluded_states=frozenset(), replayed_routes=frozenset()):
    case_ids = [str(case["id"]) for case in cases]
    if not case_ids or len(set(case_ids)) != len(case_ids):
        raise ValueError("provide a non-empty list of cases with unique ids")
    with tempfile.TemporaryDirectory(prefix="rss_probe_edit_") as scratch:
        cfg = AgentProposalV2Config(net.name, out_dir=scratch, temperature=temperature,
                                    seed=seed, replay="none", intention="off", meta="off",
                                    seed_rules=False, prefix_rollouts=0, mask_mode="physical")
        runner = AgentProposalV2Runner(policy, net, None, cfg)
        try:
            specs = [_case_spec(runner, case, window, excluded_states) for case in cases]
            rows = [_probe_case(runner, i, spec, k=k, seed=seed, batch_size=batch_size,
                                replayed_routes=replayed_routes)
                    for i, spec in enumerate(specs, 1)]
        finally:
            runner.store.con.close()
    cutoffs = sorted({cutoff for cutoff in (1, 4, 16, k) if cutoff <= k})
    target_rows = [row for row in rows if row["target_J"] is not None]
    return {"instance": net.name, "net_fingerprint": net.fingerprint,
            "adapter_version": policy.version, "seed": seed, "temperature": temperature,
            "attempts_per_case": k, "batch_size": batch_size, "cpu_search_probes": 0,
            "excluded_training_anchor_states": len(excluded_states),
            "excluded_training_routes": len(replayed_routes),
            "hit_at_k": {str(cutoff): sum(row["first_improvement_draw"] is not None
                                          and row["first_improvement_draw"] <= cutoff
                                          for row in rows) / len(rows) for cutoff in cutoffs},
            "target_hit_at_k": {str(cutoff): sum(row["first_target_draw"] is not None
                                                 and row["first_target_draw"] <= cutoff
                                                 for row in target_rows) / len(target_rows)
                                for cutoff in cutoffs} if target_rows else {},
            "cases": rows}


def _load_replay_exclusions(paths, instance):
    excluded = set()
    replayed_routes = set()
    for path in paths:
        uri = path.resolve(strict=True).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as con:
            known = {row[0] for row in con.execute("select distinct instance from route")}
            if instance not in known:
                continue
            for state, data in con.execute("select timed_state, data_json from edit_preference"):
                excluded.add(state)
                pair = json.loads(data)
                for branch in ("positive", "negative"):
                    actions = pair["prefix"] + pair[branch] + pair["tail"]
                    replayed_routes.add(content_id(instance, actions))
    return excluded, replayed_routes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", required=True, type=Path)
    ap.add_argument("--exclude-replay-db", action="append", type=Path, default=[],
                    help="exclude anchors and exact routes recorded in this training database")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--model")
    ap.add_argument("--init-ckpt", type=Path)
    ap.add_argument("--no-model", action="store_true", help="scripted smoke test only")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--window", type=int, default=0, help="case default, 0 means complete continuation")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.9)
    args = ap.parse_args()
    if (min(args.k, args.batch_size) < 1 or args.window < 0 or args.seed < 0
            or not math.isfinite(args.temperature) or args.temperature <= 0):
        ap.error("k and batch size must be positive; seed, window and temperature must be valid")
    if not args.no_model and (not args.model or args.init_ckpt is None or not args.init_ckpt.is_file()):
        ap.error("real policy probes require --model and an existing --init-ckpt")

    raw_cases = args.cases.read_bytes()
    data = json.loads(raw_cases)
    net = Net.read(data["instance"])
    excluded, replayed_routes = _load_replay_exclusions(args.exclude_replay_db, net.name)
    torch.manual_seed(args.seed)
    if args.no_model:
        from rss.policy.scripted import ScriptedPolicy
        policy = ScriptedPolicy(seed=args.seed)
    else:
        from rss.policy.llm import LoRAConfig, StepLoRAPolicy
        policy = StepLoRAPolicy(args.model, LoRAConfig(r=16, max_prompt_tokens=3072))
        policy.load(str(args.init_ckpt))
    report = run_probe(policy, net, data["cases"], k=args.k, seed=args.seed, window=args.window,
                       batch_size=args.batch_size, temperature=args.temperature,
                       excluded_states=excluded, replayed_routes=replayed_routes)
    report.update(policy="scripted_smoke" if args.no_model else args.model,
                  cases_sha256=hashlib.sha256(raw_cases).hexdigest())
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
