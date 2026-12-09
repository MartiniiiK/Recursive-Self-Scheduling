"""Dispatch the eight policies on the native RSS timed Petri net and verify each schedule."""
import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from loguru import logger

from learning import MODELS
from pn_env import GP, PNNetwork, configure, fire, finished, instance_hashes, learned_episode, menu, new_task, report
from pn_language import LocalQwen, PNLanguage
from upstream import ROOT, activate

METHODS = ("race", "gp", "dan", "iddqn", "ppo-oc", "hmpsac", "llm-direct", "reflecsched")
LANGUAGE = ("race", "llm-direct", "reflecsched")


def learn(args, method, task):
    ckpt = args.checkpoint_dir / (method + ".pt") if args.checkpoint_dir else None
    model = MODELS[method]()
    if args.train_episodes:
        experts = (0, 1, 2, None) if method == "hmpsac" else (None,)
        for expert in experts:
            for i in range(args.train_episodes):
                name = args.train_instances[i % len(args.train_instances)]
                learned_episode(model, new_task(name, args.max_steps), True, expert)
        if ckpt:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(domain="rss-pn-v1", method=method, weights=model.state_dict()), ckpt)
    else:
        if not ckpt:
            raise ValueError("Provide --checkpoint-dir or positive --train-episodes")
        data = torch.load(ckpt, map_location="cpu", weights_only=True)
        if (data["domain"], data["method"]) != ("rss-pn-v1", method):
            raise ValueError("Incompatible checkpoint")
        model.load_state_dict(data["weights"])
    model.eval()
    learned_episode(model, task)


def evaluate(args, method, client, directory):
    from pn_race import PNRace
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    task = new_task(args.instance, args.max_steps)
    calls = client.calls if client else 0
    metadata = {}
    if method in MODELS:
        learn(args, method, task)
        metadata.update(train_episodes_per_stage=args.train_episodes, training_instances=args.train_instances)
    else:
        if method == "race":
            repository = args.repository or args.output / "pn-rules.json"
            repository.parent.mkdir(parents=True, exist_ok=True)
            actor = PNRace(client, args.validation, args.max_steps, args.interval, repository,
                           sync_interval=args.race_sync_interval, performance_trigger=not args.no_performance_trigger,
                           seed=args.seed, transcript_path=args.output / "prompts.jsonl")
        elif method == "gp":
            actor = GP()
        elif method == "dan":
            actor = PNNetwork(None)
        else:
            actor = PNLanguage(client, method == "reflecsched", args.seed)
        trace = open(args.output / "decisions.jsonl", "w", encoding="utf-8") if args.trace else None
        reference = 0
        try:
            while not finished(task):
                rows = menu(task)
                chosen = actor.choose(task, rows)
                if trace is not None:
                    trace.write(json.dumps(dict(
                        decision=reference,
                        clock=float(task.clock), candidates=rows,
                        chosen=int(chosen["transition"]), delta=float(chosen["delta"]),
                        num_candidates=len(rows))) + "\n")
                    reference += 1
                fire(task, chosen)
        finally:
            if trace is not None:
                trace.close()
            if method == "race":
                actor.close()
        if method == "race":
            metadata.update(actor.diagnostics())
        elif method == "reflecsched":
            metadata["reflection_events"] = actor.reflections
    record = report(task)
    record.update(instance=args.instance, pn_sha256=instance_hashes(directory, args.instance),
                  seed=args.seed, method=method, **metadata)
    if method in LANGUAGE:
        record.update(model_calls=client.calls-calls, backend="fixture" if args.fixture else "transformers",
                      model=None if args.fixture else str(args.model_dir))
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=(*METHODS, "all"))
    p.add_argument("--instance", default="ChenFig5_22")
    p.add_argument("--rss-root", type=Path, default=ROOT.parent)
    p.add_argument("--sim-dir", type=Path, help="Optional RSS simulator Python module directory")
    p.add_argument("--pn-files", type=Path, help="Directory of RSS init and incidence matrix pairs")
    p.add_argument("--validation", nargs="+", default=["ChenFig5_11", "ChenFig5_33", "ChenFig5_44"])
    p.add_argument("--train-instances", nargs="+", default=["ChenFig5_11"])
    p.add_argument("--train-episodes", type=int, default=1)
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--model-dir", type=Path, default=Path("/home/kyle/models/Qwen3-4B-Instruct-2507"))
    p.add_argument("--fixture", action="store_true", help="Explicit deterministic stand-in for language model tests")
    p.add_argument("--repository", type=Path, help="Optional PN-specific RACE rule repository")
    p.add_argument("--interval", type=int, help="Override upstream asynchronous step interval (default 500)")
    p.add_argument("--race-sync-interval", type=int, default=0,
                   help="Use upstream forced synchronous mode every N decisions (0: upstream async)")
    p.add_argument("--no-performance-trigger", action="store_true", help="Use only the upstream step trigger")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--action-mask", choices=("enabled", "live"), default="live",
                   help="live retains only enabled transitions with a goal-reachable successor marking")
    p.add_argument("--trace", action="store_true",
                   help="Write decisions.jsonl with every candidate and the chosen transition")
    p.add_argument("--output", type=Path, required=True, help="New directory for individual verified JSON records")
    args = p.parse_args()
    methods = METHODS if args.method == "all" else (args.method,)
    if args.instance in args.validation and "race" in methods:
        p.error("RACE validation must exclude the target instance")
    if args.train_episodes and args.instance in args.train_instances and any(m in MODELS for m in methods):
        p.error("Training instances must exclude the target instance")
    if args.max_steps < 1 or (args.interval is not None and args.interval < 1) or args.race_sync_interval < 0 or args.train_episodes < 0:
        p.error("Expected positive interval and step limit and nonnegative training count")
    directory = configure(args.rss_root.resolve(), args.pn_files, args.sim_dir, args.action_mask)
    if any(m in ("gp","race") for m in methods):
        activate()
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    torch.set_num_threads(1)
    client = None
    if any(m in LANGUAGE for m in methods):
        if args.fixture:
            from language import Client
            client = Client(None, True, None)
        else:
            client = LocalQwen(args.model_dir)
    args.output.mkdir(parents=True, exist_ok=False)
    for name in methods:
        record = evaluate(args, name, client, directory)
        (args.output / (name + ".json")).write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
        print(f"{name}: {record['outcome']} makespan={record['makespan']} steps={record['decisions']} "
              f"verified={record['replay_verified']}", flush=True)


if __name__ == "__main__":
    main()
