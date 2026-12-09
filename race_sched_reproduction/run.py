"""Run, train or smoke-test RACE-Sched and its seven published comparison methods."""
import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from loguru import logger

from upstream import activate, load_race, location
from dispatch import apply, choices, load_env, makespan
from language import Client, LanguageDispatcher
from learning import MODELS, episode

METHODS = ["race", "gp", "dan", "iddqn", "ppo-oc", "hmpsac", "llm-direct", "reflecsched"]


def benchmark_agent(args, path, client):
    from dsbx.Env import DynaSchedEnv
    from dsbx.Eval.Metrics import evaluate_trajectory
    if args.method == "gp":
        from integration import gp_agent
        agent = gp_agent()
    else:
        load_race()
        from integration import race_agent
        from dsbx.Agents.RacePaper.config import LLMCoderConfig
        cfg = LLMCoderConfig(force_sync_codegen_interval=args.interval, max_steps_between_updates=args.trigger_steps,
                             repository_path=str(args.repository))
        if args.fixture:
            cfg.force_sync_codegen_interval = 4 if args.interval else 0
            cfg.max_steps_between_updates = 4
            cfg.use_performance_trigger = False  # fixture exercises the worker on a short episode
            cfg.agentic_max_plans = cfg.n_candidates = 1
            cfg.eval_min_episodes = cfg.eval_max_episodes = cfg.eval_pool_size = 2
            cfg.use_meta_advisor = False
        agent = race_agent(client, cfg, path, args.validation, args.seed, args.repository.parent / "logs")
    env = DynaSchedEnv.from_jms_jsonl(path)
    obs = env.reset()
    agent.reset({"config_path": str(path)})
    steps = 0
    while not env.done():
        actions = env.legal_actions()
        if not actions:
            before = obs["time"]
            obs = env.advance_if_idle()
            if obs["time"] == before and not env.done() and not env.legal_actions():
                raise RuntimeError("Environment stopped making progress")
            continue
        decision = agent.act(obs, actions, env)
        if decision is None:
            raise RuntimeError("Agent returned no legal decision")
        obs, _, _, _ = env.step(decision)
        steps += 1
    metrics = evaluate_trajectory(env.get_trajectory())
    result = {"makespan": float(metrics["makespan"]), "decisions": steps}
    if args.method == "race":
        if agent._worker:
            agent._worker.finish()
        result["agent_stats"] = agent.get_stats()
        result["model_calls"] = client.calls
        if args.fixture and not client.calls:
            raise RuntimeError("Contract test did not exercise candidate generation")
    return result


def run(args):
    activate()
    logger.remove()
    logger.add(lambda msg: print(msg, end=""), level="ERROR")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    path = args.instance or location("bench") / "data/GEN-Bench/GEN-Bench-Small/instance_1.jsonl"
    client = None
    if args.method in ("race", "llm-direct", "reflecsched"):
        client = Client(args.model, args.fixture, args.base_url)
    if args.method in MODELS:
        model = MODELS[args.method]()
        if args.train_episodes:
            for i in range(args.train_episodes):
                if args.method == "hmpsac":
                    for expert in range(3):
                        episode(model, path, train=True, expert=expert)
            # Train the control policy only after the low policies have been trained.
            for _ in range(args.train_episodes):
                episode(model, path, train=True)
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"method": args.method, "weights": model.state_dict()}, args.checkpoint)
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if saved["method"] != args.method:
            raise ValueError("Checkpoint method mismatch")
        model.load_state_dict(saved["weights"])
        model.eval()
        result = episode(model, path)
    elif args.method in ("gp", "race"):
        args.repository.parent.mkdir(parents=True, exist_ok=True)
        result = benchmark_agent(args, path, client)
    else:
        if args.method == "dan":
            from dan import DAN
            actor = DAN(args.checkpoint)
        else:
            actor = LanguageDispatcher(client, args.method == "reflecsched", args.seed)
        env = load_env(path)
        steps = 0
        while not env._sim.is_finished():
            apply(env, actor.choose(env, choices(env)))
            steps += 1
        result = {"makespan": float(makespan(env)), "decisions": steps}
        if client:
            result.update(model_calls=client.calls, reflection_events=actor.reflections)
    result.update(method=args.method, instance=path.name, seed=args.seed,
                  fixture=args.fixture, model=args.model if client and not args.fixture else None)
    def json_safe(value):
        if isinstance(value, dict):
            return {key: json_safe(val) for key, val in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_safe(val) for val in value]
        return None if isinstance(value, float) and not math.isfinite(value) else value

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "agent_stats"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=METHODS)
    p.add_argument("--instance", type=Path)
    p.add_argument("--validation", type=Path, help="Directory of separate JMS-format sandbox cases")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--model")
    p.add_argument("--base-url")
    p.add_argument("--fixture", action="store_true", help="Offline deterministic LLM test double")
    p.add_argument("--interval", type=int, default=16, help="Synchronous update interval. Zero selects asynchronous mode.")
    p.add_argument("--trigger-steps", type=int, default=500, help="Periodic trigger for the asynchronous background worker.")
    p.add_argument("--repository", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--train-episodes", type=int, default=0)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.repository is None:
        a.repository = Path("runs/fixture-rules.json" if a.fixture else "runs/rules.json")
    if a.method in MODELS and not a.checkpoint:
        p.error("Provide --checkpoint for training or evaluating a learned baseline.")
    if a.train_episodes < 0 or (a.train_episodes and a.method not in MODELS):
        p.error("Only trainable adapters accept a positive --train-episodes.")
    if a.fixture and a.method not in ("race", "llm-direct", "reflecsched"):
        p.error("--fixture is only for LLM methods.")
    run(a)
