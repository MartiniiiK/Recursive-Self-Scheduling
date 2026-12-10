"""Train on one target from random initialization, then evaluate one final checkpoint."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("dan", "iddqn", "ppo-oc", "hmpsac", "p3o")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def store(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def p3o(args, inputs):
    # Keep the upstream Config/Agent/Environment imports in their own process.
    sys.path.insert(0, os.environ["P3O_ROOT"])
    from Config import Config
    Config.PN_FILES_DIR = str(inputs)
    Config.AC_NET_TYPE = "gat"
    Config.EPISODES = args.episodes
    Config.TRAIN_MODE = "gen_pool"
    from Agent import PPOAgent
    from Environment import PN_Environment
    env = PN_Environment(pn_name=args.instance)
    agent = PPOAgent()

    def episode(train, number):
        state, mask = env.reset()
        actions = []
        while True:
            action, _, _ = agent.select_action(state, mask, is_training=False)
            actions.append(int(action))
            nxt, new_mask, reward, done, info = env.step(action)
            state, mask = nxt, new_mask
            if done:
                break
        return dict(transitions=actions, makespan=float(env.current_makespan) if info.get("success") else None)
    return agent.net, episode


def other(args, inputs):
    sys.path.insert(0, os.environ["RACE_REPRO"])
    from pn_env import configure, learned_episode, new_task, report
    configure(ROOT, inputs, None, "enabled")
    if args.method == "dan":
        from target_dan import TargetDAN
        dan = TargetDAN()
        net = dan.policy
    else:
        from learning import MODELS
        net = MODELS[args.method]()

    def episode(train, number):
        task = new_task(args.instance, 4000)
        if args.method == "dan":
            dan.episode(task, train)
        else:
            expert = None
            if args.method == "hmpsac" and train:
                expert = (0, 1, 2, None)[(number-1) // (args.episodes // 4)]
            learned_episode(net, task, train, expert)
        return dict(makespan=task.makespan) if train else report(task)
    return net, episode


def replay(args, record):
    sys.path.insert(0, str(ROOT))
    from rss.core.sim import PN
    pn = PN(args.instance)
    m, r = pn.get_initial_state()
    clock = 0.
    for t in record["transitions"]:
        if pn.is_goal(m, r) or not pn.get_enabled_transitions(m)[t]:
            raise ValueError(f"Illegal firing {t} during replay")
        m, r, dt = pn.step(m, r, t)
        clock += float(dt)
    if pn.is_goal(m, r):
        status = "completed"
        if record["makespan"] != clock:
            raise ValueError("Evaluation and replay makespans differ")
    else:
        status = "deadlock" if not np.any(pn.get_enabled_transitions(m)) else "truncated"
        if record["makespan"] is not None:
            raise ValueError("Unfinished schedule has a numeric makespan")
    if record.get("outcome", status) != status:
        raise ValueError("Evaluation terminal status differs from physical replay")
    return dict(record, outcome=status, replay_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "eval", "verify"))
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("instance")
    parser.add_argument("out", type=Path)
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    # A running 5c57d41 queue launches this file afresh at each missing stage.
    # Only its registered workspace delegates Chen cells to the shared CPU worker.
    out = args.out.resolve()
    if (args.method in ("dan", "iddqn", "ppo-oc") and args.instance.startswith("Chen")
            and out.name.startswith("attempt-") and out.parent.name == args.method
            and out.parent.parent.name == args.instance and out.parents[2].name == "baselines"
            and args.episodes == 5000 and args.seed == 42):
        work = out.parents[3]
        registry = work / "chen_cpu" / "coordinator.json"
        if registry.is_file():
            registered = json.loads(registry.read_text())
            if Path(registered["queue_code"]) == ROOT:
                os.execv(sys.executable, [sys.executable, "-u", registered["entry"], "join",
                         "--work", str(work), "--attempt", str(out)])
    if args.episodes < 1 or (args.method == "hmpsac" and args.episodes % 4):
        parser.error("positive episode budget required; HMPSAC uses four equal stages")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    inputs = Path(os.environ["RSS_PN_ROOT"]) / "PNfiles"
    meta = dict(method=args.method, instance=args.instance, episodes=args.episodes, seed=args.seed,
                pn_sha256={k:digest(inputs / f"{args.instance}_{k}.txt") for k in ("init","matrix")})
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / f"model_ep{args.episodes}.pth"
    if args.method == "p3o":
        if args.stage == "train" or args.episodes != 5000 or args.seed != 42:
            parser.error("P3O uses the archived GAT/gen_pool episode-5000 checkpoint and seed 42")
        checkpoint = Path(os.environ["P3O_CHECKPOINT"]).resolve()
        meta.update(train_mode="gen_pool", architecture="gat", checkpoint_path=str(checkpoint))
    else:
        meta.update(train_mode="single_instance", initialization="random", action_mask="enabled")
    if args.stage == "verify":
        greedy = json.loads((out / "greedy.json").read_text(encoding="utf-8"))
        if any(greedy.get(k) != v for k,v in meta.items()) or greedy["checkpoint_sha256"] != digest(checkpoint):
            raise ValueError("Checkpoint, target or budget mismatch")
        store(out / "result.json", replay(args, greedy))
        return
    net, episode = (p3o if args.method == "p3o" else other)(args, inputs)
    if args.stage == "train":
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        with (out / "training.jsonl").open("x", encoding="utf-8", buffering=1) as log:
            for n in range(1, args.episodes+1):
                row = episode(True, n)
                print(json.dumps(dict(episode=n, makespan=row["makespan"])), file=log)
                if n % 100 == 0:
                    print(f"{args.instance} {args.method} {n}/{args.episodes}", flush=True)
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(meta=meta, weights=net.state_dict()), tmp)
        tmp.replace(checkpoint)
    else:
        load_opts = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
        data = torch.load(checkpoint, map_location="cpu", **load_opts)
        if args.method == "p3o":
            net.load_state_dict(data)
        else:
            # Earlier checkpoints written in this attempt used the same fixed enabled mask.
            saved = {"action_mask": "enabled", **data["meta"]}
            if any(saved.get(k) != v for k, v in meta.items()):
                raise ValueError("Checkpoint does not match target protocol")
            net.load_state_dict(data["weights"])
        net.eval()
        with torch.no_grad():
            row = episode(False, 0)
        store(out / "greedy.json", dict(row, **meta, checkpoint_sha256=digest(checkpoint)))


if __name__ == "__main__":
    main()
