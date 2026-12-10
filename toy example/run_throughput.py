"""Execute one method on a single continuous fixture-cell timeline."""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np

from throughput_cell import Cell, Execution
# Use the bundled executor with checkpoint support even on hosts with other PN installs.
os.environ["RSS_ENV"] = str(Path(__file__).resolve().parent/"runtime/env")
from run_shift import HERE, I2EConfig, I2ERunner, Net, build_policy
from core import Config, PN
import torch

METHODS = ("rss", "rss-pilot", "fifo", "spt", "lpt", "dan", "iddqn", "ppo-oc", "hmpsac", "race")


def rss_plan(args, net, execution, policy, event):
    class Replanner(I2ERunner):
        def _instance_line(self):
            return super()._instance_line() + (
                f"\nAt simulation time {event['time']} {len(event['inserted'])} valve bodies arrived. "
                "Future valve fine boring uses the five-axis mill for 11 units. "
                "Continue from the current marking and remaining times."
                if event else "")

    cfg = I2EConfig(instance=net.name, seed=args.seed, rounds=args.rounds, slots=args.slots,
                    plans_per_round=args.slots, subgroup_size=4, update_every=min(8,args.rounds),
                    bootstrap_pool=args.bootstrap_pool, bootstrap_epochs=0 if event or args.no_model else 3,
                    token_budget=args.token_budget, micro_batch=args.micro_batch, model=args.model,
                    init_ckpt=args.init_ckpt, out_dir=str(args.out/net.name), save_adapters="never")
    runner = Replanner(policy, net, None, cfg)
    try:
        runner.run()
        runner.write_reports()
        best = runner.store.con.execute(
            "select draw_id, J, actual_json from draw where terminal='completed' and replay_ok=1 and J is not null "
            "order by J, round_id, slot limit 1").fetchone()
        if best is None:
            if runner.ledger.best_J is not None:
                raise RuntimeError("RSS incumbent exists but no verified draw can be retrieved")
            return None
        draw, expected, raw = best
        actions = json.loads(raw)
        m, r = execution.m.copy(), execution.r.copy()
        clock = 0
        for step, action in enumerate(actions):
            if not execution.pn.get_enabled_transitions(m)[action]:
                raise RuntimeError(f"{draw}: replay diverged at step {step}, T{action}, clock {clock}")
            m, r, dt = execution.pn.step(m, r, action)
            clock += int(dt)
        if (not execution.pn.is_goal(m,r) or clock != expected or len(actions) != net.H
                or expected != runner.ledger.best_J):
            raise RuntimeError(f"{draw}: plan length {len(actions)}/{net.H}, replay {clock}, "
                               f"stored J {expected}, incumbent {runner.ledger.best_J}")
        (args.out/net.name/"dispatch_plan.json").write_text(json.dumps(dict(
            draw_id=draw, phase_start=execution.now, J=expected, actions=actions)), encoding="utf-8")
        return iter(actions)
    finally:
        runner.store.con.close()


class Baseline:
    def __init__(self, args, folder):
        src = args.baseline_dir.resolve()
        if not (src/"run_pn.py").exists():
            raise FileNotFoundError(f"Missing repro/race-sched adapters in {src}. See THROUGHPUT.md")
        sys.path.insert(0, str(src))
        from pn_env import configure
        configure(HERE.parent, folder, HERE/"runtime/env", "enabled")
        self.method, self.actor, self.previous = args.method, None, -1
        if args.method == "dan":
            from pn_env import PNNetwork
            self.actor = PNNetwork(None)
        elif args.method == "race":
            from upstream import activate
            from pn_language import LocalQwen
            from pn_race import PNRace
            for path in (src/"pn_instances").glob("Chen*.txt"):
                shutil.copyfile(path, folder/path.name)
            activate()
            self.actor = PNRace(LocalQwen(Path(args.model)), ["ChenFig5_11","ChenFig5_33","ChenFig5_44"],
                                4000, None, args.out/"race-rules.json", sync_interval=args.race_sync_interval,
                                performance_trigger=True, seed=args.seed)
        else:
            from learning import MODELS
            data = torch.load(args.checkpoint_dir/(args.method+".pt"), map_location="cpu", weights_only=True)
            if (data["domain"], data["method"]) != ("rss-pn-v1", args.method):
                raise ValueError("Incompatible PN checkpoint")
            self.model = MODELS[args.method]()
            self.model.load_state_dict(data["weights"])
            self.model.eval()

    def start(self, name, now):
        from pn_env import new_task
        self.task = new_task(name, 4000)
        self.task.clock = float(now)
        if self.method == "race" and now:
            self.actor.summary = None  # Refresh order count while retaining the active controller.

    def choose(self, allowed):
        from pn_env import menu, state, rule_action
        rows = menu(self.task)
        if sorted(a["transition"] for a in rows) != allowed:
            raise RuntimeError("Baseline menu differs from physically enabled actions")
        if self.actor is not None:
            return self.actor.choose(self.task, rows)["transition"]
        s = state(self.task, rows)
        with torch.no_grad():
            if self.method == "ppo-oc":
                (_, self.previous, rule), _ = self.model.decision(s, self.previous, False)
            elif self.method == "hmpsac":
                option = self.model.control.select(s, False)
                rule, _ = self.model.workers[option].decisions(s, False)
            else:
                rule = self.model.rule(s, False)
        return rule_action(rule, rows)["transition"]

    def commit(self, action, execution):
        ids = self.task.peek()[1]
        self.task.take(ids.index(action))
        if (self.task.clock != execution.now or not np.array_equal(self.task.sim.M,execution.m)
                or not np.array_equal(self.task.sim.R,execution.r)):
            raise RuntimeError("Policy environment diverged from physical execution")


def dispatch(args, execution, event, policy, baseline):
    cell = execution.cell
    net = Net.read(cell.name)
    net.start = execution.m.copy()
    net.H = net.phi(net.goal) - net.phi(net.start)
    net.fingerprint = hashlib.sha256(net.fingerprint.encode()+net.start.tobytes()+execution.r.tobytes()).hexdigest()[:24]
    plan = rss_plan(args, net, execution, policy, event) if policy is not None else None
    if policy is not None and plan is None:
        return "no_verified_proposal"
    if baseline:
        baseline.start(cell.name, execution.now)
    while not execution.pn.is_goal(execution.m, execution.r):
        allowed = np.flatnonzero(execution.pn.get_enabled_transitions(execution.m)).tolist()
        if not allowed:
            return "deadlock"
        if plan is not None:
            action = next(plan, None)
            if action is None:
                raise RuntimeError("Verified dispatch sequence ended before the goal marking")
        elif baseline:
            action = baseline.choose(allowed)
        else:
            def priority(t):
                src, dst = cell.edges[t]
                entered = execution.entered[execution.jobs[src][0]]
                duration = cell.places[dst][1]
                primary = {"fifo": entered, "spt": duration, "lpt": -duration}[args.method]
                return primary, entered, t
            action = min(allowed, key=priority)
        if action not in allowed:
            raise RuntimeError("Selected action outside the common feasibility mask")
        if not execution.advance(action, None if event else args.event_time):
            return "interrupted"
        execution.log[-1]["feasible"] = allowed
        execution.log[-1]["offered"] = allowed.copy()
        if baseline:
            baseline.commit(action, execution)
    return "completed"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--out", type=Path, required=True, help="New directory for this method")
    p.add_argument("--event-time", type=int, default=50)
    p.add_argument("--scenario", choices=("fixture","reentrant","reentrant-buffered"), default="fixture")
    p.add_argument("--copies", type=int, default=1, help="Number of initial batches")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--rounds", type=int, default=24, help="RSS search rounds per planning call")
    p.add_argument("--slots", type=int, default=16)
    p.add_argument("--bootstrap-pool", type=int, default=64)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--init-ckpt", default="")
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--baseline-dir", type=Path, default=HERE.parent.parent/"rss-race"/"race_sched_reproduction")
    p.add_argument("--race-sync-interval", type=int, default=0)
    args = p.parse_args()
    if min(args.copies,args.event_time,args.rounds,args.micro_batch,args.bootstrap_pool) < 1 or args.slots < 8 or args.slots % 8:
        p.error("Use positive counts, positive event time and slots divisible by 8")
    if args.method in ("iddqn","hmpsac","ppo-oc") and args.checkpoint_dir is None:
        p.error("This method requires --checkpoint-dir with trained PN weights")
    args.no_model = args.method == "rss-pilot"
    args.token_budget, args.lr = 2600, 2e-4
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    folder = (args.out/"nets").resolve()
    folder.mkdir()
    Config.PN_FILES_DIR = str(folder)
    cell = Cell.build(False,args.copies,scenario=args.scenario)
    cell.write(folder)
    execution = Execution(cell, PN(cell.name))
    baseline = None
    policy = build_policy(args) if args.method in ("rss","rss-pilot") else None
    if policy is None and args.method not in ("spt","lpt","fifo"):
        baseline = Baseline(args, folder)
    try:
        pre = dispatch(args, execution, None, policy, baseline)
        event = execution.interrupt(args.event_time, args.copies, folder, PN)
        post = dispatch(args, execution, event, policy, baseline)
    finally:
        if args.method == "race" and baseline:
            baseline.actor.close()
    expected = sum(cell.lots.values()) + len(event["inserted"])
    done = execution.completions
    if len({d["job"] for d in done}) != len(done) or (post=="completed" and len(done)!=expected):
        raise RuntimeError("Inconsistent finished-job ledger")
    record = dict(protocol="fixture-throughput-v1", action_mask="enabled", scenario=args.scenario, method=args.method, seed=args.seed,
                  copies=args.copies, expected_jobs=expected, event=event, pre_status=pre,
                  outcome=post, last_time=execution.now, completions=done, firings=execution.log,
                  parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    if args.method == "race":
        record["race"] = baseline.actor.diagnostics()
    path = args.out/"throughput.json"
    path.with_suffix(".tmp").write_text(json.dumps(record,indent=2,allow_nan=False),encoding="utf-8")
    path.with_suffix(".tmp").replace(path)
    print(f"{args.method}: {len(done)}/{expected} jobs, {post}, t={execution.now}; {path}")


if __name__ == "__main__":
    main()
