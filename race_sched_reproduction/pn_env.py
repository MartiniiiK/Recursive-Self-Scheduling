"""RSS firing decisions and independent replay. No conversion to a job-shop timeline."""
import hashlib
from functools import lru_cache
import math
import os
from pathlib import Path
import sys

import numpy as np


_ACTION_MASK = "live"


def configure(repo, pn_files, sim_dir, action_mask):
    global _ACTION_MASK
    _ACTION_MASK = action_mask
    live_index.cache_clear()
    sys.path.insert(0, str(repo))
    if sim_dir is None and not os.environ.get("RSS_PN_ROOT"):
        sim_dir = repo / "toy example/runtime/env"
    if sim_dir is not None:
        sys.path.insert(0, str(sim_dir))
    from rss.core import sim
    if pn_files is not None:
        sim.Config.PN_FILES_DIR = str(pn_files.resolve())
    elif not os.environ.get("RSS_PN_ROOT"):
        sim.Config.PN_FILES_DIR = str(Path(__file__).parent / "pn_instances")
    return Path(sim.Config.PN_FILES_DIR)


@lru_cache(maxsize=None)
def live_index(instance):
    from rss.core.full_schedule import Net, build_live_index
    return build_live_index(Net.read(instance))


def new_task(name, limit):
    from rss.core.rollout import Roller
    from rss.core.traj import EpisodeTask
    return EpisodeTask(Roller(name), name, max_steps=limit, success_bonus=1.0)


def menu(task):
    ids, raw = task.peek_raw()
    pf = task.roller.pf
    rows = []
    for i, t in enumerate(ids):
        successor = task.sim.M + pf.lplus[:, t] - pf.lminus[:, t]
        if _ACTION_MASK == "live" and not live_index(task.instance).is_live(successor):
            continue
        bundle = tuple(p for p in pf.pre_places[t] if pf.is_res[p])
        row = {k: float(v[i]) for k, v in raw.items() if k != "b_nn"}
        row.update(transition=t, job_id=int(pf.job_of[t]), resources=list(bundle),
                   input_places=[p for p in pf.pre_places[t] if not pf.is_res[p]])
        rows.append(row)
    if ids and not rows:
        raise ValueError("No enabled successor can reach the goal marking under the live mask")
    return rows


def observation(task):
    return {"time": task.clock, "marking": task.sim.M.tolist(), "remaining": task.sim.R.tolist()}


def fire(task, row):
    current = task.peek()
    if current is None:
        raise RuntimeError("Cannot fire after termination")
    offered = menu(task)
    task.filtered = getattr(task, "filtered", 0) + len(current[1]) - len(offered)
    if row["transition"] not in [a["transition"] for a in offered]:
        raise ValueError("Dispatch selected a transition outside the policy mask")
    task.take(current[1].index(row["transition"]))


def finished(task):
    return task.peek() is None


def report(task):
    from rss.replay.exec import trace_from_task, verify_outcome, verify_trace
    trace = trace_from_task(task)
    check = verify_outcome(trace, task.roller)
    errors = check["errors"] + verify_trace(trace, task.roller)
    if errors or trace.makespan != check["J"]:
        raise RuntimeError(f"RSS replay failed: {errors}")
    return dict(outcome=check["outcome"], makespan=check["J"], replay_verified=check["verified"],
                transitions=trace.actions, deltas=trace.deltas, decisions=len(trace.actions),
                action_mask=_ACTION_MASK, filtered_choices=getattr(task, "filtered", 0))


def instance_hashes(directory, name):
    return {suffix: hashlib.sha256((directory / f"{name}_{suffix}.txt").read_bytes()).hexdigest()
            for suffix in ("init", "matrix")}


def state(task, rows):
    pn = task.roller.pn
    target = (pn.GoalM > 0) & (pn.StartM == 0)
    work_left = 1 - task.sim.M[target].sum() / max(1, pn.GoalM[target].sum())
    res = task.roller.pf.is_res
    return np.array([work_left, len(rows) / pn.N_T,
                     task.sim.M[res].sum() / max(1, pn.StartM[res].sum()),
                     len({a["job_id"] for a in rows}) / task.roller.pf.n_jobs,
                     math.log1p(np.mean([a["delta"] for a in rows])) if rows else 0], dtype=np.float32)


def rule_action(rule, rows):
    def key(a):
        primary = (a["op_t"], -a["cp"], a["cp"], -a["ops"], a["fifo"], a["queued"])[rule // 2]
        route = (a["delta"], a["conflict"])[rule % 2]
        return primary, route, a["transition"]
    return min(rows, key=key)


def learned_episode(model, task, train=False, expert=None):
    from learning import dispatch_episode
    def step(a):
        old = task.clock
        left = state(task, [a])[0]
        fire(task, a)
        delta = task.clock - old
        rewards = np.array([-delta, -delta * left, -a["op_t"]], dtype=np.float32)
        if finished(task) and task.makespan is None:
            rewards -= max(task.W, 1.0)
        return rewards
    dispatch_episode(model, lambda: finished(task), lambda: menu(task), lambda rows: state(task, rows),
                     rule_action, step, lambda: task.makespan, train, expert)


class GP:
    def __init__(self):
        from integration import gp_agent
        self.rule = gp_agent()._rule

    def choose(self, task, rows):
        def score(a):
            # Arrival, due-date and weight terminals have neutral values on this static PN.
            peers = [r for r in rows if set(a["resources"]) & set(r["resources"])]
            attrs = dict(PT=a["op_t"], NOR=a["ops"], WKR=a["cp"], W=1., rDD=0., rFDD=0.,
                         SL=0., OWT=max(0., len(task.steps)-a["fifo"]), NWT=a["delta"],
                         WIQ=sum(r["op_t"] for r in peers), NIQ=len(peers), NINQ=a["queued"])
            return self.rule.evaluate(attrs), a["transition"]
        return min(rows, key=score)


class PNNetwork:
    """DAN projection. A row represents one enabled branch and its remaining critical chain."""
    def __init__(self, checkpoint):
        from dan import DAN
        self.net = DAN(checkpoint)

    def choose(self, task, rows):
        if len(rows) == 1:
            return rows[0]
        pf = task.roller.pf
        def machine(t):
            return tuple(p for p in pf.pre_places[t] if pf.is_res[p])
        bundles = sorted({machine(t) for t in range(pf.n_t)})
        lengths, times, pairs = [], [], []
        for j, row in enumerate(rows):
            t = row["transition"]
            pairs.append((j, bundles.index(machine(t))))
            seen = set()
            while t not in seen:
                seen.add(t)
                op = pf.op_place_of[t]
                duration = pf.op_times[op] if op >= 0 else 0.
                vector = [0.] * len(bundles)
                vector[bundles.index(machine(t))] = max(1e-4, duration)
                times.append(vector)
                if not pf.succ[t]:
                    break
                t = max(pf.succ[t], key=lambda u: pf.cp_after[u])
            lengths.append(len(seen))
        return rows[self.net.rank_pairs(lengths, times, pairs)]
