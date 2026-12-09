"""Dynamic action representation shared by the independent baseline adapters."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Choice:
    job: int
    machine: int
    pt: float
    work: float
    remaining: int
    age: float
    alternatives: int
    contention: int


def choices(env):
    sim = env._sim
    legal = env.legal_actions()
    loads = {}
    for a in legal:
        mid = a["machine_id"]
        loads[mid] = loads.get(mid, 0) + 1
    result = []
    for a in legal:
        j, m = a["job_id"], a["machine_id"]
        job = sim.jobs[j]
        ops = job.ops[job.current_op_index:]
        result.append(Choice(j, m, ops[0].proc_time[m], sum(min(o.proc_time.values()) for o in ops),
                             len(ops), sim.time - job.release_time, len(ops[0].candidates), loads[m]))
    return result


def state(env, candidates):
    sim = env._sim
    visible = [j for j in sim.jobs.values() if j.status not in ("not_arrived", "cancelled")]
    remaining = sum(j.remaining_ops() for j in visible)
    total = sum(len(j.ops) for j in visible)
    down = sum(m.is_down(sim.time) for m in sim.machines.values())
    machines = len(sim.machines)
    return np.array([remaining / max(1, total), len({a.job for a in candidates}) / max(1, len(visible)),
                     down / machines, len({a.machine for a in candidates}) / machines,
                     math.log1p(np.mean([a.pt for a in candidates])) if candidates else 0], dtype=np.float32)


def priority(index, candidates):
    # Six sequencing priorities crossed with two routing priorities.
    def score(a):
        job_score = (a.pt, -a.work, a.work, -a.remaining, -a.age, a.alternatives)[index // 2]
        machine_score = (a.pt, a.contention)[index % 2]
        return job_score, machine_score, a.pt, a.job, a.machine
    return min(candidates, key=score)


def apply(env, action):
    sim = env._sim
    old = sim.time
    crew = [j for j in sim.jobs.values() if j.status in ("waiting", "processing")]
    env.step({"job_id": action.job, "machine_id": action.machine})
    # Charge idle clock advances to the decision that preceded them.
    settle(env)
    delta = sim.time - old
    return np.array([-delta, -delta * len(crew), -action.pt], dtype=np.float32)


def settle(env):
    sim = env._sim
    while not sim.is_finished() and not env.legal_actions():
        before = (sim.time, len(sim._event_heap), len(sim._completion_heap))
        env.advance_if_idle()
        if not sim.is_finished() and not env.legal_actions() and before == (
                sim.time, len(sim._event_heap), len(sim._completion_heap)):
            raise RuntimeError(f"Simulator stalled at {sim.time}")


def load_env(path):
    from dsbx.Env import JMSRawEnv
    env = JMSRawEnv.from_jsonl(path)
    env.reset()
    settle(env)
    return env


def makespan(env):
    # Match the benchmark's last-snapshot completion-time convention for cancelled jobs.
    sim = env._sim
    return max((j.completion_time if j.completion_time is not None else sim.time
                for j in sim.jobs.values()), default=sim.time)
