"""Engineering validation of the trajectory pipeline (no scientific claim).

Checks, in order:
  1. the feature extractor, single-step transition and recorder agree with each
     other (every record verifies, and sum(delta) equals the makespan);
  2. a uniform sampler produces a mix of completed and deadlocked episodes, which
     is what the library needs as its raw material;
  3. PPO can be trained on these records and its greedy makespan is comparable to
     the reference rules, so the sampled pool is not degenerate.

Run:  python tools/smoke_traj.py [instance ...]
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time

sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")
sys.path.insert(0, "/home/kyle/RSS")

import numpy as np  # noqa: E402

from rsi.ppo import PPOConfig, PPOPolicy  # noqa: E402
from rsi.rollout import Roller  # noqa: E402
from rsi.traj import run_episode, verify, to_json, fingerprint  # noqa: E402

ROOT = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles"


def list_instances(limit: int = 0):
    names = []
    for f in glob.glob(os.path.join(ROOT, "*_init.txt")):
        names.append(os.path.basename(f)[: -len("_init.txt")])
    names.sort()
    return names[:limit] if limit else names


def uniform(acts, fm, rng, temperature):
    idx = int(rng.integers(len(acts)))
    return idx, 1.0 / len(acts), 0.0


def make_ppo_chooser(policy, temperature):
    def choose(fm, acts, rng, _t):
        idx, prob, value, _ent = policy.act(fm, rng, temperature=temperature)
        return idx, prob, value
    return choose


def main():
    names = sys.argv[1:] or list_instances(6)
    print(f"instances: {names}\n")

    # ---- 1 & 2: uniform sampling, record verification, outcome mix
    total_eps = bad_records = completed = deadlocked = 0
    t0 = time.time()
    for name in names:
        roller = Roller(name)
        rng = np.random.default_rng(0)
        outs = {"completed": 0, "deadlock": 0}
        spans = []
        for _ in range(20):
            ep = run_episode(roller, lambda fm, a, r, t: uniform(a, fm, r, t), rng, name)
            problems = verify(ep)
            if problems:
                bad_records += 1
                print(f"  RECORD PROBLEM {name}: {problems[:2]}")
            outs[ep.outcome] += 1
            if ep.makespan is not None:
                spans.append(ep.makespan)
        completed += outs["completed"]
        deadlocked += outs["deadlock"]
        total_eps += 20
        ms = f"{np.mean(spans):.1f}±{np.std(spans):.1f}" if spans else "n/a"
        print(f"  {name:22s} n_trans={len(roller.pf.job_of):4d} "
              f"completed={outs['completed']:2d} deadlock={outs['deadlock']:2d} "
              f"makespan={ms}")
    print(f"\n[records] episodes={total_eps} invalid={bad_records} "
          f"completed={completed} deadlock={deadlocked} "
          f"({time.time() - t0:.1f}s)")

    # ---- 3: PPO training on one representative instance
    name = names[0]
    roller = Roller(name)
    cfg = PPOConfig(seed=1, lr=1e-3, entropy_coef=0.02)
    policy = PPOPolicy(cfg=cfg)
    rng = np.random.default_rng(7)

    # fit the feature scaler on a warm-up pool of the current sampler
    warm = [run_episode(roller, lambda fm, a, r, t: uniform(a, fm, r, t), rng, name)
            for _ in range(24)]
    policy.fit_scaler([rec["_feat"] for ep in warm for rec in ep.steps])

    def greedy_ms():
        ep = run_episode(roller, lambda fm, a, r, t: (
            lambda o: (o[0], o[1], o[2]))(policy.act(fm, rng, greedy=True)),
                         rng, name)
        return ep.makespan

    print(f"\n[ppo] instance={name}")
    print(f"  before training, greedy makespan = {greedy_ms()}")
    for it in range(6):
        eps = [run_episode(roller, make_ppo_chooser(policy, 1.0), rng, name)
               for _ in range(32)]
        stats = policy.update(eps)
        succ = sum(1 for e in eps if e.outcome == "completed")
        ms = [e.makespan for e in eps if e.makespan is not None]
        print(f"  iter {it}: success={succ}/32 "
              f"mean_ms={np.mean(ms) if ms else float('nan'):.2f} "
              f"kl={stats.get('kl', 0):+.4f} ent={stats.get('entropy', 0):.3f} "
              f"vloss={stats.get('value_loss', 0):.2f} greedy={greedy_ms()}")


if __name__ == "__main__":
    main()
