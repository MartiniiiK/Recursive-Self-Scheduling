"""Rebuild the seed trajectory library from a trained PPO policy.

    python tools/build_seed_lib.py --ckpt runs/ppo_v4/ppo_final.pt \
        --out runs/ppo_v4/seed_library.json --per-instance 12

The library is the interface between PPO and the language-model stage: `train_lm`
reads it to build prompts, and `run_full` clones it into every ablation arm.  It
therefore has to be rebuilt whenever the reward changes, because the recorded
scores, the elite ranking and the retrieval keys all derive from the policy that
produced the episodes.

The split is copied verbatim from `run_full` and from PPO training (permutation
seed 0, six held-out instances) so that the library never contains a held-out
instance and so that all three stages agree on which instances are held out.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")
sys.path.insert(0, "/home/kyle/RSS")

import numpy as np  # noqa: E402

from rsi.families import signature_of  # noqa: E402
from rsi.library import (FAILURE, FULL, LibraryConfig,  # noqa: E402
                         TrajectoryLibrary, family_map)
from rsi.ppo import PPOConfig, PPOPolicy  # noqa: E402
from rsi.rollout import Roller  # noqa: E402
from rsi.traj import run_episode, verify, verify_replay  # noqa: E402

ROOT = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles"


def list_instances():
    return sorted(os.path.basename(f)[:-len("_init.txt")]
                  for f in glob.glob(os.path.join(ROOT, "*_init.txt")))


class Cache:
    def __init__(self):
        self.d = {}

    def get(self, n):
        if n not in self.d:
            self.d[n] = Roller(n)
        return self.d[n]


def ppo_choose(policy, temperature):
    def choose(fm, acts, rng, _t):
        idx, prob, value, _e = policy.act(fm, rng, temperature=temperature)
        return idx, prob, value
    return choose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/ppo_v4/ppo_final.pt")
    ap.add_argument("--out", default="runs/ppo_v4/seed_library.json")
    ap.add_argument("--per-instance", type=int, default=12)
    ap.add_argument("--heldout", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    names = list_instances()
    idx = np.random.default_rng(0).permutation(len(names))
    held = sorted(names[i] for i in idx[:args.heldout])
    train = sorted(names[i] for i in idx[args.heldout:])
    print(f"train {len(train)} heldout {len(held)}", flush=True)

    cache = Cache()
    sigs = {n: signature_of(cache.get(n).pf) for n in names}
    fam = family_map(sigs, k=5, seed=0)

    policy = PPOPolicy(cfg=PPOConfig(seed=0))
    policy.load(args.ckpt)
    lib = TrajectoryLibrary(cfg=LibraryConfig(), family_of=fam,
                            state_scaler=policy.scaler)

    # Per-family admission budget, so one instance cannot fill a family quota.
    left = {f: {FULL: 10 ** 6, "fragment": 10 ** 6, FAILURE: 10 ** 6}
            for f in set(fam.values())}

    n_eps = 0
    n_bad = 0
    for n in train:
        roller = cache.get(n)
        for _ in range(args.per_instance):
            ep = run_episode(roller, ppo_choose(policy, args.temperature), rng, n)
            n_eps += 1
            # The library must never store an episode that does not replay on the
            # simulator: the reward and the record are only trustworthy together.
            bad = verify(ep) or verify_replay(ep, roller)
            if bad:
                n_bad += 1
                continue
            f = lib.family(n)
            for entry in lib.add_episode(ep, 0, "ppo_seed", budget=left[f]):
                left[f][entry.kind] -= 1

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    lib.snapshot(args.out)
    st = lib.stats()
    print(f"episodes {n_eps} invalid {n_bad} entries {len(lib.entries)} -> {args.out}")
    print(f"kinds {st.get('kinds')} families {st.get('families')}")


if __name__ == "__main__":
    main()
