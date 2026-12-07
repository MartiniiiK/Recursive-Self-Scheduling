#!/usr/bin/env python3
"""Train standard SB3 policies (MaskablePPO / MaskableDQN) on the raw PN state.

This replaces the in-repo PPO/DQN implementations with the reference libraries:
``stable-baselines3`` for the algorithms and ``sb3-contrib`` for action masking,
which a Petri net needs because the legal action set depends on the marking.

Nothing is tuned here: both agents keep the SB3 default hyperparameters, the
default MLP policy (two 64-unit layers), and the default optimiser settings.  The
environment is the only thing this file defines:

* observation -- the raw state ``(M, R)``, rescaled by instance constants;
* action      -- one discrete index per transition, masked to the enabled ones;
* reward      -- ``-tau`` per firing (``tau`` the firing delay), ``+1`` on
                 completion and ``-5`` on a deadlock, matching the in-repo
                 baseline so the two are comparable.

Action masking is not available in plain ``stable_baselines3.DQN`` (sb3-contrib
ships ``MaskablePPO`` but no maskable DQN), so the environment supports two
action conventions and the script picks one per algorithm:

* ``masked`` -- the action is a transition id; ``action_masks()`` reports the
  enabled set and ``MaskablePPO`` respects it.  Used for PPO.
* ``rank``   -- the action is an index into the *enabled* list, so every integer
  is legal for every state and an unmodified ``DQN`` can be trained.  The
  mapping lives in the environment, not in the learner.  Used for DQN.

Usage::

    python tools/train_rl_sb3.py --instance Huang2012Fig1Revised_1111 \
        --algo ppo --episodes 1000 --seed 0 --out runs/rl_sb3_huang/1111/ppo_s0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                                   # noqa: E402

import gymnasium as gym                                              # noqa: E402
from gymnasium import spaces                                         # noqa: E402

from rss.core.rollout import Roller                                  # noqa: E402
from rss.core.traj import EpisodeTask                                # noqa: E402
from rss.baselines.state_rl import encode_state, state_scales        # noqa: E402

REWARD_SCALE = 0.01
REWARD_SUCCESS = 1.0
REWARD_DEADLOCK = -5.0


class PNSchedEnv(gym.Env):
    """Petri-net scheduling as a masked discrete MDP."""

    metadata = {"render_modes": []}

    def __init__(self, instance: str, rank_actions: bool = False,
                 max_steps: int = 4000):
        super().__init__()
        self.instance = instance
        self.rank_actions = bool(rank_actions)
        probe = Roller(instance)
        self.n_p = int(probe.pf.n_p)
        self.n_t = int(probe.pf.n_t)
        self.n_tok = int(np.asarray(probe.R0).size // max(1, self.n_p)) or 1
        max_tok = int(max(np.max(probe.M0), 1))
        self.m_scale, self.r_scale = state_scales(
            self.n_p, max_tok, np.asarray(probe.pf.op_times))
        n_in = self.n_p + self.n_p * self.n_tok
        self.observation_space = spaces.Box(-1e3, 1e3, (n_in,), np.float32)
        self.action_space = spaces.Discrete(self.n_t)
        self.max_steps = int(max_steps)
        self.task: EpisodeTask | None = None
        self.invalid = 0
        self.episode_best: float | None = None

    # ------------------------------------------------------------- helpers
    def _obs(self) -> np.ndarray:
        assert self.task is not None
        return encode_state(self.task.sim.M, self.task.sim.R, self.m_scale,
                            self.r_scale, self.n_p, self.n_tok)

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(self.n_t, dtype=bool)
        if self.rank_actions or self.task is None:
            mask[:] = True          # every rank is legal; unused by DQN anyway
            return mask
        peek = self.task.peek()
        if peek is None:
            return mask
        mask[list(peek[1])] = True
        return mask

    # --------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.task = EpisodeTask(Roller(self.instance), self.instance,
                                max_steps=self.max_steps)
        self.invalid = 0
        return self._obs(), {}

    def step(self, action):
        assert self.task is not None
        peek = self.task.peek()
        if peek is None:                                   # already terminal
            return self._obs(), 0.0, True, False, {"makespan": None}
        acts, feats = peek[1], peek[2]
        a = int(action)
        if self.rank_actions:
            idx = a % len(acts)
        else:
            if a not in acts:
                # A masked policy never does this; if it happens, end the episode
                # as an illegal-action failure instead of silently repairing it.
                self.invalid += 1
                return (self._obs(), REWARD_DEADLOCK, True, False,
                        {"makespan": None, "illegal": True})
            idx = acts.index(a)
        self.task.take(idx, prob=1.0, value=0.0)
        # ``take`` records the firing delay of the chosen transition in the step
        # record, which is the same number the in-repo baseline rewards.
        delta = float(self.task.steps[-1]["delta"])
        reward = -REWARD_SCALE * delta
        terminated = trunc = False
        info = {"makespan": None}
        if not self.task.running:
            terminated = True
            if self.task.outcome == "completed":
                reward += REWARD_SUCCESS
                info["makespan"] = float(self.task.makespan)
                self.episode_best = self.task.makespan
            else:
                reward += REWARD_DEADLOCK
        elif len(self.task.steps) >= self.max_steps:
            trunc = True
            reward += REWARD_DEADLOCK
        return self._obs(), float(reward), terminated, trunc, info

    def close(self):
        self.task = None


class _BestRecorder:
    """Records the best completed makespan seen during training."""

    def __init__(self):
        self.best = None

    def callback(self):
        from stable_baselines3.common.callbacks import BaseCallback
        outer = self

        class _Cb(BaseCallback):
            def _on_step(self) -> bool:
                for info in self.locals.get("infos", []):
                    ms = info.get("makespan")
                    if ms is not None and (outer.best is None or ms < outer.best):
                        outer.best = float(ms)
                return True

        return _Cb()


def greedy_eval(model, env: PNSchedEnv, n: int = 4) -> dict:
    out = []
    for _ in range(n):
        obs, _ = env.reset()
        done = trunc = False
        info = {"makespan": None}
        while not (done or trunc):
            if env.rank_actions:
                action, _ = model.predict(obs, deterministic=True)
            else:
                mask = env.action_masks()
                if not mask.any():
                    break
                action, _ = model.predict(obs, deterministic=True,
                                         action_masks=mask)
            obs, _r, done, trunc, info = env.step(int(action))
        out.append(info.get("makespan"))
    ok = [m for m in out if m is not None]
    return {"n": len(out), "n_valid": len(ok),
            "succ": (len(ok) / len(out)) if out else float("nan"),
            "ms_mean": float(np.mean(ok)) if ok else None,
            "ms_min": float(np.min(ok)) if ok else None,
            "ms_max": float(np.max(ok)) if ok else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--algo", choices=("ppo", "dqn"), required=True)
    ap.add_argument("--episodes", type=int, default=1000,
                    help="episode budget; converted to SB3 timesteps with the "
                         "measured decisions-per-episode of the instance")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--eval-greedy", type=int, default=4)
    args = ap.parse_args(argv)

    from sb3_contrib import MaskablePPO
    from stable_baselines3 import DQN

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rank = args.algo == "dqn"
    env = PNSchedEnv(args.instance, rank_actions=rank)

    # decisions per episode, measured with the same env (random legal policy)
    steps = []
    rng = np.random.default_rng(args.seed)
    for _ in range(3):
        env.reset(seed=int(rng.integers(1 << 30)))
        done = trunc = False
        while not (done or trunc):
            m = env.action_masks()
            if not m.any():
                break
            obs, _r, done, trunc, _i = env.step(int(rng.choice(np.flatnonzero(m))))
        steps.append(len(env.task.steps) if env.task else 0)
    per_ep = max(1.0, float(np.mean(steps)))
    total_timesteps = int(round(args.episodes * per_ep))
    print(f"[sb3] {args.algo} {args.instance} state_dim={env.observation_space.shape[0]} "
          f"actions={env.action_space.n} decisions/ep={per_ep:.1f} "
          f"timesteps={total_timesteps}", flush=True)

    cls = MaskablePPO if args.algo == "ppo" else DQN
    # Defaults only: no hyperparameter override anywhere.
    model = cls("MlpPolicy", env, seed=args.seed, device=args.device, verbose=0)

    t0 = time.time()
    rec = _BestRecorder()
    model.learn(total_timesteps=total_timesteps, callback=rec.callback(),
                progress_bar=False)
    wall = time.time() - t0

    greedy = greedy_eval(model, env, n=args.eval_greedy)
    model.save(str(out / "model"))
    summary = {
        "instance": args.instance,
        "algo": args.algo,
        "implementation": f"sb3-contrib {cls.__name__} (default hyperparameters)",
        "seed": args.seed,
        "episodes": args.episodes,
        "decisions_per_episode": round(per_ep, 2),
        "total_timesteps": total_timesteps,
        "observation": "raw_state(M,R)",
        "action_space_mode": "rank (index into the enabled list)" if rank
                             else "masked (transition id + action_masks())",
        "reward": {"per_step": "-0.01*tau", "success": REWARD_SUCCESS,
                   "deadlock": REWARD_DEADLOCK},
        "best_over_training": rec.best,
        "greedy": greedy,
        "wall_seconds": round(wall, 2),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[sb3] done {args.instance} {args.algo} seed {args.seed}: "
          f"best {rec.best} greedy {greedy['ms_mean']} ({wall:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
