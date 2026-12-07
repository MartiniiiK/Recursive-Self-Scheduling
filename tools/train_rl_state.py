#!/usr/bin/env python3
"""Train PPO or DQN on the raw Petri-net state, S = (M, R).

No candidate features, no hand-crafted priors: the observation is the marking plus
the remaining-time table, and the network emits one number per transition.  The
episode loop, the reward and the budgets are the ones the feature-based baselines
used, so the only thing that changes relative to them is what the agent is allowed
to see.

Outputs the same files as ``tools/train_rl.py`` so the table builder reads both
formulations without special cases: ``train_log.jsonl``, ``summary.json``,
``policy.pt``.

Usage::

    python tools/train_rl_state.py --instance ChenFig6_444 --algo ppo \
        --episodes 5000 --out runs/rl_state/ChenFig6_444/ppo --device cpu
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                                   # noqa: E402

from rss.core.rollout import Roller                                      # noqa: E402
from rss.baselines.state_rl import (DQNStatePolicy, PPOStatePolicy,           # noqa: E402
                          RLStateConfig, encode_state, state_scales)
from rss.core.traj import Episode, EpisodeTask, work_total               # noqa: E402


def make_policy(algo: str, n_in: int, n_t: int, cfg: RLStateConfig,
                device: str, **kw):
    if algo == "ppo":
        return PPOStatePolicy(n_in, n_t, cfg, device, **kw)
    return DQNStatePolicy(n_in, n_t, cfg, device, **kw)


# The reference environment's reward constants (Config.py in the PN codebase):
# a step costs the waiting time it consumed, a completion adds a bonus and a
# deadlock replaces the last credit with a large penalty, everything scaled by
# REWARD_SCALE.  These are not tuned here; they are the values the original
# implementation trains with.
try:                                                                  # noqa: SIM105
    from Config import Config as _EnvConfig
    REWARD_SCALE = float(getattr(_EnvConfig, "REWARD_SCALE", 0.01))
    REWARD_DEADLOCK = float(getattr(_EnvConfig, "REWARD_DEADLOCK", -500.0))
    REWARD_SUCCESS_BONUS = float(getattr(_EnvConfig, "REWARD_SUCCESS_BONUS", 100.0))
except Exception:                                                     # noqa: BLE001
    REWARD_SCALE, REWARD_DEADLOCK, REWARD_SUCCESS_BONUS = 0.01, -500.0, 100.0


class RawTauTask(EpisodeTask):
    """Episode scored exactly like the reference environment.

    Per decision the reward is the negative waiting time of the chosen transition,
    ``-tau``; a completed episode adds ``REWARD_SUCCESS_BONUS`` on its last step
    and a deadlock (or a truncated episode) replaces that step's credit with
    ``REWARD_DEADLOCK``, both multiplied by ``REWARD_SCALE`` as the original code
    does.  The terminal terms are not decoration: with a pure ``-tau`` sum, a
    policy that deadlocks immediately collects almost nothing and would be
    rewarded for failing, which is exactly what happened before these terms were
    restored.

    ``EpisodeTask``'s own scaling (``-min(J, J_ref)/J_ref`` and a ``-1`` deadlock
    sentinel) is bypassed, because the point here is to train on the environment's
    reward, not on the loop's rescaled one.
    """

    def __init__(self, roller, instance: str, **kw):
        super().__init__(roller, instance, **kw)
        self.norm = 1.0                    # record the credits as raw -tau

    def result(self) -> Episode:
        rewards = [float(r) * REWARD_SCALE for r in self.rewards]
        if rewards:
            if self.outcome == "completed":
                rewards[-1] += REWARD_SCALE * REWARD_SUCCESS_BONUS
            else:
                rewards[-1] = REWARD_SCALE * REWARD_DEADLOCK
        return Episode(instance=self.instance, steps=self.steps,
                       outcome=self.outcome or "deadlock",
                       makespan=self.makespan, log_probs=self.log_probs,
                       values=self.values, rewards=rewards,
                       entropies=self.entropies, work_total=self.W,
                       saturated=False)


def make_task(reward: str, roller, instance: str):
    return RawTauTask(roller, instance) if reward == "raw" else EpisodeTask(
        roller, instance)


def run_episode(policy, roller, instance: str, rng, greedy: bool = False,
                temperature: float = 1.0, reward: str = "raw"):
    """One episode, recording (M, R) before each decision."""
    task = make_task(reward, roller, instance)
    while task.running:
        peek = task.peek()
        if peek is None:
            break
        _fm, acts, _feats = peek
        state = encode_state(task.sim.M, task.sim.R, policy.m_scale,
                             policy.r_scale, policy.n_p, policy.n_tok)
        tid, prob, value, _ent = policy.act(state, acts, rng,
                                            temperature=temperature,
                                            greedy=greedy)
        idx = acts.index(int(tid))
        task.take(idx, prob=prob, value=value)
    return task.result()


def stats_of(eps) -> dict:
    ok = [e.makespan for e in eps
          if e.outcome == "completed" and e.makespan is not None]
    return {"n": len(eps),
            "n_valid": len(ok),
            "succ": (len(ok) / len(eps)) if eps else float("nan"),
            "ms_mean": float(np.mean(ok)) if ok else None,
            "ms_min": float(np.min(ok)) if ok else None,
            "ms_max": float(np.max(ok)) if ok else None,
            "ms_std": float(np.std(ok, ddof=1)) if len(ok) > 1 else None,
            "ret_mean": (float(np.mean([-float(sum(e.rewards)) for e in eps]))
                         if eps else None),
            "steps": int(sum(len(e.steps) for e in eps))}


def light_stats(recs) -> dict:
    n = len(recs)
    ok = [m for (o, m, _r) in recs if o == "completed" and m is not None]
    return {"n": n,
            "n_valid": len(ok),
            "succ": (len(ok) / n) if n else float("nan"),
            "ms_mean": float(np.mean(ok)) if ok else None,
            "ms_min": float(np.min(ok)) if ok else None,
            "ms_max": float(np.max(ok)) if ok else None,
            "ms_std": float(np.std(ok, ddof=1)) if len(ok) > 1 else None,
            "ret_mean": float(np.mean([r for (_o, _m, r) in recs])) if n else None}


def convergence(history, window: int, tol: float, succ_tol: float):
    if len(history) < window:
        return False, {"reason": "not enough iterations"}
    win = history[-window:]
    half = max(1, window // 2)
    a = [h["ret_mean"] for h in win[:half] if h.get("ret_mean") is not None]
    b = [h["ret_mean"] for h in win[half:] if h.get("ret_mean") is not None]
    if not a or not b:
        return False, {"reason": "no completed episodes in the window"}
    rel = abs(np.mean(b) - np.mean(a)) / max(1e-9, abs(np.mean(a)))
    sa = float(np.mean([h["succ"] for h in win[:half]]))
    sb = float(np.mean([h["succ"] for h in win[half:]]))
    ok = bool(rel <= tol and abs(sb - sa) <= succ_tol)
    return ok, {"rel_drift": float(rel), "succ_drift": float(sb - sa)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--algo", choices=("ppo", "dqn"), required=True)
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--episodes-per-iter", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=64)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--tol", type=float, default=0.005)
    ap.add_argument("--succ-tol", type=float, default=0.01)
    ap.add_argument("--eval-greedy", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--gamma", type=float, default=0.99,
                    help="discount; the textbook PPO/DQN value is 0.99")
    ap.add_argument("--returns", choices=("gae", "mc"), default="gae",
                    help="gae: bootstrapped GAE(lambda) advantages (textbook PPO); "
                         "mc: undiscounted Monte-Carlo returns (stronger variant, "
                         "pair with --gamma 1.0)")
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--dqn-variant", choices=("vanilla", "double"),
                    default="vanilla",
                    help="vanilla: r + gamma*max_a Q(s',a) with an MSE loss "
                         "(textbook DQN); double: Double DQN with a Huber loss")
    ap.add_argument("--huber", type=float, default=0.0,
                    help="beta of a smooth-L1 loss; 0 keeps the MSE loss")
    ap.add_argument("--reward", choices=("raw", "normalized"), default="raw",
                    help="raw: the per-step reward is exactly -tau, the firing "
                         "delay, and an episode returns -J; normalized: the "
                         "rescaled credit the loop uses internally")
    args = ap.parse_args(argv)

    import torch
    torch.set_num_threads(max(1, args.threads))
    device = ("cuda" if args.device == "auto" and torch.cuda.is_available()
              else args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    roller = Roller(args.instance)
    n_p = int(roller.pf.n_p)
    n_t = int(roller.pf.n_t)
    n_tok = int(np.asarray(roller.R0).size // max(1, n_p)) or 1
    max_tok = int(max(np.max(roller.M0), 1))
    m_scale, r_scale = state_scales(n_p, max_tok,
                                    np.asarray(roller.pf.op_times))
    n_in = n_p + n_p * n_tok

    cfg = RLStateConfig(seed=args.seed, hidden=args.hidden,
                        lr=(args.lr if args.lr > 0 else
                            (1e-3 if args.algo == "ppo" else 5e-4)),
                        batch=args.batch, gamma=args.gamma,
                        returns=args.returns, gae_lambda=args.gae_lambda,
                        double=(args.dqn_variant == "double"),
                        huber=args.huber)
    kw = {"m_scale": m_scale, "r_scale": r_scale, "n_p": n_p, "n_tok": n_tok}
    policy = make_policy(args.algo, n_in, n_t, cfg, device, **kw)
    # With the reference reward (scaled to O(1)) the critic needs no rescaling;
    # the normalised-reward mode keeps the work-total conditioning.
    policy.ret_scale = 1.0 if args.reward == "raw" else (
        float(work_total(roller)) or 1.0)
    print(f"[rls] {args.algo} {args.instance} state_dim={n_in} "
          f"(M:{n_p} + R:{n_p}x{n_tok}) device={device} "
          f"gamma={cfg.gamma} returns={cfg.returns if args.algo == 'ppo' else 'td'} "
          f"dqn={args.dqn_variant} huber={cfg.huber}", flush=True)

    t0 = time.time()
    t_sample = 0.0
    t_update = 0.0
    warm = [run_episode(policy, roller, args.instance, rng, reward=args.reward)
            for _ in range(args.warmup)]
    t_sample += time.time() - t0
    print(f"[rls] warmup {len(warm)} eps in {time.time() - t0:.1f}s "
          f"succ {stats_of(warm)['succ']:.3f} reward={args.reward}", flush=True)

    episodes = len(warm)
    all_rec = [(e.outcome, e.makespan, -float(sum(e.rewards))) for e in warm]
    history, best, it = [], None, 0
    best_episode, best_seconds = None, None
    n_valid = sum(1 for e in warm if e.outcome == "completed")
    n_deadlock = sum(1 for e in warm if e.outcome != "completed")
    dqn_updates = 0
    log = (out / "train_log.jsonl").open("w")
    anneal = max(1, int(args.episodes * cfg.eps_decay_frac))
    while episodes < args.episodes:
        it += 1
        t_it = time.time()
        n = min(args.episodes_per_iter, args.episodes - episodes)
        eps = [run_episode(policy, roller, args.instance, rng, reward=args.reward)
               for _ in range(n)]
        t_scan = time.time()
        episodes += len(eps)
        n_valid += sum(1 for e in eps if e.outcome == "completed")
        n_deadlock += sum(1 for e in eps if e.outcome != "completed")
        all_rec.extend((e.outcome, e.makespan, -float(sum(e.rewards))) for e in eps)
        if args.algo == "ppo":
            st = policy.update(eps)
            extra = {"entropy": float(st.get("entropy", float("nan"))),
                     "kl": float(st.get("kl", 0.0)),
                     "loss": float(st.get("value_loss", float("nan")))}
        else:
            policy.observe(eps)
            frac = min(1.0, episodes / anneal)
            if frac >= cfg.eps_decay_frac:
                policy.set_eps(cfg.eps_end)
            else:
                policy.set_eps(cfg.eps_start + (cfg.eps_end - cfg.eps_start)
                               * (frac / max(1e-9, cfg.eps_decay_frac)))
            st = policy.update(len(eps))
            dqn_updates = int(policy.updates_done)
            extra = {"entropy": float(policy.eps), "kl": 0.0,
                     "loss": float(st.get("dqn_loss", float("nan")))}
        t_update += time.time() - t_scan
        t_sample += t_scan - t_it
        s = stats_of(eps)
        base_episode = episodes - len(eps)
        for k, e in enumerate(eps):
            if e.outcome == "completed" and e.makespan is not None:
                if best is None or e.makespan < best:
                    best = e.makespan
                    best_episode = base_episode + k + 1
                    best_seconds = time.time() - t0
        rec = {"iter": it, "episodes": episodes, "succ": round(s["succ"], 4),
               "ms_mean": None if s["ms_mean"] is None else round(s["ms_mean"], 3),
               "ms_min": None if s["ms_min"] is None else round(s["ms_min"], 3),
               "ret_mean": None if s["ret_mean"] is None else round(s["ret_mean"], 5),
               "best": best, "steps": s["steps"],
               "entropy": round(extra["entropy"], 4), "kl": round(extra["kl"], 5),
               "loss": None if extra["loss"] != extra["loss"] else round(extra["loss"], 5),
               "secs": round(time.time() - t_it, 2), "device": device}
        history.append(rec)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[rls] it {it:3d} eps {episodes:5d} succ {rec['succ']:.3f} "
              f"J {rec['ms_mean']} best {best} ent/eps {rec['entropy']:.3f} "
              f"loss {rec['loss']} ({rec['secs']}s)", flush=True)
    log.close()

    conv, info = convergence(history, args.window, args.tol, args.succ_tol)
    tail_n = max(1, int(0.1 * len(all_rec)))
    greedy = [run_episode(policy, roller, args.instance, rng, greedy=True,
                          reward=args.reward)
              for _ in range(max(1, args.eval_greedy))]
    wall = time.time() - t0
    ms_all = [m for (o, m, _r) in all_rec if o == "completed" and m is not None]
    steps_all = int(sum(r.get("steps", 0) for r in history))
    # A run is called settled if the terminal policy stopped moving, which is the
    # plateau test used for the other baselines; the strict window test is kept
    # beside it because it fires earlier on a noisy run.
    plateau = None
    if len(history) >= 20:
        k = max(1, len(history) // 10)
        a = [h["ms_mean"] for h in history[-2 * k:-k] if h.get("ms_mean") is not None]
        b = [h["ms_mean"] for h in history[-k:] if h.get("ms_mean") is not None]
        if a and b:
            rel = abs(sum(b) / len(b) - sum(a) / len(a)) / max(1e-9, abs(sum(a) / len(a)))
            sa = sum(h["succ"] for h in history[-2 * k:-k]) / k
            sb = sum(h["succ"] for h in history[-k:]) / k
            plateau = bool(rel < 0.01 and abs(sb - sa) < 0.01)
    summary = {
        "instance": args.instance, "algo": args.algo, "device": device,
        "observation": {"kind": "raw_state(M,R)", "dim": n_in,
                        "marking": n_p, "remaining": [n_p, n_tok],
                        "m_scale": m_scale, "r_scale": r_scale,
                        "actions": "one output per transition, masked to enabled"},
        "critic_scale": policy.ret_scale,
        "algorithm": {"gamma": cfg.gamma,
                      "returns": cfg.returns,
                      "gae_lambda": cfg.gae_lambda,
                      "dqn_variant": args.dqn_variant,
                      "dqn_loss": ("huber" if cfg.huber > 0 else "mse"),
                      "huber_beta": cfg.huber},
        "reward": {"mode": args.reward,
                   "per_step": ("-tau, the firing delay of the chosen transition"
                                if args.reward == "raw" else
                                "-(tau)/norm, rescaled per episode"),
                   "episode_return": ("-0.01*J + 1.0 on completion, -5.0 on the "
                                      "terminal step of a deadlock"
                                      if args.reward == "raw"
                                      else "-min(J,J_ref)/J_ref"),
                   "reward_scale": REWARD_SCALE,
                   "reward_deadlock": REWARD_DEADLOCK,
                   "reward_success_bonus": REWARD_SUCCESS_BONUS},
        "episodes": episodes,
        "episodes_warmup": args.warmup,
        "valid_episodes": int(n_valid),
        "deadlock_episodes": int(n_deadlock),
        "valid_rate": round(n_valid / max(1, episodes), 4),
        "wall_minutes": round(wall / 60, 2),
        "wall_seconds": round(wall, 2),
        "sample_minutes": round(t_sample / 60, 2),
        "update_minutes": round(t_update / 60, 2),
        "seconds_per_episode": round(wall / max(1, episodes), 4),
        "steps_total": steps_all,
        "steps_per_second": (round(steps_all / wall, 1) if wall > 0 else None),
        "best_over_all": best,
        "best_episode_index": best_episode,
        "best_seconds": (round(best_seconds, 2) if best_seconds is not None
                         else None),
        "makespan_all_valid": {
            "n": len(ms_all),
            "mean": round(float(np.mean(ms_all)), 3) if ms_all else None,
            "min": round(float(np.min(ms_all)), 3) if ms_all else None,
            "max": round(float(np.max(ms_all)), 3) if ms_all else None,
            "std": round(float(np.std(ms_all)), 3) if ms_all else None,
        },
        "converged": bool(conv), "convergence": info, "plateau": plateau,
        "last10_episodes": tail_n, "last10": light_stats(all_rec[-tail_n:]),
        "last10_valid": sum(1 for (o, _m, _r) in all_rec[-tail_n:]
                            if o == "completed"),
        "terminal_window": {
            "name": "last10pct",
            "episodes": tail_n,
            "valid": int(sum(1 for (o, _m, _r) in all_rec[-tail_n:]
                             if o == "completed")),
            "mean": (light_stats(all_rec[-tail_n:]) or {}).get("ms_mean"),
            "min": (light_stats(all_rec[-tail_n:]) or {}).get("ms_min"),
            "max": (light_stats(all_rec[-tail_n:]) or {}).get("ms_max"),
            "std": (light_stats(all_rec[-tail_n:]) or {}).get("ms_std"),
        },
        "greedy": stats_of(greedy),
        "greedy_valid": sum(1 for e in greedy if e.outcome == "completed"),
        "dqn_updates": int(dqn_updates),
        "first_iter": history[0] if history else {},
        "last_iter": history[-1] if history else {},
        "config": {"lr": cfg.lr, "hidden": cfg.hidden, "seed": args.seed,
                   "episodes_per_iter": args.episodes_per_iter,
                   "temperature": args.temperature,
                   "epochs": cfg.epochs, "minibatch": cfg.minibatch,
                   "gamma": cfg.gamma, "clip": cfg.clip,
                   "batch": cfg.batch, "buffer": cfg.buffer},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[rls] done {args.instance} {args.algo}: best {best} "
          f"last10 {summary['last10']['ms_mean']} "
          f"greedy {summary['greedy']['ms_mean']} converged {conv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
