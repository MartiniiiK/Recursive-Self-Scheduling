#!/usr/bin/env python3
"""Train one learning baseline on one instance, with PPO or DQN.

The two algorithms share everything except the update rule, which is what makes
the comparison in the paper meaningful:

* the same episode loop (:func:`rsi.traj.run_episode`),
* the same candidate features (:mod:`rsi.features`, 12 interpretable columns),
* the same network (:class:`rsi.ppo.CandidatePolicy`, one score per candidate),
* the same reward (``-delta / norm``, telescoping to ``-J / norm``).

PPO reads the score as a logit and does clipped policy gradients; DQN reads it as
an action value and does epsilon-greedy Q-learning from a replay buffer.

Outputs, under ``--out``:

``train_log.jsonl``   one record per iteration: episodes, success rate, makespan
                      mean/min, loss, entropy or epsilon, wall time
``summary.json``      convergence verdict, best-over-budget, the last-10 % window
                      statistics, and the deterministic greedy evaluation
``policy.pt``         the trained network (kept out of the delivery package)

Usage::

    python tools/train_rl.py --instance ChenFig6_444 --algo dqn --episodes 5000 \
        --out runs/rl_baselines/ChenFig6_444/dqn --device cpu
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                                   # noqa: E402

from rsi.ppo import POLICY_FEATURES, PPOConfig, PPOPolicy              # noqa: E402
from rsi.dqn import DQNConfig, DQNPolicy                            # noqa: E402
from rsi.rollout import Roller                                      # noqa: E402
from rsi.traj import run_episode                                    # noqa: E402


def resolve_device(flag: str) -> str:
    import torch
    if flag == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return flag


def sample_episodes(policy, roller, rng, n: int, temperature: float,
                    greedy: bool = False):
    eps = []
    for _ in range(n):
        def choose(fm, acts, r, t, _p=policy):
            idx, prob, value, _ent = _p.act(fm, r, temperature=t,
                                            greedy=greedy)
            return idx, prob, value
        eps.append(run_episode(roller, choose, rng, roller.name,
                               temperature=temperature))
    return eps


def episode_stats(eps) -> dict:
    ok = [e.makespan for e in eps if e.outcome == "completed" and e.makespan is not None]
    return {
        "n": len(eps),
        "succ": (len(ok) / len(eps)) if eps else float("nan"),
        "ms_mean": float(np.mean(ok)) if ok else None,
        "ms_min": float(np.min(ok)) if ok else None,
        "ms_max": float(np.max(ok)) if ok else None,
        "ret_mean": float(np.mean([-float(sum(e.rewards)) for e in eps])) if eps else None,
        "steps": int(sum(len(e.steps) for e in eps)),
    }


def light_stats(records) -> dict:
    """The same statistics from ``(outcome, makespan, return)`` triples.

    Whole episodes are too heavy to keep for a 5000-episode run: each holds the
    feature matrix of every decision.  Only what the last-10 % window needs is
    retained.
    """
    n = len(records)
    ok = [m for (o, m, _r) in records if o == "completed" and m is not None]
    return {
        "n": n,
        "succ": (len(ok) / n) if n else float("nan"),
        "ms_mean": float(np.mean(ok)) if ok else None,
        "ms_min": float(np.min(ok)) if ok else None,
        "ms_max": float(np.max(ok)) if ok else None,
        "ret_mean": float(np.mean([r for (_o, _m, r) in records])) if n else None,
    }


def convergence(history, window: int, tol: float, succ_tol: float) -> tuple[bool, dict]:
    """Same rule the PPO baseline already used: window halves must agree."""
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
    return ok, {"rel_drift": float(rel), "succ_drift": float(sb - sa),
                "tol": tol, "succ_tol": succ_tol}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--algo", choices=("ppo", "dqn"), required=True)
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--episodes-per-iter", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu",
                    help="cpu | cuda | auto; many runs in parallel should stay on cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=64)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--tol", type=float, default=0.005)
    ap.add_argument("--succ-tol", type=float, default=0.01)
    ap.add_argument("--eval-greedy", type=int, default=4,
                    help="deterministic rollouts of the final policy")
    ap.add_argument("--batch", type=int, default=64, help="dqn replay batch")
    ap.add_argument("--train-every", type=int, default=1,
                    help="dqn gradient steps per collected episode")
    ap.add_argument("--buffer", type=int, default=50_000)
    args = ap.parse_args(argv)

    import torch
    torch.set_num_threads(max(1, int(args.threads)))
    device = resolve_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    roller = Roller(args.instance)
    if args.algo == "ppo":
        cfg = PPOConfig(seed=args.seed, hidden=args.hidden,
                        lr=args.lr if args.lr > 0 else 1.5e-3)
        policy = PPOPolicy(cfg=cfg, device=device)
    else:
        cfg = DQNConfig(seed=args.seed, hidden=args.hidden,
                        lr=args.lr if args.lr > 0 else 5e-4,
                        batch=args.batch, buffer=args.buffer)
        policy = DQNPolicy(n_feat=len(POLICY_FEATURES), cfg=cfg, device=device)

    print(f"[rl] {args.algo} {args.instance} device={device} "
          f"episodes={args.episodes}", flush=True)

    t0 = time.time()
    warm = sample_episodes(policy, roller, rng, args.warmup, args.temperature)
    policy.fit_scaler([s["_feat"] for e in warm for s in e.steps])
    print(f"[rl] warmup {len(warm)} eps in {time.time() - t0:.1f}s "
          f"succ {episode_stats(warm)['succ']:.3f}", flush=True)

    episodes = len(warm)
    all_rec = [(e.outcome, e.makespan, -float(sum(e.rewards))) for e in warm]
    history = []
    log = (out / "train_log.jsonl").open("w")
    best = None
    it = 0
    anneal_total = max(1, int(args.episodes * cfg_eps_decay(args)))
    while episodes < args.episodes:
        it += 1
        t_it = time.time()
        n = min(args.episodes_per_iter, args.episodes - episodes)
        eps = sample_episodes(policy, roller, rng, n, args.temperature)
        episodes += len(eps)
        all_rec.extend((e.outcome, e.makespan, -float(sum(e.rewards))) for e in eps)
        if args.algo == "ppo":
            stats = policy.update(eps)
            extra = {"entropy": float(stats.get("entropy", float("nan"))),
                     "kl": float(stats.get("kl", 0.0)),
                     "loss": float(stats.get("value_loss", 0.0))}
        else:
            policy.observe(eps)
            frac = min(1.0, episodes / anneal_total)
            policy.set_eps(cfg_eps(cfg, frac))
            stats = policy.update(args.train_every * len(eps))
            extra = {"entropy": float(policy.eps),
                     "kl": 0.0,
                     "loss": float(stats.get("dqn_loss", float("nan")))}
        st = episode_stats(eps)
        for e in eps:
            if e.outcome == "completed" and e.makespan is not None:
                best = e.makespan if best is None else min(best, e.makespan)
        rec = {"iter": it, "episodes": episodes, "succ": round(st["succ"], 4),
               "ms_mean": None if st["ms_mean"] is None else round(st["ms_mean"], 3),
               "ms_min": None if st["ms_min"] is None else round(st["ms_min"], 3),
               "ret_mean": None if st["ret_mean"] is None else round(st["ret_mean"], 5),
               "best": best, "steps": st["steps"],
               "entropy": round(extra["entropy"], 4),
               "kl": round(extra["kl"], 5),
               "loss": None if extra["loss"] != extra["loss"] else round(extra["loss"], 5),
               "secs": round(time.time() - t_it, 2), "device": device}
        history.append(rec)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[rl] it {it:3d} eps {episodes:5d} succ {rec['succ']:.3f} "
              f"J {rec['ms_mean']} best {best} ent/eps {rec['entropy']:.3f} "
              f"loss {rec['loss']} ({rec['secs']}s)", flush=True)
    log.close()

    conv, conv_info = convergence(history, args.window, args.tol, args.succ_tol)
    tail_n = max(1, int(0.1 * len(all_rec)))
    tail = all_rec[-tail_n:]
    greedy = sample_episodes(policy, roller, rng, max(1, args.eval_greedy),
                             args.temperature, greedy=True)
    summary = {
        "instance": args.instance,
        "algo": args.algo,
        "device": device,
        "episodes": episodes,
        "wall_minutes": round((time.time() - t0) / 60, 2),
        "best_over_all": best,
        "converged": bool(conv),
        "convergence": conv_info,
        "last10_episodes": tail_n,
        "last10": light_stats(tail),
        "greedy": episode_stats(greedy),
        "first_iter": history[0] if history else {},
        "last_iter": history[-1] if history else {},
        "config": {"lr": cfg.lr, "hidden": cfg.hidden, "seed": args.seed,
                   "episodes_per_iter": args.episodes_per_iter,
                   "temperature": args.temperature},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    try:
        policy.save(str(out / "policy.pt"), extra={"summary": summary})
    except Exception as exc:                                        # noqa: BLE001
        print(f"[rl] warning: could not save the policy: {exc}", flush=True)
    print(f"[rl] done {args.instance} {args.algo}: best {best} "
          f"last10 mean {summary['last10']['ms_mean']} "
          f"greedy {summary['greedy']['ms_mean']} converged {conv}", flush=True)
    return 0


def cfg_eps_decay(args) -> float:
    return float(args.episodes) * 0.6


def cfg_eps(cfg: DQNConfig, frac: float) -> float:
    if frac >= cfg.eps_decay_frac:
        return cfg.eps_end
    span = max(1e-9, cfg.eps_decay_frac)
    return cfg.eps_start + (cfg.eps_end - cfg.eps_start) * (frac / span)


if __name__ == "__main__":
    raise SystemExit(main())
