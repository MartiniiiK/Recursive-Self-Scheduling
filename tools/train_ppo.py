"""Train the PPO base policy to convergence and save the sampling pool.

Why convergence is checked rather than assumed
----------------------------------------------
The trajectory library is built from the episodes this policy samples.  A policy
that has not converged samples near-uniformly, so the pool contains few competent
schedules and the library has almost nothing worth retrieving.  A policy that has
run far too long collapses, so the pool contains near-duplicates of one path and
the library has no diversity.  Both failure modes are invisible from the loss, so
the stopping rule watches the two quantities the library actually consumes:
how often an episode completes, and how good the completed ones are.

Stopping rule (all must hold, evaluated on a trailing window):
  * at least ``--min-episodes`` episodes have been collected;
  * the relative change of the windowed mean normalised makespan is below
    ``--tol`` between the first and second half of the window;
  * the success rate moved by less than ``--succ-tol`` over the same halves;
  * entropy has stopped falling, i.e. it is not still collapsing.
A hard cap of ``--max-iters`` iterations prevents an infinite run.

Normalised makespan ``J / W`` is the right convergence signal because raw makespan
is not comparable across instances: ``W`` is the instance's total processing work,
so ``J / W`` is a machine-count-like efficiency ratio in roughly ``[1, 3]``.

Outputs (under ``--out``):
  ppo_final.pt          weights + feature scaler
  train_log.jsonl       one record per iteration
  pool_elite.json       full records of the best episodes, for inspection
  summary.json          convergence verdict and pool statistics
"""

from __future__ import annotations

import argparse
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
from rsi.traj import run_episode, to_json, verify  # noqa: E402

ROOT = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles"
STRUCTURAL_HOLDOUT = 6      # families are small, so hold out instances not families
# Charged to a deadlocked episode in the censored objective.  Any value above the
# worst achievable J/W keeps the ordering right while giving the metric a finite
# mean, so convergence cannot be faked by dropping failures.
DEADLOCK_RATIO = 3.0


def list_instances():
    names = [os.path.basename(f)[:-len("_init.txt")]
             for f in glob.glob(os.path.join(ROOT, "*_init.txt"))]
    return sorted(names)


def split_instances(names, n_heldout=STRUCTURAL_HOLDOUT, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(names))
    held = sorted(names[i] for i in idx[:n_heldout])
    train = sorted(names[i] for i in idx[n_heldout:])
    return train, held


class RollerCache:
    def __init__(self):
        self.cache = {}

    def get(self, name):
        if name not in self.cache:
            self.cache[name] = Roller(name)
        return self.cache[name]


def fmt(x):
    return "deadlock" if x is None else f"{x:.1f}"


def evaluate(policy, instances, cache, rng, n_sample: int = 8):
    """Held-out check: greedy, best-of-n sampling, and the best reference rule.

    Reported side by side because a policy that samples worse schedules than a
    one-line priority rule has learned nothing worth retrieving, and the library
    would then be filled with noise rather than with reusable structure.
    """
    from rsi.agent import rollout_rule, rule_programs
    progs = rule_programs()
    out = {}
    for name in instances:
        roller = cache.get(name)

        def greedy(fm, acts, r, t, _p=policy):
            idx, prob, value, _e = _p.act(fm, r, greedy=True)
            return idx, prob, value

        g = run_episode(roller, greedy, rng, name).makespan

        best = None
        for _ in range(n_sample):
            def smp(fm, acts, r, t, _p=policy):
                idx, prob, value, _e = _p.act(fm, r, temperature=1.0)
                return idx, prob, value
            ms = run_episode(roller, smp, rng, name).makespan
            if ms is not None and (best is None or ms < best):
                best = ms

        rules = []
        for _, p in progs.items():
            ms, _ = rollout_rule(roller, p)
            if ms is not None and ms < 1e9:
                rules.append(ms)
        out[name] = {"greedy": g, "best_of_8": best,
                     "best_rule": min(rules) if rules else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/ppo_base")
    ap.add_argument("--min-episodes", type=int, default=3000)
    ap.add_argument("--max-iters", type=int, default=200)
    ap.add_argument("--episodes-per-iter", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--entropy-coef", type=float, default=0.02)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--tol", type=float, default=0.005)
    ap.add_argument("--succ-tol", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup-episodes", type=int, default=256)
    ap.add_argument("--keep-elite", type=int, default=300)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    names = list_instances()
    train, held = split_instances(names, seed=args.seed)
    print(f"train {len(train)} / heldout {len(held)} instances", flush=True)
    print(f"heldout: {held}", flush=True)

    cache = RollerCache()
    policy = PPOPolicy(cfg=PPOConfig(seed=args.seed, lr=args.lr,
                                    epochs=args.epochs,
                                    entropy_coef=args.entropy_coef))

    def sample(instances, n, temperature):
        """Sample n episodes spread round-robin over ``instances``."""
        eps = []
        for i in range(n):
            name = instances[i % len(instances)]
            roller = cache.get(name)
            def choose(fm, acts, r, t, _p=policy):
                idx, prob, value, _ent = _p.act(fm, r, temperature=t)
                return idx, prob, value
            eps.append(run_episode(roller, choose, rng, name, temperature=temperature))
        return eps

    # ---- warm-up: fit the feature scaler on the untrained sampler
    t0 = time.time()
    warm = sample(train, args.warmup_episodes, args.temperature)
    policy.fit_scaler([rec["_feat"] for ep in warm for rec in ep.steps])
    print(f"warm-up {len(warm)} episodes in {time.time() - t0:.1f}s, "
          f"success {sum(e.outcome == 'completed' for e in warm) / len(warm):.3f}",
          flush=True)

    log_path = os.path.join(args.out, "train_log.jsonl")
    log = open(log_path, "a")

    episodes = len(warm)
    history = []
    best_seen = {}           # instance -> (makespan, Episode), best so far
    converged = False
    it = 0

    while it < args.max_iters:
        it += 1
        t0 = time.time()
        eps = sample(train, args.episodes_per_iter, args.temperature)
        episodes += len(eps)
        stats = policy.update(eps)

        ratios = [e.makespan / e.work_total for e in eps if e.outcome == "completed"]
        succ = sum(1 for e in eps if e.outcome == "completed") / len(eps)
        bad = sum(1 for e in eps if verify(e))
        # Censored objective: report the negative episode return, which is on the same
        # scale for every instance now that the reward is normalised by W * bonus.  A
        # deadlock is strictly worse than any completion, so this cannot be gamed by
        # dropping failures from the average -- unlike the old fixed 3.0 constant,
        # which rated a slow completion worse than a deadlock (measured J/W up to 7.18).
        censored = [-float(sum(e.rewards)) for e in eps]
        for e in eps:
            if e.outcome != "completed":
                continue
            cur = best_seen.get(e.instance)
            if cur is None or e.makespan < cur[0]:
                best_seen[e.instance] = (e.makespan, e)

        mean_ratio = float(np.mean(ratios)) if ratios else float("nan")
        mean_cens = float(np.mean(censored)) if censored else float("nan")
        entropy = stats.get("entropy", float("nan"))
        rec = {"iter": it, "episodes": episodes, "succ": round(succ, 4),
               "mean_ratio": round(mean_ratio, 4),
               "mean_censored": round(mean_cens, 4),
               "n_ratio": len(ratios), "entropy": round(float(entropy), 4),
               "kl": round(float(stats.get("kl", 0.0)), 5),
               "value_loss": round(float(stats.get("value_loss", 0.0)), 4),
               "invalid_records": bad,
               "secs": round(time.time() - t0, 2)}
        history.append(rec)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"it {it:3d} eps {episodes:5d} succ {succ:.3f} "
              f"J/W {mean_ratio:.4f} cens {mean_cens:.4f} ent {entropy:.3f} "
              f"kl {rec['kl']:+.4f} vl {rec['value_loss']:.3f} ({rec['secs']}s)",
              flush=True)

        # ---- convergence check on the trailing window
        if episodes >= args.min_episodes and len(history) >= args.window:
            win = history[-args.window:]
            half = args.window // 2
            a = [h["mean_censored"] for h in win[:half] if not np.isnan(h["mean_censored"])]
            b = [h["mean_censored"] for h in win[half:] if not np.isnan(h["mean_censored"])]
            sa = np.mean([h["succ"] for h in win[:half]])
            sb = np.mean([h["succ"] for h in win[half:]])
            ea = np.mean([h["entropy"] for h in win[:half]])
            eb = np.mean([h["entropy"] for h in win[half:]])
            if a and b:
                rel = abs(np.mean(b) - np.mean(a)) / max(abs(np.mean(a)), 1e-9)
                flat = rel < args.tol
                stable = abs(sb - sa) < args.succ_tol
                ent_ok = eb >= ea - 0.02        # not still collapsing
                if flat and stable and ent_ok:
                    converged = True
                    print(f"CONVERGED at iter {it}: d(J/W)={rel:.4f} "
                          f"d(succ)={sb - sa:+.4f} d(ent)={eb - ea:+.4f}", flush=True)
                    break

    log.close()
    policy.save(os.path.join(args.out, "ppo_final.pt"),
                extra={"episodes": episodes, "iters": it, "converged": converged,
                       "train_instances": train, "heldout": held})

    # ---- persist the best episode per instance for inspection
    elite = {n: to_json(v[1], extra={"source": "ppo_base", "ratio": v[0] / v[1].work_total})
             for n, v in best_seen.items()}
    with open(os.path.join(args.out, "pool_elite.json"), "w") as fh:
        json.dump(elite, fh)

    ratios_all = [v[0] / v[1].work_total for v in best_seen.values()]
    eval_report = evaluate(policy, held, cache, rng, n_sample=8)
    print("\n[heldout evaluation] instance  ppo_greedy  ppo_best_of_8  best_rule",
          flush=True)
    for n, d in eval_report.items():
        print(f"  {n:24s} {fmt(d['greedy']):>10s} {fmt(d['best_of_8']):>13s} "
              f"{fmt(d['best_rule']):>10s}", flush=True)
    verdict = {
        "converged": converged,
        "episodes": episodes,
        "iterations": it,
        "final_succ": history[-1]["succ"] if history else None,
        "final_mean_ratio": history[-1]["mean_ratio"] if history else None,
        "final_mean_censored": history[-1]["mean_censored"] if history else None,
        "best_per_instance_mean_ratio": float(np.mean(ratios_all)) if ratios_all else None,
        "n_instances_reached": len(best_seen),
        "invalid_records_total": sum(h["invalid_records"] for h in history),
        "train_instances": train,
        "heldout": held,
        "heldout_eval": eval_report,
        "history_tail": history[-args.window:],
    }
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(verdict, fh, indent=2)
    print(json.dumps({k: v for k, v in verdict.items() if k != "history_tail"},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
