"""Round-level driver for the whole comparison.

One round is: evaluate the current policy, let the Agent propose (from scratch and
by editing), admit what it produced into the library, and optionally retrain the
PPO base on the enlarged pool.  Arms differ only in which of those steps are
switched on, so any difference between them is attributable to the mechanism being
tested rather than to a different training budget.

Arms
----
A1  ppo_only        the policy and its own samples; no library, no Agent
A2  lib_frozen      Agent + library, but neither the library nor the policy grows
A3  lib_policy      library fixed, policy retrained on Agent successes
A4  full            Agent + library + retraining + expansion
A5  success_only    A4 with failure records never admitted
A6  flat            A4 with the family tier collapsed into one bucket
A7  raw_retrieval   A4 retrieving whole trajectories instead of suffixes

All arms share one initial library and one PPO checkpoint, and are evaluated on the
same held-out instances with the same number of samples.

Run:  python tools/run_full.py --arms A1,A4 --rounds 4
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass, field

# The simulator's ``core`` module initialises CUDA on import.  vLLM then starts its
# engine core in a subprocess, and a forked child cannot re-initialise CUDA
# ("Cannot re-initialize CUDA in forked subprocess").  Starting every child with
# spawn keeps the engine process clean of the parent's CUDA context.
if mp.get_start_method(allow_none=True) != "spawn":
    mp.set_start_method("spawn", force=True)
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")
sys.path.insert(0, "/home/kyle/RSS")

import numpy as np  # noqa: E402

from rsi.families import signature_of  # noqa: E402
from rsi.library import (FAILURE, FULL, LibraryConfig, TrajectoryLibrary,  # noqa: E402
                         family_map)
from rsi.ppo import PPOConfig, PPOPolicy  # noqa: E402
from rsi.propose import Walk, plan_edits_batch, run_walks  # noqa: E402
from rsi.rollout import Roller  # noqa: E402
from rsi.traj import EpisodeTask, run_episode, verify  # noqa: E402

ROOT = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles"


# ----------------------------------------------------------------------- arms
@dataclass
class ArmSpec:
    name: str
    use_library: bool = True
    use_agent: bool = True
    expand: bool = True
    retrain: bool = True
    admit_failures: bool = True
    flat: bool = False
    retrieval_kind: str = "fragment"


ARMS = {
    "A1": ArmSpec("A1_ppo_only", use_library=False, use_agent=False, expand=False,
                  retrain=False),
    "A2": ArmSpec("A2_lib_frozen", expand=False, retrain=False),
    "A3": ArmSpec("A3_lib_policy", expand=False, retrain=True),
    "A4": ArmSpec("A4_full"),
    "A5": ArmSpec("A5_success_only", admit_failures=False),
    "A6": ArmSpec("A6_flat", flat=True),
    "A7": ArmSpec("A7_raw_retrieval", retrieval_kind=FULL),
}


def list_instances():
    names = [os.path.basename(f)[:-len("_init.txt")]
             for f in glob.glob(os.path.join(ROOT, "*_init.txt"))]
    return sorted(names)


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


def sample_pool(policy, instances, per_instance, cache, rng, temperature=1.0):
    eps = []
    for n in instances:
        for _ in range(per_instance):
            eps.append(run_episode(cache.get(n), ppo_choose(policy, temperature),
                                   rng, n))
    return eps


def evaluate(policy, instances, cache, rng, n_sample=8):
    """Best-of-n and greedy makespan per instance, plus success over n samples."""
    out = {}
    for n in instances:
        roller = cache.get(n)
        ms = []
        succ = 0
        for _ in range(n_sample):
            ep = run_episode(roller, ppo_choose(policy, 1.0), rng, n)
            if ep.outcome == "completed":
                succ += 1
                ms.append(ep.makespan)
        g = run_episode(roller, lambda fm, a, r, t: (
            lambda o: (o[0], o[1], o[2]))(policy.act(fm, r, greedy=True)), rng, n)
        out[n] = {"best_of_k": min(ms) if ms else None,
                  "greedy": g.makespan, "succ": succ / n_sample,
                  "mean_ms": float(np.mean(ms)) if ms else None}
    return out


def summarise_eval(ev):
    rows = [v for v in ev.values()]
    done = [v["best_of_k"] for v in rows if v["best_of_k"] is not None]
    return {"instances": len(rows),
            "success_rate": float(np.mean([v["succ"] for v in rows])),
            "solved": len(done),
            "mean_best_of_k": float(np.mean(done)) if done else None}


# ------------------------------------------------------------------ main loop
def run_arm(spec: ArmSpec, seed_lib: TrajectoryLibrary, base_policy_path: str,
            train, heldout, cache, rng, llm, rounds: int, ppo_per_instance: int,
            gen_per_instance: int, edit_anchors: int, out_root: str,
            temperature: float = 0.9):
    arm_dir = os.path.join(out_root, spec.name)
    os.makedirs(arm_dir, exist_ok=True)

    lib = seed_lib.clone()
    if spec.flat:                       # collapse the family tier into one bucket
        lib.family_of = {k: "F0" for k in lib.family_of}
    lib.cfg.admit_failures = spec.admit_failures
    lib.cfg.retrieval_kind = spec.retrieval_kind

    policy = PPOPolicy(cfg=PPOConfig(seed=0))
    policy.load(base_policy_path)

    log = open(os.path.join(arm_dir, "rounds.jsonl"), "w")
    history = []

    for rnd in range(rounds):
        t0 = time.time()
        lib.round = rnd
        rec = {"arm": spec.name, "round": rnd}

        # ---- 1. measure the current policy before any update this round
        ev = evaluate(policy, heldout, cache, rng, n_sample=8)
        rec["eval_pre"] = summarise_eval(ev)
        rec["eval_pre_detail"] = ev

        # ---- 2. the pool this round (always collected: it is the PPO baseline)
        pool = sample_pool(policy, train, ppo_per_instance, cache, rng)
        rec["ppo_pool"] = {"n": len(pool),
                           "succ": float(np.mean([e.outcome == "completed" for e in pool]))}

        # ---- 3. Agent proposals
        agent_results = []
        n_calls = 0
        edit_pairs = []          # (proposed, applied, J0, J1, calls)
        if spec.use_agent:
            # (a) from scratch
            walks = []
            for n in train:
                for _ in range(gen_per_instance):
                    task = EpisodeTask(cache.get(n), n)
                    walks.append(Walk(task=task, lib=lib, instance=n,
                                      source="agent_generate",
                                      use_library=spec.use_library))
            res = run_walks(walks, llm, temperature=temperature, max_tokens=24)
            n_calls += sum(r["calls"] for r in res)
            agent_results += res

            # (b) edit an existing elite solution
            anchors = []
            for n in train:
                cands = [e for e in lib.family_entries(lib.family(n), FULL)
                         if e.tier == "elite" and e.instance == n]
                if not cands:
                    cands = [e for e in lib.family_entries(lib.family(n), FULL)]
                if cands:
                    anchors.append((n, min(cands, key=lambda e: e.makespan or 1e18)))
            anchors = anchors[:edit_anchors]
            if anchors:
                plans = plan_edits_batch(anchors, lib, llm, temperature=temperature)
                n_calls += len(anchors)
                ewalks = []
                for (n, anchor), plan in zip(anchors, plans):
                    if not plan:              # Agent judged no edit worthwhile
                        edit_pairs.append({"instance": n, "proposed": 0, "applied": 0,
                                           "J0": anchor.makespan, "J1": anchor.makespan,
                                           "calls": 1})
                        continue
                    task = EpisodeTask(cache.get(n), n)
                    ewalks.append(Walk(task=task, lib=lib, instance=n, anchor=anchor,
                                       edits=plan, source="agent_edit",
                                       use_library=spec.use_library))
                eres = run_walks(ewalks, llm, temperature=temperature, max_tokens=24)
                n_calls += sum(r["calls"] for r in eres)
                for r in eres:
                    edit_pairs.append({"instance": r["episode"].instance,
                                       "proposed": r["proposed_edits"],
                                       "applied": r["applied_edits"],
                                       "J0": r["anchor"].makespan,
                                       "J1": r["episode"].makespan,
                                       "calls": r["calls"] + 1})
                agent_results += eres

            rec["agent"] = {
                "n_trajectories": len(agent_results),
                "succ": float(np.mean([r["episode"].outcome == "completed"
                                       for r in agent_results])) if agent_results else None,
                "invalid": sum(1 for r in agent_results if r["status"] == "invalid"),
                "record_problems": sum(1 for r in agent_results if r["problems"]),
                "llm_calls": n_calls,
            }
            if edit_pairs:
                improved = [p for p in edit_pairs
                            if p["J1"] is not None and p["J0"] is not None
                            and p["J1"] < p["J0"]]
                rec["edit"] = {
                    "n": len(edit_pairs),
                    "proposed_mean": float(np.mean([p["proposed"] for p in edit_pairs])),
                    "proposed_hist": {str(k): sum(1 for p in edit_pairs if p["proposed"] == k)
                                      for k in sorted({p["proposed"] for p in edit_pairs})},
                    "applied_mean": float(np.mean([p["applied"] for p in edit_pairs])),
                    "improved": len(improved),
                    "improve_rate": len(improved) / len(edit_pairs),
                    "mean_gain": float(np.mean([p["J0"] - p["J1"] for p in improved]))
                    if improved else None,
                    "calls": int(sum(p["calls"] for p in edit_pairs)),
                }

        # ---- 4. library update
        if spec.expand:
            left = {f: {FULL: lib.cfg.max_new_full,
                        "fragment": lib.cfg.max_new_fragment,
                        FAILURE: lib.cfg.max_new_failure}
                    for f in set(lib.family_of.values())}
            admitted = 0
            for r in agent_results:
                if r["problems"]:
                    continue
                f = lib.family(r["episode"].instance)
                got = lib.add_episode(r["episode"], rnd, r["source"], budget=left[f])
                for g in got:
                    left[f][g.kind] -= 1
                admitted += len(got)
            rec["library_admitted"] = admitted
        rec["library"] = lib.stats()

        # ---- 5. policy retraining
        if spec.retrain:
            # Two different data sources, two different objectives: the PPO pool is
            # on-policy and goes through the clipped policy gradient; Agent
            # trajectories come from another decision maker and are distilled by
            # weighted imitation.  Mixing them into one policy gradient would use
            # importance ratios that are wrong by construction.
            extra = [r["episode"] for r in agent_results
                     if not r["problems"] and r["episode"].outcome == "completed"]
            stats = policy.update(pool)
            rec["policy_update"] = {"n_ppo_episodes": len(pool),
                                    "kl": round(float(stats.get("kl", 0.0)), 5),
                                    "entropy": round(float(stats.get("entropy", 0.0)), 4)}
            if extra:
                bstats = policy.bc_update(extra)
                rec["policy_update"]["n_agent_distilled"] = len(extra)
                rec["policy_update"]["bc_loss"] = round(float(bstats.get("bc_loss", 0.0)), 4)
                rec["policy_update"]["bc_acc"] = round(float(bstats.get("bc_acc", 0.0)), 4)
            ev2 = evaluate(policy, heldout, cache, rng, n_sample=8)
            rec["eval_post"] = summarise_eval(ev2)
            rec["eval_post_detail"] = ev2

        rec["secs"] = round(time.time() - t0, 1)
        history.append(rec)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[{spec.name}] round {rnd}: eval_pre={rec['eval_pre']} "
              f"agent={rec.get('agent')} lib={rec['library']['total']} "
              f"({rec['secs']}s)", flush=True)

        lib.snapshot(os.path.join(arm_dir, f"library_step{rnd}.json"))
        policy.save(os.path.join(arm_dir, f"policy_step{rnd}.pt"))

    log.close()
    with open(os.path.join(arm_dir, "history.json"), "w") as fh:
        json.dump(history, fh, indent=2)
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A1,A4")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--out", default="runs/full")
    ap.add_argument("--ppo-ckpt", default="runs/ppo_base/ppo_final.pt")
    ap.add_argument("--seed-episodes", type=int, default=12,
                    help="PPO episodes per instance used to seed the shared library")
    ap.add_argument("--ppo-per-instance", type=int, default=4)
    ap.add_argument("--gen-per-instance", type=int, default=1)
    ap.add_argument("--edit-anchors", type=int, default=12)
    ap.add_argument("--heldout", type=int, default=6)
    ap.add_argument("--train-limit", type=int, default=0,
                    help="cap the number of training instances (smoke runs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm", default="/home/kyle/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--no-llm", action="store_true",
                    help="dry run that skips every Agent call")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    names = list_instances()

    # Build the engine before the simulator is exercised further, so the vLLM
    # subprocess never inherits a half-initialised CUDA context.
    llm = None
    if not args.no_llm:
        from rsi.llm import QwenBatch
        llm = QwenBatch(args.llm)
        print("llm ready", flush=True)

    # identical split to the PPO training run
    idx = np.random.default_rng(0).permutation(len(names))
    held = sorted(names[i] for i in idx[:args.heldout])
    train = sorted(names[i] for i in idx[args.heldout:])
    if args.train_limit:
        train = train[:args.train_limit]
    print(f"train {len(train)} heldout {len(held)}", flush=True)

    cache = Cache()
    sigs = {}
    for n in names:
        sigs[n] = signature_of(cache.get(n).pf)
    fam = family_map(sigs, k=5, seed=0)

    # ---- shared seed library, built once and cloned into every arm
    seed_path = os.path.join(args.out, "seed_library.json")
    if os.path.exists(seed_path):
        seed_lib = TrajectoryLibrary.load(seed_path)
        print(f"seed library loaded: {len(seed_lib.entries)} entries", flush=True)
    else:
        policy = PPOPolicy(cfg=PPOConfig(seed=0))
        policy.load(args.ppo_ckpt)
        seed_lib = TrajectoryLibrary(cfg=LibraryConfig(), family_of=fam,
                                     state_scaler=policy.scaler)
        eps = sample_pool(policy, train, args.seed_episodes, cache, rng)
        left = {f: {FULL: 10 ** 6, "fragment": 10 ** 6, FAILURE: 10 ** 6}
                for f in set(fam.values())}
        for e in eps:
            f = seed_lib.family(e.instance)
            got = seed_lib.add_episode(e, 0, "ppo_seed", budget=left[f])
            for g in got:
                left[f][g.kind] -= 1
        seed_lib.snapshot(seed_path)
        print(f"seed library built from {len(eps)} episodes: "
              f"{len(seed_lib.entries)} entries", flush=True)

    for key in args.arms.split(","):
        key = key.strip().upper()
        if key not in ARMS:
            print(f"skip unknown arm {key}")
            continue
        spec = ARMS[key]
        if args.no_llm:
            spec.use_agent = False
        run_arm(spec, seed_lib, args.ppo_ckpt, train, held, cache, rng, llm,
                rounds=args.rounds, ppo_per_instance=args.ppo_per_instance,
                gen_per_instance=args.gen_per_instance,
                edit_anchors=args.edit_anchors, out_root=args.out)


if __name__ == "__main__":
    main()
