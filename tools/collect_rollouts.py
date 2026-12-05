"""Collect experience from the trained RL scheduler, with the full feasible set at every step.

Where the experience comes from
------------------------------
The initial pool of successful and failed episodes must come from the *trained reinforcement
learning scheduler* interacting with the environment, sampled from its action distribution.
A PDR rule cannot be the source: every PDR is a deterministic function of the state, so
running it a hundred times yields the same schedule a hundred times and there is nothing to
learn from the repetition.  A stochastic policy, by contrast, gives a different schedule on
every episode, and some of them will deadlock, which is exactly the mixture of successes and
failures the library needs.

What is recorded at every step
------------------------------
Not just the chain ``s -> a -> s'``.  At each decision point the record carries

  * the state: the marking, the remaining processing times, the clock, the work done so far;
  * the **entire feasible action set**, each candidate with all twelve decision-time
    features, so a reader can see what was available and on what grounds one of them was
    picked;
  * which action was actually taken, its index inside that set, and the probability the policy
    assigned to each candidate;
  * the state the action led to, which is the next record, so the chain is explicit.

A failed episode keeps exactly the same records.  The additional information is where it
failed: the decision after which no transition was enabled, how much work was done by then,
and what the feasible set looked like there.  That is the evidence a later step distils into a
lesson of the form "why it failed and what should have been done".

Deadlocked episodes are evidence, never solutions.  This module only collects and summarises;
it never returns a schedule as a candidate answer.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Dict, List, Optional

sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")
sys.path.insert(0, "/home/kyle/RSS")

import numpy as np  # noqa: E402

from core import Sim, make_agent, nn_logits  # noqa: E402

from rsi.features import FEATURE_NAMES, PNFeatures  # noqa: E402

ROOT = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles"

INTERESTING = ("t_op", "t_cp", "t_ops", "t_jobrem", "t_delta", "t_slack", "t_newly",
               "t_block", "t_conflict", "t_queued")


def instances_with_policy() -> List[str]:
    return []


def marking_of(sim) -> List[List[int]]:
    m = np.asarray(sim.M).ravel()
    return [[int(p), int(v)] for p, v in enumerate(m) if v]


def collect(name: str, n_episodes: int, temperature: float, seed: int,
            max_steps: int = 4000) -> dict:
    agent = make_agent(name)
    pf = PNFeatures(Sim(name).pn)
    rng = np.random.default_rng(seed)

    episodes = []
    for ep in range(n_episodes):
        sim = Sim(name)
        ctx: Dict[str, object] = {"fifo_first": {}, "tick": 0,
                                  "fired_work": np.zeros(pf.n_jobs, dtype=np.float64)}
        records: List[dict] = []
        done = False
        info: dict = {}
        steps = 0
        work_total = float(pf.job_work.sum())

        while not done and steps < max_steps:
            obs, am = sim.obs()
            logits, value = nn_logits(agent, obs, am)
            acts, feats = pf.candidate_features(sim.M, sim.R, am, logits, ctx)
            if not acts:
                break
            ctx["tick"] = int(ctx["tick"]) + 1
            fifo = ctx["fifo_first"]
            for t in acts:
                fifo.setdefault(t, int(ctx["tick"]))

            # sample from the trained policy's distribution over the enabled candidates
            z = np.asarray([float(logits[int(t)]) for t in acts], dtype=np.float64)
            z = z / max(temperature, 1e-6)
            z = z - z.max()
            p = np.exp(z)
            p = p / p.sum()
            idx = int(rng.choice(len(acts), p=p))
            chosen = int(acts[idx])

            feasible = []
            for j, t in enumerate(acts):
                t = int(t)
                entry = {"transition": t, "prob": round(float(p[j]), 6)}
                for f in INTERESTING:
                    v = feats.get(f)
                    if v is not None:
                        entry[f] = round(float(v[j]), 4)
                feasible.append(entry)

            work_done = float(np.sum(ctx["fired_work"]))
            records.append({
                "step": steps,
                "clock": round(float(info.get("makespan", 0.0)), 3),
                "value_estimate": round(float(value), 4),
                "marking": marking_of(sim),
                "work_done": round(work_done, 2),
                "work_fraction": round(work_done / max(work_total, 1e-9), 4),
                "n_feasible": len(acts),
                "feasible": feasible,
                "chosen": chosen,
                "chosen_index": idx,
                "chosen_prob": round(float(p[idx]), 6),
            })

            obs, am, r, done, info = sim.step(chosen)
            j = int(pf.job_of[chosen])
            if 0 <= j < pf.n_jobs and pf.op_place_of[chosen] >= 0:
                ctx["fired_work"][j] += float(pf.op_times[pf.op_place_of[chosen]])
            steps += 1

        success = bool(info.get("success", False))
        deadlock = bool(info.get("deadlock", False)) or (not success and not done)
        ep_rec = {
            "episode": ep,
            "success": success,
            "deadlock": deadlock,
            "makespan": float(info["makespan"]) if success else None,
            "decisions": steps,
            "work_fraction": round(float(np.sum(ctx["fired_work"])) / max(work_total, 1e-9), 4),
            "actions": [r["chosen"] for r in records],
            "records": records,
        }
        if deadlock:
            ep_rec["failed_after_decision"] = steps
            ep_rec["last_feasible"] = records[-1]["feasible"] if records else []
        episodes.append(ep_rec)

    ok = [e for e in episodes if e["success"]]
    bad = [e for e in episodes if not e["success"]]
    return {
        "instance": name,
        "n_episodes": n_episodes,
        "temperature": temperature,
        "n_jobs": int(pf.n_jobs),
        "work_total": float(pf.job_work.sum()),
        "summary": {
            "success": len(ok),
            "failed": len(bad),
            "makespans": sorted(round(e["makespan"], 1) for e in ok),
            "best": min((e["makespan"] for e in ok), default=None),
            "worst": max((e["makespan"] for e in ok), default=None),
            "deadlock_work_fractions": sorted(round(e["work_fraction"], 3) for e in bad),
            "distinct_action_sequences": len({tuple(e["actions"]) for e in episodes}),
        },
        "episodes": episodes,
    }


def summarise_failures(data: dict, k: int = 3) -> List[dict]:
    """The evidence a lesson needs: where it died, what was available, what it took."""
    out = []
    for e in data["episodes"]:
        if e["success"]:
            continue
        recs = e["records"]
        tail = recs[-k:] if recs else []
        out.append({
            "episode": e["episode"],
            "decisions": e["decisions"],
            "work_fraction": e["work_fraction"],
            "failed_after_decision": e.get("failed_after_decision"),
            "last_decisions": [
                {"step": r["step"], "n_feasible": r["n_feasible"],
                 "chosen": r["chosen"], "chosen_prob": r["chosen_prob"],
                 "feasible": r["feasible"]}
                for r in tail
            ],
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="Chen2011Big_11112")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/rollouts")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    print(f"collecting {args.episodes} episodes on {args.instance} "
          f"from the trained policy at temperature {args.temperature}")
    data = collect(args.instance, args.episodes, args.temperature, args.seed)
    s = data["summary"]
    print(f"  success {s['success']} / failed {s['failed']}")
    print(f"  distinct action sequences: {s['distinct_action_sequences']} of "
          f"{args.episodes}")
    if s["makespans"]:
        print(f"  makespans: best {s['best']:.0f}  worst {s['worst']:.0f}  "
              f"all {s['makespans']}")
    if s["deadlock_work_fractions"]:
        print(f"  deadlocks died after this fraction of the work: "
              f"{s['deadlock_work_fractions']}")

    fails = summarise_failures(data)
    if fails:
        f = fails[0]
        print(f"\n  first failure: died after decision {f['failed_after_decision']} "
              f"with {f['work_fraction'] * 100:.0f}% of the work done")
        for r in f["last_decisions"]:
            print(f"    step {r['step']}: {r['n_feasible']} feasible, chose "
                  f"{r['chosen']} (p={r['chosen_prob']:.2f})")

    os.makedirs(args.out, exist_ok=True)
    tag = f"-{args.tag}" if args.tag else ""
    path = os.path.join(args.out, f"{args.instance}-n{args.episodes}-t{args.temperature}"
                                  f"-s{args.seed}{tag}.json")
    with open(path, "w") as fh:
        json.dump({"data": data, "failures": fails}, fh, indent=2)
    size = os.path.getsize(path) / 1e6
    print(f"\n  wrote {path}  ({size:.1f} MB)")


if __name__ == "__main__":
    main()
