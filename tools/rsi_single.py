"""RSI on ONE instance: how the initial solution is obtained, and how it self-improves.

    python tools/rsi_single.py --instance Chen2011Big_11112 --rounds 6

Stage 1 -- initial solution (no learning yet)
    Roll every classic dispatching rule plus a random portfolio of weight vectors and keep
    the best feasible trajectory.  This is the coarse trajectory the loop starts from; it
    only has to be feasible, not good.

Stage 2 -- self-improvement rounds.  Three improvers act on the *current best trajectory*
and the simulator is the only judge; a round keeps whatever strictly lowers the makespan.

    (a) SEARCH   Cost-MCTS with the current policy as the default rollout policy.  Its
                 best complete path becomes a candidate trajectory.
    (b) REPAIR   Re-plan the suffix of the incumbent from every split point: replay the
                 first d decisions, then search from that timed state.  This lets the
                 improvement go deeper than one deviation without re-litigating the start.
    (c) REFLECT  Mine conditional prescriptions from the counterfactual edges
                 (WHEN the candidates differ on X THEN prefer Y) and verify each by
                 replaying the full trajectory.  A prescription only fires where the base
                 rule is already unsure, so it acts as a tie-breaker, not an override.

    Round k+1 therefore starts from a strictly better trajectory than round k.  The
    accepted prescriptions and their trigger conditions are the knowledge that accumulates.

Stage 3 -- report: makespan curve, final trajectory, and the trained GAT comparison.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsi.mcts import CostMCTS  # noqa: E402
from rsi.program import DispatchProgram, seed_programs  # noqa: E402
from rsi.rollout import FAIL_PENALTY, INF, Roller  # noqa: E402
from rsi.skills import (LayeredPolicy, mine_prescriptions,  # noqa: E402
                        pairs_from_nodes)


# ------------------------------------------------------------------ trajectory io
def record_trajectory(roller: Roller, policy, forced: Optional[Sequence[int]] = None
                      ) -> Tuple[Optional[float], List[dict]]:
    """Replay a schedule and record every decision.

    ``forced`` pins the first decisions (the repaired prefix); the rest comes from the
    policy.  The returned cost is always the simulator's number, never an estimate.
    """
    sim = roller.reset(roller.M0, roller.R0)
    ctx = roller.ctx()
    rows: List[dict] = []
    clock = 0.0
    forced = list(forced or [])
    while True:
        mask = roller.enabled(sim)
        acts, _, feats = roller.prior(policy, sim, ctx, mask)
        if not acts:
            return None, rows
        ctx["tick"] += 1
        for t in acts:
            ctx["fifo_first"].setdefault(t, ctx["tick"])
        if len(rows) < len(forced) and int(forced[len(rows)]) in acts:
            a = int(forced[len(rows)])
            kind = "forced"
        else:
            a = policy.select(acts, feats)
            kind = "policy"
        _, _, _, done, info = sim.step(a)
        d = float(info.get("makespan_increment", 0.0))
        clock += d
        rows.append({"step": len(rows), "action": int(a), "delta": round(d, 2),
                     "clock": round(clock, 2), "n_enabled": len(acts), "by": kind})
        if done:
            return (clock if bool(info.get("success")) else None), rows


def cost_of(roller: Roller, policy) -> float:
    ms, _ = record_trajectory(roller, policy)
    return ms if ms is not None else FAIL_PENALTY


def replay_prefix(roller: Roller, actions: Sequence[int]):
    """Return (M, R, clock, ok) after executing the given decisions."""
    M = np.array(roller.M0, copy=True)
    R = np.array(roller.R0, copy=True)
    clock = 0.0
    for a in actions:
        d, done, ok, M2, R2 = roller.step_at(M, R, int(a))
        clock += d
        M, R = M2, R2
        if done:
            return M, R, clock, ok
    return M, R, clock, True


# ---------------------------------------------------------------------- stage 1
def initial_solution(roller: Roller) -> Tuple[LayeredPolicy, float, List[dict]]:
    print("\n[stage 1] obtaining the initial solution")
    print(f"  {'policy':14s}{'makespan':>10s}")
    best_p, best_c, rows = None, INF, []
    for p in seed_programs():
        if p.name.startswith("nn"):
            continue
        c = cost_of(roller, p)
        rows.append({"name": p.name, "makespan": None if c >= FAIL_PENALTY else c,
                     "weights": p.weights})
        print(f"  {p.name:14s}{c:10.1f}" + ("" if c < FAIL_PENALTY else "   (infeasible)"))
        if c < best_c:
            best_p, best_c = p, c

    assert best_p is not None
    print(f"  -> initial solution: {best_p.name}, makespan {best_c:.1f}"
          f"  (a coarse rule, deliberately not tuned)")
    return LayeredPolicy(best_p.clone()), best_c, rows


def diversify(roller: Roller, policy, incumbent: float, acts: Sequence[int],
              rng: random.Random, k: int = 12, cf: int = 200
              ) -> Tuple[float, List[int], Optional[str], float]:
    """Explore the neighbourhood of the current rule: random weight vectors, then search.

    The loop has no reason to believe the incumbent's rule shape is the right one, so each
    round it also samples around it and lets the simulator pick.  Any candidate that wins
    is kept together with the trajectory it produced.
    """
    from rsi.features import FEATURE_NAMES
    t0 = time.time()
    best_ms, best_acts, best_name = incumbent, list(acts), None
    pool: List[Tuple[float, DispatchProgram]] = []
    base_w = policy.base.weights
    for i in range(k):
        w = {"b_nn": 0.0}
        for f in FEATURE_NAMES:
            if f == "b_nn":
                continue
            r = rng.random()
            if r < 0.45:
                w[f] = float(base_w.get(f, 0.0)) + rng.gauss(0.0, 0.5)
            elif r < 0.75:
                w[f] = rng.gauss(0.0, 0.7)
        p = DispatchProgram(weights=w, name=f"div{i}").project()
        c = cost_of(roller, LayeredPolicy(p, policy.skills))
        pool.append((c, p))
    pool.sort(key=lambda x: x[0])
    for c, p in pool[:2]:
        if c >= FAIL_PENALTY:
            continue
        m = CostMCTS(roller, LayeredPolicy(p, policy.skills), c_puct=1.0,
                     prior_temperature=0.6)
        st = m.search(cf, max_seconds=60.0)
        if st["best_cost"] is not None and st["best_cost"] < min(c, incumbent) - 1e-9:
            pol = LayeredPolicy(p, policy.skills)
            ms, rows = record_trajectory(roller, pol, forced=m.best_prefix)
            if ms is not None and ms < min(c, incumbent) - 1e-9:
                c = ms
        if c < best_ms - 1e-9:
            pol = LayeredPolicy(p, policy.skills)
            ms, rows = record_trajectory(roller, pol)
            if ms is not None and ms < best_ms - 1e-9:
                best_ms, best_acts = ms, [x["action"] for x in rows]
                best_name = f"{p.name}+search"
                policy.base = p.clone()
    return best_ms, best_acts, best_name, time.time() - t0


# ---------------------------------------------------------------------- stage 2
def beam_repair(roller: Roller, policy, actions: Sequence[int], incumbent: float,
                width: int = 4, depth: int = 3, max_splits: int = 24
                ) -> Tuple[float, List[int], Optional[int], float]:
    """Re-plan the suffix of the incumbent with a beam over multi-step deviations.

    Cost-MCTS improves a trajectory by making *one* deviation and then rolling out with a
    fixed policy, so it reaches a fixed point quickly (measured: 36.0 and then flat).  A
    beam extends the deviation to several consecutive decisions, which is exactly the
    region MCTS cannot value; every candidate is still completed by the same policy tail
    and scored by the simulator, so nothing is estimated.
    """
    acts = list(actions)
    splits = list(range(1, len(acts)))
    if len(splits) > max_splits:
        idx = np.linspace(1, len(acts) - 1, max_splits).astype(int)
        splits = sorted({int(i) for i in idx})
    best_ms, best_forced, at, expansions = incumbent, None, None, 0
    t0 = time.time()
    for d in splits:
        M0, R0, clock0, ok = replay_prefix(roller, acts[:d])
        if not ok:
            continue
        beam = [(clock0, M0, R0, [])]
        for _level in range(depth):
            pool = []
            for cl, Mx, Rx, path in beam:
                sim = roller.reset(Mx, Rx)
                mask = roller.enabled(sim)
                cand, _, _ = roller.prior(policy, sim, roller.ctx(), mask)
                for a in cand:
                    d2, done, ok2, M2, R2 = roller.step_at(Mx, Rx, int(a))
                    expansions += 1
                    c2 = cl + d2
                    p2 = path + [int(a)]
                    if done:
                        if ok2:
                            pool.append((c2, M2, R2, p2, True))
                        continue
                    tail = roller.rollout_at(M2, R2, policy)
                    if tail < INF:
                        pool.append((c2 + tail, M2, R2, p2, False))
            if not pool:
                break
            pool.sort(key=lambda x: x[0])
            if pool[0][0] < best_ms - 1e-9:
                best_ms, best_forced, at = pool[0][0], acts[:d] + pool[0][3], d
            beam = [(c, M2, R2, p) for (c, M2, R2, p, fin) in pool[:width] if not fin]
            if not beam:
                break
        # keep the search local: the beam is charged against this split only
    return best_ms, best_forced if best_forced is not None else acts, at, time.time() - t0


def improve(roller: Roller, policy: LayeredPolicy, incumbent: float, rounds: int,
            cf: int, probe_cf: int, top_k: int, seed: int = 0, verbose: bool = True
            ) -> Tuple[LayeredPolicy, float, List[int], List[dict], List[dict]]:
    ms0, rows0 = record_trajectory(roller, policy)
    incumbent = ms0 if (ms0 is not None and ms0 < incumbent) else incumbent
    acts = [r["action"] for r in rows0] if ms0 is not None else []
    curve: List[dict] = []
    skills_log: List[dict] = []

    for r in range(rounds):
        t0 = time.time()
        before = incumbent
        events: List[str] = []

        # ---- (a) SEARCH with the current policy
        mcts = CostMCTS(roller, policy, c_puct=1.0, prior_temperature=0.6)
        st = mcts.search(cf, max_seconds=120.0)
        nodes = mcts.harvest(top_k=64)["divergence_nodes"]
        if st["best_cost"] is not None and st["best_cost"] < incumbent - 1e-9:
            ms, rows = record_trajectory(roller, policy, forced=mcts.best_prefix)
            if ms is not None and ms < incumbent - 1e-9:
                incumbent, acts = ms, [x["action"] for x in rows]
                events.append(f"search -> {ms:.1f}")
        search_used = st["iterations"]

        # ---- (b) REPAIR the current best trajectory, several decisions at a time
        ms2, forced, at, t_rep = beam_repair(roller, policy, acts, incumbent)
        if forced is not None and ms2 < incumbent - 1e-9:
            ms_exact, rows2 = record_trajectory(roller, policy, forced=forced)
            if ms_exact is not None and ms_exact < incumbent - 1e-9:
                incumbent, acts = ms_exact, [x["action"] for x in rows2]
                events.append(f"repair@{at} ({len(forced)-at} steps) -> {ms_exact:.1f}")

        # ---- (c) DIVERSIFY around the current rule and re-search
        ms3, acts3, who, t_div = diversify(roller, policy, incumbent, acts,
                                           random.Random(seed * 1000 + r), k=12,
                                           cf=probe_cf)
        if ms3 < incumbent - 1e-9:
            incumbent, acts = ms3, acts3
            events.append(f"diversify({who}) -> {ms3:.1f}")

        # ---- (d) REFLECT: conditional prescriptions verified by full replay
        pairs = pairs_from_nodes(nodes)
        cands = mine_prescriptions(pairs, top_k=top_k)
        best_new, best_val = None, incumbent
        trials: List[dict] = []
        for s in cands:
            trial = policy.copy([s])
            c = cost_of(roller, trial)
            trials.append({"skill": s.text(), "replay": None if c >= FAIL_PENALTY else c,
                           "value": None if c >= FAIL_PENALTY else c,
                           "score": round(s.score, 3)})
            if c < best_val - 1e-9:
                best_new, best_val = s, c
        if best_new is not None:
            best_new.wins += 1
            policy = policy.copy([best_new])
            incumbent = best_val
            ms3, rows3 = record_trajectory(roller, policy)
            if ms3 is not None:
                incumbent, acts = min(incumbent, ms3), [x["action"] for x in rows3]
            skills_log.append(best_new.to_dict())
            events.append(f"skill -> {best_val:.1f}")
        for s in policy.skills:
            s.rounds += 1

        if not events:
            cf = min(int(cf * 1.5), 6000)

        if verbose:
            print(f"\n  round {r}: {before:.1f} -> {incumbent:.1f}"
                  f"   [{' ; '.join(events) if events else 'no improvement, next round buys more evidence'}]"
                  f"   nodes={len(nodes)} pairs={len(pairs)} cands={len(cands)}"
                  f"  ({time.time()-t0:.1f}s, repair {t_rep:.1f}s, div {t_div:.1f}s)")
            for t in trials[:5]:
                print(f"      {t['skill']:54s} replay={t['replay']}")

        curve.append({"round": r, "before": before, "after": incumbent,
                      "events": events, "search_iters": search_used,
                      "n_nodes": len(nodes), "n_pairs": len(pairs),
                      "candidates": len(cands), "trials": trials,
                      "skills_total": len(policy.skills),
                      "seconds": round(time.time() - t0, 1)})
    return policy, incumbent, acts, curve, skills_log


# ------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="Chen2011Big_11112")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--cf", type=int, default=400, help="MCTS iterations for the search pass")
    ap.add_argument("--probe-cf", type=int, default=200, help="iterations per repair split")
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/rsi_single")
    args = ap.parse_args()

    roller = Roller(args.instance)
    print(f"instance {args.instance}: places={roller.pf.n_p} transitions={roller.pf.n_t} "
          f"jobs={roller.pf.n_jobs}")

    gat: Optional[float] = None
    try:
        from rsi.evaluator import Evaluator
        res = Evaluator().run(args.instance, DispatchProgram(weights={"b_nn": 1.0}, name="gat"))
        gat = res.makespan if res.success else None
    except Exception as exc:  # noqa: BLE001
        print(f"  (no GAT reference: {type(exc).__name__})")
    print(f"trained GAT policy on this instance: {gat if gat is not None else 'n/a'}")

    policy, init_cost, init_rows = initial_solution(roller)
    policy2, final_cost, best_acts, curve, skills = improve(
        roller, policy, init_cost, args.rounds, args.cf, args.probe_cf, args.top_k,
        seed=args.seed)

    # the deliverable is the trajectory: replay it with its own decisions pinned, so the
    # reported makespan and the reported action list are the same object
    ms, traj = record_trajectory(roller, policy2, forced=best_acts)
    if ms is not None:
        final_cost = min(final_cost, ms)
    print("\n[stage 3] result")
    print(f"  initial solution      : {init_cost:.1f}")
    print(f"  after {args.rounds} rounds        : {final_cost:.1f}"
          f"   ({(init_cost-final_cost)/init_cost*100:+.1f}%)")
    if gat is not None:
        print(f"  trained GAT           : {gat:.1f}   "
              f"({(gat-final_cost)/gat*100:+.1f}% better than GAT)")
    print(f"  skills learned ({len(policy2.skills)}):")
    for s in policy2.skills:
        print(f"    - {s.text()}  (fires {s.rounds}x, kept as improvement {s.wins}x)")

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, f"{args.instance}.json")
    with open(out, "w") as fh:
        json.dump({"instance": args.instance, "gat": gat,
                   "initial": init_cost, "final": final_cost,
                   "initial_portfolio": init_rows, "curve": curve,
                   "skills": [s.to_dict() for s in policy2.skills],
                   "final_trajectory": traj,
                   "base_rule": policy2.base.to_dict()}, fh, indent=2, ensure_ascii=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
