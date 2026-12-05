"""E1 + E2: is there room above coarse scheduling trajectories?

One pass answers three questions that decide whether the RSI-over-coarse-trajectories
design can work at all:

  E1  how much does one-step lookahead improve a *coarse* heuristic seed?
      (my earlier probe used the trained GAT policy as the continuation and found ~0;
       the whole design rests on the opposite regime being true)

  E2  at the nodes the seed visits, how much does the choice of action actually matter?
      spread = max_a value(a) - min_a value(a); if this is ~0 everywhere the evidence
      generator has nothing to hand the reflector

  M1  transposition rate: do different prefixes reach the same full timed state (M, R)?

No training, no LLM, no GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import statistics as st
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import Sim, make_agent, nn_logits  # noqa: E402
from rsi.features import PNFeatures  # noqa: E402
from rsi.program import DispatchProgram, seed_programs  # noqa: E402

INSTANCES = ["ChenFig5_11", "ChenFig5_22", "ChenFig6_111", "new4x3_2222", "Chen2011Big_11112"]
SEED_NAMES = ["SPT", "LRPT", "FIFO"]


def am_of(sim: Sim) -> np.ndarray:
    sim._sync_env()
    sim.env.state_M = sim.M
    sim.env.state_R = sim.R
    return sim.env.get_action_mask()


def fresh_ctx(pf: PNFeatures) -> dict:
    return {"fifo_first": {}, "tick": 0, "fired_work": np.zeros(pf.n_jobs, dtype=np.float64)}


def rollout(sim: Sim, prog: DispatchProgram, pf: PNFeatures,
            use_nn=None, record_states: Optional[set] = None) -> Tuple[float, int, List[Tuple[int, ...]]]:
    """Run to completion; return (cost, steps, [(state_hash, n_enabled), ...])."""
    ctx = fresh_ctx(pf)
    clock = 0.0
    steps = 0
    trail: List[Tuple[int, ...]] = []
    while steps < 4000:
        am = am_of(sim)
        acts, feats = pf.candidate_features(sim.M, sim.R, am, None, ctx)
        if not acts:
            break
        ctx["tick"] += 1
        for t in acts:
            ctx["fifo_first"].setdefault(t, ctx["tick"])
        a = prog.select(acts, feats)
        key = state_hash(sim.M, sim.R)
        if record_states is not None:
            record_states.add(key)
        trail.append(key)
        _, _, _, done, info = sim.step(a)
        clock += float(info.get("makespan_increment", 0.0))
        j = int(pf.job_of[a])
        if 0 <= j < pf.n_jobs and pf.op_place_of[a] >= 0:
            ctx["fired_work"][j] += float(pf.op_times[pf.op_place_of[a]])
        steps += 1
        if done:
            if not info.get("success"):
                return float("inf"), steps, trail
            return clock, steps, trail
    return float("inf"), steps, trail


def state_hash(M: np.ndarray, R: np.ndarray) -> Tuple[int, ...]:
    return tuple(int(x) for x in M) + tuple(int(round(x)) for x in np.asarray(R).ravel())


def lookahead_run(pf: PNFeatures, prog: DispatchProgram, name: str) -> dict:
    """Receding-horizon one-step lookahead whose continuation policy is `prog`."""
    sim = Sim(name)
    ctx = fresh_ctx(pf)
    clock = 0.0
    steps = 0
    spreads: List[float] = []
    flat = 0
    nodes = 0
    chosen_better = 0
    while steps < 4000:
        am = am_of(sim)
        acts, _ = pf.candidate_features(sim.M, sim.R, am, None, ctx)
        if not acts:
            break
        ctx["tick"] += 1
        for t in acts:
            ctx["fifo_first"].setdefault(t, ctx["tick"])

        values: Dict[int, float] = {}
        for a in acts:
            child = sim.clone()
            _, _, _, done, info = child.step(int(a))
            d = float(info.get("makespan_increment", 0.0))
            if done and not info.get("success"):
                values[a] = float("inf")
                continue
            if done:
                values[a] = d
                continue
            rest, _, _ = rollout(child, prog, pf)
            values[a] = d + rest

        finite = [v for v in values.values() if v != float("inf")]
        if finite:
            lo, hi = min(finite), max(finite)
            spreads.append(hi - lo)
            nodes += 1
            if hi - lo < 1e-9:
                flat += 1
        base_a = prog.select(acts, pf.candidate_features(sim.M, sim.R, am, None, ctx)[1])
        best_a = min(values, key=lambda k: values[k]) if values else base_a
        if best_a != base_a and values.get(best_a, float("inf")) < values.get(base_a, float("inf")):
            chosen_better += 1

        _, _, _, done, info = sim.step(int(best_a))
        clock += float(info.get("makespan_increment", 0.0))
        j = int(pf.job_of[best_a])
        if 0 <= j < pf.n_jobs and pf.op_place_of[best_a] >= 0:
            ctx["fired_work"][j] += float(pf.op_times[pf.op_place_of[best_a]])
        steps += 1
        if done:
            if not info.get("success"):
                return {"cost": float("inf"), "steps": steps, "spreads": spreads,
                        "flat": flat, "nodes": nodes, "overrides": chosen_better}
            return {"cost": clock, "steps": steps, "spreads": spreads,
                    "flat": flat, "nodes": nodes, "overrides": chosen_better}
    return {"cost": float("inf"), "steps": steps, "spreads": spreads,
            "flat": flat, "nodes": nodes, "overrides": chosen_better}


def lower_bound(pf: PNFeatures) -> float:
    """Longest root-to-goal chain (admissible: every token must traverse one such chain)."""
    return float(pf.cp_max)


def resource_bound(pf: PNFeatures) -> float:
    """Busiest-resource load / capacity; reported separately because op places can be shared."""
    out = 0.0
    for p in range(pf.n_p):
        if not pf.is_res[p]:
            continue
        cap = max(float(pf.pn.StartM[p]), 1.0)
        load = 0.0
        seen = set()
        for t in range(pf.n_t):
            if pf.lminus[p, t] > 0 and pf.op_place_of[t] >= 0:
                op = pf.op_place_of[t]
                if op in seen:
                    continue
                seen.add(op)
                load += float(pf.op_times[op])
        out = max(out, load / cap)
    return out


def gat_greedy(name: str) -> float:
    from rsi.evaluator import Evaluator
    ev = Evaluator()
    return ev.run(name, DispatchProgram(weights={"b_nn": 1.0})).score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", default=SEED_NAMES)
    ap.add_argument("--skip-gat", action="store_true")
    args = ap.parse_args()

    instances = args.instances or INSTANCES
    programs = {p.name: p for p in seed_programs()}

    print(f"{'instance':22s}{'seed':6s}{'base':>8s}{'LA-1':>8s}{'gain':>8s}"
          f"{'overrides':>10s}{'flat%':>7s}{'medSpread':>10s}{'sec':>7s}")
    rows = []
    for name in instances:
        pf = PNFeatures(Sim(name).pn)
        lb = lower_bound(pf)
        rb = resource_bound(pf)
        gat = float("nan") if args.skip_gat else gat_greedy(name)
        print(f"\n--- {name}  LB(chain)={lb:.1f}  LB(res)={rb:.1f}  GAT={gat:.1f}  "
              f"P={pf.n_p} T={pf.n_t} jobs={pf.n_jobs} res={int(pf.is_res.sum())}")
        seen: set = set()
        total_states = 0
        for sname in args.seeds:
            prog = programs[sname]
            t0 = time.time()
            base_cost, base_steps, trail = rollout(Sim(name), prog, pf, record_states=None)
            total_states += len(trail)
            seen.update(trail)
            la = lookahead_run(pf, prog, name)
            dt = time.time() - t0
            gain = (base_cost - la["cost"]) / base_cost * 100 if base_cost < 1e9 and la["cost"] < 1e9 else float("nan")
            flatp = 100.0 * la["flat"] / max(la["nodes"], 1)
            med = st.median(la["spreads"]) if la["spreads"] else 0.0
            print(f"{name:22s}{sname:6s}{base_cost:8.1f}{la['cost']:8.1f}{gain:+8.1f}"
                  f"{la['overrides']:10d}{flatp:6.1f}%{med:10.1f}{dt:7.1f}")
            rows.append((name, sname, base_cost, la["cost"], gain, la["overrides"], flatp, med))
        dup = 1.0 - len(seen) / max(total_states, 1)
        print(f"    M1 transposition: {len(seen)} distinct / {total_states} visited "
              f"= merge rate {dup*100:.1f}%")

    print("\n=== summary ===")
    bad = [r for r in rows if not (r[4] == r[4])]
    ok = [r for r in rows if r[4] == r[4]]
    if ok:
        print(f"median gain over seeds: {st.median([r[4] for r in ok]):+.1f}%  "
              f"(mean {st.mean([r[4] for r in ok]):+.1f}%)")
        print(f"median flat-node share : {st.median([r[6] for r in ok]):.1f}%  "
              f"(mean {st.mean([r[6] for r in ok]):.1f}%)")
        print(f"median spread (abs)    : {st.median([r[7] for r in ok]):.1f}")
    print(f"rows with deadlock/∞: {len(bad)}")


if __name__ == "__main__":
    main()
