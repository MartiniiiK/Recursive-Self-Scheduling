"""Locate where a deadlocked episode actually went wrong, by counterfactual replay.

A failed episode is only useful if it says *why* it failed.  The tail of the trace is
misleading: in the episodes collected so far the last three decisions before death each had a
single feasible action, so nothing could have been chosen differently there and the mistake is
earlier.  Reading the trace by eye does not settle this, because whether an early choice was
fatal depends on everything that follows it.

So the question is made computable.  For a deadlocked episode, replay its first i recorded
actions on the simulator, and at decision i try every candidate that was feasible in the
recorded state, then let a reference rule finish the schedule.  If some alternative at i leads
to a schedule that completes, then the state at i was still recoverable and the recorded
choice is what made it unrecoverable.  The earliest such i is the decision that actually cost
the episode.

That gives a lesson with measured content rather than a guess:

    at decision i, the feasible set was {...}, the policy took X (probability p),
    taking Y instead still completed in M, and taking X made completion impossible

which is what a later distillation step turns into a principle in the library.  The deadlocked
schedule itself never becomes a candidate answer; only this evidence is kept.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List, Optional

sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")
sys.path.insert(0, "/home/kyle/RSS")

import numpy as np  # noqa: E402

from core import Sim, make_agent, nn_logits  # noqa: E402

from rsi.features import PNFeatures  # noqa: E402
from rsi.program import DispatchProgram, seed_programs  # noqa: E402

INTERESTING = ("t_op", "t_cp", "t_ops", "t_jobrem", "t_delta", "t_slack",
               "t_newly", "t_block", "t_conflict", "t_queued")


class Runner:
    """Replay a prefix, then finish with a reference rule."""

    def __init__(self, name: str, program: DispatchProgram) -> None:
        self.name = name
        self.agent = make_agent(name)
        self.program = program

    def _fresh(self):
        sim = Sim(self.name)
        pf = PNFeatures(sim.pn)
        ctx: Dict[str, object] = {"fifo_first": {}, "tick": 0,
                                  "fired_work": np.zeros(pf.n_jobs, dtype=np.float64)}
        return sim, pf, ctx

    def _advance(self, sim, pf, ctx, a: int):
        obs, am, r, done, info = sim.step(a)
        j = int(pf.job_of[a])
        if 0 <= j < pf.n_jobs and pf.op_place_of[a] >= 0:
            ctx["fired_work"][j] += float(pf.op_times[pf.op_place_of[a]])
        return obs, am, done, info

    def to_state(self, prefix: List[int]):
        sim, pf, ctx = self._fresh()
        info: dict = {}
        for a in prefix:
            obs, am = sim.obs()
            logits, _v = nn_logits(self.agent, obs, am)
            acts, _f = pf.candidate_features(sim.M, sim.R, am, logits, ctx)
            if not acts:
                return None
            ctx["tick"] = int(ctx["tick"]) + 1
            for t in acts:
                ctx["fifo_first"].setdefault(t, int(ctx["tick"]))
            obs, am, done, info = self._advance(sim, pf, ctx, int(a))
        obs, am = sim.obs()
        logits, _v = nn_logits(self.agent, obs, am)
        acts, feats = pf.candidate_features(sim.M, sim.R, am, logits, ctx)
        return sim, pf, ctx, acts, feats

    def finish(self, prefix: List[int], action: int) -> Optional[float]:
        """Run prefix + action, then the reference rule to the end.  None on deadlock."""
        st = self.to_state(prefix)
        if st is None:
            return None
        sim, pf, ctx, acts, feats = st
        if action not in [int(t) for t in acts]:
            return None
        ctx["tick"] = int(ctx["tick"]) + 1
        for t in acts:
            ctx["fifo_first"].setdefault(t, int(ctx["tick"]))
        obs, am, done, info = self._advance(sim, pf, ctx, int(action))
        steps = len(prefix) + 1
        while not done and steps < 4000:
            obs, am = sim.obs()
            logits, _v = nn_logits(self.agent, obs, am)
            a2, f2 = pf.candidate_features(sim.M, sim.R, am, logits, ctx)
            if not a2:
                return None
            ctx["tick"] = int(ctx["tick"]) + 1
            for t in a2:
                ctx["fifo_first"].setdefault(t, int(ctx["tick"]))
            chosen = int(self.program.select(a2, f2))
            obs, am, done, info = self._advance(sim, pf, ctx, chosen)
            steps += 1
        return float(info["makespan"]) if info.get("success") else None


def feasible_at(prefix: List[int], reference: DispatchProgram, name: str) -> Optional[dict]:
    runner = Runner(name, reference)
    st = runner.to_state(prefix)
    if st is None:
        return None
    sim, pf, ctx, acts, feats = st
    out = []
    for j, t in enumerate(acts):
        entry = {"transition": int(t)}
        for f in INTERESTING:
            v = feats.get(f)
            if v is not None:
                entry[f] = round(float(v[j]), 4)
        out.append(entry)
    return {"n_feasible": len(acts), "feasible": out,
            "work_fraction": round(float(np.sum(ctx["fired_work"]))
                                   / max(float(pf.job_work.sum()), 1e-9), 4)}


def localize(name: str, actions: List[int], reference: DispatchProgram) -> dict:
    """Earliest decision at which some alternative keeps the schedule completable."""
    runner = Runner(name, reference)
    n = len(actions)
    for i in range(n):
        prefix = actions[:i]
        chosen = int(actions[i])
        info = feasible_at(prefix, reference, name)
        if info is None:
            return {"recoverable": False, "note": "prefix itself could not be replayed"}
        alts = []
        for cand in info["feasible"]:
            t = cand["transition"]
            if t == chosen:
                continue
            ms = runner.finish(prefix, t)
            if ms is not None:
                alts.append({"transition": t, "completion_makespan": round(ms, 1),
                             "features": cand})
        chosen_completes = runner.finish(prefix, chosen)
        if alts and chosen_completes is None:
            return {
                "recoverable": True,
                "critical_decision": i,
                "chosen": chosen,
                "chosen_features": next((c for c in info["feasible"]
                                         if c["transition"] == chosen), {}),
                "chosen_completion": None,
                "alternatives_that_complete": sorted(
                    alts, key=lambda a: a["completion_makespan"])[:5],
                "n_feasible": info["n_feasible"],
                "feasible": info["feasible"],
                "work_fraction": info["work_fraction"],
            }
    return {"recoverable": False,
            "note": "no single alternative at any decision point avoided the deadlock "
                    "with the reference rule finishing"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--instance", default="")
    ap.add_argument("--rule", default="LRPT", help="reference rule used to test recoverability")
    ap.add_argument("--max-failures", type=int, default=3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    blob = json.load(open(args.rollouts))
    data = blob["data"]
    name = args.instance or data["instance"]
    programs = {p.name: p for p in seed_programs()}
    reference = programs[args.rule]
    print(f"instance {name}, reference rule {args.rule}")

    fails = [e for e in data["episodes"] if not e["success"]]
    print(f"  {len(fails)} failed episodes in this file")
    lessons = []
    for e in fails[: args.max_failures]:
        actions = e["actions"]
        loc = localize(name, actions, reference)
        loc["episode"] = e["episode"]
        loc["died_after_decision"] = e.get("failed_after_decision")
        loc["work_fraction_at_death"] = e["work_fraction"]
        lessons.append(loc)
        if not loc.get("recoverable"):
            print(f"  episode {e['episode']}: no single-decision repair found "
                  f"({loc.get('note')})")
            continue
        i = loc["critical_decision"]
        print(f"  episode {e['episode']}: died after {loc['died_after_decision']} "
              f"decisions at {loc['work_fraction_at_death'] * 100:.0f}% work; "
              f"critical decision is {i} of {loc['n_feasible']} feasible")
        cf = loc.get("chosen_features", {})
        print(f"    took transition {loc['chosen']} "
              f"(cp={cf.get('t_cp')}, op={cf.get('t_op')}, delta={cf.get('t_delta')})"
              f" and the schedule became uncompletable")
        for a in loc["alternatives_that_complete"][:3]:
            f = a["features"]
            print(f"    transition {a['transition']} instead completes in "
                  f"{a['completion_makespan']:.0f} "
                  f"(cp={f.get('t_cp')}, op={f.get('t_op')}, delta={f.get('t_delta')})")

    out = args.out or args.rollouts.replace(".json", "-lessons.json")
    with open(out, "w") as fh:
        json.dump({"instance": name, "reference_rule": args.rule,
                   "lessons": lessons}, fh, indent=2)
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
