"""Headroom probe: how much makespan is actually recoverable on top of the frozen policy?

Three references per instance:
  greedy     : argmax over network logits (this is the "baseline" the reflect stage improves)
  look1      : 1-step lookahead with the greedy policy as continuation  (upper bound on
               *policy-local* improvement for any myopic dispatch rule)
  look2      : 2-step lookahead (tighter bound, more expensive)

If look1 does not beat greedy anywhere, the whole "reflect to lower makespan" premise
fails and the framework would be pointless on these instances.
"""
from __future__ import annotations

import sys
import time

import numpy as np

import rss.core.sim as corefrom rss.core.sim import Sim, make_nn_policy, make_agent, nn_logits, rollout, score_of

CYCLES = ["ChenFig5_11", "ChenFig5_22", "ChenFig5_33", "ChenFig6_111", "new4x3_1111",
          "new4x3_2211", "new4x3_2222", "Chen2011Big_11112", "Chen2011Big_22222",
          "Chen2011Big_33333"]


def lookahead_policy(agent, depth: int) -> core.Policy:
    greedy = make_nn_policy(agent, 0)

    def _pol(sim: Sim, obs, am):
        valid = np.where(np.asarray(am) > 0)[0]
        if valid.size == 1:
            return int(valid[0])
        best, best_s = int(valid[0]), float("inf")
        for a in valid:
            child = sim.clone()
            child.step(int(a))
            for _ in range(depth - 1):
                o, mask = child.obs()
                v = np.where(np.asarray(mask) > 0)[0]
                if v.size == 0:
                    break
                child.step(int(v[np.argmax(nn_logits(agent, o, mask)[0][v])]))
            s = score_of(rollout(child, greedy))
            if s < best_s - 1e-9:
                best, best_s = int(a), s
        return best

    return _pol


def main():
    names = sys.argv[1:] or CYCLES
    print(f"{'instance':22s} {'greedy':>8s} {'look1':>8s} {'d1':>7s} {'look2':>8s} {'d2':>7s} {'t(s)':>6s}")
    tot = {"g": 0.0, "l1": 0.0, "l2": 0.0}
    for name in names:
        t0 = time.time()
        agent = make_agent(name)
        g = rollout(Sim(name), make_nn_policy(agent, 0))
        l1 = rollout(Sim(name), lookahead_policy(agent, 1))
        l2 = rollout(Sim(name), lookahead_policy(agent, 2)) if len(sys.argv) <= 1 or True else g
        tot["g"] += score_of(g)
        tot["l1"] += score_of(l1)
        tot["l2"] += score_of(l2)
        print(f"{name:22s} {score_of(g):8.1f} {score_of(l1):8.1f} {score_of(l1)-score_of(g):+7.1f} "
              f"{score_of(l2):8.1f} {score_of(l2)-score_of(g):+7.1f} {time.time()-t0:6.1f}")
    n = len(names)
    print(f"{'MEAN':22s} {tot['g']/n:8.2f} {tot['l1']/n:8.2f} {(tot['l1']-tot['g'])/n:+7.2f} "
          f"{tot['l2']/n:8.2f} {(tot['l2']-tot['g'])/n:+7.2f}")


if __name__ == "__main__":
    main()
