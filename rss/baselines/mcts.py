"""Cost-MCTS as an *evidence collector*, not a solver.

Deviations from textbook MCTS, and why:

* Backup uses **min**, because the objective is the minimum accumulated cost (sum of
  clock advances) to reach the goal, not an expected game outcome.
* The default (rollout) policy is the **current best dispatch rule**, not a random
  policy.  Random rollouts deadlock almost surely here; a rule-based rollout gives a
  low-variance, always-feasible estimate.
* Selection is PUCT on *cost*: the exploration bonus is subtracted from the cost
  estimate, so high-prior / low-visit actions get tried first.
* Nodes merge on the **full timed state** (M, R).  Marking-only merging would be wrong
  because R determines the future.
* The best complete trajectory is always retained, so the collector can never return
  something worse than the default policy's own rollout (floor guarantee).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from rss.core.program import DispatchProgram
from rss.core.rollout import INF, Roller


@dataclass
class CostNode:
    key: Tuple[int, ...]
    M: np.ndarray
    R: np.ndarray
    depth: int
    clock: float
    parent: Optional["CostNode"] = None
    action_in: Optional[int] = None
    children: Dict[int, "CostNode"] = field(default_factory=dict)
    tried: Dict[int, float] = field(default_factory=dict)   # action -> completion cost
    n: int = 0
    n_acts: int = 0
    min_completion: float = INF
    terminal: bool = False

    @property
    def fully_expanded(self) -> bool:
        return self.terminal or (self.n_acts > 0 and len(self.children) >= self.n_acts)


class CostMCTS:
    def __init__(self, roller: Roller, default_policy: DispatchProgram,
                 c_puct: float = 1.0, prior_temperature: float = 0.6,
                 root_M: Optional[np.ndarray] = None, root_R: Optional[np.ndarray] = None,
                 root_clock: float = 0.0):
        self.roller = roller
        self.policy = default_policy
        self.c_puct = c_puct
        self.temp = prior_temperature
        self.root_M = np.array(roller.M0 if root_M is None else root_M, copy=True)
        self.root_R = np.array(roller.R0 if root_R is None else root_R, copy=True)
        self.root_clock = float(root_clock)
        self.index: Dict[Tuple[int, ...], CostNode] = {}
        self.root: Optional[CostNode] = None
        self.merges = 0
        self.expansions = 0
        self.best_cost = INF
        self.best_prefix: List[int] = []
        self.seed_cost = INF
        self.stats: dict = {}

    # ------------------------------------------------------------------ helpers
    def _make_node(self, M, R, depth, clock, parent=None, action_in=None) -> CostNode:
        node = CostNode(key=Roller.state_key(M, R), M=np.array(M, copy=True),
                        R=np.array(R, copy=True), depth=depth, clock=clock,
                        parent=parent, action_in=action_in)
        self.roller.reset(node.M, node.R)
        mask = self.roller.enabled(self.roller._sim)
        acts, _, _ = self.roller.prior(self.policy, self.roller._sim,
                                       self.roller.ctx(), mask)
        node.terminal = len(acts) == 0
        node.n_acts = len(acts)
        return node

    def _acts_priors(self, node: CostNode) -> Tuple[List[int], Dict[int, float]]:
        sim = self.roller.reset(node.M, node.R)
        mask = self.roller.enabled(sim)
        acts, priors, _ = self.roller.prior(self.policy, sim, self.roller.ctx(), mask)
        return acts, priors

    # ------------------------------------------------------------------ search
    def search(self, budget: int, max_seconds: Optional[float] = None) -> dict:
        t0 = time.time()
        self.seed_cost = self.roller.rollout_at(self.root_M, self.root_R, self.policy)
        if self.seed_cost < INF:
            self.seed_cost += self.root_clock
        root = self._make_node(self.root_M, self.root_R, 0, self.root_clock)
        root.min_completion = self.seed_cost
        self.index[root.key] = root
        self.root = root
        self.best_cost = self.seed_cost

        it = 0
        while it < budget:
            if max_seconds is not None and time.time() - t0 > max_seconds:
                break
            self._iterate(root)
            it += 1

        self.stats = {
            "instance": self.roller.name,
            "iterations": it,
            "rollouts": self.roller.rollouts,
            "nodes": len(self.index),
            "merges": self.merges,
            "merge_rate": round(self.merges / max(len(self.index) + self.merges, 1), 3),
            "expansions": self.expansions,
            "seed_cost": round(self.seed_cost, 3) if self.seed_cost < INF else None,
            "best_cost": round(self.best_cost, 3) if self.best_cost < INF else None,
            "seconds": round(time.time() - t0, 2),
        }
        return self.stats

    def _iterate(self, root: CostNode) -> None:
        # ---- SELECT
        node, path = root, [root]
        while (not node.terminal) and node.fully_expanded:
            a = self._select(node)
            nxt = node.children.get(a)
            if nxt is None:
                break
            node = nxt
            path.append(node)

        # ---- EXPAND (+ state merge)
        if not node.terminal:
            acts, priors = self._acts_priors(node)
            pending = [a for a in acts if a not in node.children]
            if pending:
                a = max(pending, key=lambda x: priors.get(x, 0.0))
                delta, done, ok, M2, R2 = self.roller.step_at(node.M, node.R, a)
                clock = node.clock + delta
                key = Roller.state_key(M2, R2)
                if key in self.index:
                    child = self.index[key]
                    self.merges += 1
                else:
                    child = self._make_node(M2, R2, node.depth + 1, clock, node, a)
                    if done and not ok:
                        child.terminal = True
                    self.index[key] = child
                    self.expansions += 1
                node.children[a] = child
                node = child
                path.append(node)

        # ---- ROLLOUT with the default policy
        if node.terminal and not self._is_goal(node):
            total = INF
        else:
            tail = self.roller.rollout_at(node.M, node.R, self.policy)
            total = node.clock + tail
        if total < self.best_cost:
            self.best_cost = total
            self.best_prefix = self._actions_to(node)

        # ---- BACKUP (min)
        if total < INF:
            for nd in path:
                nd.n += 1
                if total < nd.min_completion:
                    nd.min_completion = total
            for nd in path:
                if nd.parent is not None and nd.action_in is not None:
                    if total < nd.parent.tried.get(nd.action_in, INF):
                        nd.parent.tried[nd.action_in] = total

    def _is_goal(self, node: CostNode) -> bool:
        sim = self.roller.reset(node.M, node.R)
        return bool(sim.pn.is_goal(sim.M, sim.R))

    def _actions_to(self, node: CostNode) -> List[int]:
        acts: List[int] = []
        cur = node
        while cur.parent is not None:
            acts.append(int(cur.action_in))  # type: ignore[arg-type]
            cur = cur.parent
        return list(reversed(acts))

    def replay_best(self) -> float:
        """Independently re-simulate best_prefix + default policy; must equal best_cost."""
        sim = self.roller.reset(self.root_M, self.root_R)
        clock = self.root_clock
        for a in self.best_prefix:
            _, _, _, done, info = sim.step(int(a))
            clock += float(info.get("makespan_increment", 0.0))
            if done:
                return clock if info.get("success") else INF
        return clock + self.roller.rollout_at(np.array(sim.M, copy=True),
                                              np.array(sim.R, copy=True), self.policy)

    def best_path_pairs(self) -> List[Tuple[Dict[str, float], Dict[str, float]]]:
        """(winner, loser) feature pairs along the best complete path found.

        Node-level preferences say "at this state this alternative is better".  Distilling
        the whole best path says "at these states take these actions", which is exactly
        what a dispatch rule is asked to do at run time, so it is the stronger signal for
        turning a searched trajectory back into a reusable policy.
        """
        out: List[Tuple[Dict[str, float], Dict[str, float]]] = []
        if not self.best_prefix:
            return out
        sim = self.roller.reset(self.root_M, self.root_R)
        for a in self.best_prefix:
            mask = self.roller.enabled(sim)
            acts, _, feats = self.roller.prior(self.policy, sim, self.roller.ctx(), mask)
            if not acts or int(a) not in acts:
                break
            i = acts.index(int(a))
            win = {k: float(v[i]) for k, v in feats.items()}
            for j, b in enumerate(acts):
                if int(b) == int(a):
                    continue
                lose = {k: float(v[j]) for k, v in feats.items()}
                out.append((dict(win), dict(lose)))
            _, _, _, done, _ = sim.step(int(a))
            if done:
                break
        return out

    def _select(self, node: CostNode) -> int:
        acts, priors = self._acts_priors(node)
        total_n = max(sum(c.n for c in node.children.values()), 1)
        best_a, best_v = acts[0], INF
        for a in acts:
            child = node.children.get(a)
            if child is None:
                # an unexpanded action must look optimistic, otherwise a high-prior child
                # monopolises the budget and the tree never widens
                q = -1e-6
            else:
                q = child.min_completion - node.clock
            n_a = child.n if child is not None else 0
            p = priors.get(a, 1.0 / max(len(acts), 1))
            v = q - self.c_puct * p * math.sqrt(total_n) / (1 + n_a)
            if v < best_v:
                best_a, best_v = a, v
        return int(best_a)

    # ------------------------------------------------------------------ evidence
    def harvest(self, top_k: int = 12) -> dict:
        rows = []
        for n in self.index.values():
            vals = [v for v in n.tried.values() if v < INF]
            if len(vals) < 2:
                continue
            lo, hi = min(vals), max(vals)
            if hi - lo <= 1e-9:
                continue
            acts, priors = self._acts_priors(n)
            sim = self.roller.reset(n.M, n.R)
            mask = self.roller.enabled(sim)
            acts2, _, feats = self.roller.prior(self.policy, sim, self.roller.ctx(), mask)
            chosen = int(self.policy.select(acts2, feats)) if acts2 else -1
            chosen_feats = ({k: round(float(v[acts2.index(chosen)]), 3) for k, v in feats.items()}
                            if chosen in acts2 else {})
            alts = []
            for a, comp in n.tried.items():
                if comp == INF:
                    continue
                row = {"action": int(a), "completion": round(float(comp), 3),
                       "delta_vs_best": round(float(comp - lo), 3),
                       "prior": round(float(priors.get(int(a), 0.0)), 4),
                       "is_rule_choice": int(a) == chosen}
                if int(a) in acts:
                    i = acts.index(int(a))
                    row["features"] = {k: round(float(v[i]), 3) for k, v in feats.items()}
                alts.append(row)
            alts.sort(key=lambda d: d["completion"])
            # state-level views of the candidate set: a *conditional* prescription needs
            # to know how differentiated the state is, not just which action is better
            spread = {k: round(float(v.max() - v.min()), 3) for k, v in feats.items()} \
                if feats else {}
            rows.append({
                "depth": n.depth,
                "clock": round(n.clock, 3),
                "n_actions": len(n.tried),
                "n_candidates": len(acts2),
                "spread": spread,
                "best_completion": round(lo, 3),
                "worst_completion": round(hi, 3),
                "information_gain": round(hi - lo, 3),
                "visits": n.n,
                "chosen": {"action": chosen, "features": chosen_feats},
                "alternatives": alts,
            })
        rows.sort(key=lambda d: -d["information_gain"])
        gains = [r["information_gain"] for r in rows]
        return {
            "instance": self.roller.name,
            "seed_makespan": round(self.seed_cost, 3) if self.seed_cost < INF else None,
            "best_found": round(self.best_cost, 3) if self.best_cost < INF else None,
            "mcts": self.stats,
            "n_divergence_nodes": len(rows),
            "median_gain": round(float(np.median(gains)), 3) if gains else 0.0,
            "max_gain": round(float(max(gains)), 3) if gains else 0.0,
            "divergence_nodes": rows[:top_k],
        }
