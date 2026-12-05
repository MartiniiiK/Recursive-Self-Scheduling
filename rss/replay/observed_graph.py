"""Observed timed-state graph for one instance. Edge sources refer to actual firings.

Two jobs live here, and they are kept apart:

``publish(round_id)``
    **Registration and a read-only index.**  It records the verified routes, the exact
    ``(marking, clocks)`` states they passed through, the arrival clock each route had at
    each of those states, and the edges those firings produced.  The menu it returns is
    built only from those measured facts: which routes reached the same state, how long each
    took to get there, what they did next, and how much of their own route was still to run.
    It never hands the agent a pre-combined best.

``solve()``
    **The exact shortest route over the observed edges.**  This is the dynamic programme the
    earlier version ran during the round.  It is now offline-only: ``tools/graph_gain.py``,
    ``tools/replay_observed_graph.py``, the report and ``offline_observed_best_by_round.jsonl``
    use it to measure what the observed history *could* have produced.  The online loop must
    not read it, because an agent that is told the answer cannot be said to have chosen the
    join.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from rss.replay.composition import pn_state, state_key


@dataclass(frozen=True)
class Edge:
    dest: int
    action: int
    delta: float
    draw: str
    step: int
    arrival: float


class ObservedGraph:
    """All supported nets advance one job level per firing (Net.phi)."""

    def __init__(self, pn):
        self.pn = pn
        self.states = []
        self.ids = {}
        self.outgoing = []
        self.depth = []
        self.layers = []
        self.root = self._intern(pn_state(*pn.get_initial_state()), 0)
        self.goals = set()
        self.edge_count = 0
        self.new_edges = []
        self.best = None
        self.path = []
        #: trace id -> {"actions", "deltas", "J"} for every registered route
        self.routes: Dict[str, dict] = {}
        #: node -> {trace id: (arrival clock, step index)}
        self.sources: Dict[int, Dict[str, Tuple[float, int]]] = {}
        self.arrivals: Dict[int, float] = {}
        self.best_observed: Optional[float] = None
        self.best_route: Optional[str] = None

    def _intern(self, key, depth):
        # A flexible route can reach the same physical state after a different
        # number of firings, so the node identity carries the depth.  On a
        # fixed-route net a state has exactly one depth and this is the same
        # partition as keying on the state alone.
        node_key = (key, int(depth))
        if node_key in self.ids:
            return self.ids[node_key]
        node = len(self.states)
        self.ids[node_key] = node
        self.states.append(key)
        self.outgoing.append({})
        self.depth.append(depth)
        if depth == len(self.layers):
            self.layers.append([])
        self.layers[depth].append(node)
        return node

    def add(self, trace):
        """The caller supplies replay-verified completed executions only."""
        if trace.J is None or trace.outcome != "completed":
            raise ValueError("A verified completion is required")
        n = len(trace.actions)
        if any(len(v) != n for v in (trace.states, trace.rs, trace.deltas)):
            raise ValueError("Incomplete per-firing evidence")
        src = self.root
        arrival = 0.
        # Collect first, commit after the cost check: a trace that is rejected
        # must leave no half-registered state behind, otherwise a later menu
        # build sees a source entry whose route was never stored.
        pending = {self.root: (0.0, 0)}
        for i, (act, m, r, dt) in enumerate(zip(trace.actions, trace.states, trace.rs, trace.deltas)):
            dest = self._intern(state_key(m, r), i + 1)
            dt = float(dt)
            if dt < 0 or not math.isfinite(dt):
                raise ValueError("Invalid firing duration")
            old = self.outgoing[src].get(act)
            if old is None:
                edge = Edge(dest, act, dt, trace.trace_id, i, arrival)
                self.outgoing[src][act] = edge
                self.new_edges.append((src, edge, trace.J))
                self.edge_count += 1
            elif old.dest != dest or old.delta != dt:
                raise ValueError(f"Inconsistent observed successor for {trace.trace_id} step {i}")
            arrival += dt
            src = dest
            pending[src] = (arrival, i + 1)
            self.arrivals[src] = min(self.arrivals.get(src, math.inf), arrival)
        if not math.isclose(arrival, trace.J, abs_tol=1e-6):
            raise ValueError("Trace cost mismatch")
        for node, fact in pending.items():
            self.sources.setdefault(node, {})[trace.trace_id] = fact
        self.goals.add(src)
        self.routes[trace.trace_id] = {"actions": [int(t) for t in trace.actions],
                                       "deltas": [float(x) for x in trace.deltas],
                                       "J": float(trace.J)}
        if self.best_observed is None or float(trace.J) < self.best_observed:
            self.best_observed = float(trace.J)
            self.best_route = trace.trace_id

    def _verify(self, path):
        m, r = self.pn.get_initial_state()
        for src, edge in path:
            if pn_state(m, r) != self.states[src] or self.pn.is_goal(m, r):
                raise ValueError("Graph candidate has an incorrect prefix")
            if not self.pn.get_enabled_transitions(m)[edge.action]:
                raise ValueError("Graph candidate contains a disabled transition")
            m, r, dt = self.pn.step(m, r, edge.action)
            if pn_state(m, r) != self.states[edge.dest] or float(dt) != edge.delta:
                raise ValueError("Graph candidate failed independent transition replay")
        if not self.pn.is_goal(m, r):
            raise ValueError("Graph candidate did not finish")

    def publish(self, round_id):
        """Publish the read-only index and a menu of measured facts.

        No shortest path is computed here: the online loop is not allowed to read one.  The
        report carries only what was actually observed.
        """
        report = dict(round=round_id, states=len(self.states), edges=self.edge_count,
                      routes=len(self.routes), best_observed_J=self.best_observed,
                      best_route=self.best_route, discovery=None,
                      new_edges=len(self.new_edges))
        self.new_edges.clear()
        return report, self._measured_menu()

    def solve(self) -> Optional[dict]:
        """Exact shortest route over the observed edges (offline tools only)."""
        if not self.goals:
            return None
        cost = {node: 0. for node in self.goals}
        following = {}
        for layer in reversed(self.layers):
            for node in layer:
                if node in self.goals:
                    continue
                if not self.outgoing[node]:
                    cost[node] = math.inf
                    continue
                edge = min(self.outgoing[node].values(),
                           key=lambda e: (e.delta + cost[e.dest], e.action))
                following[node] = edge
                cost[node] = edge.delta + cost[edge.dest]
        if not math.isfinite(cost[self.root]):
            return None
        if self.best is not None and cost[self.root] >= self.best:
            return {"J": self.best,
                    "actions": [e.action for _, e in self.path],
                    "deltas": [e.delta for _, e in self.path],
                    "edge_sources": [[e.draw, e.step] for _, e in self.path]}
        node = self.root
        path = []
        while node not in self.goals:
            edge = following[node]
            path.append((node, edge))
            node = edge.dest
        self._verify(path)
        self.path, self.best = path, cost[self.root]
        return {"J": self.best, "actions": [e.action for _, e in path],
                "deltas": [e.delta for _, e in path],
                "edge_sources": [[e.draw, e.step] for _, e in path]}

    # ---------------------------------------------------------------- the menu
    def shared_states(self) -> List[Tuple[int, Dict[str, Tuple[float, int]]]]:
        """Nodes visited by at least two distinct routes, in a stable order."""
        out = [(node, src) for node, src in self.sources.items()
               if len(src) >= 2 and node != self.root]
        out.sort(key=lambda x: (self.depth[x[0]], x[0]))
        return out

    def _route_facts(self, draw: str, node: int, step: int) -> dict:
        route = self.routes[draw]
        arrival = float(self.sources[node][draw][0])
        nxt = (int(route["actions"][step]) if step < len(route["actions"]) else None)
        ndelta = (float(route["deltas"][step]) if step < len(route["deltas"]) else None)
        return {"draw": draw, "arrival": arrival,
                "remaining": float(route["J"]) - arrival,
                "next": nxt, "next_delta": ndelta, "J": float(route["J"]),
                "steps_left": len(route["actions"]) - step}

    def _measured_menu(self) -> List[dict]:
        """Only measured facts: arrival clocks, remaining time, next actions.

        Nothing is ranked by a combined makespan.  Each option reports what two real routes
        did at one exact state, so the agent can decide what to splice; the program never
        decides first and asks for confirmation afterwards.
        """
        if not self.routes:
            return []
        menu: List[dict] = []
        shared = self.shared_states()
        # 1) same exact state, different arrival clocks
        best = None
        for node, src in shared:
            times = [v[0] for v in src.values()]
            spread = max(times) - min(times)
            if spread <= 1e-9:
                continue
            if best is None or spread > best[0]:
                best = (spread, node, src)
        if best is not None:
            spread, node, src = best
            facts = [self._route_facts(d, node, n) for d, (_, n) in
                     sorted(src.items(), key=lambda kv: (kv[1][0], kv[0]))]
            lines = []
            for f in facts[:4]:
                nxt = (f"next T{f['next']} costing {f['next_delta']:g}"
                       if f["next"] is not None else "it finishes here")
                lines.append(f"{f['draw']} arrives at {f['arrival']:g} "
                             f"(remaining {f['remaining']:g}, {f['steps_left']} firings "
                             f"left; {nxt})")
            menu.append(dict(
                kind="same_state", node=node, step=self.depth[node], action=None,
                draws=[f["draw"] for f in facts], facts=facts,
                title=f"Compare {len(facts)} routes through the same exact state at step "
                      f"{self.depth[node]} (arrival {facts[0]['arrival']:g} vs "
                      f"{facts[-1]['arrival']:g})",
                text=(f"State S{node} after {self.depth[node]} firings, reached by "
                      f"{len(facts)} verified routes; clock spread {spread:g}. "
                      + " | ".join(lines)
                      + ". One route may serve as the prefix up to this state and another "
                        "as the suffix from it. Nothing has been combined for you.")))
        # 2) same exact state, different continuation
        best = None
        for node, src in shared:
            acts = {self.routes[d]["actions"][k] for d, (_, k) in src.items()
                    if k < len(self.routes[d]["actions"])}
            if len(acts) < 2:
                continue
            if best is None or len(src) > len(best[1]):
                best = (node, src)
        if best is not None:
            node, src = best
            facts = [self._route_facts(d, node, n) for d, (_, n) in
                     sorted(src.items(), key=lambda kv: (kv[1][0], kv[0]))]
            shown = [f for f in facts if f["next"] is not None][:3]
            menu.append(dict(
                kind="divergence", node=node, step=self.depth[node],
                action=(shown[0]["next"] if shown else None),
                draws=[f["draw"] for f in shown], facts=shown,
                title=f"Inspect the {len(shown)} different continuations observed at step "
                      f"{self.depth[node]}",
                text=(f"State S{node} after {self.depth[node]} firings. From here the "
                      f"observed routes diverge: "
                      + "; ".join(f"{f['draw']} -> T{f['next']} (arrival {f['arrival']:g}, "
                                  f"own J {f['J']:g})" for f in shown) + ".")))
        # 3) a joinable prefix/suffix pair, reported as two separate measurements
        best = None
        for node, src in shared:
            ordered = sorted(src.items(), key=lambda kv: (kv[1][0], kv[0]))
            early, late = ordered[0], ordered[-1]
            if late[1][0] - early[1][0] <= 1e-9:
                continue
            e = self._route_facts(early[0], node, early[1][1])
            l = self._route_facts(late[0], node, late[1][1])
            if best is None or (l["arrival"] - e["arrival"]) > (best[0]):
                best = (l["arrival"] - e["arrival"], node, e, l)
        if best is not None:
            spread, node, e, l = best
            menu.append(dict(
                kind="junction", node=node, step=self.depth[node], action=e["next"],
                draws=[e["draw"], l["draw"]], facts=[e, l],
                title=f"Inspect joinable segments at step {self.depth[node]}: "
                      f"{e['draw']} arrives {e['arrival']:g} (remaining {e['remaining']:g}), "
                      f"{l['draw']} leaves with {l['remaining']:g}",
                text=(f"At state S{node} after {self.depth[node]} firings: {e['draw']} "
                      f"reaches it at {e['arrival']:g} with {e['remaining']:g} still to run; "
                      f"{l['draw']} reaches it at {l['arrival']:g} with {l['remaining']:g} "
                      f"still to run ({spread:g} later). The suffixes are different segments "
                      f"of different routes. If you want to join them, name the intervals; "
                      f"the program replays the result and reports the makespan it gets.")))
        # 4) the slowest single firing of the best observed route
        if self.best_route:
            route = self.routes[self.best_route]
            k = max(range(len(route["deltas"])), key=lambda j: route["deltas"][j])
            lo, hi = max(0, k - 4), min(len(route["actions"]), k + 6)
            window = " ".join(f"T{t}" for t in route["actions"][lo:hi])
            menu.append(dict(
                kind="delay", node=0, step=k, action=int(route["actions"][k]),
                draws=[self.best_route], facts=[],
                title=f"Inspect the largest firing time increment at step {k} "
                      f"(J={route['J']:g})",
                text=(f"Best observed route {self.best_route} (J={route['J']:g}) spends "
                      f"{route['deltas'][k]:g} on T{route['actions'][k]} at step {k}. "
                      f"Steps [{lo},{hi}): {window}.")))
        # 5) the whole best observed route, as executed
        if self.best_route:
            route = self.routes[self.best_route]
            order = " ".join(f"T{t}" for t in route["actions"])
            menu.append(dict(
                kind="whole_route", node=0, step=0, action=None,
                draws=[self.best_route], facts=[],
                title=f"Read the full replayed {len(route['actions'])}-firing order "
                      f"(J={route['J']:g})",
                actions=[int(t) for t in route["actions"]],
                text=(f"Complete independently replayed historical order, J={route['J']:g}, "
                      f"from {self.best_route}: {order}. Propose a complete order; you may "
                      f"explore new connections.")))
        return menu

    def followed(self, trace, option) -> bool:
        """Did this execution use the queried, exact state/action pair?"""
        if option.get("kind") == "whole_route":
            return [int(t) for t in trace.actions] == [int(t) for t in option["actions"]]
        k = int(option.get("step", 0))
        if k >= len(trace.actions):
            return False
        key = self.root if k == 0 else state_key(trace.states[k - 1], trace.rs[k - 1])
        if key != option.get("node"):
            return False
        action = option.get("action")
        return action is None or int(trace.actions[k]) == int(action)
