"""Feature extraction for the timed-Petri-net dispatcher.

At every decision step the dispatcher sees the set of *enabled* transitions and must
pick one.  Every candidate is mapped to an interpretable feature vector, so a dispatch
rule becomes a small weight vector -- an artifact the RSI loop can read, critique and
rewrite.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.environ.get(
    "RSS_ENV",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "env")))

from PN import PN  # noqa: E402


def assign_place_to_job(pn: PN) -> List[int]:
    """Same semantics as ``Utils._assign_place_to_job`` but without the plotting deps.

    Resource places get -1; start / operation / end places inherit the job id of the
    start place their token flow originates from.
    """
    n_p, n_t = int(pn.N_P), int(pn.N_T)
    job_of = [-1] * n_p
    start_places = [p for p in range(n_p) if pn.StartM[p] > 0 and pn.GoalM[p] == 0]

    def is_res(p2: int) -> bool:
        return pn.StartM[p2] > 0 and pn.GoalM[p2] > 0 and pn.StartM[p2] == pn.GoalM[p2]

    for job_id, sp in enumerate(start_places):
        queue = [sp]
        visited = set()
        while queue:
            p = queue.pop(0)
            if p in visited:
                continue
            visited.add(p)
            job_of[p] = job_id
            for t in range(n_t):
                if pn.LMINUS[p, t] > 0:
                    for p2 in range(n_p):
                        if pn.LPLUS[p2, t] > 0 and not is_res(p2) and p2 not in visited:
                            queue.append(p2)
    return job_of

FEATURE_NAMES = [
    "b_nn",        # standardised frozen-policy logit                    (prior)
    "t_op",        # processing time of the token produced by t
    "t_cp",        # longest remaining processing path after t          (critical path)
    "t_ops",       # operations left on t's chain
    "t_jobrem",    # remaining work of t's job
    "t_delta",     # clock advance if t fires now
    "t_slack",     # min remaining time over t's input tokens
    "t_newly",     # transitions that become enabled after firing t
    "t_block",     # enabled transitions that stay enabled after firing t
    "t_conflict",  # other enabled transitions sharing an input place with t
    "t_queued",    # tokens already waiting at t's output place
    "t_fifo",      # rank of first-enable time (0 = waited longest)
]


def _is_resource(pn: PN, p: int) -> bool:
    s, g = int(pn.StartM[p]), int(pn.GoalM[p])
    return s > 0 and g > 0 and s == g


class PNFeatures:
    """Static structure of one instance plus dynamic per-state candidate features."""

    def __init__(self, pn: PN):
        self.pn = pn
        self.n_p = int(pn.N_P)
        self.n_t = int(pn.N_T)
        self.lminus = np.asarray(pn.LMINUS, dtype=np.int32)
        self.lplus = np.asarray(pn.LPLUS, dtype=np.int32)
        self.op_times = np.asarray(pn.operationTimes, dtype=np.float64)

        self.pre_places = [np.where(self.lminus[:, t] > 0)[0].tolist() for t in range(self.n_t)]
        self.post_places = [np.where(self.lplus[:, t] > 0)[0].tolist() for t in range(self.n_t)]
        self.is_res = np.array([_is_resource(pn, p) for p in range(self.n_p)], dtype=bool)

        self.op_place_of = [-1] * self.n_t
        for t in range(self.n_t):
            for p in self.post_places[t]:
                if not self.is_res[p]:
                    self.op_place_of[t] = int(p)
                    break
        self.pre_op = [[p for p in self.pre_places[t] if self.op_times[p] > 0] for t in range(self.n_t)]
        self.post_op = [[p for p in self.post_places[t] if not self.is_res[p]] for t in range(self.n_t)]

        job_of_place = assign_place_to_job(pn)
        self.job_of_place = np.asarray(job_of_place, dtype=np.int32)
        jm = [int(self.job_of_place[self.op_place_of[t]]) if self.op_place_of[t] >= 0 else -1
              for t in range(self.n_t)]
        self.job_of = np.asarray(jm, dtype=np.int32)
        self.n_jobs = max(1, (max(jm) + 1) if jm else 1)

        # successor relation through non-resource places
        self.succ: List[List[int]] = [[] for _ in range(self.n_t)]
        for u in range(self.n_t):
            for p in self.post_places[u]:
                if self.is_res[p]:
                    continue
                for v in range(self.n_t):
                    if self.lminus[p, v] > 0:
                        self.succ[u].append(v)

        self.cp_after = np.zeros(self.n_t, dtype=np.float64)
        self.ops_after = np.zeros(self.n_t, dtype=np.float64)
        for u in reversed(self._topo_order()):
            best_cp, best_ops = 0.0, 0.0
            for v in self.succ[u]:
                if self.cp_after[v] > best_cp:
                    best_cp, best_ops = self.cp_after[v], self.ops_after[v]
            own = float(self.op_times[self.op_place_of[u]]) if self.op_place_of[u] >= 0 else 0.0
            self.cp_after[u] = own + best_cp
            self.ops_after[u] = (1.0 if own > 0 else 0.0) + best_ops
        self.cp_max = float(max(self.cp_after.max(), 1.0))

        # --- precomputed local checks: does firing t change enabling of v? -------
        self.checks: List[List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = []
        for t in range(self.n_t):
            touched = set(self.pre_places[t]) | set(self.post_places[t])
            chk: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
            for v in range(self.n_t):
                if v == t:
                    continue
                ps = [p for p in self.pre_places[v] if p in touched]
                if not ps:
                    continue
                pa = np.asarray(ps, dtype=np.int32)
                chk.append((v, pa, self.lminus[pa, v].astype(np.int64),
                            (self.lplus[pa, t] - self.lminus[pa, t]).astype(np.int64)))
            self.checks.append(chk)
        self.pre_sets = [set(self.pre_places[t]) for t in range(self.n_t)]

        # per-job remaining work: iterate over *operation places*, not transitions, so a
        # place that two transitions write to is not counted twice
        self.job_work = np.zeros(self.n_jobs, dtype=np.float64)
        for p in range(self.n_p):
            if self.is_res[p] or self.op_times[p] <= 0:
                continue
            j = int(self.job_of_place[p])
            if 0 <= j < self.n_jobs:
                self.job_work[j] += float(self.op_times[p])
        self.job_work_max = float(max(self.job_work.max(), 1.0))
        self.horizon = float(max(self.cp_max, self.job_work.sum(), 1.0))

    def _topo_order(self) -> List[int]:
        indeg = [0] * self.n_t
        for u in range(self.n_t):
            for v in self.succ[u]:
                indeg[v] += 1
        stack = [u for u in range(self.n_t) if indeg[u] == 0]
        out: List[int] = []
        while stack:
            u = stack.pop()
            out.append(u)
            for v in self.succ[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    stack.append(v)
        if len(out) != self.n_t:
            out = list(range(self.n_t))
        return out

    # ------------------------------------------------------------------ dynamic
    def candidate_features(
        self,
        M: np.ndarray,
        R: np.ndarray,
        enabled: np.ndarray,
        nn_logits: Optional[np.ndarray],
        ctx: Dict[str, object],
    ) -> Tuple[List[int], Dict[str, np.ndarray]]:
        acts = np.where(enabled[: self.n_t] > 0)[0]
        k = int(acts.size)
        if k == 0:
            return [], {}

        acts_list, raw = self._raw(M, R, enabled, nn_logits, ctx, acts)

        def z(v: np.ndarray) -> np.ndarray:
            s = v.std()
            return np.zeros_like(v) if s < 1e-9 else (v - v.mean()) / s

        feats = {
            "b_nn": z(raw["b_nn"]),
            "t_op": z(raw["op_t"]),
            "t_cp": z(raw["cp"] / self.cp_max),
            "t_ops": z(raw["ops"]),
            "t_jobrem": z(raw["jobrem"] / self.job_work_max),
            "t_delta": z(raw["delta"] / self.horizon),
            "t_slack": z(raw["slack"] / self.horizon),
            "t_newly": z(raw["newly"]),
            "t_block": z(raw["kept"]),
            "t_conflict": z(raw["conflict"]),
            "t_queued": z(raw["queued"]),
            "t_fifo": z(-raw["fifo"]),
        }
        return acts_list, feats

    def raw_candidates(self, M: np.ndarray, R: np.ndarray, enabled: np.ndarray,
                       ctx: Dict[str, object]) -> Tuple[List[int], Dict[str, np.ndarray]]:
        """The same candidates in physical units.

        The policy consumes z-scores, which are scale-free but unreadable for
        anything that has to reason about them in words (the Agent, or a human
        reading a log).  This returns clock advances, remaining work and counts as
        they actually are.
        """
        acts = np.where(enabled[: self.n_t] > 0)[0]
        if int(acts.size) == 0:
            return [], {}
        return self._raw(M, R, enabled, None, ctx, acts)

    def _raw(self, M, R, enabled, nn_logits, ctx, acts):
        k = int(acts.size)

        op = self.op_times
        Mi = M.astype(np.int64)
        fifo_first: Dict[int, int] = ctx["fifo_first"]  # type: ignore[assignment]
        tick = int(ctx["tick"])
        fired_work: np.ndarray = ctx["fired_work"]  # type: ignore[assignment]
        n_slots = R.shape[1]

        delta = np.zeros(k)
        slack = np.zeros(k)
        for i in range(k):
            t = int(acts[i])
            d, mn = 0.0, float("inf")
            for p in self.pre_op[t]:
                idx = int(Mi[p]) - 1
                if 0 <= idx < n_slots:
                    v = float(R[p, idx])
                    if v > d:
                        d = v
                    if v < mn:
                        mn = v
            delta[i] = d
            slack[i] = 0.0 if mn == float("inf") else mn

        enabled_set = set(int(x) for x in acts)
        newly = np.zeros(k)
        kept = np.zeros(k)
        for i in range(k):
            t = int(acts[i])
            new_c = 0
            lost_c = 0
            for v, pa, need, dm in self.checks[t]:
                now = bool(np.all(Mi[pa] + dm >= need))
                if now:
                    if v not in enabled_set:
                        new_c += 1
                elif v in enabled_set:
                    lost_c += 1
            newly[i] = new_c
            kept[i] = k - 1 - lost_c

        conflict = np.zeros(k)
        for i in range(k):
            t = int(acts[i])
            s = self.pre_sets[t]
            conflict[i] = sum(1 for u in acts if int(u) != t and s & self.pre_sets[int(u)])

        op_t = np.zeros(k)
        cp = np.zeros(k)
        ops = np.zeros(k)
        jobrem = np.zeros(k)
        queued = np.zeros(k)
        for i in range(k):
            t = int(acts[i])
            op_t[i] = float(op[self.op_place_of[t]]) if self.op_place_of[t] >= 0 else 0.0
            cp[i] = self.cp_after[t]
            ops[i] = self.ops_after[t]
            j = int(self.job_of[t])
            jobrem[i] = max(self.job_work[j] - float(fired_work[j]), 0.0) if 0 <= j < self.n_jobs else 0.0
            queued[i] = float(sum(int(Mi[p]) for p in self.post_op[t]))

        b_nn = (np.array([float(nn_logits[int(t)]) for t in acts], dtype=np.float64)
                if nn_logits is not None else np.zeros(k))
        fifo = np.array([float(fifo_first.get(int(t), tick)) for t in acts])

        raw = {"op_t": op_t, "cp": cp, "ops": ops, "jobrem": jobrem,
               "delta": delta, "slack": slack, "newly": newly, "kept": kept,
               "conflict": conflict, "queued": queued, "fifo": fifo, "b_nn": b_nn}
        return [int(t) for t in acts], raw
