"""Instance families and a structure-only router.

The previous framework used one global dispatch program for every Petri net and then
patched individual steps.  Two published results say that is the wrong decomposition:
OO-Harness shows the same harness edit can help one task group and hurt another, and
HDA shows per-instance patching is indistinguishable from a dataset shortcut.  So we
specialise at the *family* level and route using observable structure only.

A family is a cluster of instances with a similar structural signature.  The router
never sees an instance name -- only the signature -- so it cannot leak.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .evaluator import Evaluator
from .features import PNFeatures


@dataclass(frozen=True)
class Signature:
    n_jobs: int
    n_resources: int
    n_transitions: int
    n_places: int
    mean_chain: float      # average operations per job chain
    depth_ratio: float     # critical path / total job work in (0, 1]
    contention: float      # resources shared by >=2 chains, normalised

    def vector(self) -> List[float]:
        return [self.n_jobs, self.n_resources, self.n_transitions / 10.0,
                self.depth_ratio * 3.0, self.contention * 3.0]


def signature_of(pf: PNFeatures) -> Signature:
    n_jobs = max(pf.n_jobs, 1)
    n_res = int(pf.is_res.sum())
    chains = [0] * n_jobs
    for t in range(pf.n_t):
        j = int(pf.job_of[t])
        if 0 <= j < n_jobs:
            chains[j] += 1
    mean_chain = float(np.mean(chains)) if chains else 0.0
    total_work = float(pf.job_work.sum()) or 1.0
    depth_ratio = float(np.clip(pf.cp_max / total_work, 0.0, 1.0))

    # fraction of resource places consumed by more than one transition
    shared = sum(1 for p in range(pf.n_p) if pf.is_res[p] and int((pf.lminus[p] > 0).sum()) > 1)
    contention = shared / max(n_res, 1)

    return Signature(n_jobs, n_res, pf.n_t, pf.n_p, mean_chain, depth_ratio, contention)


def kmeans(points: Sequence[Sequence[float]], k: int, iters: int = 60) -> List[int]:
    """Deterministic k-means (farthest-point init).  Small n, so no numpy tricks needed."""
    n = len(points)
    k = max(1, min(k, n))
    P = np.asarray(points, dtype=float)
    mu = P.mean(axis=0)
    sd = P.std(axis=0)
    sd[sd < 1e-9] = 1.0
    P = (P - mu) / sd

    centres = [P[0]]
    while len(centres) < k:
        d = np.min([np.linalg.norm(P - c, axis=1) for c in centres], axis=0)
        centres.append(P[int(np.argmax(d))])
    C = np.asarray(centres)

    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        d = np.linalg.norm(P[:, None, :] - C[None, :, :], axis=2)
        new = np.argmin(d, axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            if np.any(labels == j):
                C[j] = P[labels == j].mean(axis=0)
    return [int(x) for x in labels]


def build_families(evaluator: Evaluator, instances: List[str], k: int = 3) -> Dict[str, List[str]]:
    """Group instances into families by structural signature."""
    sigs = {n: signature_of(evaluator.features(n)) for n in instances}
    labels = kmeans([sigs[n].vector() for n in instances], k)
    fams: Dict[str, List[str]] = {}
    for name, lab in zip(instances, labels):
        fams.setdefault(f"F{lab}", []).append(name)
    # families with a single member cannot be validated -> keep them, but mark them
    return dict(sorted(fams.items()))


def describe_family(evaluator: Evaluator, members: List[str]) -> dict:
    sigs = [signature_of(evaluator.features(m)) for m in members]
    return {
        "members": list(members),
        "n_jobs": round(float(np.mean([s.n_jobs for s in sigs])), 2),
        "n_resources": round(float(np.mean([s.n_resources for s in sigs])), 2),
        "n_transitions": round(float(np.mean([s.n_transitions for s in sigs])), 1),
        "depth_ratio": round(float(np.mean([s.depth_ratio for s in sigs])), 3),
        "contention": round(float(np.mean([s.contention for s in sigs])), 3),
    }


def route(evaluator: Evaluator, instance: str, family_centroids: Dict[str, np.ndarray]) -> str:
    """Pick the family whose centroid is closest in signature space (observable only)."""
    v = np.asarray(signature_of(evaluator.features(instance)).vector())
    best, bestd = None, float("inf")
    for fam, c in family_centroids.items():
        d = float(np.linalg.norm(v - c))
        if d < bestd - 1e-12:
            best, bestd = fam, d
    return best or ""
