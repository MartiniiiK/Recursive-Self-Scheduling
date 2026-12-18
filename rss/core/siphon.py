"""Sound goal impossibility certificates for RSS's ordinary timed P/T nets.

Waiting changes clocks only. The only way to put a token in a place is
through a transition in the input/output matrices. Do not use this guard
for a simulator with external arrivals or automatic token creation.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from rss.core.full_schedule import Net


MASK_MODE = "goal_siphon_v1"


class SiphonGuard:
    """Structural closure on empty places. No continuation is simulated."""

    def __init__(self, net: Net):
        self.n_t = net.n_t
        self._delta = net.plus - net.minus
        self._goal = tuple(map(int, np.flatnonzero(net.goal > 0)))
        # Arc multiplicities matter when firing. For the proof we only
        # require that every positive input must have at least one token.
        self._inputs = tuple(map(int, np.count_nonzero(net.minus, axis=0)))
        self._sources = tuple(t for t, n in enumerate(self._inputs) if not n)
        self._outputs = [tuple(map(int, np.flatnonzero(col))) for col in net.plus.T]
        self._consumers = [tuple(map(int, np.flatnonzero(row))) for row in net.minus]

    @lru_cache(maxsize=16384)
    def _closure(self, occupied: bytes) -> tuple[int, ...]:
        # Complement of the largest empty siphon. Mark every place that
        # could be replenished from outside the remaining empty set. Each
        # positive input arc is counted down once, even for self-loops.
        marked = bytearray(occupied)
        pending = list(self._inputs)
        ready = list(self._sources)
        for p, present in enumerate(marked):
            if present:
                for t in self._consumers[p]:
                    pending[t] -= 1
                    if pending[t] == 0:
                        ready.append(t)
        while ready:
            for p in self._outputs[ready.pop()]:
                if marked[p]:
                    continue
                marked[p] = 1
                for t in self._consumers[p]:
                    pending[t] -= 1
                    if pending[t] == 0:
                        ready.append(t)
        if all(marked[p] for p in self._goal):
            return ()
        return tuple(p for p, present in enumerate(marked) if not present)

    def certificate(self, marking) -> tuple[int, ...]:
        """Empty siphon intersecting the positive goal support, or no proof."""
        m = np.asarray(marking, dtype=np.int64).reshape(-1)
        if m.size != self._delta.shape[0] or np.any(m < 0):
            raise ValueError("invalid marking for siphon check")
        return self._closure((m > 0).tobytes())

    def after(self, marking, prefix):
        """Apply a sampled prefix in marking space without advancing clocks."""
        m = np.asarray(marking, dtype=np.int64).reshape(-1).copy()
        for t in prefix:
            if t == self.n_t:  # stop token
                break
            m += self._delta[:, t]
        return m

    def menu(self, marking, physical_actions):
        """Return effective menu and all proofs keyed by transition ID.

        If all physical choices have proofs, retain the original menu.
        Do not fabricate a physical deadlock or resample the prefix.
        """
        actions = tuple(map(int, physical_actions))
        m = np.asarray(marking, dtype=np.int64).reshape(-1)
        proofs = {}
        for t in actions:
            proof = self.certificate(m + self._delta[:, t])
            if proof:
                proofs[t] = proof
        kept = tuple(t for t in actions if t not in proofs)
        return kept or actions, proofs


def siphon_guard(net: Net) -> SiphonGuard:
    """Compile once per static task. Closure cache keys include the guard."""
    guard = getattr(net, "_siphon_guard", None)
    if guard is None:
        guard = net._siphon_guard = SiphonGuard(net)
    return guard
