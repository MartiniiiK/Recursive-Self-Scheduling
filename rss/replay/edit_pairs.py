"""Construct comparable supervision from an independently verified branch edit."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from rss.core.full_schedule import State
from rss.replay.composition import replay_exact


@dataclass(frozen=True)
class EditPair:
    """Two executable continuations from one timed prefix."""

    prefix: Tuple[int, ...]
    positive: Tuple[int, ...]
    negative: Tuple[int, ...]
    tail: Tuple[int, ...]
    state: State
    parent_J: float
    edited_J: float
    child_J: float
    source_cut: int
    divergence: int
    positive_terminal: bool
    negative_terminal: bool

    @property
    def position(self) -> int:
        return len(self.prefix)


def build_edit_pair(pn, parent_actions: Sequence[int], parent_J: float,
                    child_actions: Sequence[int], child_J: float, *,
                    window: int, source_cut: int = 0) -> Optional[EditPair]:
    """Verify a full-suffix pair or a fixed-budget edit that preserves the parent tail.

    The first divergent firing locates the edit. Its successors may differ too, so
    the measured benefit belongs to the whole verified continuation. For a bounded
    edit, the positive window has to improve the exact splice with the parent's
    untouched tail. A nearby earlier cut is allowed to end the edit before a later
    difference. At most four window splices are considered.
    """
    if window < 0:
        raise ValueError("edit window must be non-negative")
    parent, child = tuple(map(int, parent_actions)), tuple(map(int, child_actions))
    if not (math.isfinite(parent_J) and math.isfinite(child_J) and child_J < parent_J):
        return None
    divergence = next((i for i, (p, c) in enumerate(zip(parent, child)) if p != c), None)
    if divergence is None or not 0 <= source_cut <= divergence:
        return None

    parent_run, child_run = replay_exact(pn, parent), replay_exact(pn, child)
    parent_J_measured, child_J_measured = parent_run["J"], child_run["J"]
    if (parent_J_measured is None or child_J_measured is None
            or not math.isclose(parent_J_measured, parent_J, rel_tol=0, abs_tol=1e-6)
            or not math.isclose(child_J_measured, child_J, rel_tol=0, abs_tol=1e-6)
            or child_J_measured >= parent_J_measured):
        return None

    cut = divergence
    if window == 0:
        positive, negative = child[cut:], parent[cut:]
        tail = ()
        edited_J = child_J_measured
    else:
        best = None
        earliest = max(source_cut, divergence - min(3, window - 1))
        for start in range(divergence, earliest - 1, -1):
            end = min(start + window, len(parent))
            if end > len(child):
                continue
            replacement, untouched = child[start:end], parent[end:]
            candidate = parent[:start] + replacement + untouched
            edited = child_run if candidate == child else replay_exact(pn, candidate)
            new_J = edited["J"]
            if new_J is not None and new_J < (best[0] if best else parent_J_measured):
                best = (new_J, start, replacement, parent[start:end], untouched)
        if best is None:
            return None
        edited_J, cut, positive, negative, tail = best

    if cut:
        index = cut - 1
        start = State(parent_run["markings"][index], parent_run["rs"][index],
                      parent_run["g"][index])
    else:
        marking, residual = pn.get_initial_state()
        start = State(tuple(int(x) for x in marking.ravel()),
                      tuple(float(x) for x in residual.ravel()), 0.0)
    return EditPair(prefix=parent[:cut], positive=positive, negative=negative,
                    tail=tail, state=start, parent_J=parent_J_measured,
                    edited_J=edited_J, child_J=child_J_measured,
                    source_cut=source_cut, divergence=divergence,
                    positive_terminal=not tail, negative_terminal=not tail)
