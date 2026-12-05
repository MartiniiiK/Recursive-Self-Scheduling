"""Turn one replay answer into same-state continuation evidence for I2E."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from rss.core.full_schedule import Net, State, advance
from rss.intention.intention import anchored_relation_pool
from rss.replay.composition import content_id
from rss.replay.dynamic_replay import BRANCH, STATE, Record, ReplayController, ReplayError
from rss.replay.exec import state_key
from rss.replay.tree import Node


Completion = Tuple[str, float, Tuple[int, ...]]


@dataclass(frozen=True)
class AnchoredReplayEvidence:
    address: str
    prefix: Tuple[int, ...]
    start: State
    state_key: tuple
    completions: Tuple[Completion, ...]
    pool: list[dict]


def _completion(ctrl: ReplayController, record: Record, anchor: Node,
                key: tuple, mode: str) -> Optional[Completion]:
    if record.kind != mode or not record.exact_state:
        return None
    tree = ctrl.tree
    try:
        source = tree.nodes[ctrl.resolve(record.address)]
    except ReplayError:
        return None
    if mode == BRANCH:
        if source.parent != anchor.nid or source.action != record.action:
            return None
        # A branch record describes a child, but its firing is part of the
        # continuation from the shared parent that the model actually queried.
        cut = anchor
    else:
        if source.state != key or source.nid == anchor.nid:
            return None
        cut = source

    terminal_id = tree.best_terminal(source.nid)
    if terminal_id is None:
        return None
    terminal = tree.nodes[terminal_id]
    full = tuple(tree.prefix_actions(terminal_id))
    suffix = full[cut.depth:]
    remaining_cost = float(terminal.best_ms) - cut.g
    if not suffix or not math.isfinite(remaining_cost) or remaining_cost < -1e-6:
        return None
    reference = f"{content_id(tree.instance, full)}[{cut.depth}:{len(full)})"
    return reference, max(0.0, remaining_cost), suffix


def build_anchored_evidence(ctrl: ReplayController, result: dict, address: str,
                            net: Net, *, roller=None, max_pairs: int = 8,
                            max_relations: int = 24) -> Optional[AnchoredReplayEvidence]:
    """Read exact completions from the current answer without querying again.

    A nonempty answer can yield an anchor with no relations when its returned
    completions agree in order or duration. Marking-only records do not enter
    the evidence. The state key includes raw residual-time bytes for scoping
    in memory. Completion references are archive content IDs with suffix cuts.
    """
    mode = result.get("mode")
    records = result.get("records") or ()
    if mode not in (BRANCH, STATE) or not records:
        return None
    try:
        anchor_id = ctrl.resolve(address)
    except ReplayError:
        return None
    if result.get("address") != ctrl.address(anchor_id) or ctrl.instance != net.name:
        return None

    anchor = ctrl.tree.nodes[anchor_id]
    prefix = tuple(ctrl.tree.prefix_actions(anchor_id))
    if anchor_id == 0:
        start = advance(net, prefix, roller=roller)
    else:
        payload = anchor.state_payload
        if anchor.state is None or payload is None:
            return None
        start = State(tuple(payload["marking"]), tuple(payload["remaining"]), float(anchor.g))
    key = state_key({"marking": start.marking, "remaining": start.residual})
    if anchor.state is not None and anchor.state != key:
        return None

    by_suffix: dict[Tuple[int, ...], Completion] = {}
    for record in records:
        completion = _completion(ctrl, record, anchor, key, mode)
        if completion is None:
            continue
        reference, cost, suffix = completion
        previous = by_suffix.get(suffix)
        if previous is None or (cost, reference) < (previous[1], previous[0]):
            by_suffix[suffix] = completion
    if not by_suffix:
        return None
    completions = tuple(sorted(by_suffix.values(), key=lambda item: (item[1], item[0])))
    pool = anchored_relation_pool(completions, net, max_pairs=max_pairs, max_relations=max_relations)
    return AnchoredReplayEvidence(ctrl.address(anchor_id), prefix, start, key, completions, pool)
