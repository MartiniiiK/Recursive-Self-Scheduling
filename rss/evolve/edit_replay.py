"""Persist verified improvements as training evidence, independently of the incumbent."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from rss.replay.composition import content_id
from rss.replay.edit_pairs import build_edit_pair


def _edit_source(row: dict, rollout: dict):
    if row["lane"] == "prefix_rollout":
        actions = rollout.get("source_actions")
        if actions:
            return actions, rollout["source_J"], rollout["source_cut"]
    anchor = row.get("anchor") or {}
    if anchor.get("parent_suffix"):
        prefix = anchor["prefix"]
        return (prefix + anchor["parent_suffix"] + (anchor.get("tail_after") or []),
                anchor.get("J"), len(prefix))
    return None


class EditReplay:
    def __init__(self, con, net, pn, window: int) -> None:
        self.con = con
        self.net = net
        self.pn = pn
        self.window = window
        con.execute(
            "create table if not exists edit_preference("
            "pair_id text primary key, timed_state text, source text, source_round integer, "
            "gain real, data_json text, attempted_round integer, accepted integer)")

    def collect(self, rows, rollout: dict, round_id: int, *, limit: int = 8) -> dict:
        candidates = []
        for row in rows:
            if row.get("J") is None or not row.get("exact") or not row.get("replay_ok"):
                continue
            source = _edit_source(row, rollout)
            if source is not None and source[1] is not None and row["J"] < source[1]:
                candidates.append((row, source))
        candidates.sort(key=lambda item: (item[0]["J"], item[0]["draw_id"]))
        return self._insert(candidates[:limit], round_id, "live")

    def _insert(self, candidates, round_id: int, origin: str) -> dict:
        added = rejected = 0
        for row, (parent, parent_J, cut) in candidates:
            pair = build_edit_pair(self.pn, parent, parent_J, row["actual"], row["J"],
                                   window=self.window, source_cut=cut)
            if pair is None:
                rejected += 1
                continue
            key = hashlib.sha256(repr((pair.prefix, pair.positive, pair.negative)).encode()).hexdigest()
            state = hashlib.sha256(repr((pair.state.marking, pair.state.residual)).encode()).hexdigest()
            inserted = self.con.execute(
                "insert or ignore into edit_preference("
                "pair_id, timed_state, source, source_round, gain, data_json) values (?, ?, ?, ?, ?, ?)",
                (key, state, f"{origin}:{row['draw_id']}", int(row.get("round", round_id)),
                 pair.parent_J - pair.edited_J, json.dumps(asdict(pair))))
            added += inserted.rowcount
        return {"verified_pairs_added": added, "rejected": rejected, "considered": len(candidates)}

    def import_run(self, path: str, *, limit: int = 32) -> dict:
        """Read old proposals as supervision. Their costs are independently checked."""
        uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as source:
            instances = {row[0] for row in source.execute("select distinct instance from route")}
            if instances != {self.net.name}:
                raise ValueError(f"edit replay source instances {sorted(instances)} "
                                 f"do not match {self.net.name}")
            routes = {key: (json.loads(actions), J) for key, actions, J in
                      source.execute("select route_id, actions_json, J from route")}
            moments = {r: (json.loads(data).get("prefix_rollout") or {}) for r, data in
                       source.execute("select round_id, metrics_json from round")}
            candidates = []
            for r, draw, lane, reason, raw, J, anchor in source.execute(
                "select round_id, draw_id, lane, origin_reason, actual_json, J, anchor_json "
                "from draw where round_id>0 and replay_ok=1 and exact=1 and J is not null "
                "order by J, round_id, slot"
            ):
                row = {"round": r, "draw_id": draw, "lane": lane,
                       "actual": json.loads(raw), "J": J,
                       "anchor": json.loads(anchor) if anchor else None}
                rollout = moments.get(r, {})
                parent = _edit_source(row, rollout)
                if parent is None and lane == "prefix_rollout":
                    source_id = str(reason).partition(":")[2]
                    stored = routes.get(source_id)
                    if stored is None:
                        stored = next(((entry["actions"], entry["J"]) for entry in
                                       (rollout.get("state") or {}).get("pool", ())
                                       if content_id(self.net.name, entry["actions"]) == source_id),
                                      None)
                    if stored is not None:
                        parent = (*stored, int(rollout.get("source_cut") or 0))
                if parent is not None and parent[1] is not None and J < parent[1]:
                    candidates.append((row, parent))
                    if len(candidates) >= limit:
                        break
        return self._insert(candidates, 0, Path(path).parent.name)

    def pending(self, limit: int) -> list:
        batch = []
        seen = set()
        for key, state, data in self.con.execute(
            "select pair_id, timed_state, data_json from edit_preference "
            "where attempted_round is null order by gain desc, source_round, pair_id"
        ):
            if state in seen:
                continue
            batch.append((key, json.loads(data)))
            seen.add(state)
            if len(batch) == limit:
                break
        return batch

    def mark_attempted(self, keys, round_id: int, accepted: bool) -> None:
        self.con.executemany(
            "update edit_preference set attempted_round=?, accepted=? where pair_id=?",
            [(int(round_id), int(accepted), key) for key in keys])
