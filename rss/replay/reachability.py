"""Partial reachability graph over ``(M, R)`` with a single-writer publish model.

The loop this serves is different from the proposal-table loop: instead of editing
one decision of a verified schedule, it samples complete trajectories from the
initial state, verifies them independently, and learns from the comparison
between complete schedules.  That makes the graph the *only* memory the round
context is allowed to read, so the graph has to be a real store with a real
transaction boundary rather than a dict that everyone mutates.

Three properties are load-bearing.

**Physical identity.**  A state is the exact pair ``(M, R)``: the marking, plus
the float32 bytes of the remaining-time matrix and its shape.  Two prefixes that
reach the same pair share one node; two prefixes that reach the same marking at
different clocks do not.  Float bytes are compared, not a rounded copy: the
simulator's own deadlock decisions turn on distinctions that ``int(round(x))``
erases, which is exactly the mistake an earlier in-memory index made.

**Path identity is separate from state identity.**  A node is a physical state; a
prefix is a walk, with its own accumulated clock ``g``, depth and policy context.
Repeated samples of the same action sequence share the prefix, but each sample is
its own row: the training set is per sample, the graph is per fact.

**Candidates are staged, never published mid-round.**  ``stage_verified`` returns
a ``GraphDelta`` held in memory; only ``commit_round`` writes it, inside one
SQLite transaction together with the round manifest.  A reader can therefore never
see an edge that was discovered by the round it is currently sampling, and a crash
before the commit leaves the previous snapshot intact.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import struct
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA_VERSION = 1
SIM_SEMANTICS = "pn-spiral-2026-11-29"      # bump when the successor rule changes

_SCHEMA = """
CREATE TABLE IF NOT EXISTS case_meta (
  case_hash TEXT PRIMARY KEY,
  instance TEXT NOT NULL,
  system TEXT NOT NULL,
  lotsize INTEGER NOT NULL,
  pn_hash TEXT NOT NULL,
  semantics TEXT NOT NULL,
  root_sid INTEGER
);
CREATE TABLE IF NOT EXISTS states (
  sid INTEGER PRIMARY KEY AUTOINCREMENT,
  case_hash TEXT NOT NULL,
  m_key TEXT NOT NULL,
  r_shape TEXT NOT NULL,
  r_bytes BLOB NOT NULL,
  enabled BLOB,
  terminal INTEGER NOT NULL DEFAULT 0,
  first_round INTEGER NOT NULL,
  UNIQUE (case_hash, m_key, r_shape, r_bytes)
);
CREATE TABLE IF NOT EXISTS edges (
  src_sid INTEGER NOT NULL,
  tid INTEGER NOT NULL,
  dst_sid INTEGER NOT NULL,
  delta REAL NOT NULL,
  first_round INTEGER NOT NULL,
  visits INTEGER NOT NULL DEFAULT 1,
  PRIMARY KEY (src_sid, tid)
);
CREATE TABLE IF NOT EXISTS edge_conflicts (
  src_sid INTEGER NOT NULL,
  tid INTEGER NOT NULL,
  dst_sid INTEGER NOT NULL,
  delta REAL NOT NULL,
  round INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS prefixes (
  pid INTEGER PRIMARY KEY AUTOINCREMENT,
  parent_pid INTEGER NOT NULL,
  tid INTEGER NOT NULL,
  sid INTEGER NOT NULL,
  depth INTEGER NOT NULL,
  g REAL NOT NULL,
  UNIQUE (parent_pid, tid)
);
CREATE TABLE IF NOT EXISTS paths (
  path_id INTEGER PRIMARY KEY AUTOINCREMENT,
  case_hash TEXT NOT NULL,
  end_pid INTEGER NOT NULL,
  outcome TEXT NOT NULL,
  J REAL,
  signature TEXT,
  n_steps INTEGER NOT NULL,
  source TEXT,
  first_round INTEGER NOT NULL,
  UNIQUE (case_hash, end_pid, outcome)
);
CREATE TABLE IF NOT EXISTS samples (
  episode_id TEXT PRIMARY KEY,
  case_hash TEXT NOT NULL,
  round INTEGER NOT NULL,
  group_id TEXT NOT NULL,
  slot_id INTEGER NOT NULL,
  path_id INTEGER,
  policy_version TEXT,
  graph_round INTEGER NOT NULL,
  outcome TEXT,
  J REAL,
  reward REAL,
  sim_steps INTEGER,
  decisions INTEGER,
  file_offset INTEGER,
  verify_ok INTEGER
);
CREATE TABLE IF NOT EXISTS observations (
  observation_id TEXT PRIMARY KEY,
  model_version TEXT,
  tokenizer_version TEXT,
  template_version TEXT,
  n_tokens INTEGER NOT NULL,
  ids BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS rounds (
  r INTEGER PRIMARY KEY,
  seed INTEGER,
  adapter_sha TEXT,
  optim_sha TEXT,
  data_sha TEXT,
  manifest_sha TEXT,
  baseline REAL,
  incumbent REAL,
  budget_json TEXT,
  committed_at TEXT
);
"""


# --------------------------------------------------------------- physical keys
def physical_key(marking: Sequence[int], remaining: Sequence[float]
                 ) -> Tuple[str, str, bytes]:
    """The exact key of a state: marking text, ``R`` length, ``R`` bytes.

    The remaining times are **flattened** before packing.  ``EpisodeTask`` records
    them flattened, so a caller that happens to hold the ``(P, K)`` matrix would
    otherwise produce a second key for the same physical state: the first version
    of this function did exactly that and the root state ended up stored twice,
    once with shape ``PxK`` and once with shape ``P*K``.

    The bytes are little-endian float32 and are compared as bytes; a non-finite
    value is a recording fault, not a state, so it is rejected instead of being
    folded into the index.
    """
    m = np.asarray(marking, dtype=np.int64).ravel()
    r = np.asarray(remaining, dtype="<f4").ravel()
    if not np.all(np.isfinite(r)):
        raise ValueError("non-finite remaining time in physical state")
    m_key = ",".join(str(int(x)) for x in m)
    return m_key, str(int(r.size)), r.astype("<f4").tobytes(order="C")


def key_from_state(state: Dict[str, Sequence]) -> Tuple[str, str, bytes]:
    return physical_key(state["marking"], state["remaining"])


def case_hash(instance: str, pn_paths: Sequence[str] = (),
              semantics: str = SIM_SEMANTICS) -> str:
    """Identity of one (system, lot size) case.

    The PN files are hashed by content, so two runs that load the same case share a
    graph and two runs that load a different lot size never do, even if the name
    looks similar.
    """
    h = hashlib.sha256()
    h.update(instance.encode("utf-8"))
    h.update(b"|")
    h.update(semantics.encode("utf-8"))
    for p in pn_paths:
        try:
            with open(p, "rb") as f:
                h.update(f.read())
        except OSError:
            h.update(p.encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()[:32]


# ------------------------------------------------------------------- evidence
@dataclass
class EdgeEvidence:
    tid: int
    dst_sid: int
    delta: float
    visits: int
    first_round: int

    def to_dict(self) -> dict:
        return {"tid": int(self.tid), "dst_sid": int(self.dst_sid),
                "delta": float(self.delta), "visits": int(self.visits),
                "first_round": int(self.first_round)}


@dataclass
class StateEvidence:
    """What the graph knows about one exact physical state."""

    sid: int
    first_round: int
    terminal: bool
    prefix_count: int
    edges: List[EdgeEvidence] = field(default_factory=list)
    suffix_cost: Optional[float] = None      # J - g of the cheapest known suffix
    suffix_hops: Optional[int] = None
    suffix_path_id: Optional[int] = None

    def to_dict(self) -> dict:
        return {"sid": int(self.sid), "first_round": int(self.first_round),
                "terminal": bool(self.terminal),
                "prefix_count": int(self.prefix_count),
                "edges": [e.to_dict() for e in self.edges],
                "suffix_cost": self.suffix_cost, "suffix_hops": self.suffix_hops,
                "suffix_path_id": self.suffix_path_id}


@dataclass
class PathSlice:
    path_id: int
    outcome: str
    J: Optional[float]
    n_steps: int
    steps: List[dict]                      # tid, sid, g, delta, resources

    def to_dict(self) -> dict:
        return {"path_id": int(self.path_id), "outcome": self.outcome,
                "J": self.J, "n_steps": int(self.n_steps), "steps": self.steps}


@dataclass
class PathComparison:
    left_id: int
    right_id: int
    left_J: Optional[float]
    right_J: Optional[float]
    aligned: List[dict]
    shared_states: int

    def to_dict(self) -> dict:
        return {"left_id": int(self.left_id), "right_id": int(self.right_id),
                "left_J": self.left_J, "right_J": self.right_J,
                "shared_states": int(self.shared_states),
                "aligned": self.aligned}


@dataclass
class Overview:
    best_path: Optional[dict]
    successes: List[dict]
    failures: List[dict]
    n_states: int
    n_edges: int
    n_paths: int
    n_completed: int
    n_deadlock: int

    def to_dict(self) -> dict:
        return {"best_path": self.best_path, "successes": self.successes,
                "failures": self.failures, "n_states": self.n_states,
                "n_edges": self.n_edges, "n_paths": self.n_paths,
                "n_completed": self.n_completed, "n_deadlock": self.n_deadlock}


@dataclass
class GraphDelta:
    """Verified facts of one episode, held until the round commits."""

    case_hash: str
    round: int
    states: List[dict] = field(default_factory=list)   # m_key, r_shape, r_bytes, enabled, terminal
    edges: List[dict] = field(default_factory=list)    # src idx, tid, dst idx, delta
    conflicts: List[dict] = field(default_factory=list)
    prefix: List[dict] = field(default_factory=list)   # parent idx, tid, sid idx, depth, g
    path: Optional[dict] = None
    episode_id: str = ""
    signature: Optional[str] = None
    verdict: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"case_hash": self.case_hash, "round": self.round,
                "n_states": len(self.states), "n_edges": len(self.edges),
                "n_conflicts": len(self.conflicts), "n_prefix": len(self.prefix),
                "path": self.path, "episode_id": self.episode_id,
                "verdict": self.verdict}


def resource_signature(pf, actions: Sequence[int]) -> str:
    """Per-resource order of operation starts, zero-delta starts included."""
    by_res: Dict[int, List[int]] = {}
    for a in actions:
        t = int(a)
        if pf.op_place_of[t] < 0:
            continue
        for p in pf.pre_places[t]:
            if bool(pf.is_res[p]):
                by_res.setdefault(int(p), []).append(t)
    return ";".join(f"{p}:{'-'.join(str(x) for x in ts)}"
                    for p, ts in sorted(by_res.items()))


class GraphView:
    """Read-only snapshot of the committed graph."""

    def __init__(self, conn: sqlite3.Connection, case: str, snapshot_round: int):
        self.case = case
        self.snapshot_round = int(snapshot_round)
        self._states: Dict[Tuple[str, str, bytes], int] = {}
        self._sid_key: Dict[int, Tuple[str, str, bytes]] = {}
        self._first_round: Dict[int, int] = {}
        self._terminal: Dict[int, bool] = {}
        self._edges: Dict[int, Dict[int, Tuple[int, float, int, int]]] = {}
        self._parents: Dict[int, Tuple[int, int, int, float]] = {}   # pid -> (parent, tid, sid, g)
        self._children: Dict[int, Dict[int, int]] = {}
        self._paths: Dict[int, dict] = {}
        self._prefix_count: Dict[int, int] = {}
        self._suffix: Dict[int, Tuple[float, int, int]] = {}
        self._load(conn)

    # ------------------------------------------------------------------ loading
    def _load(self, conn: sqlite3.Connection) -> None:
        for sid, m_key, r_shape, r_bytes, terminal, fr in conn.execute(
                "SELECT sid, m_key, r_shape, r_bytes, terminal, first_round "
                "FROM states WHERE case_hash=?", (self.case,)):
            k = (m_key, r_shape, bytes(r_bytes))
            self._states[k] = int(sid)
            self._sid_key[int(sid)] = k
            self._first_round[int(sid)] = int(fr)
            self._terminal[int(sid)] = bool(terminal)
        for src, tid, dst, delta, visits, fr in conn.execute(
                "SELECT e.src_sid, e.tid, e.dst_sid, e.delta, e.visits, e.first_round "
                "FROM edges e JOIN states s ON s.sid=e.src_sid WHERE s.case_hash=?",
                (self.case,)):
            self._edges.setdefault(int(src), {})[int(tid)] = (
                int(dst), float(delta), int(visits), int(fr))
        for pid, parent, tid, sid, g in conn.execute(
                "SELECT p.pid, p.parent_pid, p.tid, p.sid, p.g FROM prefixes p "
                "JOIN states s ON s.sid=p.sid WHERE s.case_hash=?", (self.case,)):
            self._parents[int(pid)] = (int(parent), int(tid), int(sid), float(g))
            self._children.setdefault(int(parent), {})[int(tid)] = int(pid)
            self._prefix_count[int(sid)] = self._prefix_count.get(int(sid), 0) + 1
        for row in conn.execute(
                "SELECT path_id, end_pid, outcome, J, signature, n_steps, source, "
                "first_round FROM paths WHERE case_hash=?", (self.case,)):
            self._paths[int(row[0])] = {
                "path_id": int(row[0]), "end_pid": int(row[1]), "outcome": row[2],
                "J": (None if row[3] is None else float(row[3])),
                "signature": row[4], "n_steps": int(row[5]), "source": row[6],
                "first_round": int(row[7])}
        # cheapest verified suffix per state: cost J-g, tie broken by hops, then id
        for p in self._paths.values():
            if p["outcome"] != "completed" or p["J"] is None:
                continue
            chain = self._chain(p["end_pid"])
            end_depth = len(chain)
            for depth, pid in enumerate(chain):
                sid = self._parents[pid][2]
                g = self._parents[pid][3]
                cost = float(p["J"]) - g
                hops = end_depth - depth
                cur = self._suffix.get(sid)
                if cur is None or (cost, hops, p["path_id"]) < cur:
                    self._suffix[sid] = (cost, hops, p["path_id"])

    def _chain(self, pid: int) -> List[int]:
        out: List[int] = []
        while pid and pid in self._parents:
            out.append(pid)
            pid = self._parents[pid][0]
        return out[::-1]

    # ------------------------------------------------------------------- queries
    def sid_of(self, key: Tuple[str, str, bytes]) -> Optional[int]:
        return self._states.get(key)

    def state(self, exact_key: Tuple[str, str, bytes]) -> Optional[StateEvidence]:
        sid = self._states.get(exact_key)
        if sid is None:
            return None
        edges = [EdgeEvidence(tid=t, dst_sid=v[0], delta=v[1], visits=v[2],
                              first_round=v[3])
                 for t, v in sorted(self._edges.get(sid, {}).items())]
        suf = self._suffix.get(sid)
        return StateEvidence(sid=sid, first_round=self._first_round.get(sid, 0),
                             terminal=self._terminal.get(sid, False),
                             prefix_count=self._prefix_count.get(sid, 0),
                             edges=edges,
                             suffix_cost=None if suf is None else suf[0],
                             suffix_hops=None if suf is None else suf[1],
                             suffix_path_id=None if suf is None else suf[2])

    def edge_tried(self, sid: int, tid: int) -> bool:
        return int(tid) in self._edges.get(int(sid), {})

    def overview(self, *, success_limit: int = 3, failure_limit: int = 2) -> Overview:
        done = [p for p in self._paths.values()
                if p["outcome"] == "completed" and p["J"] is not None]
        dead = [p for p in self._paths.values() if p["outcome"] == "deadlock"]
        done.sort(key=lambda p: (p["J"], p["path_id"]))
        # one representative per resource order first, then the rest by J
        picked, seen = [], set()
        for p in done:
            sig = p["signature"] or ""
            if sig in seen:
                continue
            seen.add(sig)
            picked.append(p)
            if len(picked) >= success_limit:
                break
        if len(picked) < success_limit:
            for p in done:
                if p in picked:
                    continue
                picked.append(p)
                if len(picked) >= success_limit:
                    break
        fails = sorted(dead, key=lambda p: (-p["n_steps"], p["path_id"]))[:failure_limit]
        best = None
        if done:
            b = done[0]
            best = {"path_id": b["path_id"], "J": b["J"], "n_steps": b["n_steps"],
                    "signature": b["signature"], "first_round": b["first_round"]}
        return Overview(best_path=best,
                        successes=[{"path_id": p["path_id"], "J": p["J"],
                                    "n_steps": p["n_steps"],
                                    "signature": p["signature"]} for p in picked],
                        failures=[{"path_id": p["path_id"], "n_steps": p["n_steps"]}
                                  for p in fails],
                        n_states=len(self._states),
                        n_edges=sum(len(v) for v in self._edges.values()),
                        n_paths=len(self._paths), n_completed=len(done),
                        n_deadlock=len(dead))

    def read_path(self, path_id: int, *, start: int = 0,
                  stop: Optional[int] = None) -> Optional[PathSlice]:
        p = self._paths.get(int(path_id))
        if p is None:
            return None
        chain = self._chain(p["end_pid"])
        stop = len(chain) if stop is None else min(int(stop), len(chain))
        steps = []
        for pid in chain[int(start):stop]:
            parent, tid, sid, g = self._parents[pid]
            delta = self._edges.get(parent, {}).get(tid, (0, 0.0, 0, 0))[1]
            steps.append({"pid": pid, "tid": tid, "sid": sid,
                          "g": g, "delta": delta})
        return PathSlice(path_id=p["path_id"], outcome=p["outcome"], J=p["J"],
                         n_steps=p["n_steps"], steps=steps)

    def compare_paths(self, left_id: int, right_id: int) -> Optional[PathComparison]:
        a = self.read_path(left_id)
        b = self.read_path(right_id)
        if a is None or b is None:
            return None
        idx_a: Dict[Tuple[int, int], int] = {}
        seen: Dict[int, int] = {}
        for i, s in enumerate(a.steps):
            k = seen.get(s["tid"], 0)
            seen[s["tid"]] = k + 1
            idx_a[(s["tid"], k)] = i
        aligned = []
        seen_b: Dict[int, int] = {}
        shared = 0
        for j, s in enumerate(b.steps):
            k = seen_b.get(s["tid"], 0)
            seen_b[s["tid"]] = k + 1
            i = idx_a.get((s["tid"], k))
            same = None
            if i is not None:
                same = a.steps[i]["sid"] == s["sid"]
                if same:
                    shared += 1
            aligned.append({"occurrence": k, "left_index": i, "right_index": j,
                            "tid": s["tid"], "same_state": same,
                            "left_sid": (None if i is None else a.steps[i]["sid"]),
                            "right_sid": s["sid"],
                            "left_g": (None if i is None else a.steps[i]["g"]),
                            "right_g": s["g"]})
        return PathComparison(left_id=a.path_id, right_id=b.path_id,
                              left_J=a.J, right_J=b.J, aligned=aligned,
                              shared_states=shared)

    def stats(self) -> dict:
        return {"snapshot_round": self.snapshot_round,
                "states": len(self._states),
                "edges": sum(len(v) for v in self._edges.values()),
                "paths": len(self._paths),
                "completed": sum(1 for p in self._paths.values()
                                 if p["outcome"] == "completed"),
                "deadlock": sum(1 for p in self._paths.values()
                                if p["outcome"] == "deadlock")}


class ReachabilityStore:
    """Single-writer SQLite store; candidates are staged and published per round."""

    def __init__(self, path: str, *, write: bool = True):
        self.path = path
        self.write = bool(write)
        if write:
            os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        if write:
            self.conn.executescript(_SCHEMA)
        self.conn.commit()
        self.case: Optional[str] = None
        self.pf = None

    # -------------------------------------------------------------------- setup
    def initialize_case(self, case: dict, initial_state: Dict[str, Sequence]) -> str:
        """Register the case and its root state; returns the case hash."""
        h = case["case_hash"]
        self.case = h
        m_key, r_shape, r_bytes = key_from_state(initial_state)
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO case_meta (case_hash, instance, system, "
                "lotsize, pn_hash, semantics, root_sid) VALUES (?,?,?,?,?,?,NULL)",
                (h, case["instance"], case.get("system", case["instance"]),
                 int(case.get("lotsize", 0)), case.get("pn_hash", ""),
                 case.get("semantics", SIM_SEMANTICS)))
            cur = self.conn.execute(
                "SELECT sid FROM states WHERE case_hash=? AND m_key=? AND r_shape=? "
                "AND r_bytes=?", (h, m_key, r_shape, r_bytes))
            row = cur.fetchone()
            if row is None:
                cur = self.conn.execute(
                    "INSERT INTO states (case_hash, m_key, r_shape, r_bytes, enabled, "
                    "terminal, first_round) VALUES (?,?,?,?,?,?,0)",
                    (h, m_key, r_shape, r_bytes, None, 0))
                sid = int(cur.lastrowid)
            else:
                sid = int(row[0])
            self.conn.execute("UPDATE case_meta SET root_sid=? WHERE case_hash=?",
                              (sid, h))
            # The root needs a *prefix* row of its own, not just a state row:
            # every walk starts there, and without it the root's own evidence
            # (prefix count, cheapest verified suffix) could never be answered.
            self.conn.execute(
                "INSERT OR IGNORE INTO prefixes (parent_pid, tid, sid, depth, g) "
                "VALUES (0, -1, ?, 0, 0.0)", (sid,))
        return h

    def root_pid(self) -> Optional[int]:
        sid = self.root_sid()
        if sid is None:
            return None
        row = self.conn.execute(
            "SELECT pid FROM prefixes WHERE parent_pid=0 AND tid=-1 AND sid=?",
            (sid,)).fetchone()
        return None if row is None else int(row[0])

    def root_sid(self) -> Optional[int]:
        row = self.conn.execute("SELECT root_sid FROM case_meta WHERE case_hash=?",
                                (self.case,)).fetchone()
        return None if row is None or row[0] is None else int(row[0])

    def snapshot(self, committed_round: Optional[int] = None) -> GraphView:
        if committed_round is None:
            committed_round = self.last_committed_round()
        return GraphView(self.conn, self.case, committed_round)

    def last_committed_round(self) -> int:
        row = self.conn.execute("SELECT MAX(r) FROM rounds").fetchone()
        return 0 if row is None or row[0] is None else int(row[0])

    # ------------------------------------------------------------------ staging
    def stage_verified(self, episode: dict, verdict: dict,
                       *, round_idx: int, source: str = "rollout",
                       signature: Optional[str] = None,
                       policy_version: str = "") -> GraphDelta:
        """Turn one verified episode into a delta; touches no committed row.

        Only states and edges the replay actually produced are staged.  A
        truncated episode still contributes the edges it did verify; a deadlock
        is staged as a terminal state.  An edge that contradicts a committed edge
        from the same state is *not* staged: it becomes a conflict row so the
        physical fact that was already earned stays trusted and the anomaly stays
        visible.
        """
        d = GraphDelta(case_hash=self.case or "", round=int(round_idx),
                       episode_id=str(episode.get("episode_id", "")),
                       signature=signature, verdict=dict(verdict))
        index: Dict[Tuple[str, str, bytes], int] = {}

        def _state_idx(st: Dict[str, Sequence], terminal: bool,
                       enabled: Optional[Sequence[int]] = None) -> int:
            key = key_from_state(st)
            if key in index:
                return index[key]
            index[key] = len(d.states)
            d.states.append({"m_key": key[0], "r_shape": key[1], "r_bytes": key[2],
                             "enabled": (None if enabled is None else
                                         json.dumps([int(x) for x in enabled])),
                             "terminal": int(bool(terminal))})
            return index[key]

        def _known(src_key, tid) -> Optional[Tuple[int, float]]:
            row = self.conn.execute(
                "SELECT e.dst_sid, e.delta FROM edges e JOIN states s ON "
                "s.sid=e.src_sid WHERE s.case_hash=? AND s.m_key=? AND s.r_shape=? "
                "AND s.r_bytes=? AND e.tid=?",
                (self.case, src_key[0], src_key[1], src_key[2], int(tid))).fetchone()
            return None if row is None else (int(row[0]), float(row[1]))

        steps = episode["steps"]
        init = steps[0]["state"] if steps else episode.get("initial_state")
        if init is None:
            raise ValueError("episode has neither steps nor an initial state")
        src_idx = _state_idx(init, False,
                             [int(f["transition"]) for f in steps[0]["feasible"]]
                             if steps else None)
        for k, step in enumerate(steps):
            src_key = key_from_state(step["state"])
            nxt_key = key_from_state(step["state_after"])
            tid = int(step["chosen"])
            delta = float(step["delta"])
            dst_idx = _state_idx(step["state_after"],
                                 bool(step.get("terminal", False)))
            known = _known(src_key, tid)
            if known is None:
                d.edges.append({"src": src_idx, "tid": tid, "dst": dst_idx,
                                "delta": delta})
            else:
                same_dst = self.conn.execute(
                    "SELECT m_key, r_shape, r_bytes FROM states WHERE sid=?",
                    (known[0],)).fetchone()
                same = (tuple(same_dst) == nxt_key) if same_dst else False
                if not same or abs(known[1] - delta) > 1e-9:
                    # the graph already owns a fact for this (state, action); the
                    # contradiction is quarantined instead of overwriting it
                    d.conflicts.append({"src": src_idx, "tid": tid, "dst": dst_idx,
                                        "delta": delta})
            # prefix entries point at the previous *prefix index*, so the parent
            # chain is a walk and not a state graph
            d.prefix.append({"parent": -1 if k == 0 else k - 1, "tid": tid,
                             "sid": dst_idx, "depth": k + 1,
                             "g": float(step.get("clock", 0.0)) + delta})
            src_idx = dst_idx
            nxt_feas = (steps[k + 1]["feasible"] if k + 1 < len(steps) else None)
            if nxt_feas is not None:
                _state_idx_index = None
                d.states[dst_idx]["enabled"] = json.dumps(
                    [int(f["transition"]) for f in nxt_feas])
        outcome = str(verdict.get("outcome") or episode.get("outcome") or "")
        d.path = {"end": len(d.prefix), "outcome": outcome,
                  "J": (None if verdict.get("J") is None else float(verdict["J"])),
                  "n_steps": len(d.prefix), "source": source,
                  "first_round": int(round_idx)}
        return d

    # ------------------------------------------------------------------ commit
    def commit_round(self, manifest: dict, deltas: Sequence[GraphDelta],
                     sample_rows: Sequence[dict],
                     observations: Optional[Dict[str, Sequence[int]]] = None,
                     episode_files: Optional[Dict[str, int]] = None) -> dict:
        """Publish one round atomically; returns the committed summary.

        Everything that a later round may read is written inside a single
        transaction: states, edges, prefixes, paths, samples, observations and the
        round row.  A failure anywhere rolls the whole round back, so the graph a
        reader sees is always a whole round.
        """
        r = int(manifest["round"])
        summary = {"round": r, "states_new": 0, "edges_new": 0, "edges_conflict": 0,
                   "paths_new": 0, "samples_new": 0, "duplicate_samples": 0}
        ep_files = episode_files or {}
        with self.conn:                       # one transaction, implicit commit
            for ep, ids in (observations or {}).items():
                h = hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()[:32]
                self.conn.execute(
                    "INSERT OR IGNORE INTO observations (observation_id, "
                    "model_version, tokenizer_version, template_version, n_tokens, ids)"
                    " VALUES (?,?,?,?,?,?)",
                    (ep, manifest.get("model_version", ""),
                     manifest.get("tokenizer_version", ""),
                     manifest.get("template_version", ""), len(ids),
                     np.asarray(ids, dtype="<i4").tobytes()))
                _ = h
            for d in deltas:
                sid_of: List[int] = []
                for st in d.states:
                    cur = self.conn.execute(
                        "SELECT sid FROM states WHERE case_hash=? AND m_key=? AND "
                        "r_shape=? AND r_bytes=?",
                        (self.case, st["m_key"], st["r_shape"], st["r_bytes"]))
                    row = cur.fetchone()
                    if row is None:
                        cur = self.conn.execute(
                            "INSERT INTO states (case_hash, m_key, r_shape, r_bytes, "
                            "enabled, terminal, first_round) VALUES (?,?,?,?,?,?,?)",
                            (self.case, st["m_key"], st["r_shape"], st["r_bytes"],
                             st["enabled"], int(st["terminal"]), r))
                        sid_of.append(int(cur.lastrowid))
                        summary["states_new"] += 1
                    else:
                        sid_of.append(int(row[0]))
                        if st["terminal"]:
                            self.conn.execute(
                                "UPDATE states SET terminal=1 WHERE sid=?", (row[0],))
                pids: List[int] = []
                root = self.root_pid()
                if root is None:
                    raise RuntimeError("case has no root prefix; call "
                                       "initialize_case first")
                for k, pre in enumerate(d.prefix):
                    parent = root if k == 0 else pids[pre["parent"]]
                    sid = sid_of[pre["sid"]]
                    cur = self.conn.execute(
                        "SELECT pid FROM prefixes WHERE parent_pid=? AND tid=?",
                        (parent, pre["tid"]))
                    row = cur.fetchone()
                    if row is None:
                        cur = self.conn.execute(
                            "INSERT INTO prefixes (parent_pid, tid, sid, depth, g) "
                            "VALUES (?,?,?,?,?)",
                            (parent, pre["tid"], sid, pre["depth"], pre["g"]))
                        pids.append(int(cur.lastrowid))
                    else:
                        pids.append(int(row[0]))
                for e in d.edges:
                    src = sid_of[e["src"]]
                    dst = sid_of[e["dst"]]
                    cur = self.conn.execute(
                        "SELECT dst_sid, delta FROM edges WHERE src_sid=? AND tid=?",
                        (src, e["tid"]))
                    row = cur.fetchone()
                    if row is None:
                        self.conn.execute(
                            "INSERT INTO edges (src_sid, tid, dst_sid, delta, "
                            "first_round, visits) VALUES (?,?,?,?,?,1)",
                            (src, e["tid"], dst, e["delta"], r))
                        summary["edges_new"] += 1
                    else:
                        self.conn.execute(
                            "UPDATE edges SET visits=visits+1 WHERE src_sid=? AND tid=?",
                            (src, e["tid"]))
                for c in d.conflicts:
                    self.conn.execute(
                        "INSERT INTO edge_conflicts (src_sid, tid, dst_sid, delta, round)"
                        " VALUES (?,?,?,?,?)",
                        (sid_of[c["src"]], c["tid"], sid_of[c["dst"]], c["delta"], r))
                    summary["edges_conflict"] += 1
                end_pid = pids[d.path["end"] - 1] if d.prefix else 0
                if end_pid:
                    cur = self.conn.execute(
                        "SELECT path_id FROM paths WHERE case_hash=? AND end_pid=? "
                        "AND outcome=?", (self.case, end_pid, d.path["outcome"]))
                    row = cur.fetchone()
                    if row is None:
                        cur = self.conn.execute(
                            "INSERT INTO paths (case_hash, end_pid, outcome, J, "
                            "signature, n_steps, source, first_round) "
                            "VALUES (?,?,?,?,?,?,?,?)",
                            (self.case, end_pid, d.path["outcome"], d.path["J"],
                             d.signature, d.path["n_steps"], d.path["source"], r))
                        summary["paths_new"] += 1
                    else:
                        self.conn.execute(
                            "UPDATE paths SET J=COALESCE(J, ?) WHERE path_id=?",
                            (d.path["J"], row[0]))
            for s in sample_rows:
                try:
                    self.conn.execute(
                        "INSERT INTO samples (episode_id, case_hash, round, group_id, "
                        "slot_id, path_id, policy_version, graph_round, outcome, J, "
                        "reward, sim_steps, decisions, file_offset, verify_ok) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (s["episode_id"], self.case, r, s["group_id"], s["slot_id"],
                         s.get("path_id"), s.get("policy_version", ""),
                         s.get("graph_round", r - 1), s.get("outcome"),
                         s.get("J"), s.get("reward"), s.get("sim_steps"),
                         s.get("decisions"), ep_files.get(s["episode_id"]),
                         int(bool(s.get("verify_ok", True)))))
                    summary["samples_new"] += 1
                except sqlite3.IntegrityError:
                    summary["duplicate_samples"] += 1
            self.conn.execute(
                "INSERT OR REPLACE INTO rounds (r, seed, adapter_sha, optim_sha, "
                "data_sha, manifest_sha, baseline, incumbent, budget_json, committed_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,datetime('now'))",
                (r, manifest.get("seed"), manifest.get("adapter_sha"),
                 manifest.get("optim_sha"), manifest.get("data_sha"),
                 manifest.get("manifest_sha"), manifest.get("baseline"),
                 manifest.get("incumbent"),
                 json.dumps(manifest.get("budget") or {}, ensure_ascii=False)))
        return summary

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
