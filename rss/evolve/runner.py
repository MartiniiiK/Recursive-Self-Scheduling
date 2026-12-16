"""``agent_proposal``: the agent decides, per slot, whether to write or to splice.

The previous profile (``record_search``) gave every slot the same two prompts and let the
observed graph publish its own shortest route beside them.  This profile changes the unit of
work: each of the 16 slots first chooses a **mode**

``GENERATE``
    write a complete order from the initial state, exactly as before;

``COMPOSE``
    name segments of already verified routes, one at a time, and let the program replay the
    concatenation.

The two modes are not two prompts for the same thing.  A composed slot has no plan tokens at
all -- its model output is a sequence of ``(route_id, lo, hi)`` pointers -- so it cannot be
fed to the plan-token GRPO loss without inventing per-token probabilities.  Every draw
therefore carries ``training_protocol`` (``plan_tokens`` | ``segment_refs``), and only the
former enters the update.  That is a filter on an explicit field, not on the lane name, the
makespan or the presence of actions.

Three rules are enforced rather than documented:

1. **The group is fixed before any makespan is known.**  The GENERATE slots, in slot order,
   are cut into consecutive groups of eight.  A group with a failure or a missing terminal
   label is marked untrainable; it is never re-cut with the survivors, and no extra draw is
   requested to fill it.
2. **The block sees the eighth round.**  Round/draw/decision rows are committed first, the
   block is recorded as ``pending``, and only then are the committed rounds read for the
   update and the block marked ``done``.
3. **Nothing is composed for the agent.**  :mod:`lab.composition` offers measured facts and
   legal continuations; :func:`lab.composition.replay_exact` executes exactly what was asked
   for and refuses reordering or repair.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rss.replay.composition import (CompositionError, RouteRef, RouteView, SegmentRef,
                         check_composition, closure_content, compose_exact, content_id,
                         fragments, improved_prefix, junctions, legal_segments, paginate,
                         sides)
from rss.replay.dynamic_replay import (BACKENDS as REPLAY_BACKENDS, BRANCH as REPLAY_BRANCH,
                             NONE as REPLAY_NONE, ROUTES as REPLAY_ROUTES,
                             STATE as REPLAY_STATE, TREE as REPLAY_TREE,
                             ReplayController, ReplayError, render_directory,
                             render_query)
from rss.replay.exec import run_plan, verify_trace
from rss.core.full_schedule import (State, advance, as_trace, decode, decode_from,
                                    remaining_bound, tail_time)
from rss.evolve.dispatch_proposals import sample_dispatch_proposals
from rss.evolve.edit_replay import EditReplay
from rss.evolve.fork_search import finish_fork_metrics, sample_own_fork, select_own_fork
from rss.evolve.local_search import PrefixRollouts
from rss.evolve.meta import BudgetAdapter, EditMemory, PositionBandit
from rss.evolve.positions import HEURISTICS, choose_positions, score_positions
from rss.evolve.saturation import ChannelSaturation
from rss.evolve.system_rollout import sample_system_rollouts
from rss.evolve.system_training import apply_feasibility_credit, start_choice_audit, system_samples
from rss.evolve.fresh_quality import fresh_references, open_quality
from rss.intention.dispatch_experience import DispatchExperience
from rss.intention.system_experience import SystemExperience
from rss.intention.intention import (AnchoredPosterior, Candidate, Posterior, Relation, RelationSet,
                        anchored_relation_pool,
                        candidates as intention_candidates, realization,
                        relation_evidence, relation_pool,
                        select as intention_select)
from rss.intention.replay_evidence import build_anchored_evidence
from rss.replay.observed_graph import ObservedGraph
from rss.evolve.sampling import RecordConfig, RecordSearchRunner
from rss.policy.llm import choice_label
from rss.replay.tree import PrefixTree
from rss.replay.round_thought import (MAX_MATERIALS, Material, ThoughtError, bind_observation,
                            catalog_text, library_catalog, position_facts, position_text,
                            read_material, recap_rows, recap_text, render_thought,
                            representatives, write_round_thought)
from rss.distill.schedule_grpo import (build_plan_block, plan_block_step,
                           reference_plan_logps)
from rss.replay.witness import WitnessTrace

PROTOCOL = "agent_proposal/v1"
GENERATE = "generate"
COMPOSE = "compose"
RECOMBINE = "recombine"
PREFIX_ROLLOUT = "prefix_rollout"
PLAN_TOKENS = "plan_tokens"
SYSTEM_TOKENS = "system_tokens"
SEGMENT_REFS = "segment_refs"
SEGMENT_CHOICES = "segment_choices"


@dataclass
class AgentProposalConfig(RecordConfig):
    """Config for the two-mode profile.  Inherits everything the old loop needed."""
    slots: int = 16
    group_size: int = 8
    segment_cap: int = 12          # candidate segments per pointer stage (label budget safe)
    max_segments: int = 24         # slices per composition; 18 are needed for the
                                   # observed optimum on Chen2011Big_11112
    menu_pages: int = 3            # how many pages of segments may be paged through
    profile: str = "agent_proposal"
    protocol: str = PROTOCOL


class AgentProposalRunner(RecordSearchRunner):
    """16 slots; each chooses GENERATE or COMPOSE; both can refresh the record."""

    def __init__(self, policy, net, index, cfg: AgentProposalConfig) -> None:
        super().__init__(policy, net, index, cfg)
        self.profile = "agent_proposal"
        self.view = RouteView(net.name)
        self.route_rows: List[dict] = []
        self.block_rows: List[dict] = []
        self.offline_rows: List[dict] = []
        self._pending_block: Optional[int] = None

    # ------------------------------------------------------------------ helpers
    @property
    def n_slots(self) -> int:
        return max(1, int(self.cfg.slots))

    def _start_key(self) -> Tuple:
        return ("start",)

    def _label_table(self) -> str:
        """Both the transition id and the exact label token the model must emit."""
        n = min(int(self.net.n_t), 26)
        head = ", ".join(f"{chr(65 + i)}=T{i}" for i in range(n))
        tail = ""
        if int(self.net.n_t) > n:
            rest = ", ".join(f"{chr(97 + i)}=T{n + i}" for i in range(int(self.net.n_t) - n))
            tail = "; " + rest
        return head + tail

    def _emit_line(self) -> str:            # reuses the parent wording
        return super()._emit_line()

    # ------------------------------------------------------------------ prompts
    def _mode_messages(self, r: int, evidence: str, query: dict) -> List[dict]:
        parts = [self._instance_line(), f"# Evidence (published through round {r - 1})",
                 evidence.strip()]
        body = "\n".join(parts)
        body += ("\n\n# How to propose this round\n"
                 "A) GENERATE: write a complete firing order from the initial state.\n"
                 "B) COMPOSE: name segments of already verified routes and let the program "
                 "concatenate and replay them.\n"
                 f"Verified routes available: {len(self.view.routes)}; exact states reached "
                 f"by two or more routes: {len(self.view.shared)}.\n"
                 "Answer with one option label only.")
        return [{"role": "system",
                 "content": "You schedule jobs on a timed Petri net and may reuse verified "
                            "partial routes."},
                {"role": "user", "content": body}]

    def _generate_messages(self, r: int, evidence: str, query: dict) -> List[dict]:
        body = "\n\n".join([
            self._instance_line(),
            f"# Evidence (published through round {r - 1})",
            evidence.strip(),
            "# Transition labels\n" + self._label_table(),
            self._emit_line()])
        return [{"role": "system", "content": "You schedule jobs on a timed Petri net."},
                {"role": "user", "content": body}]

    def _pointer_messages(self, r: int, st: dict, segs: Sequence[SegmentRef],
                          total: int, pages: int, page: int,
                          nav: Sequence[str] = ()) -> List[dict]:
        route_rows = []
        for i, seg in enumerate(segs):
            ref = self.view.routes[seg.route_id]
            dur = ref.arrival(seg.hi) - ref.arrival(seg.lo)
            window = " ".join(f"T{t}" for t in ref.actions[seg.lo:min(seg.hi, seg.lo + 6)])
            route_rows.append(
                f"{chr(65 + i)}) {seg.route_id} {seg.render()} -- {seg.length} firings, "
                f"{dur:g} time, remaining after cut {ref.remaining(seg.hi):g}, "
                f"starts with {window}, its own J={ref.J:g}")
        done = " ".join(f"T{t}" for t in st["actions"][-6:])
        body = "\n".join([
            self._instance_line(),
            f"# Composition so far ({len(st['actions'])} of {self.net.H} firings)",
            (f"segments: " + " + ".join(s.render() for s in st["segments"])) if st["segments"]
            else "segments: none yet (choose the prefix)",
            f"arrival clock at the current exact state: {st['clock']:g}; last firings: "
            f"{done or '(none)'}",
            f"# Candidate segments from this exact state ({total} in total, page {page + 1}"
            f"/{pages})",
            "\n".join(route_rows) + ("".join(
                [f"\n{chr(65 + len(segs) + i)}) turn to the "
                 f"{'next' if k == 'next' else 'previous'} page" for i, k in enumerate(nav)])),

            "Each candidate is a real recorded segment that starts at the exact state you are "
            "in (same marking and same resource clocks). Answer with one option label only."])
        return [{"role": "system",
                 "content": "You choose which recorded segment continues the current route."},
                {"role": "user", "content": body}]

    # --------------------------------------------------------------- round thought
    def _ensure_thought_column(self) -> None:
        """Add the thought link to an existing database instead of refusing old runs."""
        cols = [r[1] for r in self.store.con.execute("pragma table_info(proposal_decision)")]
        if "thought_id" not in cols:
            self.store.con.execute(
                "alter table proposal_decision add column thought_id text")
            self.store.con.commit()

    def _last_recap(self) -> dict:
        for row in reversed(self.store.rounds()):
            recap = (row.get("metrics") or {}).get("recap")
            if recap:
                return dict(recap)
        return {}

    def _plan_of(self, draw_id: str) -> Optional[List[int]]:
        row = self.store.con.execute("select plan_json from draw where draw_id=?",
                                     (draw_id,)).fetchone()
        if not row or not row[0]:
            return None
        try:
            return [int(x) for x in json.loads(row[0])]
        except (TypeError, ValueError):
            return None

    def _encode(self, messages: List[dict], kind: str) -> Tuple[List[int], str]:
        """Tokenise a prompt, trimming whole optional sections instead of the tail.

        The inherited rule cut the user message by characters counted from the end, which can
        delete the label table or the answer instruction.  Here the first block, the round's
        judgement, the label table and the answer instruction are always kept, and whole
        evidence sections are dropped from the middle until the budget is met.
        """
        encode = self.policy.encode_schedule_prompt
        if kind == "system_segment":
            encode = getattr(self.policy, "encode_schedule_prompt_full", encode)
        ids = encode(messages)
        if kind == "system_segment":
            limit = getattr(getattr(self.policy, "cfg", None), "max_prompt_tokens", None)
            if len(ids) > self.cfg.token_budget or (limit and len(ids) > limit):
                raise ValueError("system prompt changed after budgeting")
        text = json.dumps(messages, ensure_ascii=False)
        budget = int(self.cfg.token_budget)
        if len(ids) > budget:
            keep = ("# Objective", "# Menu options", "# Candidate intentions",
                    "# This round's judgement", "# Transition labels",
                    "# Scheduling intention", "# Timed manufacturing state", "# Immediate effects of offered choices",
                    "Offered first choices before sibling exclusions",
                    "Answer with one option label only",
                    "Emit the complete firing sequence")
            msgs = [dict(m) for m in messages]
            blocks = str(msgs[-1].get("content") or "").split("\n\n")
            order = [i for i in range(1, max(1, len(blocks) - 1))
                     if not any(k in blocks[i] for k in keep)]
            for i in order:
                blocks[i] = ""
                msgs[-1]["content"] = "\n\n".join(b for b in blocks if b)
                ids = self.policy.encode_schedule_prompt(msgs)
                if len(ids) <= budget:
                    break
            text = json.dumps(msgs, ensure_ascii=False)
        sha = self.store.put_prompt(kind, text, len(ids), ids)
        self.prompt_log.append({"kind": kind, "sha": sha, "n_tokens": len(ids)})
        return ids, sha

    # ----------------------------------------------------------------- retrieval
    def _retrieve(self, r: int) -> Tuple[str, dict, Optional[dict]]:
        """One round-level retrieval, broadcast to all slots as text."""
        snapshot = self.published_graph or {}
        options = list(self.graph_menu or [])
        titles = [o["title"] for o in options] + ["Review the previous round's outcome"]
        query = {"through": snapshot.get("round"), "choice": None, "options": titles}
        text = ""
        if options:
            menu = "\n".join(f"{chr(65 + i)}) {t}" for i, t in enumerate(titles))
            previous = (self.last_feedback or {}).get("summary", "no previous round")
            messages = [{"role": "system",
                         "content": "Choose which measured history to read before proposing."},
                        {"role": "user", "content": "\n\n".join([
                            self._instance_line(),
                            f"Through round {snapshot.get('round')}: {snapshot.get('routes')} "
                            f"verified routes, {snapshot.get('states')} observed states, "
                            f"{snapshot.get('edges')} edges, best observed J="
                            f"{snapshot.get('best_observed_J')}.",
                            f"Previous round: {previous}",
                            menu,
                            "Answer with one option label only."])}]
            ids, sha = self._encode(messages, "graph_query")
            n = len(titles)
            picked = self.policy.sample_schedule_batch(
                [ids], lambda prefix: list(range(n)), 1, n,
                temperature=self.cfg.temperature, batch_size=1,
                label_ids=self.policy.schedule_labels(n))
            self.cost["model_calls"] += 1
            idx = int(picked[0]["plan"][0])
            if not 0 <= idx < n:
                raise ValueError("invalid retrieval choice")
            item = options[idx] if idx < len(options) else None
            query.update(prompt_sha=sha, selected=idx, title=titles[idx],
                         choice=(item["kind"] if item else "previous_comparison"),
                         result=item)
            if item is not None:
                text = (f"# Requested evidence ({item['kind']}, through round "
                        f"{snapshot.get('round')})\n{item['text']}")
        else:
            query["title"] = "no verified route yet"
        return text, query, (options[query.get("selected", -1)]
                             if isinstance(query.get("selected"), int)
                             and 0 <= query["selected"] < len(options) else None)

    # -------------------------------------------------------------------- modes
    def _sample_modes(self, r: int, evidence: str, query: dict) -> Tuple[List[str], dict]:
        ids, sha = self._encode(self._mode_messages(r, evidence, query), "mode")
        forced: Optional[str] = None
        allowed = [0, 1]
        if not self.view.shared:
            allowed = [0]
            forced = "no_cross_route_junction"
        n = self.n_slots
        picked = self.policy.sample_schedule_batch(
            [ids] * n, lambda prefix, keep=allowed: list(keep), 1, 2,
            temperature=self.cfg.temperature, batch_size=n,
            label_ids=self.policy.schedule_labels(2))
        self.cost["model_calls"] += 1
        modes = [COMPOSE if int(p["plan"][0]) == 1 else GENERATE for p in picked]
        info = {"prompt_sha": sha, "options": [GENERATE, COMPOSE],
                "choices": [int(p["plan"][0]) for p in picked],
                "modes": modes, "forced": forced, "allowed": allowed}
        return modes, info

    @staticmethod
    def _assign_groups(modes: Sequence[str], r: int, size: int) -> Dict[int, str]:
        """Consecutive GENERATE slots, in slot order, cut into groups of ``size``."""
        out: Dict[int, str] = {}
        gen = [i for i, m in enumerate(modes) if m == GENERATE]
        for k in range(0, len(gen), max(1, size)):
            gid = f"r{r:02d}-g{k // max(1, size)}"
            for i in gen[k:k + max(1, size)]:
                out[i] = gid
        return out

    # ----------------------------------------------------------------- generate
    def _run_generate(self, r: int, slots: Sequence[int], evidence: str, query: dict,
                      groups: Dict[int, str]) -> List[dict]:
        if not slots:
            return []
        ids, sha = self._encode(self._generate_messages(r, evidence, query), "generate")
        raw = self.sample_plans([ids] * len(slots), [GENERATE] * len(slots), slots, r)
        rows = []
        for draw in raw:
            draw["context_sha"] = sha
            draw["origin_reason"] = (draw.get("anchor_label")
                                     or "complete order written from the initial state"
                                     + (f"; read {query.get('choice')}" if query.get("choice")
                                        else ""))
            row = self.execute(draw, r)
            row["mode"] = GENERATE
            row["training_protocol"] = PLAN_TOKENS
            row["group_id"] = groups.get(int(row["slot"]))
            row["parents"] = []
            rows.append(row)
        return rows

    # ------------------------------------------------------------------ compose
    def _run_compose(self, r: int, slots: Sequence[int], evidence: str, query: dict) -> List[dict]:
        """Stage-synchronous pointer protocol across all COMPOSE slots.

        Every stage is one single-label choice per still-active slot, batched together, with a
        per-row mask: two slots in the same stage typically see different candidate lists, so
        one shared mask would silently offer one slot another slot's options.  A catalog larger
        than the label budget is paginated deterministically, and the page can be turned by
        choosing the explicit navigation option (logged like any other choice).
        """
        if not slots:
            return []
        pn = self._roll().pn
        cap = int(self.cfg.segment_cap)
        state: Dict[int, dict] = {}
        for s in slots:
            state[int(s)] = {"actions": [], "segments": [], "state": self._start_key(),
                             "clock": 0.0, "fail": None, "done": False,
                             "stages": [], "prompt_shas": [], "pages": [],
                             "page": 0, "turns": 0}
        budget = int(self.cfg.max_segments) + int(self.cfg.menu_pages) * 2
        for _ in range(budget):
            active = [int(s) for s in slots
                      if not state[int(s)]["done"] and state[int(s)]["fail"] is None]
            if not active:
                break
            prompts, masks, metas = [], [], []
            for s in active:
                st = state[s]
                page = int(st["page"])
                segs, total, pages = legal_segments(self.view, st["state"], st["actions"],
                                                    cap=cap, page=page)
                if not segs:
                    st["fail"] = (f"no legal continuation from step {len(st['actions'])} "
                                  f"(no route with a suffix starts at this exact state)")
                    continue
                nav: List[str] = []
                if page + 1 < pages:
                    nav.append("next")
                if page > 0:
                    nav.append("prev")
                ids, sha = self._encode(
                    self._pointer_messages(r, st, segs, total, pages, page, nav), "pointer")
                prompts.append(ids)
                n_opt = len(segs) + len(nav)
                masks.append(lambda prefix, n=n_opt: list(range(n)))
                metas.append((s, segs, sha, page, total, pages, nav))
            if not prompts:
                break
            n_lab = max(len(m[1]) + len(m[6]) for m in metas)
            picked = self.policy.sample_schedule_batch(
                prompts, masks, 1, n_lab, temperature=self.cfg.temperature,
                batch_size=max(1, len(prompts)),
                label_ids=self.policy.schedule_labels(n_lab))
            self.cost["model_calls"] += 1
            for (s, segs, sha, page, total, pages, nav), pick in zip(metas, picked):
                idx = int(pick["plan"][0])
                st = state[s]
                if idx >= len(segs):
                    turn = nav[idx - len(segs)] if idx - len(segs) < len(nav) else None
                    if turn is None:
                        st["fail"] = f"chose option {idx} outside 0..{len(segs) + len(nav) - 1}"
                        continue
                    st["page"] = max(0, page + (1 if turn == "next" else -1))
                    st["turns"] += 1
                    continue
                seg = segs[idx]
                ref = self.view.routes[seg.route_id]
                st["segments"].append(seg)
                st["actions"].extend(int(t) for t in ref.actions[seg.lo:seg.hi])
                st["state"] = ref.state_at(seg.hi)
                st["clock"] = ref.arrival(seg.hi)
                st["page"] = 0
                st["stages"].append({"stage": len(st["stages"]), "page": page,
                                     "page_size": len(segs), "n_options": total,
                                     "n_pages": pages, "nav": nav,
                                     "options": [x.to_dict() for x in segs],
                                     "choice": idx, "segment": seg.to_dict(),
                                     "prompt_sha": sha, "forced": bool(len(segs) == 1)})
                st["prompt_shas"].append(sha)
                if len(st["actions"]) > int(self.net.H):
                    st["fail"] = (f"the chosen segments expand past H={self.net.H} "
                                  f"({len(st['actions'])} firings)")
                elif len(st["actions"]) == int(self.net.H):
                    st["done"] = True
                elif len(st["segments"]) >= int(self.cfg.max_segments):
                    # ``max_segments`` is a cap on segments, not on loop iterations; page
                    # turns share the loop budget and must not buy extra slices.
                    st["fail"] = (f"segment budget of {int(self.cfg.max_segments)} used up at "
                                  f"{len(st['actions'])}/{self.net.H} firings")
        rows: List[dict] = []
        for s in slots:
            st = state[int(s)]
            draw_id = f"r{r:02d}-compose-{int(s)}"
            if not st["done"] and st["fail"] is None:
                st["fail"] = (f"stopped after {len(st['segments'])} segments at "
                              f"{len(st['actions'])}/{self.net.H} firings")
            verdict = {"ok": False, "reason": st["fail"] or "not composed"}
            if st["done"]:
                verdict = check_composition(self.view, st["segments"], pn, self.net.H,
                                            self.net.name)
            row = {"slot": int(s), "lane": COMPOSE, "draw_id": draw_id, "mode": COMPOSE,
                   "plan": [], "label_ids": [], "prompt_ids": [], "logq": None,
                   "actual": list(st["actions"]), "J": None, "outcome": "rejected",
                   "moved": 0, "inserted": 0, "replay_ok": False,
                   "duplicate_of": None, "relation": None, "training_protocol": SEGMENT_REFS,
                   "group_id": None, "parents": [x.to_dict() for x in st["segments"]],
                   "context_sha": (st["prompt_shas"][0] if st["prompt_shas"] else ""),
                   "origin_reason": ("segments named by the model and replayed exactly"
                                     + (f"; read {query.get('choice')}" if query.get("choice")
                                        else "")),
                   "compose": {"segments": [x.to_dict() for x in st["segments"]],
                               "stages": st["stages"], "pages": st["pages"],
                               "page_turns": st["turns"],
                               "expanded": len(st["actions"]),
                               "reason": verdict.get("reason", "")}}
            if verdict["ok"]:
                rep = verdict["replay"]
                trace = verdict["trace"]
                problems = verify_trace(trace, self._roll())
                self.cost["sim_firings"] += len(rep["actions"])
                J = float(rep["J"])
                wt = WitnessTrace(trace_id=draw_id, round_idx=r, lane=COMPOSE,
                                  actions=[int(t) for t in trace.actions],
                                  plan=[int(t) for t in trace.actions],
                                  deltas=[float(x) for x in trace.deltas],
                                  g=list(rep["g"]),
                                  states=[tuple(m) for m in rep["markings"]],
                                  rs=[tuple(x) for x in rep["rs"]],
                                  J=J, outcome=rep["outcome"],
                                  source="compose", policy_id=self.policy.version)
                self.witness.add(wt)
                dup = self.witness.duplicate_of(wt.actions)
                submit = self.ledger.submit(trace, f"r{r:02d}-compose",
                                            roller=self._roll(), round_idx=r)
                row.update(J=J, outcome=rep["outcome"], replay_ok=not problems,
                           replay_problems=problems, witness=wt, trace=trace,
                           improved=bool(submit["improved"]),
                           duplicate_of=(None if dup is None or dup == draw_id else dup))
            else:
                row["replay_problems"] = [verdict.get("reason", "")]
                row["witness"] = None
                row["trace"] = None
                row["improved"] = False
            rows.append(row)
        return rows

    # --------------------------------------------------------------------- round
    def round_once(self, r: int) -> dict:
        t0 = time.time()
        self.ledger.start_round()
        before = self.ledger.best_J
        self.claim = None
        published = self.last_published(r)
        evidence, query, anchor = self._retrieve(r)
        modes, mode_info = self._sample_modes(r, evidence, query)
        groups = self._assign_groups(modes, r, int(self.cfg.group_size))
        gen_slots = [i for i, m in enumerate(modes) if m == GENERATE]
        cmp_slots = [i for i, m in enumerate(modes) if m == COMPOSE]
        rows: List[dict] = []
        self._any_record_last_round = False
        rows.extend(self._run_generate(r, gen_slots, evidence, query, groups))
        rows.extend(self._run_compose(r, cmp_slots, evidence, query))
        rows.sort(key=lambda x: int(x["slot"]))

        # ``execute`` already folded each row into the ledger, so the previous value has to be
        # the round's starting incumbent; reading ``ledger.best_J`` here would record the new
        # best as its own predecessor.
        prev_incumbent = before
        for row in rows:
            if row.get("improved"):
                self._any_record_last_round = True
                self._write_record(row, r, prev_incumbent)
                prev_incumbent = row["J"]
        self.cost["plans"] += len(rows)
        end = self.ledger.end_round(int(r), decided_n=len(rows), decision_source="agent",
                                    reason="mode choice")

        blocked: List[str] = []
        for row in rows:
            if row["J"] is not None and row.get("replay_ok"):
                ref, added = self._register_route(row, r)
                if not added:
                    blocked.append(row["draw_id"])
        metrics = self._metrics_agent(rows, modes, mode_info, end)
        seconds = time.time() - t0
        self.cost["seconds"] += seconds

        # ---- commit order matters: round + draws + decisions first, block afterwards
        self.store.con.execute(
            "insert or replace into round(round_id, published_through, evidence_json, "
            "claim_json, selector_json, metrics_json, incumbent_before, incumbent_after, "
            "seconds, update_json, created) values (?,?,?,?,?,?,?,?,?,?,?)",
            (r, published, json.dumps({"evidence_id": f"ev{r:03d}",
                                       "kind": "graph_retrieval", "text": evidence}),
             json.dumps({"hypothesis_id": None, "validity": "none"}),
             json.dumps(mode_info), json.dumps(metrics), before, self.ledger.best_J,
             seconds, None, time.time()))
        for row in rows:
            self._commit_draw(row, r)
            self._commit_decision(row, r, mode_info, query)
        self.store.con.commit()

        update = None
        if r % max(1, int(self.cfg.update_every)) == 0:
            block_id = int(r // max(1, int(self.cfg.update_every)))
            self.store.con.execute(
                "insert or replace into block(block_id, status, rounds_json, policy_version, "
                "stats_json, started, finished) values (?,?,?,?,?,?,?)",
                (block_id, "pending",
                 json.dumps(list(range(max(1, r - int(self.cfg.update_every) + 1),
                                       r + 1))), self.policy.version, "{}", time.time(),
                 None))
            self.store.con.commit()
            update = self._update_block(r)
            self.store.con.execute(
                "update block set status=?, stats_json=?, finished=? where block_id=?",
                ("done" if update and update.get("updated") else "skipped",
                 json.dumps(update or {}, default=str), time.time(), block_id))
            self.store.con.execute("update round set update_json=? where round_id=?",
                                   (json.dumps(update, default=str), r))
            self.store.con.commit()

        snapshot = self._publish_graph(r, [row for row in rows])
        metrics["graph"] = snapshot
        metrics["graph_query"] = query
        self.store.con.execute("update round set metrics_json=? where round_id=?",
                               (json.dumps(metrics), r))
        self.store.con.commit()
        self._write_offline_line(r)

        rec = {"round": r, "metrics": metrics, "update": update,
               "seconds": round(seconds, 2), "modes": modes, "mode_info": mode_info,
               "incumbent_before": before, "incumbent_after": self.ledger.best_J,
               "rows": [{k: v for k, v in row.items()
                         if k in ("slot", "mode", "draw_id", "J", "outcome", "replay_ok",
                                  "improved", "duplicate_of", "group_id",
                                  "training_protocol")} for row in rows],
               "duplicates": blocked}
        self.rows.append(rec)
        self._print_round_agent(rec)
        return rec

    def last_published(self, r: int) -> int:
        return int(r) - 1

    # ------------------------------------------------------------------- routes
    def _register_route(self, row: dict, r: int) -> Tuple[Optional[RouteRef], bool]:
        wt = row.get("witness")
        if wt is None or wt.J is None:
            return None, False
        parents = tuple(SegmentRef(route_id=x["route_id"], lo=int(x["lo"]), hi=int(x["hi"]))
                        for x in row.get("parents") or [])
        ref = RouteRef(route_id=content_id(self.net.name, wt.actions),
                       draw_id=row["draw_id"], round=int(r), origin=row.get("mode", ""),
                       J=float(wt.J), trace=wt, parents=parents)
        added = self.view.add(ref)
        stored = self.view.routes.get(ref.route_id)
        payload = (stored or ref).to_dict()
        payload["sources"] = list((stored or ref).sources)
        self.store.con.execute(
            "insert or replace into route(route_id, instance, draw_id, round_id, slot, origin, "
            "J, actions_json, deltas_json, parents_json, sources_json, created) "
            "values (?,?,?,?,?,?,?,?,?,?,?,?)",
            (payload["route_id"], self.net.name, payload["draw_id"], int(payload["round"]),
             int(row["slot"]), payload["origin"], float(payload["J"]),
             json.dumps(payload["actions"]), json.dumps(payload["deltas"]),
             json.dumps(payload["parents"]), json.dumps(payload["sources"]), time.time()))
        self.route_rows.append(payload)
        return (stored or ref), added

    def _rebuild_views(self) -> None:
        """Resume: rebuild the route index from committed rows, oldest first."""
        rows = list(self.store.con.execute(
            "select route_id, draw_id, round_id, origin, J, parents_json, sources_json "
            "from route order by round_id, slot"))
        for rid, draw, rr, origin, J, parents, sources in rows:
            wt = self.witness.traces.get(draw)
            if wt is None:
                continue
            refs = tuple(SegmentRef(route_id=x["route_id"], lo=int(x["lo"]),
                                  hi=int(x["hi"]))
                        for x in json.loads(parents or "[]"))
            self.view.add(RouteRef(route_id=rid, draw_id=draw, round=int(rr),
                                   origin=str(origin), J=float(J), trace=wt,
                                   parents=refs,
                                   sources=tuple(json.loads(sources or "[]"))))

    # --------------------------------------------------------------------- store
    def _commit_decision(self, row: dict, r: int, mode_info: dict, query: dict) -> None:
        self.store.con.execute(
            "insert or replace into proposal_decision(draw_id, round_id, slot, mode, "
            "mode_prompt_sha, mode_options_json, mode_choice, mode_forced, pointer_json, "
            "segments_json, prompt_shas_json, training_protocol, group_id, created) "
            "values (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (row["draw_id"], int(r), int(row["slot"]), row.get("mode", ""),
             mode_info.get("prompt_sha", ""), json.dumps(mode_info.get("options") or []),
             int(mode_info.get("choices", [0] * self.n_slots)[int(row["slot"])]),
             mode_info.get("forced") or "",
             json.dumps((row.get("compose") or {}).get("stages") or [],
                        default=str),
             json.dumps((row.get("compose") or {}).get("segments") or []),
             json.dumps((row.get("compose") or {}).get("stages") and
                        [s.get("prompt_sha") for s in row["compose"]["stages"]] or
                        [row.get("context_sha", "")]),
             row.get("training_protocol", ""), row.get("group_id") or "", time.time()))

    # ------------------------------------------------------------------ metrics
    def _metrics_agent(self, rows: Sequence[dict], modes: Sequence[str],
                       mode_info: dict, end_row) -> dict:
        vals = [x["J"] for x in rows if x["J"] is not None and x.get("replay_ok")]
        gen = [x["J"] for x in rows if x["mode"] == GENERATE and x["J"] is not None]
        cmp_ = [x["J"] for x in rows if x["mode"] == COMPOSE and x["J"] is not None]
        best_row = (min((x for x in rows if x["J"] is not None and x.get("replay_ok")),
                        key=lambda x: x["J"]) if vals else None)
        return {"round_best": (min(vals) if vals else None),
                "round_best_draw": (best_row["draw_id"] if best_row else None),
                "round_best_lane": (best_row["mode"] if best_row else None),
                "generate_best": (min(gen) if gen else None),
                "compose_best": (min(cmp_) if cmp_ else None),
                "n_generate": sum(1 for m in modes if m == GENERATE),
                "n_compose": sum(1 for m in modes if m == COMPOSE),
                "mode_forced": mode_info.get("forced"),
                "round_median_completed": (float(np.median(vals)) if vals else None),
                "n_completed": len(vals), "n_plans": len(rows),
                "n_failed": sum(1 for x in rows if x["J"] is None),
                "n_duplicate": sum(1 for x in rows if x.get("duplicate_of")),
                "incumbent": self.ledger.best_J,
                "cumulative_candidates": self.ledger.n_candidates,
                "begin_J": end_row.begin_J, "end_J": end_row.end_J,
                "improved": bool(end_row.improved),
                "replay_problems": sum(0 if x.get("replay_ok") else 1 for x in rows)}

    # ------------------------------------------------------------------- update
    def _update_block(self, r: int) -> Optional[dict]:
        """Plan-token GRPO over the pre-assigned groups inside this block.

        Only ``training_protocol == "plan_tokens"`` rows are eligible.  A group whose eight
        members are not all present, or not all labelled with a terminal makespan, is marked
        untrainable and recorded: survivors are never re-cut into a new group, because that
        would compare a sample with samples chosen for having survived.
        """
        every = max(1, int(self.cfg.update_every))
        lo = max(1, r - every + 1)
        draws = [d for d in self.store.draws(upto=r) if int(d["round"]) >= lo]
        gen = [d for d in draws
               if (d.get("training_protocol") == PLAN_TOKENS) and d.get("logq") is not None]
        by_group: Dict[Tuple[int, str], List[dict]] = {}
        for d in gen:
            by_group.setdefault((int(d["round"]), str(d.get("group_id") or "")), []).append(d)
        usable: List[dict] = []
        skipped: List[dict] = []
        for key, members in sorted(by_group.items()):
            gid = key[1]
            if not gid:
                skipped.append({"group": gid, "reason": "no pre-assigned group id",
                                "size": len(members)})
                continue
            if len(members) != int(self.cfg.group_size):
                skipped.append({"group": gid, "size": len(members),
                                "reason": (f"incomplete group: {len(members)} of "
                                           f"{int(self.cfg.group_size)} slots")})
                continue
            if any(m["J"] is None for m in members):
                skipped.append({"group": gid, "reason": "a member has no terminal label",
                                "size": len(members)})
                continue
            usable.extend(members)
        stats = {"block": int(r // every), "rounds": list(range(lo, r + 1)),
                 "policy_version": self.policy.version,
                 "slots_total": len(draws),
                 "generated": len(gen),
                 "composed": sum(1 for d in draws
                                 if d.get("training_protocol") == SEGMENT_REFS),
                 "trainable_groups": (len(usable) // int(self.cfg.group_size)
                                      if usable else 0),
                 "skipped": skipped}
        if not usable:
            stats.update(updated=False, reason="no complete valid group in this block",
                         samples=0)
            self.block_log.append(stats)
            return stats
        samples = [{**d, "repairs": int(d.get("inserted") or 0),
                    "logq_old": d["logq"],
                            "parent_J": d.get("parent_J"),} for d in usable]
        block = build_plan_block(samples, self.sigma,
                                 group_key=lambda s: (s["round"], s["group_id"]))
        stats["samples"] = len(block.rows)
        stats["groups"] = len(block.groups)
        stats["group_sizes"] = sorted({len(g) for g in block.groups})
        t0 = time.time()
        out = plan_block_step(self.policy, block, self.allowed, self.net.n_t,
                              clip=self.cfg.clip, kl_coef=self.cfg.kl_coef,
                              batch_size=self.cfg.micro_batch, lr=self.cfg.lr,
                              label_ids=self.labels)
        out["seconds"] = round(time.time() - t0, 2)
        out.update({k: stats[k] for k in ("block", "rounds", "slots_total", "generated",
                                          "composed", "trainable_groups", "skipped",
                                          "policy_version")})
        out["policy_version_after"] = self.policy.version
        self.block_log.append(out)
        return out

    # ---------------------------------------------------------------- publishing
    def _publish_graph(self, r, rows):
        """Register this round's verified routes; publish the index (no shortest path)."""
        for row in rows:
            if (getattr(self.cfg, "search_policy", "legacy") != "legacy"
                    and not row.get("rss_proposed")
                    and not (r == 0 and row.get("training_protocol") == "self_distillation")):
                continue
            wt = row.get("witness")
            if wt is None or wt.J is None or not row.get("replay_ok"):
                continue
            try:
                self.graph.add(wt)
            except ValueError as exc:            # identical content, different tag
                row["graph_note"] = str(exc)[:120]
        snapshot, menu = self.graph.publish(int(r))
        self.published_graph, self.graph_menu = snapshot, menu
        return snapshot

    def _write_offline_line(self, r: int) -> None:
        """Offline measurement: what the observed history could have produced by round r."""
        offline = self._offline_solve()
        agent_best = self.ledger.best_J
        row = {"round": int(r), "agent_best": agent_best,
               "observed_graph_best": (offline["J"] if offline else None),
               "gap": ((agent_best - offline["J"]) if (offline and agent_best is not None)
                       else None),
               "note": "offline only; never enters the ledger or the stopping rule"}
        self.offline_rows.append(row)
        path = os.path.join(self.cfg.out_dir, "offline_observed_best_by_round.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for x in self.offline_rows:
                f.write(json.dumps(x) + "\n")

    def _offline_solve(self) -> Optional[dict]:
        if not self.graph.goals:
            return None
        return self.graph.solve()

    # -------------------------------------------------------------------- output
    def _print_round_agent(self, rec: dict) -> None:
        m = rec["metrics"]
        best = m["round_best"]
        before, after = rec["incumbent_before"], rec["incumbent_after"]
        star = "*" if (after is not None and before is not None and after < before) else " "
        print(f"[r{rec['round']:02d}/{self.cfg.rounds}]{star} 本轮最低 "
              f"{best if best is not None else 'NA'}"
              f"（{m['round_best_lane'] or '-'}, {m['round_best_draw'] or '-'}）｜ "
              f"历史 {before if before is not None else 'NA'} → "
              f"{after if after is not None else 'NA'} ｜ "
              f"方式 G{m['n_generate']}/C{m['n_compose']} ｜ "
              f"生成 {m['generate_best']} / 组合 {m['compose_best']} ｜ "
              f"完工 {m['n_completed']}/{m['n_plans']} 重复 {m['n_duplicate']} ｜ "
              f"路由 {len(self.view.routes)} ｜ 查询 {rec['metrics'].get('graph_query', {}).get('choice')} ｜ "
              f"{rec['seconds']}s", flush=True)

    def summary(self) -> dict:
        out = super().summary()
        out.update(profile="agent_proposal", routes=len(self.view.routes),
                   route_rows=len(self.route_rows), blocks=self.block_log,
                   offline_rows=self.offline_rows)
        return out

    def write_reports(self) -> None:
        from rss.report.report import write_agent_report
        try:
            write_agent_report(self)
        except Exception as exc:            # a report failure must not lose the run
            with open(os.path.join(self.cfg.out_dir, "report_error.txt"), "w") as f:
                f.write(repr(exc) + "\n")

    # ------------------------------------------------------------------- resume
    def _rebuild_state(self) -> None:
        super()._rebuild_state()
        self._rebuild_views()

    def run(self, *, checkpoint=None, state_loaded: bool = False) -> dict:
        cfg = self.cfg
        start = self.store.last_round() + 1 if cfg.resume else 1
        if not cfg.resume:
            self._register_bootstrap()
            self._seed_views_from_bootstrap()
        elif not state_loaded:
            self._rebuild_state()
        # Reproduce the index and the published menu from committed routes, in order.
        for rr in range(0 if state_loaded else start):
            rows = [{"witness": self.witness.traces[d["draw_id"]], "replay_ok": True, "J": d["J"],
                     "mode": d["lane"], "slot": d["slot"], "draw_id": d["draw_id"],
                     "training_protocol": d.get("training_protocol"), "rss_proposed": d.get("rss_proposed")}
                    for d in self.store.draws(upto=rr)
                    if int(d["round"]) == rr and d["J"] is not None and d["replay_ok"]]
            if rr == 0 or rows:
                self._publish_graph(rr, rows)
        pending = list(self.store.con.execute(
            "select block_id from block where status='pending' order by block_id"))
        for (block_id,) in pending:
            r = min(int(cfg.rounds), int(block_id) * max(1, int(cfg.update_every)))
            stats = self._update_block(r)
            self.store.con.execute(
                "update block set status=?, stats_json=?, finished=? where block_id=?",
                ("done" if stats and stats.get("updated") else "skipped",
                 json.dumps(stats or {}, default=str), time.time(), block_id))
            self.store.con.commit()
        for r in range(start, int(cfg.rounds) + 1):
            self.round_once(r)
            if checkpoint is not None:
                checkpoint(self, r)
            # The report scans every committed row, so it is written periodically rather
            # than on every gradient step (which is now every round).
            if (r % max(1, int(getattr(cfg, "report_every", 8))) == 0
                    or r == int(cfg.rounds)):
                self.write_reports()
        self.write_reports()
        return self.summary()

    def _seed_views_from_bootstrap(self) -> None:
        """Round-zero witnesses become referenceable routes, with no parents."""
        for d in self.store.draws(upto=0):
            wt = self.witness.traces.get(d["draw_id"])
            if wt is None or wt.J is None:
                continue
            ref = RouteRef(route_id=content_id(self.net.name, wt.actions),
                           draw_id=d["draw_id"], round=0, origin="bootstrap",
                           J=float(wt.J), trace=wt)
            self.view.add(ref)
            self.store.con.execute(
                "insert or replace into route(route_id, instance, draw_id, round_id, slot, "
                "origin, J, actions_json, deltas_json, parents_json, sources_json, created) "
                "values (?,?,?,?,?,?,?,?,?,?,?,?)",
                (ref.route_id, self.net.name, ref.draw_id, 0, int(d["slot"]), "bootstrap",
                 float(ref.J), json.dumps(ref.actions), json.dumps(ref.deltas), "[]",
                 json.dumps([ref.draw_id]), time.time()))
        self.store.con.commit()


# ============================================================================ v2
# ``agent_proposal/v2`` replaces the v1 pointer loop with a bidirectional join search and
# moves the round's ledger settlement out of the two proposal branches, so that the order in
# which GENERATE and COMPOSE happen cannot change what counts as a record.
PROTOCOL_V2 = "agent_proposal/v2.2"

#: A row produced by executing a reuse candidate rather than by sampling a plan.
REPLAY = "replay"
#: Replay rows are settled after the sixteen slots, so a reuse can only improve the
#: record and never take it away from a sampled plan.
#: A reused template has no per-token model probability, so it never enters the
#: plan-token update -- the same filter ``segment_refs`` rows go through.
REUSE_REFS = "reuse_refs"

# ---- intention-to-execution channels (§3.3 of the paper) -----------------------------
INTENTION_OFF = "off"
INTENTION_ON = "on"
INTENTION_MODES = (INTENTION_OFF, INTENTION_ON)
GUIDED = "guided"
OPEN = "open"


class _MenuMask:
    """The grammar of one menu: option ``i`` of the rendered list is label ``i``.

    A recombination is a sequence of menus, so each step's support is its own set.  The
    bounds are label indices, which is what both the sampler's logits processor and the
    scorer's ``allowed(prefix)`` are given; the token ids follow from the policy's label
    table, so a menu token and a plan token are scored by one code path.
    """

    def __init__(self, n: int) -> None:
        self.n = int(max(1, n))

    def __call__(self, prefix) -> List[int]:
        return list(range(self.n))


def lane_of(rank: int, guided_slots: int, *, on: bool = True) -> str:
    """Which channel a proposal belongs to, by its rank among the GENERATE slots.

    Rank rather than absolute slot index, because the model chooses GENERATE or COMPOSE per
    slot and the absolute indices rarely split evenly.  With ``on=False`` the whole round is
    one unnamed channel, which is exactly the old behaviour and keeps the control arm
    bit-identical to previous runs.
    """
    if not on:
        return GENERATE
    return GUIDED if int(rank) < max(0, int(guided_slots)) else OPEN


def guided_count(n_generate: int, guided_slots: int) -> int:
    """Size of the guided channel: half the generated proposals, capped at ``guided_slots``.

    Equality is not a stylistic choice.  ``Δ_r`` is the difference of two channel maxima, and
    the maximum of more draws is stochastically larger, so a channel with eight proposals
    would beat one with two even when the intention carries no information at all.  Phase 0
    measured this contrast under the null on equal channels, so the runner must keep them
    equal or the number it produces is not the number it measured.
    """
    n = max(0, int(n_generate))
    if n < 2:
        return 0
    return max(1, min(int(guided_slots), n // 2))


def _release_cuda() -> None:
    """Return cached blocks to the driver before a large allocation.

    The intention arm adds one forward pass per round on top of the sixteen plan samples, and
    repeated variable-size allocations fragment the caching allocator.  On a 24 GB card that
    was enough to make the update block fail to find 1.1 GB while 21 GB sat in the cache of a
    process that no longer needed it.
    """
    try:
        import torch  # noqa: F401  (local: the CPU paths never import it here)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

QUERY_KINDS = (("new", "junctions that appeared most recently"),
               ("arrival", "junctions where arrival clocks differ most"),
               ("remaining", "junctions where remaining work differs most"),
               ("previous", "re-read the previous round's outcome"))
INTERVALS = ("left_forward", "left_backward", "right_forward")


@dataclass
class AgentProposalV2Config(RecordConfig):
    slots: int = 16
    search_policy: str = "legacy"
    trajectory_reuse: bool = True
    segment_cap: int = 8            # cards per menu screen
    max_segments: int = 24          # pieces one composition may name
    max_choices: int = 32           # model choices per composition, navigation included
    kl_mode: str = "on_policy"
    #: Which history the round consults before proposing.  ``routes`` keeps the shipped
    #: round-range catalogue and junction compose search; ``tree`` replaces the catalogue
    #: with the addressable prefix tree plus model-chosen suffix reuse; ``none`` consults
    #: no history at all, which is the control arm for "does retrieval matter".
    replay: str = REPLAY_ROUTES
    replay_page: int = 8            # addresses per directory page
    replay_budget_cap: int = 8      # most records one query may return
    replay_max_reuse: int = 4       # reuse candidates executed per round
    replay_node_budget: int = 20000  # tree capacity; pruning never touches the best path
    replay_allow_cross_prefix: bool = True
    profile: str = "agent_proposal_v2"
    protocol: str = PROTOCOL_V2
    #: ``off`` keeps the shipped loop exactly as it was; ``on`` adds the §3.3 mechanism.
    intention: str = INTENTION_OFF
    guided_slots: int = 8          # cap on the guided channel; the other half is open
    relation_budget: int = 3       # B_h
    candidate_sets: int = 6        # |H_r| before abstain
    fb_window: int = 4             # H_fb, from runs/intention/noise.json
    fb_prior: float = 1.0          # nu, from the same measurement
    subgroup_size: int = 2         # K, from the same measurement
    delta_min: float = 0.05        # evidence threshold, in units of sum(op_time)
    evidence_pairs: int = 8        # execution pairs compared per round
    posterior_prior: str = "none"  # none | distill
    intention_epsilon: float = 0.1  # the paper's epsilon mixture
    #: What the PPO ratio is measured against.  ``behaviour`` uses the log-probability the plan
    #: was sampled with; ``live`` reproduces the archived behaviour, where the denominator came
    #: from the same forward pass, ratio was identically one and the clip never engaged.
    denom_mode: str = "behaviour"
    #: ``pg`` is the production path: one on-policy gradient at the behaviour policy, with a
    #: post-step forward-KL acceptance gate.  ``ppo`` keeps the archived clipped objective for
    #: reproducing old runs.
    update_mode: str = "pg"
    target_kl_per_token: float = 0.01
    max_shrinks: int = 2
    #: AEPO v3 slot budget.  ``anchor_slots`` is capped by whatever is left after the
    #: replay and compose channels are reserved, so the total stays ``slots``.
    anchor_mode: str = "both"     # off disables ordinary anchored edits
    compose_slots: int = 3
    replay_slots: int = 3
    #: ``off`` keeps the segment compose channel; ``llm`` replaces it with multi-pivot
    #: recombination whose menu choices are trained; ``random`` picks the same menus
    #: uniformly and is the same-budget control for "the LLM's choice matters".
    recombine: str = "llm"
    #: Junction depth must be at least this fraction of H from either end, so a
    #: recombination spans several resource cycles instead of trimming the tail.
    pivot_fraction: float = 0.25
    #: ``incumbent`` edits the record every round; ``stratified`` samples the edited
    #: schedule by J rank in ``[1, parent_rank_hi)``; ``mixed`` gives a fraction
    #: ``parent_record_frac`` of the anchored slots to the record and the rest to sampled
    #: parents, which is the only setting where the advantage is dense *and* the record is
    #: still edited.
    parent_mode: str = "mixed"
    parent_rank_hi: int = 30
    parent_record_frac: float = 0.25
    #: ``record`` anchors the KL to the last policy that produced a record; ``sft`` keeps
    #: the post-SFT snapshot (the old behaviour, which constrains toward a policy that
    #: writes a median 3745-makespan order).
    kl_ref: str = "record"
    #: A channel is declared saturated after this many rounds of "best never beat parent".
    sat_rounds: int = 10
    live_plot: bool = True
    #: 0 rewrites the whole remaining tail; >0 generates this many firings and then keeps
    #: the incumbent's own continuation.  The window is what makes the edit local.
    edit_window: int = 8
    prefix_rollouts: int = 0
    own_fork_slots: int = 0
    replay_distill: bool = False
    replay_distill_from: str = ""
    #: Register the reference dispatching rules as verified routes and start the search
    #: from the best one.  Off reproduces the model-only parent used by the mechanism
    #: checks, where a rule would otherwise hide what the check is measuring.
    seed_rules: bool = True
    #: Position bandit + edit memory + budget adaptation.  ``off`` reproduces the old
    #: round-robin anchoring, which is kept only so an archived run can be rebuilt.
    meta: str = "on"
    #: Kept for compatibility with archived configurations.
    fail_scale: float = 0.25

    def __post_init__(self) -> None:
        backend = str(self.replay or "").strip().lower()
        if backend not in REPLAY_BACKENDS:
            raise ValueError(f"replay must be one of {REPLAY_BACKENDS}, got {self.replay!r}")
        self.replay = backend
        mode = str(self.intention or "").strip().lower()
        if mode not in INTENTION_MODES:
            raise ValueError(f"intention must be one of {INTENTION_MODES}, got "
                             f"{self.intention!r}")
        self.intention = mode
        if int(self.guided_slots) < 1:
            raise ValueError("guided_slots must be at least 1")
        if not 1 <= int(self.relation_budget) <= 8:
            raise ValueError("relation_budget must be in 1..8")
        if int(self.candidate_sets) < 2:
            raise ValueError("candidate_sets must be at least 2")
        if int(self.subgroup_size) < 2:
            raise ValueError("subgroup_size must be at least 2")
        if not 0.0 <= float(self.intention_epsilon) < 1.0:
            raise ValueError("intention_epsilon must be in [0, 1)")
        if float(self.fb_prior) <= 0.0:
            raise ValueError("fb_prior must be positive")
        if str(self.posterior_prior).lower() not in ("none", "distill"):
            raise ValueError("posterior_prior must be 'none' or 'distill'")
        if str(self.denom_mode).lower() not in ("behaviour", "live"):
            raise ValueError("denom_mode must be 'behaviour' or 'live'")
        self.denom_mode = str(self.denom_mode).lower()
        if str(self.update_mode).lower() not in ("pg", "ppo"):
            raise ValueError("update_mode must be 'pg' or 'ppo'")
        self.update_mode = str(self.update_mode).lower()
        if float(self.target_kl_per_token) <= 0.0:
            raise ValueError("target_kl_per_token must be positive")
        if str(self.recombine).lower() not in ("off", "llm", "random"):
            raise ValueError("recombine must be 'off', 'llm' or 'random'")
        self.recombine = str(self.recombine).lower()
        if not 0.0 < float(self.pivot_fraction) < 0.5:
            raise ValueError("pivot_fraction must be in (0, 0.5)")
        if str(self.meta).lower() not in ("on", "off"):
            raise ValueError("meta must be 'on' or 'off'")
        self.meta = str(self.meta).lower()
        if isinstance(self.seed_rules, str):
            self.seed_rules = self.seed_rules.strip().lower() in ("on", "true", "1", "yes")
        if int(self.compose_slots) < 0 or int(self.replay_slots) < 0:
            raise ValueError("compose_slots and replay_slots must be non-negative")
        if self.prefix_rollouts < 0:
            raise ValueError("prefix_rollouts must be non-negative")
        if self.own_fork_slots < 0 or self.own_fork_slots % 2:
            raise ValueError("own_fork_slots must be a non-negative even number")
        if not 0.0 < float(self.fail_scale) <= 1.0:
            raise ValueError("fail_scale must be in (0, 1]")
        if str(getattr(self, "mask_mode", "physical")) not in ("physical", "abstract"):
            raise ValueError("mask_mode must be 'physical' or 'abstract'")
        self.mask_mode = str(getattr(self, "mask_mode", "physical"))
        if self.search_policy not in ("legacy", "dispatch", "evolve"):
            raise ValueError("search_policy must be 'legacy', 'dispatch' or 'evolve'")
        if not self.trajectory_reuse and self.search_policy != "evolve":
            raise ValueError("disabling trajectory reuse requires the evolve policy")
        if self.search_policy != "legacy":
            if (self.prefix_rollouts or self.own_fork_slots or self.replay_distill
                    or self.replay_distill_from or self.register_traces
                    or (self.search_policy == "dispatch" and (self.bootstrap_pool > 0 or self.save_bootstrap))):
                raise ValueError("self-generated search cannot use legacy search, bootstrap "
                                 "or distillation inputs")
            if self.mask_mode != "physical":
                raise ValueError("self-generated search requires the physical action mask")
            if self.search_policy == "evolve" and self.init_ckpt:
                raise ValueError("evolve starts with the base policy; use --resume-from "
                                 "to continue this run's learned weights")
            self.seed_rules = False
            self.bootstrap_rules = False
            self.register_seed_library = ""
            self.replay = REPLAY_NONE
            self.intention = INTENTION_OFF
            self.anchor_mode = "off"
            self.compose_slots = self.replay_slots = self.edit_window = 0
            self.recombine = "off"
            self.meta = "off"


def build_round_feedback(result: dict) -> dict:
    """What the next round is told about this one.

    The v1 loop kept this in memory only, so a resumed run lost it and the first prompt after
    a restart claimed there was no history.  It is written into the round row instead.
    """
    metrics = result.get("metrics") or {}
    modes = result.get("modes") or []
    rows = result.get("rows") or []
    failures: Dict[str, int] = {}
    for row in rows:
        if row.get("J") is None:
            reason = str(row.get("fail_reason") or "no verified schedule")[:80]
            failures[reason] = failures.get(reason, 0) + 1
    best_row = None
    for row in rows:
        if row.get("J") is not None and (best_row is None or row["J"] < best_row["J"]):
            best_row = row
    return {"round": result.get("round"),
            "query": (result.get("query") or {}).get("choice"),
            "query_options": (result.get("query") or {}).get("options"),
            "evidence_id": (result.get("query") or {}).get("evidence_id"),
            "snapshot_id": (result.get("query") or {}).get("snapshot_id"),
            "attempted_states": (result.get("query") or {}).get("states_shown"),
            "n_generate": sum(1 for m in modes if m == GENERATE),
            "n_compose": sum(1 for m in modes if m == COMPOSE),
            "completed": metrics.get("n_completed"),
            "duplicates": metrics.get("n_duplicate"),
            "new_routes": metrics.get("n_new_routes"),
            "round_best": metrics.get("round_best"),
            "round_best_source": metrics.get("round_best_draw"),
            "round_best_kind": metrics.get("round_best_lane"),
            "incumbent": result.get("incumbent_after"),
            "failures": failures,
            "new_junctions": metrics.get("new_junctions"),
            "policy_version": result.get("policy_version")}


class AgentProposalV2Runner(AgentProposalRunner):
    """Generate or join, with the join search organised around junctions."""

    @property
    def bootstrap_is_incumbent(self):
        return self.cfg.search_policy == "evolve"

    def __init__(self, policy, net, index, cfg: AgentProposalV2Config) -> None:
        super().__init__(policy, net, index, cfg)
        if str(cfg.save_adapters).lower() != "never":
            raise ValueError("agent_proposal/v2 never writes weights; save_adapters must be "
                             "'never'")
        self.protocol = PROTOCOL_V2
        self.profile = "agent_proposal_v2"
        self.menus: List[dict] = []
        self.thought: Optional[dict] = None
        self.last_recap: dict = {}
        self._materials: List[Material] = []
        self._position: Optional[dict] = None
        self._closure_cache: Dict[tuple, Optional[str]] = {}
        self._closure_dropped = 0
        self._prefix_rollouts = (PrefixRollouts(net, self._roll())
                                 if cfg.prefix_rollouts else None)
        self._edit_replay = (EditReplay(self.store.con, net, self._roll().pn,
                                        max(0, int(cfg.edit_window)))
                             if cfg.replay_distill or cfg.replay_distill_from else None)
        self._dispatch = (DispatchExperience(self.store, net, self._roll())
                          if cfg.search_policy == "dispatch" else None)
        self._system = (SystemExperience(self.store, net, self._roll())
                        if cfg.search_policy == "evolve" else None)
        # ---- replay layer (see lab/dynamic_replay.py).  ``routes`` is the shipped
        # catalogue retrieval, ``tree`` replaces it with the addressable prefix tree plus
        # model-chosen suffix reuse, ``none`` consults no history at all.
        self.replay_backend: str = str(cfg.replay)
        self.replay_rows: List[dict] = []
        self._tree: Optional[PrefixTree] = None
        self._replay: Optional[ReplayController] = None
        self._replay_seen: set = set()
        self._replay_templates: List[object] = []
        self._ensure_thought_column()
        if self.replay_backend == REPLAY_TREE:
            self._ensure_replay_table()
        # ---- intention layer (lab/intention.py).  ``off`` leaves every existing code path
        # untouched; ``on`` adds relation-level credit and the guided/open split.
        self.intention_on: bool = str(cfg.intention) == INTENTION_ON
        self.intention: Optional[RelationSet] = None
        self.intention_round: Optional[dict] = None
        self.posterior = Posterior(fb_window=int(cfg.fb_window),
                                   fb_prior=float(cfg.fb_prior))
        self.anchored_posteriors: Dict[str, AnchoredPosterior] = {}
        self._intention_rng = np.random.default_rng(int(cfg.seed or 0) + 7919)
        if self.intention_on:
            self._ensure_intention_tables()
            self._load_posterior_state()
        # ---- AEPO v3: position choice, edit memory, budget adaptation.  The bandit is the
        # only component that learns *where* to spend the round; the model learns *what* to
        # write.  Keeping them separate is what makes an improvement per 100 slots a
        # measurable quantity rather than an anecdote.
        self.meta_on: bool = str(getattr(cfg, "meta", "on")) == "on"
        self.bandit = PositionBandit(HEURISTICS)
        self.edits = EditMemory(self.store, height=3)
        self.budget = BudgetAdapter(window=8)
        self._tail = tail_time(self.net)
        self._slot_budget = self._initial_budget()
        self._round_positions: List[dict] = []
        self._round_arm: Optional[str] = None
        self._round_budget_note: dict = {}
        self._meta_round: dict = {}
        #: Suffixes that were executed differently from what the model wrote, with the
        #: state at the first deviation.  Rendered into the next round's prompt: a failure
        #: is evidence, and it costs no extra sampling slot.
        self._blocked: List[dict] = []
        self._positions_rng = np.random.default_rng(int(cfg.seed or 0) + 104729)
        #: Positions chosen for this round, shared by the intention evidence and the
        #: proposal step.  ``_paired`` says whether a guided/open contrast is worth
        #: running: with no relation set the two prompts are byte-identical.
        self._picked_positions: List = []
        self._paired: bool = False
        #: The schedule this round's edits rewrite.  ``--parent-mode stratified`` draws it
        #: from the archive instead of always using the record, which is what makes
        #: "beat the parent" a reachable event at all.
        self._round_parent: Optional[tuple] = None
        self._parent_rng = np.random.default_rng(int(cfg.seed or 0) + 15485863)
        self.saturation = ChannelSaturation(rounds=int(getattr(cfg, "sat_rounds", 10)
                                                       or 10))

    def _ordinary_anchor_enabled(self) -> bool:
        return str(self.cfg.anchor_mode) != "off" and int(self.cfg.anchor_slots) > 0

    def _initial_budget(self) -> dict:
        """Reserve the structural channels proportionally, never starving generation.

        The absolute defaults (3 + 3 on 16 slots) describe the production budget.  On a
        small slot count -- the regression checks run with four -- reserving them verbatim
        would leave one generation slot and no room to compare anything, so each channel is
        capped at a quarter of the budget before the anchor takes the rest.
        """
        n = int(self.cfg.slots)
        replay = min(int(self.cfg.replay_slots), max(0, n // 4))
        if self.replay_backend == REPLAY_TREE and n >= 2 and int(self.cfg.replay_slots) > 0:
            replay = max(1, replay)
        compose = min(int(self.cfg.compose_slots), max(0, (n - replay) // 4))
        anchor = (min(int(self.cfg.anchor_slots), max(0, n - replay - compose))
                  if self._ordinary_anchor_enabled() else 0)
        return {"anchor": int(anchor), "compose": int(compose), "replay": int(replay)}

    # ------------------------------------------------------------------ helpers
    def _cards_per_screen(self) -> int:
        return max(2, int(self.cfg.segment_cap or 8))

    def _seed_views_from_bootstrap(self) -> None:
        super()._seed_views_from_bootstrap()
        if self._system is not None:
            for row in self.store.draws(upto=0):
                if row.get("training_protocol") == "self_distillation":
                    self._system.seed_bootstrap(row["draw_id"], self.witness.traces[row["draw_id"]])
            self._system._limit_archive()
            self.store.con.commit()
        self._seed_rules()
        if self._edit_replay is not None and self.cfg.replay_distill_from:
            report = self._edit_replay.import_run(self.cfg.replay_distill_from)
            self.store.con.commit()
            print(f"[edit replay] imported {report['verified_pairs_added']} verified pairs "
                  f"out of {report['considered']} comparisons", flush=True)

    def _seed_rules(self) -> dict:
        """Register the reference rules as verified routes and start from the best one.

        The position operator edits the incumbent.  If the incumbent is the best *model*
        sample, every edit starts from a schedule that is already far worse than a
        one-line dispatching rule -- on Huang 4444 the model's best was 2304 against
        LPT 1325 -- and no local search can recover that gap.  The rules are verified by
        the same decoder the loop uses, so they are legitimate parents; the RSS formal
        best stays separate and is only updated by a model-proposed record.
        """
        if not bool(getattr(self.cfg, "seed_rules", True)):
            self._rule_seed = {"rules": [], "added": 0, "disabled": True}
            return self._rule_seed
        anchors = self.rule_anchors()
        info = {"rules": [(a["id"], float(a["J"])) for a in anchors], "added": 0}
        traces: Dict[str, object] = {}
        for a in anchors:
            tag = f"rule-{a['id']}"
            # Replay the rule once, keeping the residual-time vector after every firing:
            # the route index keys states on (marking, residual), so a trace without ``rs``
            # cannot be inserted.
            dec = decode(self.net, a["plan"], None, roller=self._roll())
            if dec.J is None or dec.repairs:
                continue
            trace = WitnessTrace(
                trace_id=tag, round_idx=0, lane="rule",
                actions=[int(t) for t in dec.actions],
                plan=[int(t) for t in a["plan"]],
                deltas=[float(x) for x in dec.deltas],
                g=[float(x) for x in dec.g],
                states=[tuple(int(x) for x in m) for m in dec.markings],
                rs=[tuple(float(x) for x in r) for r in dec.rs],
                J=float(dec.J), outcome=dec.outcome,
                source=f"rule:{a['id']}", policy_id="rule")
            traces[tag] = trace
            ref = RouteRef(route_id=content_id(self.net.name, trace.actions),
                           draw_id=tag, round=0, origin=f"rule:{a['id']}",
                           J=float(trace.J), trace=trace)
            if self.view.add(ref):
                info["added"] = int(info["added"]) + 1
            self.store.con.execute(
                "insert or replace into route(route_id, instance, draw_id, round_id, slot, "
                "origin, J, actions_json, deltas_json, parents_json, sources_json, created) "
                "values (?,?,?,?,?,?,?,?,?,?,?,?)",
                (ref.route_id, self.net.name, tag, 0, 0, f"rule:{a['id']}",
                 float(ref.J), json.dumps(ref.actions), json.dumps(ref.deltas), "[]",
                 json.dumps([tag]), time.time()))
        self.store.con.commit()
        best = min(anchors, key=lambda x: float(x["J"]), default=None)
        if best is not None and f"rule-{best['id']}" in traces:
            trace = traces[f"rule-{best['id']}"]
            j = float(trace.J)
            # Seeded through the ledger so it is recorded as a *seed*: it becomes the
            # schedule edits start from, but it can never be reported as the run's own
            # best (``ledger.rss_best_J`` stays None until the model produces one).
            self.ledger.assign_seed(trace, f"rule:{best['id']}", round_idx=0)
            info["best"] = (f"rule:{best['id']}", j)
            info["seeded_J"] = float(self.ledger.best_J or j)
        self._rule_seed = info
        return info

    def _snapshot_id(self) -> str:
        ids = ",".join(sorted(self.view.routes))
        return hashlib.sha1(f"{self.net.name}|{ids}".encode()).hexdigest()[:12]

    def _last_feedback(self) -> dict:
        rounds = self.store.rounds()
        for row in reversed(rounds):
            fb = (row.get("metrics") or {}).get("feedback")
            if fb:
                return dict(fb, _round=row["round"])
        return {}

    def _has_material(self) -> bool:
        page = junctions(self.view, "new", cursor=0, size=1)
        return page.total > 0

    # ---------------------------------------------------------- intention layer
    def _ensure_intention_tables(self) -> None:
        """Three tables, one per question a reader will ask.

        ``intention_choice`` records what was offered and what was picked (including the
        abstain option), ``intention_round`` records how the round then measured it, and
        ``relation_stat`` records what the system now believes about each relation.  The
        last one is the appendix table.
        """
        self.store.con.executescript("""
        create table if not exists intention_choice(
            round_id integer, hid text, kind text, key text, relations_json text,
            candidates_json text, logp_json text, bonus_json text, probs_json text,
            picked integer, prompt_sha text, reason text, created real,
            primary key (round_id, hid));
        create table if not exists intention_round(
            round_id integer primary key, kind text, hid text, n_relations integer,
            guided integer, open integer, subgroups integer, subgroup_size integer,
            guided_best real, open_best real, delta real, delta_bar real,
            applicable integer, fulfilled integer, f real, f_old real, f_plan real,
            z real, evaluable integer, applied integer, updated integer,
            reason text, created real);
        create table if not exists relation_stat(
            key text primary key, alpha real, beta real, alpha_full real,
            beta_full real, n_applicable integer, score real, mean real,
            last_round integer, updated real);
        create table if not exists intention_state(
            state_id integer primary key, state_json text, updated real);
        """)
        self.store.con.commit()

    def _load_posterior_state(self) -> None:
        """Continue the posterior after a restart instead of starting from α = β = 1."""
        try:
            row = self.store.con.execute(
                "select state_json from intention_state order by state_id desc limit 1"
            ).fetchone()
        except Exception:
            return
        if not row or not row[0]:
            return
        try:
            state = json.loads(row[0])
            self.posterior = Posterior.load_state(state)
            self.anchored_posteriors = {
                key: AnchoredPosterior.load_state(value)
                for key, value in state.get("anchored", {}).items()}
        except (ValueError, KeyError, TypeError):
            self.posterior = Posterior(fb_window=int(self.cfg.fb_window),
                                       fb_prior=float(self.cfg.fb_prior))

    def _save_posterior_state(self, r: int) -> None:
        self.store.con.execute(
            "insert or replace into intention_state(state_id, state_json, updated) "
            "values (?,?,?)",
            (int(r), json.dumps({**self.posterior.state(),
                                 "anchored": {key: value.state() for key, value in
                                              self.anchored_posteriors.items()}}), time.time()))
        self.store.con.commit()

    def _commit_intention_choice(self, r: int, rec: dict) -> None:
        got = rec.get("choice") or {}
        menu = rec.get("menu") or []
        h = rec.get("h")
        self.store.con.execute(
            "insert or replace into intention_choice(round_id, hid, kind, key, "
            "relations_json, candidates_json, logp_json, bonus_json, probs_json, picked, "
            "prompt_sha, reason, created) values (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (int(r), (h.key() if h is not None else "-"), str(rec.get("kind") or ""),
             (h.key() if h is not None else "-"),
             json.dumps(h.to_dict() if h is not None else None),
             json.dumps([c.to_dict() for c in menu]),
             float(got.get("logp") or 0.0),
             json.dumps(got.get("bonus") or []),
             json.dumps(got.get("probs") or []),
             int(got.get("index", -1)), str(rec.get("prompt_sha") or ""),
             str(rec.get("reason") or ""), time.time()))
        self.store.con.commit()

    def _commit_intention_round(self, rec: dict) -> None:
        self.store.con.execute(
            "insert or replace into intention_round(round_id, kind, hid, n_relations, "
            "guided, open, subgroups, subgroup_size, guided_best, open_best, delta, "
            "delta_bar, applicable, fulfilled, f, f_old, f_plan, z, evaluable, applied, "
            "updated, reason, created) values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (int(rec["round"]), str(rec.get("kind") or ""), str(rec.get("hid") or ""),
             int(rec.get("n_relations") or 0), int(rec.get("guided") or 0),
             int(rec.get("open") or 0), int(rec.get("subgroups") or 0),
             int(rec.get("K") or 0), rec.get("guided_best"), rec.get("open_best"),
             rec.get("delta"), rec.get("delta_bar"), int(rec.get("applicable") or 0),
             int(rec.get("fulfilled") or 0), rec.get("f"), rec.get("f_old"),
             rec.get("f_plan"), rec.get("z"), 1 if rec.get("evaluable") else 0,
             1 if rec.get("applied") else 0, int(rec.get("updated") or 0),
             str(rec.get("reason") or ""), time.time()))
        self.store.con.commit()

    def _commit_relation_stats(self, r: int) -> None:
        now = time.time()
        self.store.con.execute("delete from relation_stat")
        for row in self.posterior.rows():
            self.store.con.execute(
                "insert or replace into relation_stat(key, alpha, beta, alpha_full, "
                "beta_full, n_applicable, score, mean, last_round, updated) "
                "values (?,?,?,?,?,?,?,?,?,?)",
                (str(row["key"]), float(row["alpha"]), float(row["beta"]),
                 float(row["alpha_full"]), float(row["beta_full"]),
                 int(row["n_applicable"]), float(row["score"]), float(row["mean"]),
                 int(row["last_round"]), now))
        self.store.con.commit()

    def _intention_block(self, h: Optional[RelationSet]) -> str:
        """The text the guided channel gets and the open channel does not.

        The height is fixed at ``B_h`` lines, padded with ``(none)``, so the guided prompt
        does not grow and shrink with the number of relations.  Otherwise the guided block
        would change length together with the mechanism and the two could not be separated.
        """
        if h is None or len(h) == 0:
            return ""
        return ("# Scheduling intention\n"
                "Measured executions that finished earlier ordered these resource "
                "acquisitions this way.  Prefer these orders where the job flow allows; "
                "the simulator remains the only authority on feasibility.\n"
                + h.render(int(self.cfg.relation_budget)))

    def _intention_messages(self, r: int, pool: Sequence[dict], menu: Sequence[Candidate],
                            edited_state: Optional[Tuple[str, int, float]] = None) -> List[dict]:
        rows = []
        for d in list(pool)[:6]:
            rel = d["relation"]
            rows.append(f"- {rel.render()}  (seen in {int(d['support'])} execution pair(s), "
                        f"best makespan gap {float(d['delta_ms']):g})")
        options = []
        for i, cand in enumerate(menu):
            options.append(f"{chr(65 + i)}) {cand.render()}")
        context = []
        if edited_state is not None:
            scope, depth, clock = edited_state
            context.append(f"# Common execution state {scope[:16]}\n"
                           f"The prefix to be edited has {depth} firings and elapsed time {clock:g}. "
                           "All compared continuations share its marking and residual times. "
                           "Order occurrences refer to the remaining firings.")
        body = "\n\n".join([
            self._instance_line(),
            *context,
            f"# Measured order differences (through round {max(0, int(r) - 1)})\n"
            + ("\n".join(rows) or "- none"),
            "# Candidate intentions\n" + "\n".join(options),
            "Each candidate is a set of resource-order preferences taken from those "
            "measured differences.  Choose the one most likely to shorten the next "
            "schedule, or choose to explore without an order preference.  "
            "Answer with one option label only."])
        return [{"role": "system",
                 "content": "You choose which measured resource-order preference to test "
                            "next."},
                {"role": "user", "content": body}]

    def _choice_probs(self, ids: List[int], n: int) -> List[float]:
        """The model's prior ``P_r(h)`` over the candidate menu, one forward pass.

        A policy without a label distribution (the scripted CPU policy) falls back to the
        uniform prior rather than inventing one; the mixture then carries the posterior
        alone, which is visible in the recorded ``prior`` column.
        """
        n = max(1, int(n))
        method = getattr(self.policy, "choice_distribution", None)
        if method is not None and n <= len(self.labels):
            try:
                p = np.asarray(method(ids, list(range(n)), int(self.net.n_t),
                                      temperature=float(self.cfg.temperature),
                                      label_ids=self.labels), dtype=float)
                if p.shape == (n,) and np.isfinite(p).all() and p.sum() > 0:
                    return (p / p.sum()).tolist()
            except Exception:
                pass
        return [1.0 / n] * n

    def _position_completions(self, actions: Sequence[int], index: int) -> Tuple[tuple, List[tuple], float]:
        """Every recorded continuation that starts from this exact timed state.

        The key is ``(marking, residual times)``, not the marking alone: two routes can
        reach the same marking with different remaining processing times, and then their
        continuations are not comparable.  The incumbent itself is one of the entries, so
        a pool needs a second route through the same state to produce any contrast.
        """
        state = advance(self.net, list(actions)[:int(index)], roller=self._roll())
        key = (tuple(state.marking), tuple(float(x) for x in state.residual))
        best: Dict[Tuple[int, ...], tuple] = {}
        for rid, k in self.view.at.get(key, []):
            ref = self.view.routes.get(rid)
            if ref is None:
                continue
            suffix = tuple(int(t) for t in ref.actions[int(k):])
            cost = float(ref.J) - float(ref.arrival(int(k)))
            if not suffix or cost < -1e-6:
                continue
            ref_id = f"{rid}[{int(k)}:{len(ref.actions)})"
            cur = best.get(suffix)
            if cur is None or (cost, ref_id) < (cur[1], cur[0]):
                best[suffix] = (ref_id, max(0.0, cost), suffix)
        return key, sorted(best.values(), key=lambda x: (x[1], x[0])), float(state.clock)

    def _position_pool(self, positions: Sequence):
        """First chosen position that has at least two different continuations."""
        for cut, ((actions, _J, _source), pos) in enumerate(positions):
            depth = int(pos.index)
            key, comps, clock = self._position_completions(actions, depth)
            if len(comps) < 2:
                continue
            pool = anchored_relation_pool(
                comps, self.net, max_pairs=int(self.cfg.evidence_pairs),
                max_relations=max(4, 4 * int(self.cfg.candidate_sets)))
            if pool:
                scope = self._position_scope(*key)
                return pool, comps, cut, (scope, depth, clock)
        return [], [], None, None

    def _intention_select(self, r: int, query: dict,
                          positions: Optional[Sequence] = None) -> dict:
        """Build the candidate sets from measured differences, then select one."""
        if not self.intention_on:
            return {"kind": INTENTION_OFF, "h": None, "reason": "arm off", "menu": []}
        episode = query.get("anchored_evidence")
        scope = None
        paired_cut = None
        edited_state = None
        posterior = self.posterior
        previous = self.intention
        if self.replay_backend == REPLAY_TREE:
            pool, comps, paired_cut, edited_state = self._position_pool(positions or [])
            if pool:
                scope = edited_state[0]
                posterior = self.anchored_posteriors.setdefault(
                    scope, AnchoredPosterior(fb_window=int(self.cfg.fb_window),
                                             fb_prior=float(self.cfg.fb_prior)))
                domain = sorted({int(t) for _ref, _cost, suffix in comps for t in suffix})
            else:
                domain = []
            # Residual times determine future enabling and waits. The absolute
            # elapsed clock adds the same constant to all suffix makespans.
            previous = None
        elif self.replay_backend == REPLAY_NONE:
            pool, domain = [], []
        else:
            pool = relation_pool(self.view.routes, self.net,
                                 max_pairs=int(self.cfg.evidence_pairs),
                                 delta_min=float(self.cfg.delta_min), sigma=self.sigma,
                                 max_relations=max(4, 4 * int(self.cfg.candidate_sets)))
            domain = list(range(int(self.net.n_t)))
        if not pool:
            reason = ("no_same_state_contrast"
                      if (episode is not None or positions) else "no_evidence")
            rec = {"kind": "abstain", "h": None, "reason": reason,
                   "menu": [], "prompt_sha": "", "pool": 0, "scope": scope}
            self._commit_intention_choice(r, rec)
            return rec
        menu = intention_candidates(pool, previous,
                                    budget=int(self.cfg.relation_budget),
                                    max_sets=int(self.cfg.candidate_sets),
                                    net=self.net, domain=domain)
        messages = self._intention_messages(r, pool, menu, edited_state)
        ids, sha = self._encode(messages, "intention")
        probs = self._choice_probs(ids, len(menu))
        for cand, p in zip(menu, probs):
            cand.prior = float(p)
        got = intention_select(menu, posterior, self._intention_rng,
                               epsilon=float(self.cfg.intention_epsilon), round_idx=r)
        h = got["candidate"].relation_set
        rec = {"kind": "relation_set" if h is not None else "abstain", "h": h,
               "reason": "selected" if h is not None else "model_abstained",
               "menu": menu, "choice": got, "pool": len(pool), "prompt_sha": sha,
               "scope": scope, "paired_cut": paired_cut,
               "evidence": [d["relation"].key() for d in list(pool)[:8]]}
        self._commit_intention_choice(r, rec)
        return rec

    def _contrast(self, guided: Sequence[dict], opened: Sequence[dict], K: int):
        """Difference of channel maxima in ``U`` units, over ``K``-sized subgroups."""
        def U(x: dict) -> float:
            if x.get("J") is None or not x.get("replay_ok"):
                return 0.0
            return 1.0 + float(self.sigma) / (float(self.sigma) + float(x["J"]))

        k = max(1, int(K))
        m = (min(len(guided), len(opened)) // k) if (guided and opened) else 0
        if m < 1:
            return None, 0
        parts = []
        for j in range(m):
            g = max(U(x) for x in guided[j * k:(j + 1) * k])
            o = max(U(x) for x in opened[j * k:(j + 1) * k])
            parts.append(g - o)
        return float(np.mean(parts)), m

    def _suffix_rows(self, group: Sequence[dict], field: str) -> List[dict]:
        result = []
        for row in group:
            if field == "plan" or (row.get("replay_ok") and row.get("J") is not None):
                prefix = (row.get("anchor") or {}).get("prefix", [])
                result.append({field: (row.get(field) or [])[len(prefix):]})
        return result

    @staticmethod
    def _position_scope(marking, residual) -> str:
        """Posterior key for an edit's starting timed state."""
        key = (tuple(marking), tuple(float(x) for x in residual))
        return hashlib.sha256(repr(key).encode()).hexdigest()

    def _credit_positions(self, r: int, comparable: Sequence[dict], h,
                          applied: bool) -> List[dict]:
        """Credit every cut point with its own paired contrast.

        A round edits up to five positions at five different timed states.  The round-level
        contrast collapsed all of them into one scalar for the one scope the intention was
        read at, so a relation that helped at step 86 and hurt at step 99 arrived as a
        single average and neither state's posterior could learn which was which.  Each
        position already carries its own guided/open pair, so the same contrast is
        computed there: one credit unit per cut instead of one per round.
        """
        if not applied or not comparable:
            return []
        by: Dict[tuple, Dict[str, List[dict]]] = {}
        for row in comparable:
            anchor = row.get("anchor") or {}
            pos = anchor.get("position")
            lane = row.get("group_id")
            marking, residual = anchor.get("marking"), anchor.get("residual")
            if pos is None or marking is None or residual is None or lane not in (GUIDED, OPEN):
                continue
            scope = self._position_scope(marking, residual)
            key = (int(pos), str(anchor.get("parent_draw") or ""), scope)
            by.setdefault(key, {GUIDED: [], OPEN: []})[lane].append(row)
        per_scope: Dict[str, List[dict]] = {}
        for (pos, _parent, scope), groups in sorted(by.items()):
            guided = groups.get(GUIDED) or []
            opened = groups.get(OPEN) or []
            if not guided or not opened:
                continue
            K = max(1, min(int(self.cfg.subgroup_size), min(len(guided), len(opened))))
            delta, m = self._contrast(guided, opened, K)
            if delta is None:
                continue
            f_g = realization(self._suffix_rows(guided, "actual"), h).get("f")
            f_o = realization(self._suffix_rows(opened, "actual"), h).get("f")
            d = float(np.clip(delta, -1.0, 1.0))
            lift = (f_g - f_o) if (f_g is not None and f_o is not None) else None
            if d < 0:
                z = -min(1.0, abs(d))
            else:
                z = min(1.0, d) if (lift is not None and float(lift) > 0.0) else 0.0
            per_scope.setdefault(scope, []).append(
                {"position": int(pos), "scope": scope[:12], "full": scope,
                 "K": int(K), "subgroups": int(m), "delta": d, "z": float(z),
                 "f": f_g, "f_open": f_o})
        # One update per timed state per round: the posterior rejects a second record for the
        # same relation set in the same round, and two slots can cut the same state.
        out: List[dict] = []
        for scope, items in per_scope.items():
            z = float(np.mean([x["z"] for x in items]))
            posterior = self.anchored_posteriors.setdefault(
                scope, AnchoredPosterior(fb_window=int(self.cfg.fb_window),
                                         fb_prior=float(self.cfg.fb_prior)))
            upd = posterior.update(h, z, int(r))
            item = dict(items[0])
            item.update(z=z, positions=[x["position"] for x in items],
                        updated=int(upd.get("updated") or 0))
            out.append(item)
        return out

    def _intention_feedback(self, r: int, rows: Sequence[dict], sel: dict) -> dict:
        """Measure this round's contrast and credit the relations that earned it.

        Three quantities are kept apart on purpose.  ``delta`` is the raw difference of the
        channel maxima in ``U`` units, ``f`` is the realisation rate over *applicable*
        relations, and ``z`` is the round-level audit score the paper prints.  Only the
        relation-level update learns; ``z`` is reported, never optimised.
        """
        h = (sel or {}).get("h")
        applied = h is not None and len(h) > 0
        local = self.replay_backend == REPLAY_TREE
        comparable = [row for row in rows if row.get("paired_anchor")] if local else rows
        guided = [x for x in comparable
                  if x.get("group_id") == GUIDED and x.get("mode") == GENERATE]
        opened = [x for x in comparable
                  if x.get("group_id") == OPEN and x.get("mode") == GENERATE]
        K = max(2, int(self.cfg.subgroup_size))
        if local and guided and opened:
            K = min(K, len(guided), len(opened))

        def U(x: dict) -> float:
            if x.get("J") is None or not x.get("replay_ok"):
                return 0.0
            return 1.0 + float(self.sigma) / (float(self.sigma) + float(x["J"]))

        m = (min(len(guided), len(opened)) // K) if (guided and opened) else 0
        delta = None
        if m >= 1:
            parts = []
            for j in range(m):
                g = max(U(x) for x in guided[j * K:(j + 1) * K])
                o = max(U(x) for x in opened[j * K:(j + 1) * K])
                parts.append(g - o)
            delta = float(np.mean(parts))
        # ``U`` is already in [1, 2], so the contrast is in [-1, 1] without a rescale.
        delta_bar = None if delta is None else float(np.clip(delta, -1.0, 1.0))
        def suffix_rows(group, field):
            result = []
            for row in group:
                if field == "plan" or (row.get("replay_ok") and row.get("J") is not None):
                    prefix = (row.get("anchor") or {}).get("prefix", [])
                    result.append({field: (row.get(field) or [])[len(prefix):]})
            return result

        g_exec = suffix_rows(guided, "actual") if local else guided
        real = (realization(g_exec, h) if applied else
                {"applicable": 0, "fulfilled": 0, "f": None, "f_old": 0.0,
                 "unevaluable": True, "per_relation": {}})
        real_plan = (realization(suffix_rows(guided, "plan"), h)
                     if applied else real)
        f = real.get("f")
        f_open = (realization(suffix_rows(opened, "actual"), h)["f"]
                  if local and applied else None)
        z = (None if (f is None or delta_bar is None)
             else f * max(0.0, delta_bar) - max(0.0, -delta_bar))
        evaluable = bool(applied and delta_bar is not None and not real["unevaluable"])
        upd = {"updated": 0}
        per_cut: List[dict] = []
        if local:
            scope = (sel or {}).get("scope")
            lift = f - f_open if f is not None and f_open is not None else None
            evaluable = bool(applied and scope and delta_bar is not None)
            if not evaluable:
                z = None
            elif delta_bar < 0:
                # A worse round is evidence against the set whatever its realisation:
                # an intention that was followed exactly and still lost is the clearest
                # case against it.
                z = -min(1.0, abs(float(delta_bar)))
            else:
                # Positive only when the guided channel beat open *and* the relations it
                # was given were actually followed.  The product form used here before was
                # not a reward: a high realisation rate multiplied a negative delta into
                # blame, and a positive delta with low realisation into exactly zero.
                z = (min(1.0, float(delta_bar))
                     if (lift is not None and float(lift) > 0.0) else 0.0)
            if evaluable:
                # Per-cut credit runs first: it is the finer partition of the same evidence.
                # The round-level update is only the fallback for a round whose intention
                # state is not among the edited positions, and never runs twice on one
                # relation set in one round (the posterior rejects that).
                per_cut = self._credit_positions(r, comparable, h, applied)
                if not per_cut:
                    upd = self.anchored_posteriors[scope].update(h, z, int(r))
        elif evaluable:
            upd = self.posterior.update(h, real["per_relation"], float(delta_bar), int(r))
        rec = {"round": int(r), "kind": (sel or {}).get("kind") or INTENTION_OFF,
               "hid": (h.key() if applied else ""),
               "n_relations": (len(h) if applied else 0),
               "guided": len(guided), "open": len(opened), "subgroups": m, "K": K,
               "guided_best": min((x["J"] for x in guided
                                   if x.get("J") is not None), default=None),
               "open_best": min((x["J"] for x in opened
                                 if x.get("J") is not None), default=None),
               "delta": delta, "delta_bar": delta_bar,
               "applicable": int(real.get("applicable") or 0),
               "fulfilled": int(real.get("fulfilled") or 0), "f": f,
               "f_old": real.get("f_old"), "f_plan": real_plan.get("f"),
               "f_open": f_open, "z": z, "paired_anchor": local and bool(comparable),
               "cuts": per_cut,
               "evaluable": evaluable, "applied": applied,
               "updated": int(upd.get("updated") or 0),
               "reason": (sel or {}).get("reason") or ""}
        if self.intention_on:
            self._commit_intention_round(rec)
            self._commit_relation_stats(r)
            self._save_posterior_state(r)
        return rec

    # -------------------------------------------------------------- replay layer
    # Three arms behind one flag.  ``routes`` is everything below in ``_retrieve_routes``
    # (round-range catalogue, material reading, junction compose).  ``tree`` replaces the
    # retrieval and adds executable suffix reuse; ``none`` consults no history.  Every arm
    # keeps the 16 slots, the mode choice, the compose pointer menu, the settlement and the
    # plan-token update identical, so the difference between arms is the mechanism and not
    # the budget.
    def _ensure_replay_table(self) -> None:
        """One row per reuse candidate that was executed, with how it ended.

        Three levels are stored separately because they answer different questions:
        what the model was shown (the query), what it selected (the template), and what
        the simulator actually did when the candidate was executed.
        """
        self.store.con.executescript(
            "create table if not exists replay_decision("
            "round_id integer, slot integer, tid text, address text, source text, "
            "mode text, budget integer, prefix_json text, suffix_json text, "
            "g real, d real, j_est real, cross_prefix integer, verified integer, "
            "executed integer, prefix_matched integer, state_matched integer, "
            "suffix_matched integer, makespan real, reason text, created real, "
            "primary key (round_id, tid));")
        self.store.con.commit()

    def _replay_sync(self) -> Optional[ReplayController]:
        """Insert every verified route the tree has not seen yet, then return the view.

        The tree is fed through ``run_plan`` rather than the decoder object on purpose:
        the decoder records the marking only, while the replay index keys on marking plus
        the raw clock vector.  Both sides must come from the same recorder, or the exact
        state comparison could never match and every reuse would look unverifiable.
        """
        if self.replay_backend != REPLAY_TREE:
            return None
        if self._tree is None:
            self._tree = PrefixTree(self.net.name,
                                    node_budget=int(self.cfg.replay_node_budget))
            self._replay = ReplayController(
                self._tree,
                page_size=min(max(2, int(self.cfg.replay_page)), 20),
                budget_cap=max(1, int(self.cfg.replay_budget_cap)))
        fresh = [ref for rid, ref in self.view.routes.items()
                 if rid not in self._replay_seen and ref.trace is not None]
        fresh.sort(key=lambda ref: (int(ref.round), float(ref.J or 0.0)))
        for ref in fresh:
            actions = [int(a) for a in ref.actions]
            trace = run_plan(self.net.name, actions, tag=f"tree-r{int(ref.round):02d}")
            self.cost["sim_firings"] += len(trace.actions)
            self._tree.insert(trace, round_idx=int(ref.round))
            self._replay_seen.add(ref.route_id)
        if fresh:
            best = min((r for r in self.view.routes.values() if r.J is not None),
                       key=lambda r: float(r.J), default=None)
            if best is not None:
                self._tree.protect(best.actions)
        return self._replay

    def _directory_screen(self, page: dict):
        """One page of addresses plus navigation, as a lettered menu."""
        options = [{"kind": "prefix", "address": e["address"], "entry": e}
                   for e in page["entries"]]
        nav = []
        if page["page"] < page["pages"]:
            nav.append("next")
        if page["page"] > 1:
            nav.append("prev")
        lines = [render_directory(page)]
        for i, turn in enumerate(nav, start=len(options)):
            if 65 + i > 90:
                break
            lines.append(f"{chr(65 + i)}) turn to the {turn} page")
        return "\n".join(lines), options + [{"kind": "nav", "turn": t} for t in nav]

    def _mode_screen(self, entry: dict):
        """Mode and inspection budget in one answer, so the query costs one call."""
        cap = max(1, int(self.cfg.replay_budget_cap))
        budgets: List[int] = []
        for b in (2, 4, cap):
            if b <= cap and b not in budgets:
                budgets.append(b)
        options = ([{"mode": REPLAY_BRANCH, "budget": b} for b in budgets]
                   + [{"mode": REPLAY_STATE, "budget": b} for b in budgets])
        left = "-" if entry["steps_left"] is None else entry["steps_left"]
        best = "-" if entry["best_ms"] is None else f"{entry['best_ms']:.0f}"
        lines = [f"# Address {entry['address']}: {entry['depth']} firings so far, "
                 f"clock {entry['g']:.0f}, {left} firings still needed, cheapest "
                 f"recorded finish under it {best}, {entry['children']} recorded next "
                 f"firings",
                 "# Choose how to interrogate this prefix"]
        for i, opt in enumerate(options):
            if opt["mode"] == REPLAY_BRANCH:
                lines.append(f"{chr(65 + i)}) branch, up to {opt['budget']} records: the "
                             f"different next firings recorded under this prefix")
            else:
                lines.append(f"{chr(65 + i)}) state, up to {opt['budget']} records: other "
                             f"prefixes recorded at this exact timed state")
        return "\n".join(lines), options

    def _reuse_screen(self, address: str, result: dict):
        """The query reply as a lettered menu of reusable records plus an abstain."""
        lines = [f"# {result['mode']} query at {address}: inspected "
                 f"{result['inspected']}, shown {result['shown']} of budget "
                 f"{result['budget']}"]
        options: List[dict] = []
        for i, rec in enumerate(result["records"]):
            bits = [f"{chr(65 + i)})", rec.address, rec.kind,
                    ("exact timed state" if rec.exact_state
                     else "same marking, clocks differ"),
                    f"depth {rec.depth}", f"clock {rec.g:.0f}"]
            if rec.steps_left is not None:
                bits.append(f"left {rec.steps_left}")
            if rec.best_ms is not None:
                bits.append(f"recorded finish {rec.best_ms:.0f}")
            if rec.action is not None:
                bits.append(f"next T{rec.action}")
            lines.append("  ".join(bits))
            options.append({"kind": "record", "record": rec})
        if 65 + len(options) <= 90:
            lines.append(f"{chr(65 + len(options))}) reuse nothing from this query")
        options.append({"kind": "none"})
        lines.append("")
        lines.append("Reusing a record means: keep this prefix, then continue with the "
                     "way that record finished. The recorded finish is history, not a "
                     "promise; the candidate is executed afterwards and the reuse is "
                     "counted only if the execution really took that suffix.")
        return "\n".join(lines), options

    def _offer_text(self, templates: Sequence[dict]) -> str:
        lines = ["# What you asked to reuse (measured history, not yet executed)"]
        for t in templates:
            kind = "cross-prefix" if t["cross_prefix"] else "own continuation"
            lines.append(f"{t['tid']}  anchor {t['anchor']}"
                         f"{' source ' + str(t['source']) if t.get('source') else ''}  "
                         f"{len(t['prefix'])} firings so far + {len(t['suffix'])} reused  "
                         f"clock {t['g']:.0f} + recorded remainder {t['d']:.0f} = "
                         f"{t['j_est']:.0f} ({kind})")
        return "\n".join(lines)

    def _retrieve_tree(self, r: int) -> Tuple[str, dict]:
        """Directory, one query, then the suffixes the model asks to reuse.

        This is the mechanism the paper describes.  The program maintains the index and
        enforces the budget; the model chooses the address, the mode, the budget and the
        reuse; the simulator decides afterwards whether the reuse happened.  Nothing on
        the screen ranks branches, and no suffix is executed before the model asks for it.
        """
        self.thought = None
        self._position = None
        self._materials = []
        self._replay_templates = []
        snapshot = {"through": int(r - 1), "snapshot_id": self._snapshot_id()}
        query = {"through": int(r - 1), "snapshot_id": snapshot["snapshot_id"],
                 "evidence_id": f"ev{r:03d}", "choice": "tree", "materials": [],
                 "position": None, "reads": [], "prompt_shas": [],
                 "forced_reason": None,
                 "replay": {"backend": REPLAY_TREE, "address": None, "mode": None,
                            "budget": 0, "inspected": 0, "shown": 0, "pages": 0,
                            "addressable": 0, "templates": [], "outcomes": [],
                            "undecodable": 0}}
        ctrl = self._replay_sync()
        addressable = ctrl.non_terminal() if ctrl is not None else []
        if not addressable:
            query["forced_reason"] = "no_verified_route"
            return ("# Recorded library\nempty: nothing has been verified yet, so this "
                    "round must be written from the initial state."), query
        query["replay"]["addressable"] = len(addressable)
        recap = self._last_recap()

        # ---- 1. which recorded prefix to address
        cursor, page = 0, ctrl.directory(1)
        query["replay"]["pages"] = page["pages"]
        for _ in range(8):
            menu, options = self._directory_screen(page)
            task = "Choose which recorded prefix to address."
            if self.intention_on:
                task += (" Prefer an unfinished state with different recorded ways to finish "
                         "where a comparison could guide a shorter continuation.")
            idx, sha = self._pick(
                self._screen_messages(menu, task),
                len(options), range(len(options)), "replay_directory")
            query["prompt_shas"].append(sha)
            chosen = options[idx]
            if chosen["kind"] == "nav":
                cursor = max(0, min(page["pages"] - 1,
                                    cursor + (1 if chosen["turn"] == "next" else -1)))
                page = ctrl.directory(cursor + 1)
                continue
            break
        else:
            # Fall back to a concrete address if the model keeps paging.
            chosen = next(option for option in self._directory_screen(page)[1]
                          if option["kind"] == "prefix")
            query["replay"]["navigation_limit_hit"] = True
        address = str(chosen["address"])
        query["replay"]["address"] = address
        query["reads"].append({"kind": "directory", "address": address,
                               "page": page["page"], "of": page["pages"]})

        # ---- 2. mode and inspection budget
        mode_menu, mode_options = self._mode_screen(chosen["entry"])
        task = "Choose how to interrogate this prefix."
        if self.intention_on:
            task += " Retrieve comparable recorded continuations from this timed state."
        idx, sha = self._pick(
            self._screen_messages(mode_menu, task),
            len(mode_options), range(len(mode_options)), "replay_mode")
        query["prompt_shas"].append(sha)
        mode, budget = mode_options[idx]["mode"], int(mode_options[idx]["budget"])

        # ---- 3. the program answers, within the budget it was given
        try:
            result = ctrl.query(address, mode, budget)
        except ReplayError as exc:
            query["forced_reason"] = str(exc)[:160]
            return ("# Recorded library\n" + mode_menu + "\n\nthe query was refused: "
                    + str(exc) + "\n\nthis round must be written from the initial "
                    "state."), query
        query["replay"].update(mode=mode, budget=budget,
                               inspected=int(result["inspected"]),
                               shown=int(result["shown"]))
        if self.intention_on:
            query["anchored_evidence"] = build_anchored_evidence(
                ctrl, result, address, self.net, roller=self._roll(),
                max_pairs=int(self.cfg.evidence_pairs),
                max_relations=max(4, 4 * int(self.cfg.candidate_sets)))
        reply = render_query(result)

        # ---- 4. which recorded suffixes to reuse (nothing is executed yet)
        reuse_limit = min(int(self.cfg.replay_max_reuse),
                          int(self._slot_budget.get("replay", 0)), len(result["records"]))
        if reuse_limit > 0:
            reuse_menu, reuse_options = self._reuse_screen(address, result)
            picked, sha = self._pick_multi(
                self._screen_messages(
                    reuse_menu, f"Name up to {reuse_limit} reuse(s); repeating a label means "
                                f"you want fewer.", multiple=True),
                len(reuse_options), range(len(reuse_options)), reuse_limit, "replay_reuse")
            query["prompt_shas"].append(sha)
            for i in dict.fromkeys(picked):
                opt = reuse_options[int(i)]
                if opt["kind"] != "record":
                    continue
                rec = opt["record"]
                try:
                    if not rec.exact_state:
                        raise ReplayError("same marking with different clocks is not a "
                                          "reusable source")
                    if mode == REPLAY_BRANCH:
                        tpl = ctrl.template(rec.address)
                    else:
                        if not bool(self.cfg.replay_allow_cross_prefix):
                            raise ReplayError("cross-prefix reuse is disabled for this arm")
                        tpl = ctrl.template(address, rec.address)
                except ReplayError as exc:
                    query["replay"]["outcomes"].append(
                        {"status": "refused", "address": rec.address,
                         "reason": str(exc)[:200]})
                    continue
                if len(self._replay_templates) >= reuse_limit:
                    break
                self._replay_templates.append(tpl)
                query["replay"]["templates"].append(ctrl.describe(tpl))
                query["replay"]["outcomes"].append(
                    {"status": "selected", "tid": tpl.tid, "address": rec.address})
        query["reads"].append({"kind": "replay_query", "address": address, "mode": mode,
                               "budget": budget, "shown": int(result["shown"]),
                               "selected": [t["tid"]
                                            for t in query["replay"]["templates"]]})

        parts = [render_directory(page), reply]
        if query["replay"]["templates"]:
            parts.append(self._offer_text(query["replay"]["templates"]))
        else:
            parts.append("# What you chose\nnothing: no recorded continuation is being "
                         "reused this round")
        parts.append("# Previous round, measured\n" +
                     (recap_text(recap, r - 1) or "no previous round"))
        self.menus.append({"kind": "tree", "round": int(r), "address": address,
                           "mode": mode, "budget": budget,
                           "shown": int(result["shown"]),
                           "templates": [t["tid"] for t in query["replay"]["templates"]]})
        return "\n\n".join(parts), query

    def _retrieve_none(self, r: int) -> Tuple[str, dict]:
        """The control arm: no history is consulted at all."""
        self.thought = None
        self._position = None
        self._materials = []
        self._replay_templates = []
        snapshot = {"through": int(r - 1), "snapshot_id": self._snapshot_id()}
        query = {"through": int(r - 1), "snapshot_id": snapshot["snapshot_id"],
                 "evidence_id": f"ev{r:03d}", "choice": "none", "materials": [],
                 "position": None, "reads": [], "prompt_shas": [],
                 "forced_reason": "replay_off",
                 "replay": {"backend": REPLAY_NONE, "address": None, "mode": None,
                            "budget": 0, "inspected": 0, "shown": 0, "pages": 0,
                            "addressable": 0, "templates": [], "outcomes": [],
                            "undecodable": 0}}
        recap = self._last_recap()
        parts = ["# Recorded library\nnot consulted for this round (replay is off for "
                 "this arm)",
                 "# Previous round, measured\n" +
                 (recap_text(recap, r - 1) or "no previous round")]
        return "\n\n".join(parts), query

    def _retrieve(self, r: int) -> Tuple[str, dict]:
        """Dispatch on the announced arm, so the ablation is one flag away."""
        if self.replay_backend == REPLAY_TREE:
            return self._retrieve_tree(r)
        if self.replay_backend == REPLAY_NONE:
            return self._retrieve_none(r)
        return self._retrieve_routes(r)

    # ------------------------------------------------------------------ prompts
    def _evidence_block(self, evidence: str, query: dict) -> str:
        head = (f"[evidence {query.get('evidence_id')} / snapshot {query.get('snapshot_id')}"
                f" / through round {query.get('through')}]")
        # The production path has no free-text judgement; the intention is the only
        # round-level text, and it lives in its own block.
        if getattr(self, "thought", None) is None:
            return "\n".join([head, evidence.strip()])
        return "\n".join([head, render_thought(self.thought), evidence.strip()])

    def _mode_messages(self, r: int, evidence: str, query: dict,
                       intention: Optional[RelationSet] = None) -> List[dict]:
        blocks = [self._instance_line(), self._evidence_block(evidence, query)]
        block = self._intention_block(intention)
        if block:
            blocks.append(block)
        blocks.append(
            "# How to propose this round\n"
            "A) GENERATE: write a complete firing order from the initial state.\n"
            "B) COMPOSE: pick a meeting state, then name real recorded pieces left and right "
            "of it yourself.\n"
            f"Verified routes: {len(self.view.routes)}; meeting states between two of them: "
            f"{junctions(self.view, 'new', size=1).total}.\n"
            "Answer with one option label only.")
        body = "\n\n".join(blocks)
        return [{"role": "system",
                 "content": "You schedule jobs on a timed Petri net and may reuse verified "
                            "partial routes."},
                {"role": "user", "content": body}]

    def _generate_messages(self, r: int, evidence: str, query: dict,
                           intention: Optional[RelationSet] = None) -> List[dict]:
        from rss.evolve import briefing

        record_J = self.ledger.best_J
        objective = briefing.objective_block(
            instance=self.net.name, record_J=record_J, parent_J=None,
            budget=int(self.net.H_bound), lane="whole-plan generation from the initial state")
        progress = briefing.progress_block(self.store, r)
        blocks = [self._instance_line(), objective, progress,
                  self._evidence_block(evidence, query)]
        block = self._intention_block(intention)
        if block:
            blocks.append(block)
        blocks += ["# Transition labels\n" + self._label_table(), self._emit_line()]
        body = "\n\n".join(b for b in blocks if b)
        return [{"role": "system", "content": "You schedule jobs on a timed Petri net."},
                {"role": "user", "content": body}]

    def _pointer_messages(self, r: int, st: dict, menu_text: str, ask: str,
                          evidence: str, query: dict,
                          intention: Optional[RelationSet] = None) -> List[dict]:
        filled = " + ".join(x.render() for x in st["pieces"]) or "nothing yet"
        blocks = [self._instance_line(), self._evidence_block(evidence, query)]
        block = self._intention_block(intention)
        if block:
            blocks.append(block)
        blocks += [
            f"# Composition\nmeeting state {st['junction_id']} at step {st['junction_depth']}; "
            f"filled so far: {filled}",
            f"Current choice stage: {st['phase']}; "
            f"partial left interval [{st['left_a']},{st['left_b']}), "
            f"right cursor {st['right_e']} (multi-piece mode only).",
            ask,
            menu_text,
            "Answer with one option label only."]
        body = "\n\n".join(blocks)
        return [{"role": "system",
                 "content": "You choose recorded pieces of real schedules to join."},
                {"role": "user", "content": body}]

    # ----------------------------------------------------------------- retrieval
    def _screen_messages(self, body: str, ask: str, *, multiple: bool = False) -> List[dict]:
        return [{"role": "system",
                 "content": "You choose what measured history to inspect."},
                {"role": "user", "content": "\n\n".join([
                    self._instance_line(), body, ask,
                    ("Answer with option labels only." if multiple
                     else "Answer with one option label only.")])}]

    def _pick(self, messages: List[dict], n_labels: int, allowed, kind: str):
        ids, sha = self._encode(messages, kind)
        rows = self.policy.sample_schedule_batch(
            [ids], lambda prefix, keep=list(allowed): list(keep), 1, int(n_labels),
            temperature=self.cfg.temperature, batch_size=1,
            label_ids=self.policy.schedule_labels(int(n_labels)))
        self.cost["model_calls"] += 1
        idx = int(rows[0]["plan"][0])
        if idx not in list(allowed):
            idx = int(list(allowed)[0])
        return idx, sha

    def _pick_multi(self, messages: List[dict], n_labels: int, allowed, steps: int,
                    kind: str):
        ids, sha = self._encode(messages, kind)
        rows = self.policy.sample_schedule_batch(
            [ids], lambda prefix, keep=list(allowed): list(keep), int(steps), int(n_labels),
            temperature=self.cfg.temperature, batch_size=1,
            label_ids=self.policy.schedule_labels(int(n_labels)))
        self.cost["model_calls"] += 1
        out: List[int] = []
        for value in rows[0]["plan"]:
            v = int(value)
            if v not in list(allowed):
                v = int(list(allowed)[0])
            if v not in out:
                out.append(v)
        return out, sha

    def _catalog_screen(self, r: int, catalog: dict, cursor: int):
        """One screen of round ranges, always reaching round zero."""
        size = self._cards_per_screen()
        room = max(2, size - 2)
        buckets = catalog["buckets"]
        pages = max(1, (len(buckets) + room - 1) // room)
        cursor = max(0, min(int(cursor), pages - 1))
        shown = buckets[cursor * room:(cursor + 1) * room]
        options = [{"kind": "bucket", "bucket": b} for b in shown]
        if catalog.get("best"):
            options.append({"kind": "best"})
        nav = []
        if cursor + 1 < pages:
            nav.append("next")
        if cursor > 0:
            nav.append("prev")
        lines = [f"# Recorded library through round {r - 1}: {catalog['routes']} verified "
                 f"routes in {len(buckets)} round ranges (page {cursor + 1}/{pages})"]
        for i, opt in enumerate(options):
            if opt["kind"] == "bucket":
                b = opt["bucket"]
                label = ("round 0 (bootstrap)" if b["index"] <= 0
                         else f"rounds {b['lo']}-{b['hi']}")
                lines.append(f"{chr(65 + i)}) {label}: {b['routes']} routes, cheapest "
                             f"J={b['best']:g} at round {b['best_round']}")
            else:
                best = catalog["best"]
                lines.append(f"{chr(65 + i)}) the cheapest route anywhere: round "
                             f"{best['round']} J={best['J']:g} ({best['origin']})")
        for i, turn in enumerate(nav, start=len(options)):
            lines.append(f"{chr(65 + i)}) turn to the {turn} page")
        return "\n".join(lines), options + [{"kind": "nav", "turn": t} for t in nav], pages

    def _material_screen(self, reps, label: str) -> str:
        lines = [f"# Routes recorded in {label} ({len(reps)} shown, cheapest first)"]
        for i, ref in enumerate(reps):
            lines.append(f"{chr(65 + i)}) {ref.route_id} round {int(ref.round)} "
                         f"{ref.origin} J={ref.J:g}, {ref.n} firings")
        return "\n".join(lines)

    def _retrieve_routes(self, r: int) -> Tuple[str, dict]:
        """Whole-library catalogue, then only what the model asks to read.

        No record prefix is injected and nothing is pinned: a round may open round zero, an
        early range, or the newest one, and it costs one short selection per level.
        """
        self.thought = None
        self._position = None
        self._materials = []
        self._closure_cache = {}
        self._closure_dropped = 0
        snapshot = {"through": int(r - 1), "snapshot_id": self._snapshot_id()}
        catalog = library_catalog(self.view, snapshot)
        recap = self._last_recap()
        query = {"through": int(r - 1), "snapshot_id": snapshot["snapshot_id"],
                 "evidence_id": f"ev{r:03d}", "choice": "new", "materials": [],
                 "position": None, "reads": [], "prompt_shas": [], "forced_reason": None,
                 "catalog": {"routes": catalog["routes"], "ranges": len(catalog["buckets"]),
                             "best": catalog.get("best")}}
        if not self.view.routes:
            query["forced_reason"] = "no_published_route"
            return ("# Recorded library\nempty: nothing has been verified yet, so this round "
                    "must be written from the initial state."), query

        cursor = 0
        text, options, _pages = self._catalog_screen(r, catalog, cursor)
        while True:
            idx, sha = self._pick(self._screen_messages(
                text, "Choose which part of the recorded library to open."),
                len(options), range(len(options)), "catalog")
            query["prompt_shas"].append(sha)
            chosen = options[idx]
            if chosen["kind"] == "nav":
                cursor = max(0, cursor + (1 if chosen["turn"] == "next" else -1))
                text, options, _pages = self._catalog_screen(r, catalog, cursor)
                continue
            break
        query["reads"].append({"kind": "catalog", "choice": chosen["kind"],
                               "range": (chosen.get("bucket") or {}).get("label")})

        if chosen["kind"] == "best":
            reps = [self.view.routes[catalog["best"]["route_id"]]]
            label = "the whole library"
        else:
            bucket = chosen["bucket"]
            reps = representatives(self.view, bucket["lo"], bucket["hi"])
            label = ("round 0" if bucket["index"] <= 0
                     else f"rounds {bucket['lo']}-{bucket['hi']}")
        mat_text = self._material_screen(reps, label)
        if len(reps) == 1:
            picked = [0]
            query["forced_reason"] = query["forced_reason"] or "single_candidate_in_range"
        else:
            n_steps = max(1, min(MAX_MATERIALS, len(reps)))
            picked, sha = self._pick_multi(
                self._screen_messages(
                    mat_text, f"Choose up to {n_steps} materials to read. Write {n_steps} "
                              f"labels; repeating a label means you want to read fewer."),
                len(reps), range(len(reps)), n_steps, "material")
            query["prompt_shas"].append(sha)
            picked = list(dict.fromkeys(picked))
        for n, i in enumerate(picked, start=1):
            ref = reps[int(i)]
            self._materials.append(read_material(self.view, ref.route_id, f"m{n}",
                                                 plan_of=self._plan_of))
        query["reads"].append({"kind": "materials", "range": label,
                               "picked": [m.route_id for m in self._materials]})

        shared = [m for m in self._materials if m.junctions]
        if shared:
            pos_text = "\n".join(
                [f"# Positions you may read: {len(shared)} material(s) have states another "
                 f"recorded route also reached", "A) skip this step"]
                + [f"{chr(66 + i)}) {m.mid} route {m.route_id}: shared states at steps "
                   + ", ".join(str(j["step"]) for j in m.junctions[:6])
                   for i, m in enumerate(shared)])
            idx, sha = self._pick(self._screen_messages(
                pos_text, "Read the routes that reached one exact state, or skip."),
                len(shared) + 1, range(len(shared) + 1), "position")
            query["prompt_shas"].append(sha)
            if idx > 0:
                material = shared[idx - 1]
                steps = [j["step"] for j in material.junctions]
                step_text = "\n".join([f"# Cut points of {material.mid} "
                                        f"(route {material.route_id})"]
                                       + [f"{chr(65 + i)}) step {s}" for i, s in
                                          enumerate(steps)])
                sidx, sha2 = self._pick(self._screen_messages(
                    step_text, "Choose the one position to read."), len(steps),
                    range(len(steps)), "position_step")
                query["prompt_shas"].append(sha2)
                self._position = position_facts(self.view, material.route_id, steps[sidx])
                query["position"] = self._position
                query["reads"].append({"kind": "position", "route": material.route_id,
                                       "step": int(steps[sidx]),
                                       "faster": self._position["faster_than_mine"]})

        query["materials"] = [m.to_dict() for m in self._materials]
        parts = [text, mat_text,
                 "# What you read\n" + "\n\n".join(m.facts() for m in self._materials)]
        if self._position is not None:
            parts.append(position_text(self._position))
        parts.append("# Previous round, measured\n" +
                     (recap_text(recap, r - 1) or "no previous round"))
        self.menus.append({"kind": "catalog", "round": r, "chosen": chosen["kind"],
                           "materials": [m.route_id for m in self._materials],
                           "position": (self._position or {}).get("state")})
        return "\n\n".join(parts), query

    def _write_thought(self, r: int, query: dict) -> dict:  # noqa: C901
        """One judgement per round, written before any slot is sampled."""
        allowed = [m.mid for m in self._materials]
        materials_text = "\n\n".join(m.facts() for m in self._materials)
        recap = self._last_recap()
        catalog_line = (f"{len(self.view.routes)} recorded routes through round {r - 1}"
                        + (f"; cheapest so far {self.view.best_observed().J:g}"
                           if self.view.routes else "; nothing recorded yet"))
        if not hasattr(self.policy, "generate"):
            raise ThoughtError("the policy has no free-text generator, so the round-level "
                               "judgement cannot be written")
        self.cost["model_calls"] += 1
        # The schedule adapter is trained on transition labels only; prose written with it on
        # comes out as a label sequence.  The judgement is not a trained output, so it is
        # written with the adapter switched off and the fact is recorded here.
        mode = getattr(self.policy, "base_text_mode", None)
        ctx = mode() if mode is not None else None
        try:
            if ctx is not None:
                ctx.__enter__()
            thought = write_round_thought(
                lambda prompts: self.policy.generate(prompts, temperature=0.4,
                                                     max_new_tokens=260, micro_batch=1),
                getattr(self.policy, "render",
                        lambda messages: json.dumps(messages, ensure_ascii=False)),
                self._instance_line(), catalog_line, materials_text,
                recap_text(recap, r - 1), allowed)
        except ThoughtError as exc:
            thought = {"ok": False, "reason": str(exc)[:240], "raw": getattr(exc, "raw", ""),
                       "evidence": [], "plan": "", "falsify": "", "observation": {}}
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)
        thought["written_by"] = ("base_instruct(no_adapter)" if ctx is not None
                                 else "policy")
        thought["observation"] = bind_observation(thought.get("observation"),
                                                  self._materials)
        # The judgement prompt is stored like every other prompt, so the order in which the
        # loop asked for it (before any slot was sampled) can be checked afterwards.
        rendered = thought.pop("rendered_prompt", "")
        ids = self.policy.encode_schedule_prompt(
            [{"role": "user", "content": rendered}]) if rendered else []
        sha = self.store.put_prompt("thought", rendered, len(ids), ids)
        self.prompt_log.append({"kind": "thought", "sha": sha, "n_tokens": len(ids)})
        thought.update(thought_id=f"th{r:03d}", round=int(r),
                       snapshot_id=query["snapshot_id"],
                       evidence_ids=list(thought.get("evidence") or []), prompt_sha=sha,
                       prompt_tokens=len(ids))
        return thought

    # ------------------------------------------------------- closure de-duplication
    def _closure_id(self, st: dict, card) -> Optional[str]:
        seg = SegmentRef(card.route_id, card.lo, card.hi)
        key = (tuple((p.route_id, p.lo, p.hi) for p in st["pieces"]),
               seg.route_id, seg.lo, seg.hi)
        cache = getattr(self, "_closure_cache", None)
        if cache is None:
            cache = self._closure_cache = {}
        if key not in cache:
            instance = getattr(self.net, "name", "") or getattr(self.view, "instance", "")
            cache[key] = closure_content(list(st["pieces"]), seg, self.view,
                                         int(self.net.H), instance)
        return cache[key]

    def _filter_closures(self, st: dict, cards):
        """Keep partial pieces; drop a piece whose complete assembly is already recorded."""
        kept, dropped = [], []
        for card in cards:
            cid = self._closure_id(st, card)
            if cid is None or cid not in self.view.by_content:
                kept.append(card)
            else:
                dropped.append({"route_id": card.route_id, "lo": int(card.lo),
                                "hi": int(card.hi), "content": cid})
        self._closure_dropped = int(getattr(self, "_closure_dropped", 0)) + len(dropped)
        return kept, dropped

    # -------------------------------------------------------------------- modes
    def _sample_modes(self, r: int, evidence: str, query: dict) -> Tuple[List[str], dict]:
        ids, sha = self._encode(self._mode_messages(r, evidence, query), "mode")
        material = self._has_material()
        allowed = [0, 1] if material else [0]
        n = self.n_slots
        picked = self.policy.sample_schedule_batch(
            [ids] * n, lambda prefix, keep=allowed: list(keep), 1, 2,
            temperature=self.cfg.temperature, batch_size=n,
            label_ids=self.policy.schedule_labels(2))
        self.cost["model_calls"] += 1
        modes = [COMPOSE if int(p["plan"][0]) == 1 else GENERATE for p in picked]
        info = {"prompt_sha": sha, "options": [GENERATE, COMPOSE],
                "choices": [int(p["plan"][0]) for p in picked], "modes": modes,
                "forced_reason": None if material else "no_junction_between_two_routes",
                "allowed": allowed}
        return modes, info

    # -------------------------------------------------------- positions (AEPO v3)
    def _incumbent_actions(self) -> Optional[Tuple[List[int], float, str]]:
        """The schedule the round edits: the fastest *verified* one, rule or model.

        The parent is a schedule, not a training sample, so the reference rules count.
        Anchoring only on the model's own best was the magnitude bug: on Huang 4444 the
        model's best is ~2300 while LPT is 1325, and every local edit then starts from a
        schedule that is already 2.5x worse than a one-line rule.
        """
        candidates: List[Tuple[float, List[int], str]] = []
        trace = self.ledger.best_trace
        if trace is not None and self.ledger.best_J is not None:
            actions = [int(t) for t in getattr(trace, "actions", [])]
            if len(actions) >= 3:
                candidates.append((float(self.ledger.best_J), actions,
                                   str(self.ledger.best_source or
                                       getattr(trace, "tag", ""))))
        routes = [r for r in self.view.routes.values() if getattr(r, "J", None) is not None]
        best = min(routes, key=lambda r: float(r.J), default=None)
        if best is not None:
            actions = [int(t) for t in getattr(best, "actions", [])]
            if len(actions) >= 3:
                candidates.append((float(best.J), actions,
                                   f"route:{getattr(best, 'route_id', '')}"))
        if not candidates:
            return None
        J, actions, source = min(candidates, key=lambda x: x[0])
        return actions, J, source

    def _edit_parent(self, r: int) -> Optional[tuple]:
        """The schedule this round will rewrite: ``(actions, J, source)``.

        ``incumbent`` edits the record. ``stratified`` samples a route by J rank in
        ``[1, parent_rank_hi)`` because sampled-parent edits more often beat their parent.
        ``mixed`` uses that sampled route alongside the record.
        """
        base = str(getattr(self.cfg, "parent_mode", "incumbent") or "incumbent")
        if base == "incumbent":
            return self._incumbent_actions()
        routes = [x for x in self.view.routes.values() if x.trace is not None]
        if len(routes) < 4:
            return self._incumbent_actions()
        routes.sort(key=lambda x: float(x.J))
        hi = max(2, min(int(getattr(self.cfg, "parent_rank_hi", 30) or 30), len(routes)))
        rank = int(self._parent_rng.integers(1, hi))
        pick = routes[rank]
        return [int(t) for t in pick.actions], float(pick.J), str(pick.route_id)

    def _choose_positions(self, k: int) -> List:
        """Allocate cuts to parents before scoring each parent's timed states."""
        self._round_arm = None
        self._round_positions = []
        if k <= 0:
            return []
        record = self._incumbent_actions()
        if record is None:
            return []
        learn = self._round_parent or record
        mode = str(getattr(self.cfg, "parent_mode", "incumbent"))
        n_record = k
        if learn[0] != record[0]:
            if mode == "stratified":
                n_record = 0
            elif mode == "mixed":
                frac = min(1.0, max(0.0, float(self.cfg.parent_record_frac)))
                n_record = max(1, round(k * frac)) if frac > 0 else 0

        self._round_arm = self.bandit.choose(self._positions_rng) if self.meta_on else None
        cuts = []
        for parent, count in ((record, n_record), (learn, k - n_record)):
            if count <= 0:
                continue
            actions, J, source = parent
            scores = score_positions(self.net, actions, self._roll(), J, tail=self._tail,
                                     sigma=self.sigma)
            gap = max(1, len(actions) // (2 * count + 1))
            picked = choose_positions(scores, count, self._positions_rng,
                                      heuristic=self._round_arm, min_gap=gap,
                                      temperature=0.5, J=J, sigma=self.sigma)
            chosen = {p.index for p in picked}
            self._round_positions.extend(dict(s.to_dict(), parent=source,
                                              picked=s.index in chosen) for s in scores)
            cuts.extend((parent, pos) for pos in picked)
        return cuts

    def _position_specs(self, r: int, slots: Sequence[int], positions: Sequence,
                        evidence: str, query: dict, guidance: str,
                        paired: bool = True, paired_cut: Optional[int] = None
                        ) -> Tuple[Dict[int, dict], Dict[int, str]]:
        """One suffix per slot, paired guided/open at the same position.

        Pairing is what makes the intention contrast a paired comparison: the two channels
        see the same timed state, the same evidence and the same edit memory, and differ
        only by the relation block.  The prompt is encoded once per position and reused by
        its two slots, so the pair is byte-identical apart from ``guidance``.
        """
        specs: Dict[int, dict] = {}
        channels: Dict[int, str] = {}
        cursor = 0
        picked = set()
        for cut, ((actions, J, source), pos) in enumerate(positions):
            if cursor >= len(slots):
                break
            contrast = paired and (paired_cut is None or cut == paired_cut) \
                and cursor + 1 < len(slots)
            cut_channels = (GUIDED, OPEN) if contrast else (GENERATE,)
            index = int(pos.index)
            picked.add((source, index))
            prefix = actions[:index]
            state = advance(self.net, prefix, roller=self._roll())
            window = max(0, int(getattr(self.cfg, "edit_window", 0) or 0))
            if window:
                budget = min(window, len(actions) - index)
                tail_after = [int(t) for t in actions[index + budget:]]
                parent_window = [int(t) for t in actions[index:index + budget]]
            else:
                budget = max(1, int(remaining_bound(self.net, state.marking)))
                tail_after = []
                parent_window = [int(t) for t in actions[index:]]
            origin = f"parent:{source}@{index}"
            spec = self._anchor_spec(
                origin, prefix, state, budget, origin,
                extra={"J": J, "position": index,
                       "heuristic": self._round_arm or "mixture",
                       "parent_draw": source,
                       "parent_suffix": parent_window,
                       "tail_after": tail_after,
                       "window": int(budget) if window else 0})
            memory = self.edits.render(exclude_position=index) if self.meta_on else ""
            local_evidence = evidence
            if getattr(self, "replay_backend", REPLAY_NONE) == REPLAY_TREE:
                episode = query.get("anchored_evidence")
                if episode is None or (tuple(episode.start.marking), tuple(episode.start.residual)) != (
                    tuple(state.marking), tuple(state.residual)
                ):
                    local_evidence = ""
            open_pair, guided_pair = self.encode_replay_anchor_prompts(
                spec, local_evidence, guidance if contrast else "", memory)
            for channel in cut_channels:
                slot = int(slots[cursor])
                ids, sha = guided_pair if channel == GUIDED else open_pair
                specs[slot] = dict(spec, prompt_ids=list(ids), prompt_sha=sha)
                channels[slot] = channel
                cursor += 1
        for scored in self._round_positions:
            scored["picked"] = (scored["parent"], scored["index"]) in picked
        return specs, channels

    # ------------------------------------------------- recombine (multi-segment)
    def _choose_menu(self, r: int, text: str, ask: str, n: int, kind: str,
                     random_choice: bool = False, objective: str = "") -> Tuple[Optional[int], Optional[dict]]:
        """One menu decision, with the chosen label's log-probability.

        A menu of one is not a decision: it is taken without a model call and without
        credit, so the proposal's decision count reflects real choices only.
        """
        if int(n) <= 0:
            return None, None
        if int(n) == 1:
            return 0, {"prompt_ids": [], "prompt_sha": "", "label": 0,
                       "menu": 1, "idx": 0, "logq": 0.0}
        body = "\n\n".join(x for x in (self._instance_line(), objective,
                                         "# Menu options\n" + text, ask) if x)
        menu_labels = ", ".join(choice_label(i) for i in range(n))
        messages = [{"role": "system",
                     "content": "You schedule jobs on a timed Petri net."},
                    {"role": "user",
                     "content": body
                     + f"\nAnswer with exactly one of these labels: {menu_labels}."}]
        ids, sha = self._encode(messages, kind)
        mask = _MenuMask(int(n))
        if random_choice:
            idx = int(self.rng.integers(int(n)))
        else:
            picked = self.policy.sample_schedule_batch(
                [ids], mask, 1, self.net.n_t, temperature=self.cfg.temperature,
                batch_size=1, label_ids=self.labels)
            self.cost["model_calls"] += 1
            if not picked or not picked[0].get("plan"):
                # The mask allows only menu labels, so an empty draw means the model emitted
                # something outside it.  Skipping the proposal is safer than inventing a
                # choice that was never scored.
                return None, None
            idx = int(picked[0]["plan"][0])
        if not 0 <= idx < int(n):
            return None, None
        # ``label_lists`` are the label *token ids* the policy emitted, exactly as a plan
        # sample records them; the mask (option i = label i) is the same object sampling
        # used, so the two distributions cannot disagree.
        tok = int(self.labels[idx])
        lp = self.policy.score_schedule_tokens(
            [ids], [[tok]], mask, self.net.n_t,
            temperature=self.cfg.temperature, batch_size=1, label_ids=self.labels)
        self.cost["model_calls"] += 1
        logq = float(lp[0].sum().detach())
        return idx, {"prompt_ids": list(ids), "prompt_sha": sha,
                     "label": tok, "menu": int(n), "idx": idx,
                     "logq": logq}

    def _run_recombine(self, r: int, slots: Sequence[int], evidence: str,
                       query: dict) -> List[dict]:
        """Join two recorded routes at a mid-schedule junction, chosen by the model.

        The model makes up to three structural decisions per slot: which meeting state,
        which prefix, which suffix.  Each one is a menu token whose log-probability is
        recorded, so the update can credit the choice itself rather than only a suffix.
        The junction is restricted to the middle of the schedule: a recombination that
        only trims the tail is the operator this one replaces.
        """
        if not slots:
            return []
        inc = self._incumbent_actions()
        record_J = float(inc[1]) if inc else None
        lo = max(2, int(float(self.cfg.pivot_fraction) * int(self.net.H)))
        hi = max(lo + 1, int(self.net.H) - lo)
        page = junctions(self.view, "remaining", depth_band=(lo, hi),
                         size=max(12, 4 * len(slots)))
        if not page.items:
            return []
        menu = list(page.items[:6])
        random_choice = str(self.cfg.recombine) == "random"
        from rss.evolve import briefing
        objective = briefing.objective_block(
            instance=self.net.name, record_J=record_J, parent_J=record_J, budget=0,
            lane="multi-cycle recombination (prefix of one recorded route + suffix of "
                 "another, joined at a mid-schedule state)")
        rows: List[dict] = []
        for slot in slots:
            steps: List[dict] = []
            text = briefing.menu_brief(menu, record_J)
            idx, info = self._choose_menu(
                r, text, "Choose the meeting state where the two sides will join. The "
                "joined makespan on each line is the quantity to minimise; it must come "
                "out below the current record.",
                len(menu), f"recombine/junction/{int(slot)}", random_choice, objective)
            if idx is None:
                continue
            card = menu[idx]
            if info and info["prompt_ids"]:
                steps.append(info)
            left_page = sides(self.view, card.state_id, "left", size=128)
            left_menu = list(left_page.items[:6])
            if not left_menu:
                continue
            text = briefing.menu_brief(left_menu, record_J, kind="left")
            idx2, info2 = self._choose_menu(
                r, text, "Choose the prefix that ends at the meeting state. Prefer the "
                "one that reaches it earliest.",
                len(left_menu), f"recombine/left/{int(slot)}", random_choice, objective)
            if idx2 is None:
                continue
            left = left_menu[idx2]
            if info2 and info2["prompt_ids"]:
                steps.append(info2)
            right_page = sides(self.view, card.state_id, "right", size=128,
                               exclude_route=left.route_id)
            right_menu = list(right_page.items[:6])
            if not right_menu:
                continue
            text = briefing.menu_brief(right_menu, record_J, kind="right")
            idx3, info3 = self._choose_menu(
                r, text, "Choose the suffix that starts at the meeting state. It must "
                "come from a different recorded route than the prefix, and the shorter "
                "the better.",
                len(right_menu), f"recombine/right/{int(slot)}", random_choice, objective)
            if idx3 is None:
                continue
            right = right_menu[idx3]
            if info3 and info3["prompt_ids"]:
                steps.append(info3)
            refs = [SegmentRef(left.route_id, left.lo, left.hi),
                    SegmentRef(right.route_id, right.lo, right.hi)]
            # The baseline is the better of the two schedules actually joined, not the
            # record: a splice can beat both of its sources while still being slower than
            # the record, and comparing it to the record threw those gains away (round 1 of
            # the measured run: 3170 built from 3313+3717 was scored as a loss).
            left_J = float(self.view.routes[left.route_id].J)
            right_J = float(self.view.routes[right.route_id].J)
            parent_J = min(left_J, right_J)
            parent_draw = f"{left.route_id[:8]}+{right.route_id[:8]}"
            # The acceptance length is the composed order's own length, so no length is
            # imposed here: ``expand_segments`` joins on the timed state, and a cross-depth
            # join (legal on a flexible route, where the same state is reachable at two
            # different depths) has no single expected total.
            verdict = compose_exact(refs, self.view, self._roll().pn, None, self.net.name)
            draw_id = f"r{int(r):02d}-recombine-{int(slot)}"
            protocol = SEGMENT_CHOICES if not random_choice else "recombine_random"
            row = {"slot": int(slot), "lane": RECOMBINE, "mode": RECOMBINE,
                   "draw_id": draw_id, "plan": list(verdict.get("actions") or []),
                   "label_ids": [s["label"] for s in steps],
                   "prompt_ids": (steps[-1]["prompt_ids"] if steps else []),
                   "logq": (sum(s["logq"] for s in steps) if steps else None),
                   "actual": list(verdict.get("actions") or []), "J": None,
                   "outcome": "rejected", "moved": 0, "inserted": 0,
                   "replay_ok": False, "exact": False,
                   "duplicate_of": verdict.get("duplicate_of"),
                   "training_protocol": protocol, "group_id": None, "group_key": None,
                   "parents": verdict.get("parents") or [],
                   "context_sha": (steps[-1]["prompt_sha"] if steps else ""),
                   "origin_reason": (f"recombination at {card.state_id} from "
                                     f"{left.route_id[:8]}+{right.route_id[:8]}"),
                   "position": int(card.depth), "heuristic": "recombine",
                   "parent_J": parent_J, "parent_draw": parent_draw,
                   "token_mask": ([1.0] * len(steps) if steps else None),
                   "steps": steps,
                   "compose": {"junction": card.state_id, "depth": int(card.depth),
                               "segments": [x.to_dict() for x in refs],
                               "stages": steps, "contents": verdict.get("contents"),
                               "cross_route": verdict.get("cross_route"),
                               "parent_left": left_J, "parent_right": right_J,
                               "record_J": record_J,
                               "reason": verdict.get("reason", "")},
                   "fail_reason": verdict.get("reason") or None}
            if verdict.get("ok"):
                trace = verdict["trace"]
                problems = verify_trace(trace, self._roll())
                self.cost["sim_firings"] += len(trace.actions)
                wt = WitnessTrace(
                    trace_id=draw_id, round_idx=int(r), lane=RECOMBINE,
                    actions=[int(t) for t in trace.actions],
                    plan=[int(t) for t in trace.actions],
                    deltas=[float(x) for x in trace.deltas],
                    g=[float(x) for x in verdict["replay"]["g"]],
                    states=[tuple(m) for m in verdict["replay"]["markings"]],
                    rs=[tuple(x) for x in verdict["replay"]["rs"]],
                    J=float(verdict["J"]), outcome=trace.outcome,
                    source="recombine", policy_id=self.policy.version)
                self.witness.add(wt)
                row.update(witness=wt, trace=trace, outcome=trace.outcome,
                           replay_ok=not problems, exact=not problems,
                           J=float(verdict["J"]))
                if problems:
                    row.update(J=None, fail_reason=problems[0], exact=False)
            else:
                row["witness"] = None
                row["trace"] = None
            # Persisted with the proposal, not with the draw: a choice that was made and
            # then failed verification is still a decision the policy took, and the next
            # update should be able to score it.
            for k, st in enumerate(steps):
                self.store.put_choice_step(draw_id, k, st["prompt_sha"], st["label"],
                                           st["menu"], st["logq"])
            rows.append(row)
        return rows

    def _recombine_samples(self, draws: Sequence[dict]) -> List[dict]:
        """Turn recorded menu decisions into one training unit per recombination.

        A recombination is three tokens chosen from three different prompts.  They cannot
        be scored as one sequence, so each step becomes its own row and the proposal-level
        advantage is shared by all of them through ``unit``.  Only the model arm is
        trained; ``recombine_random`` exists to measure what the choices are worth.
        """
        out: List[dict] = []
        for d in draws:
            if d.get("training_protocol") != SEGMENT_CHOICES:
                continue
            if not d.get("exact") or d.get("J") is None:
                continue
            rows = list(self.store.con.execute(
                "select step, prompt_sha, label, menu_size, logq from choice_step "
                "where draw_id=? order by step", (str(d["draw_id"]),)))
            if not rows:
                continue
            for step, sha, label, menu, logq in rows:
                pids = self.store.prompt_ids(str(sha))
                if not pids:
                    continue
                out.append({"draw_id": f"{d['draw_id']}#{int(step)}",
                            "unit": str(d["draw_id"]),
                            "prompt_ids": list(pids),
                            "label_ids": [int(label)], "plan": [int(label)],
                            "temperature": float(self.cfg.temperature),
                            "logq_old": float(logq), "J": float(d["J"]),
                            "outcome": "completed", "repairs": 0,
                            "inserted": 0,
                            "allowed": _MenuMask(int(menu)),
                            "parent_J": d.get("parent_J"),
                            "token_mask": [1.0],
                            "training_protocol": SEGMENT_CHOICES,
                            "update_key": (int(d["round"]), SEGMENT_CHOICES)})
        return out

    # ----------------------------------------------------------------- generate
    def _run_generate(self, r: int, anchor_slots: Sequence[int],
                      free_slots: Sequence[int], evidence: str, query: dict,
                      digests: Dict[int, str],
                      positions: Optional[Sequence] = None,
                      paired_cut: Optional[int] = None,
                      behaviour_version: Optional[str] = None) -> List[dict]:
        """Anchored edits plus whole-plan samples, one settlement for both."""
        anchor_slots = [int(s) for s in anchor_slots]
        free_slots = [int(s) for s in free_slots]
        specs: Dict[int, dict] = {}
        lanes: Dict[int, str] = {}
        split_free = self._paired and self.replay_backend != REPLAY_TREE
        if anchor_slots:
            chosen = (list(positions) if positions is not None
                      else self._choose_positions((len(anchor_slots) + 1) // 2
                                                  if split_free else len(anchor_slots)))
            if chosen:
                guidance = (self._intention_block(self.intention)
                            if self._paired and self.intention is not None else "")
                specs, lanes = self._position_specs(r, anchor_slots, chosen, evidence,
                                                    query, guidance,
                                                    paired=self._paired, paired_cut=paired_cut)
        # Spend any slots without a distinct feasible cut on whole-plan samples.
        free_slots = [s for s in anchor_slots if s not in specs] + free_slots
        anchor_slots = [s for s in anchor_slots if s in specs]
        if split_free:
            h = self.intention
            ids_g, sha_g = self._encode(self._generate_messages(r, evidence, query, h),
                                        "generate_guided")
            ids_o, sha_o = self._encode(self._generate_messages(r, evidence, query, None),
                                        "generate_open")
        else:
            # One channel, one prompt: a relation set is what creates the second.
            h = None
            ids_g, sha_g = self._encode(
                self._generate_messages(r, evidence, query, None), "generate")
            ids_o, sha_o = ids_g, sha_g
        if split_free:
            n_guided = guided_count(len(free_slots), int(self.cfg.guided_slots))
            free_lanes = [lane_of(rank, n_guided) for rank in range(len(free_slots))]
        else:
            free_lanes = [GENERATE] * len(free_slots)
        prompts, lane_order, slot_order, shas = [], [], [], []
        for slot in anchor_slots:
            prompts.append(specs[slot]["prompt_ids"])
            lane_order.append(lanes.get(slot, GUIDED))
            slot_order.append(slot)
            shas.append(specs[slot]["prompt_sha"])
        for rank, slot in enumerate(free_slots):
            lane = free_lanes[rank]
            prompts.append(ids_g if lane == GUIDED else ids_o)
            lane_order.append(lane)
            slot_order.append(int(slot))
            shas.append(sha_g if lane == GUIDED else sha_o)
        if not slot_order:
            return []
        raw = self.sample_plans(prompts, lane_order, slot_order, r,
                                anchor_specs=specs)
        version = behaviour_version if behaviour_version is not None else self.policy.version
        rows: List[dict] = []
        for i, draw in enumerate(raw):
            draw["policy_id"] = version
            draw["context_sha"] = draw.get("prompt_sha") or shas[i]
            if not draw.get("anchor"):
                draw["origin_reason"] = (
                    "complete order written from the initial state"
                    + (f" under a {len(h)}-relation intention"
                       if (lane_order[i] == GUIDED and h is not None) else
                       (" without an order preference"
                        if lane_order[i] == OPEN else "")))
            row = self._evaluate_plan(draw, r)
            row["mode"] = GENERATE
            row["training_protocol"] = draw.get("training_protocol") or PLAN_TOKENS
            # The channel is the comparison group: a guided draw must never be scored
            # against an open draw, or the effect being measured leaks into the gradient.
            channel = lane_order[i]
            row["group_id"] = channel if channel in (GUIDED, OPEN) else None
            # An anchored draw is one half of a paired comparison at a fixed timed state;
            # the intention feedback must only look at those, or a whole-plan draw that
            # happened to share a channel would enter the contrast with a different parent.
            row["paired_anchor"] = bool(draw.get("anchor")) and channel in (GUIDED, OPEN)
            row["group_key"] = (int(r), str(draw.get("prompt_sha") or ""),
                                str(version), float(self.cfg.temperature))
            row["parents"] = []
            rows.append(row)
        return rows

    def _run_replay_suffixes(self, r, slots, evidence, query, spec, paired, n_each):
        """Test one retrieved state with equal guided and open suffix budgets."""
        open_prompt, guided_prompt = paired
        n_paired = 2 * n_each
        plans = [guided_prompt] * n_each + [open_prompt] * n_each
        lanes = [GUIDED] * n_each + [OPEN] * n_each
        anchored = {
            slot: {**spec, "prompt_ids": ids, "prompt_sha": sha}
            for slot, (ids, sha) in zip(slots[:n_paired], plans)}
        if n_paired < len(slots):
            root = self._encode(self._generate_messages(r, evidence, query), "generate")
            plans.extend([root] * (len(slots) - n_paired))
            lanes.extend([GENERATE] * (len(slots) - n_paired))
        draws = self.sample_plans([ids for ids, _ in plans], lanes, slots, r,
                                  anchor_specs=anchored)
        rows = []
        for i, draw in enumerate(draws):
            draw["context_sha"] = plans[i][1]
            row = self._evaluate_plan(draw, r)
            row.update(mode=GENERATE, group_id=lanes[i] if i < n_paired else None,
                       training_protocol=draw.get("training_protocol") or PLAN_TOKENS,
                       group_key=(int(r), plans[i][1], str(self.policy.version),
                                  float(self.cfg.temperature)),
                       parents=[], paired_anchor=(i < n_paired))
            rows.append(row)
        return rows

    def _evaluate_plan(self, draw: dict, r: int) -> dict:
        """Decode, replay and register the witness -- without touching the ledger."""
        plan = list(draw["plan"])
        logq = float(draw.get("logq") or 0.0)
        prefix = (draw.get("anchor") or {}).get("prefix", [])
        anchored = draw.get("anchor_state")
        repairs = None
        if any(t < 0 for t in plan):
            dec = None
        elif anchored is None:
            dec = decode(self.net, plan, self.index)
        else:
            suffix = decode_from(self.net, plan[len(prefix):], self.index,
                                 start=anchored, roller=self._roll())
            repairs = int(suffix.repairs)
            expected = list(prefix) + suffix.actions
            dec = decode(self.net, expected, None, roller=self._roll())
            same_J = (dec.J is suffix.J if dec.J is None or suffix.J is None
                      else math.isclose(dec.J, suffix.J, rel_tol=0.0, abs_tol=1e-6))
            if (dec.actions != expected or dec.repairs or not same_J
                    or dec.outcome != suffix.outcome):
                dec = None
        if dec is None:
            return {**draw, "J": None, "outcome": "rejected", "replay_ok": False,
                    "replay_problems": ["plan is not decodable"], "moved": 0, "inserted": 0,
                    "logq": logq, "actual": [], "witness": None, "trace": None,
                    "duplicate_of": None, "improved": False, "exact": False,
                    "fail_reason": "not decodable"}
        trace = as_trace(dec, self.net.name, work_total=self.sigma)
        problems = verify_trace(trace, self._roll())
        self.cost["sim_firings"] += len(dec.actions)
        if repairs is not None:
            dec.repairs = repairs
            dec.reordered = suffix.reordered
        version = draw["policy_id"] if "policy_id" in draw else self.policy.version
        wt = self.witness.add_decoded(draw["draw_id"], r, draw["lane"], plan, dec,
                                      policy_id=version)
        # Exact execution: the sequence the model wrote *is* the sequence that ran.  In a
        # window edit only the generated head is graded: the tail is the incumbent's own
        # continuation, and the decoder is allowed to repair it after the window.  In a
        # full-suffix edit the whole plan must be followed, because there is no part of it
        # the parent supplied.
        window = int(draw.get("window") or 0)
        if window:
            head = len(prefix) + len(draw.get("label_ids") or [])
            exact = list(dec.actions[:head]) == list(plan[:head])
        else:
            exact = (list(dec.actions) == list(plan) and not dec.repairs
                     and not dec.reordered)
        return {**draw, "J": (None if dec.J is None else float(dec.J)),
                "outcome": dec.outcome, "replay_ok": not problems,
                "replay_problems": problems, "moved": int(dec.reordered),
                "inserted": int(dec.repairs), "logq": logq,
                "exact": bool(exact),
                "actual": [int(t) for t in dec.actions], "witness": wt, "trace": trace,
                "relation": None, "duplicate_of": None, "improved": False,
                "fail_reason": (problems[0] if problems else
                                (None if dec.J is not None else dec.outcome))}

    def _run_prefix_rollouts(self, r: int) -> Tuple[Optional[dict], dict]:
        trace = self.ledger.best_trace
        parent_J = self.ledger.best_J
        if self._prefix_rollouts is None or trace is None or parent_J is None:
            return None, {}
        rng = np.random.default_rng([int(self.cfg.seed or 0), int(r)])
        parents = [(route.actions, float(route.J))
                   for route in sorted(self.view.routes.values(), key=lambda x: x.J)[:8]]
        result = self._prefix_rollouts.improve(trace.actions, parent_J,
                                               budget=self.cfg.prefix_rollouts, rng=rng,
                                               parents=parents)
        self.cost["sim_firings"] += result.firings
        stats = {"probes": result.probes, "firings": result.firings,
                 "incumbent_J": parent_J, "best_J": result.J, "elite_n": result.elite_n,
                 "source_J": result.source_J, "source_cut": result.source_cut,
                 "changed_from_incumbent": result.cut,
                 "state": self._prefix_rollouts.snapshot()}
        if result.actions is None:
            return None, stats
        stats["source_actions"] = list(result.source_actions)
        parent_source = content_id(self.net.name, result.source_actions)
        row = self._evaluate_plan({
            "slot": self.n_slots, "draw_id": f"prefix-rollout-r{r:03d}",
            "lane": PREFIX_ROLLOUT, "mode": PREFIX_ROLLOUT,
            "plan": list(result.actions), "parent_J": result.source_J, "parent_draw": parent_source,
            "position": result.source_cut, "heuristic": PREFIX_ROLLOUT,
            "origin_reason": f"{PREFIX_ROLLOUT}:{parent_source}", "policy_id": PREFIX_ROLLOUT,
        }, r)
        if (not row["exact"] or not row["replay_ok"] or row["J"] is None
                or not math.isclose(row["J"], result.J, rel_tol=0.0, abs_tol=1e-6)):
            raise RuntimeError("prefix rollout disagreed with independent schedule replay")
        return row, stats

    # ------------------------------------------------------------------ compose
    def _compose_state(self) -> dict:
        return {"phase": "junction", "junction_id": None, "junction_depth": None,
                "junction_key": None, "pieces": [], "left_a": 0, "left_b": None,
                "left_key_a": ("start",), "left_key_b": None,
                "right_e": None, "right_key_e": None,
                "choices": 0, "kind": None, "direction": None, "fail": None,
                "stages": [], "open_text": "", "pages": []}

    def _menu_for(self, st: dict, cursor: int) -> Tuple[List, str, str, dict]:
        """Return (options, rendered menu, question, meta) for one composition state."""
        size = self._cards_per_screen()
        if st["phase"] == "junction":
            page = junctions(self.view, st.get("query_kind") or "new", cursor=cursor,
                             size=size)
            meta = {"kind": "junction", "page": page.to_dict()}
            text = "\n".join(f"{chr(65 + i)}) {c.render()}" for i, c in enumerate(page.items))
            return list(page.items), text, ("Choose the meeting state where the two sides of "
                                            "your route will meet."), meta
        if st["phase"] == "method":
            opts = ["prefix_first", "suffix_first", "multiple"]
            text = ("A) Choose a complete prefix, then a complete suffix.\n"
                    "B) Choose a complete suffix, then a complete prefix.\n"
                    "C) Choose shorter pieces at additional junctions.")
            return opts, text, "How do you want to build this schedule?", {"kind": "method"}
        if st["phase"] == "side":
            side = st["side"]
            first = st["pieces"][0].route_id if st["pieces"] else ""
            full = sides(self.view, st["junction_id"], side, cursor=0, size=100000,
                         exclude_route=first)
            kept, dropped = self._filter_closures(st, full.items)
            if dropped:
                st.setdefault("dropped_closures", []).extend(dropped)
            if not kept:
                raise CompositionError(
                    f"every complete {side} side at this meeting state would reproduce a "
                    f"recorded route ({len(dropped)} already seen); choose another first side "
                    f"or another meeting state")
            page = paginate(kept, cursor, size, f"side/{side}")
            text = "\n".join(f"{chr(65 + i)}) {c.render()}"
                              for i, c in enumerate(page.items))
            if dropped:
                text += (f"\n({len(dropped)} further {side} side(s) were left out: their "
                         f"complete firing order is already recorded)")
            return list(page.items), text, f"Choose the complete {side} side.", {
                "kind": "side", "page": page.to_dict(), "dropped": len(dropped)}
        if st["phase"] == "interval":
            open_left = st["left_a"] < st["left_b"]
            open_right = st["right_e"] < int(self.net.H)
            # Only stretches that actually have a recorded piece are offered.  Offering an
            # empty stretch is how a slot used to spend its whole budget and then fail with
            # "no recorded material".
            counts: Dict[str, int] = {}
            if open_left:
                for name, direction in (("left_forward", "forward"),
                                        ("left_backward", "backward")):
                    counts[name] = fragments(
                        self.view, self.view.short_id(st["left_key_a"]),
                        self.view.short_id(st["left_key_b"]), direction, size=1).total
            if open_right:
                counts["right_forward"] = fragments(
                    self.view, self.view.short_id(st["right_key_e"]), "", "forward",
                    size=1).total
            opts = [k for k, v in counts.items() if v > 0]
            meta = {"kind": "interval", "open_left": open_left, "open_right": open_right,
                    "counts": counts}
            if not opts:
                raise CompositionError(
                    f"no recorded piece continues either side (counts {counts})")
            text = "\n".join(
                f"{chr(65 + i)}) {name} ({counts[name]} recorded pieces): "
                + {"left_forward": f"fill [{st['left_a']},{st['left_b']}) from the start side",
                   "left_backward": f"fill [{st['left_a']},{st['left_b']}) backwards from the "
                                    f"meeting state",
                   "right_forward": f"fill from step {st['right_e']} onwards"}[name]
                for i, name in enumerate(opts))
            return opts, text, "Choose which stretch to fill next.", meta
        # piece
        kind, direction = st["kind"], st["direction"]
        if kind == "left_forward":
            full = fragments(self.view, self.view.short_id(st["left_key_a"]),
                             self.view.short_id(st["left_key_b"]), "forward",
                             cursor=0, size=100000)
        elif kind == "left_backward":
            full = fragments(self.view, self.view.short_id(st["left_key_a"]),
                             self.view.short_id(st["left_key_b"]), "backward",
                             cursor=0, size=100000)
        else:
            full = fragments(self.view, self.view.short_id(st["right_key_e"]), "", "forward",
                             cursor=0, size=100000)
        kept, dropped = self._filter_closures(st, full.items)
        if dropped:
            st.setdefault("dropped_closures", []).extend(dropped)
        if not kept:
            raise CompositionError(
                f"every piece that would close this stretch reproduces a recorded route "
                f"({len(dropped)} already seen); choose another cut or another meeting state")
        page = paginate(kept, cursor, size, f"piece/{kind}")
        meta = {"kind": kind, "page": page.to_dict(), "dropped": len(dropped)}
        text = "\n".join(f"{chr(65 + i)}) {c.render()}" for i, c in enumerate(page.items))
        if dropped:
            text += (f"\n({len(dropped)} piece(s) were left out: their complete firing order "
                     f"is already recorded)")
        ask = ("Choose one recorded piece. Pieces that end on the other side of the stretch "
               "close it; others leave a smaller stretch to fill.")
        return list(page.items), text, ask, meta

    def _nav_options(self, meta: dict) -> List[str]:
        page = meta.get("page") or {}
        nav = []
        if page.get("has_next"):
            nav.append("next")
        if page.get("has_prev"):
            nav.append("prev")
        return nav

    def _apply_choice(self, st: dict, item, meta: dict) -> None:
        kind = meta["kind"]
        if kind == "junction":
            st["junction_id"] = item.state_id
            st["junction_depth"] = item.depth
            st["junction_key"] = self.view.key_of(item.state_id)
            st["left_b"] = item.depth
            st["left_key_b"] = st["junction_key"]
            st["right_e"] = item.depth
            st["right_key_e"] = st["junction_key"]
            st["phase"] = "method"
            st["stages"].append({"step": "junction", "state": item.state_id,
                                 "depth": item.depth, "card": item.to_dict()})
            return
        if kind == "method":
            st["stages"].append({"step": "method", "choice": item})
            if item == "multiple":
                st["phase"] = "interval"
            else:
                st["phase"] = "side"
                st["side"] = "left" if item == "prefix_first" else "right"
            return
        if kind == "side":
            segment = SegmentRef(item.route_id, item.lo, item.hi)
            st["pieces"].append(segment)
            st["stages"].append({"step": "piece", "interval": item.side, "closes": True,
                                 "segment": segment.to_dict(), "leg": item.leg,
                                 "card": item.to_dict()})
            if len(st["pieces"]) == 2:
                st["phase"] = "complete"
            else:
                st["side"] = "right" if item.side == "left" else "left"
            return
        if kind == "interval":
            st["kind"] = item
            st["direction"] = ("backward" if item == "left_backward" else "forward")
            st["phase"] = "piece"
            st["stages"].append({"step": "interval", "interval": item})
            return
        seg = SegmentRef(item.route_id, item.lo, item.hi)
        st["stages"].append({"step": "piece", "interval": kind,
                             "segment": seg.to_dict(), "leg": item.leg,
                             "closes": item.closes, "card": item.to_dict()})
        if kind == "left_forward":
            st["pieces"].append(seg)
            st["left_a"] = item.hi
            st["left_key_a"] = self.view.key_of(item.right_state)
            st["left_key_b"] = self.view.key_of(item.right_state) if item.closes \
                else st["left_key_b"]
            if item.closes:
                st["left_b"] = item.hi
        elif kind == "left_backward":
            st["pieces"].insert(0, seg)
            st["left_b"] = item.lo
            st["left_key_b"] = self.view.key_of(item.left_state)
            if item.closes:
                st["left_a"] = item.lo
                st["left_key_a"] = self.view.key_of(item.left_state)
        else:
            st["pieces"].append(seg)
            st["right_e"] = item.hi
            st["right_key_e"] = self.view.key_of(item.right_state)
        st["phase"] = "interval"
        left_done = st["left_a"] == st["left_b"]
        right_done = st["right_e"] >= int(self.net.H)
        if left_done and right_done:
            st["phase"] = "complete"

    def _run_compose(self, r: int, slots: Sequence[int], evidence: str, query: dict) -> List[dict]:
        if not slots:
            return []
        slots = list(slots)
        n_guided = (guided_count(len(slots), int(self.cfg.guided_slots))
                    if self.intention_on else 0)
        lanes = {int(s): lane_of(rank, n_guided) for rank, s in enumerate(slots)}
        state = {int(s): self._compose_state() for s in slots}
        for s in state.values():
            s["query_kind"] = query.get("choice") if query.get("choice") in (
                "new", "arrival", "remaining") else "new"
        budget = int(self.cfg.max_choices)
        while budget > 0:
            active = [s for s in state if state[s]["phase"] not in ("complete", "failed")]
            if not active:
                break
            prompts, masks, metas = [], [], []
            for s in active:
                st = state[s]
                if st["choices"] >= int(self.cfg.max_choices) or \
                        len(st["pieces"]) >= int(self.cfg.max_segments):
                    st["fail"] = ("choice budget exhausted" if st["choices"] >= int(
                        self.cfg.max_choices) else "segment budget exhausted")
                    st["phase"] = "failed"
                    continue
                cursor = st.get("cursor", 0)
                try:
                    opts, text, ask, meta = self._menu_for(st, cursor)
                except CompositionError as exc:
                    if "reproduce a recorded route" in str(exc) and st["pieces"]:
                        # Every complete ending of this first side is already recorded, so the
                        # slot would only re-submit history.  Hand the choice back, inside the
                        # same budget, instead of failing the slot.
                        stages, pages = st["stages"], st["pages"]
                        choices = st["choices"] + 1
                        dropped = list(st.get("dropped_closures") or [])
                        fresh = self._compose_state()
                        fresh["query_kind"] = st.get("query_kind")
                        fresh["stages"] = stages
                        fresh["pages"] = pages
                        fresh["choices"] = choices
                        fresh["dropped_closures"] = dropped
                        fresh["stages"].append({"step": "backtrack",
                                                "reason": str(exc)[:160]})
                        state[s] = fresh
                        continue
                    st["fail"] = str(exc)[:120]
                    st["phase"] = "failed"
                    continue
                nav = self._nav_options(meta)
                if not opts and not nav:
                    st["fail"] = f"no recorded material for {meta['kind']}"
                    st["phase"] = "failed"
                    continue
                for index, direction in enumerate(nav, start=len(opts)):
                    text += f"\n{chr(65 + index)}) {direction} page"
                ids, sha = self._encode(self._pointer_messages(
                    r, st, text, ask, evidence, query,
                    self.intention if lanes.get(s) == GUIDED else None), "pointer")
                prompts.append(ids)
                n_opt = len(opts) + len(nav)
                masks.append(lambda prefix, n=n_opt: list(range(n)))
                metas.append((s, opts, nav, meta, sha))
            if not prompts:
                break
            n_lab = max(len(m[1]) + len(m[2]) for m in metas)
            picked = self.policy.sample_schedule_batch(
                prompts, masks, 1, n_lab, temperature=self.cfg.temperature,
                batch_size=max(1, len(prompts)), label_ids=self.policy.schedule_labels(n_lab))
            self.cost["model_calls"] += 1
            budget -= 1
            for (s, opts, nav, meta, sha), pick in zip(metas, picked):
                st = state[s]
                idx = int(pick["plan"][0])
                st["choices"] += 1
                if not 0 <= idx < len(opts) + len(nav):
                    st.update(phase="failed", fail="choice outside displayed menu")
                    continue
                if idx >= len(opts):
                    turn = nav[idx - len(opts)] if idx - len(opts) < len(nav) else None
                    if turn is None:
                        st["fail"] = f"chose option {idx} outside the menu"
                        st["phase"] = "failed"
                        continue
                    st["cursor"] = max(0, st.get("cursor", 0) + (1 if turn == "next" else -1))
                    event = {"step": "navigation", "page": st["cursor"], "turn": turn,
                             "selected": idx, "prompt_sha": sha}
                    st["pages"].append(event)
                    st["stages"].append(event)
                    continue
                st["cursor"] = 0
                self._apply_choice(st, opts[idx], meta)
                st["stages"][-1].update(prompt_sha=sha, selected=idx)
                st.setdefault("prompt_shas", []).append(sha)
                self.menus.append({"kind": f"compose/{meta['kind']}", "round": r,
                                   "offered": len(opts), "nav": nav,
                                   "total": (meta.get("page") or {}).get("total"),
                                   "prompt_sha": sha, "slot": s})
        rows: List[dict] = []
        for s in slots:
            st = state[int(s)]
            draw_id = f"r{r:02d}-compose-{int(s)}"
            if st["phase"] != "complete":
                if st["fail"] is None:
                    st["fail"] = ("choice budget exhausted" if st["choices"] >= self.cfg.max_choices
                                  else "composition left an open stretch")
                st["phase"] = "failed"
            ordered = sorted(st["pieces"], key=lambda seg: (seg.lo, seg.hi))
            # Same rule as the recombination channel: the composition is as long as it is.
            # Demanding ``net.H`` firings silently rejected every piece set whose total was
            # not exactly the nominal horizon (routes run 96..112 here).
            verdict = (compose_exact(ordered, self.view, self._roll().pn, None,
                                     self.net.name)
                       if st["phase"] == "complete" else
                       {"ok": False, "reason": st["fail"], "J": None, "actions": [],
                        "parents": [], "contents": 0, "cross_route": False,
                        "duplicate_of": None, "trace": None})
            row = {"slot": int(s), "lane": COMPOSE, "draw_id": draw_id, "mode": COMPOSE,
                   "plan": [], "label_ids": [], "prompt_ids": [], "logq": None,
                   "actual": list(verdict.get("actions") or []), "J": None,
                   "outcome": "rejected", "moved": 0, "inserted": 0, "replay_ok": False,
                   "exact": bool(verdict.get("ok")),
                   "duplicate_of": verdict.get("duplicate_of"), "relation": None,
                   "training_protocol": SEGMENT_REFS,
                   "group_id": None,
                   "group_key": None,
                   "parents": verdict.get("parents") or [],
                   "context_sha": (st.get("prompt_shas") or [""])[0],
                   "origin_reason": ("meeting state " + str(st["junction_id"]) +
                                     " joined from recorded pieces"
                                     if st["phase"] == "complete"
                                     else f"composition failed: {st['fail'] or 'open stretch'}"),
                   "compose": {"junction": st["junction_id"], "depth": st["junction_depth"],
                               "segments": [p.to_dict() for p in ordered],
                               "stages": st["stages"], "choices": st["choices"],
                               "pages": st["pages"], "contents": verdict.get("contents"),
                               "cross_route": verdict.get("cross_route"),
                               "reason": verdict.get("reason", "")},
                   "fail_reason": verdict.get("reason") or None,
                   "dropped_closures": list(st.get("dropped_closures") or [])}
            if verdict["ok"]:
                trace = verdict["trace"]
                problems = verify_trace(trace, self._roll())
                self.cost["sim_firings"] += len(trace.actions)
                wt = WitnessTrace(trace_id=draw_id, round_idx=r, lane=COMPOSE,
                                  actions=[int(t) for t in trace.actions],
                                  plan=[int(t) for t in trace.actions],
                                  deltas=[float(x) for x in trace.deltas],
                                  g=list(verdict["replay"]["g"]),
                                  states=[tuple(m) for m in verdict["replay"]["markings"]],
                                  rs=[tuple(x) for x in verdict["replay"]["rs"]],
                                  J=float(verdict["J"]), outcome=trace.outcome,
                                  source="compose", policy_id=self.policy.version)
                self.witness.add(wt)
                row.update(J=float(verdict["J"]), outcome=trace.outcome,
                           replay_ok=not problems, replay_problems=problems,
                           witness=wt, trace=trace)
                if problems:
                    row.update(J=None, fail_reason=problems[0])
            else:
                row["replay_problems"] = [verdict.get("reason", "")]
                row["witness"] = None
                row["trace"] = None
            rows.append(row)
        return rows

    # ------------------------------------------------------------------- replay
    def _replay_candidates(self, r: int, query: dict, slots: Sequence[int]) -> List[dict]:
        """Execute the reuses the model asked for, and let the simulator judge them.

        The candidate is the template's own plan, so the decoder is free to reorder it --
        and that is exactly what the verification is for.  A row here is a legitimate
        schedule whether or not the reuse held, so it settles like any other candidate;
        the reuse itself is counted separately, from the executed trace, and never from
        the fact that a template was selected.
        """
        templates = list(self._replay_templates)
        if self.replay_backend != REPLAY_TREE or not templates or not slots:
            return []
        rows: List[dict] = []
        offered = [t["tid"] for t in (query.get("replay") or {}).get("templates") or []]
        for k, (slot, tpl) in enumerate(zip(slots, templates)):
            plan = [int(a) for a in tpl.prefix_actions] + [int(a) for a in
                                                           tpl.suffix_actions]
            draw = {"draw_id": f"r{int(r):02d}-reuse-{k}", "plan": plan,
                    "slot": int(slot), "lane": REPLAY, "logq": None}
            row = self._evaluate_plan(draw, r)
            row["mode"] = REPLAY
            row["training_protocol"] = REUSE_REFS
            row["group_id"] = None
            row["group_key"] = None
            row["parents"] = []
            row["logq"] = None
            row["context_sha"] = (query.get("prompt_shas") or [""])[-1]
            detail = ((query.get("replay") or {}).get("templates") or [])
            detail = dict(detail[k]) if k < len(detail) else {}
            row["template"] = str(detail.get("tid") or tpl.tid)
            row["template_detail"] = detail
            wt = row.get("witness")
            if row.get("trace") is None:
                # nothing was executed, so there is nothing to verify: fail closed and
                # say so rather than counting it as a selected reuse
                query["replay"]["undecodable"] = int(
                    query["replay"].get("undecodable") or 0) + 1
                row["reuse"] = {"tid": tpl.tid, "verified": False, "executed": False,
                                "reason": "the candidate plan was not decodable",
                                "prefix_matched": False, "state_matched": False,
                                "suffix_matched": False,
                                "cross_prefix": bool(tpl.cross_prefix),
                                "makespan": None, "executed_by": "none"}
            else:
                outcome = self._replay.verify(
                    tpl, tag=f"r{int(r):02d}-reuse",
                    trace=row["trace"],
                    rs=(None if wt is None else getattr(wt, "rs", None)))
                row["reuse"] = outcome.to_dict()
            why = ("cross-prefix suffix" if tpl.cross_prefix else "own continuation")
            row["origin_reason"] = (f"reuse of a recorded {why} at "
                                    f"{'n' + str(tpl.anchor)}: "
                                    f"{len(tpl.prefix_actions)} recorded firings then "
                                    f"{len(tpl.suffix_actions)} reused")
            rows.append(row)
        return rows

    def _commit_replay(self, row: dict, r: int, query: dict) -> None:
        """Store the three levels: what was shown, what was chosen, what happened."""
        reuse = row.get("reuse") or {}
        rep = query.get("replay") or {}
        detail = row.get("template_detail") or {}
        self.store.con.execute(
            "insert or replace into replay_decision(round_id, slot, tid, address, source, "
            "mode, budget, prefix_json, suffix_json, g, d, j_est, cross_prefix, verified, "
            "executed, prefix_matched, state_matched, suffix_matched, makespan, reason, "
            "created) values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (int(r), int(row["slot"]), str(row.get("template") or ""),
             str(detail.get("anchor") or ""), str(detail.get("source") or ""),
             str(rep.get("mode") or ""), int(rep.get("budget") or 0),
             json.dumps(detail.get("prefix") or []),
             json.dumps(detail.get("suffix") or []),
             detail.get("g"), detail.get("d"), detail.get("j_est"),
             1 if reuse.get("cross_prefix") else 0,
             1 if reuse.get("verified") else 0,
             1 if reuse.get("executed") else 0,
             1 if reuse.get("prefix_matched") else 0,
             1 if reuse.get("state_matched") else 0,
             1 if reuse.get("suffix_matched") else 0,
             row.get("J"), str(reuse.get("reason") or "")[:200], time.time()))
        self.store.con.commit()
        self.replay_rows.append({"round": int(r), "tid": row.get("template"),
                                 "verified": bool(reuse.get("verified")),
                                 "J": row.get("J"),
                                 "reason": reuse.get("reason")})

    # -------------------------------------------------------------------- round
    def round_once(self, r: int) -> dict:
        t0 = time.time()
        self.ledger.start_round()
        before = self.ledger.best_J
        self.claim = None
        published = self.last_published(r)
        t_ret = time.time()
        evidence, query = self._retrieve(r)
        pure_search = self.cfg.search_policy != "legacy"
        if self._system is not None:
            evidence = "Resource decisions are learned from this run's exact executions."
            query.update(choice="evolve", forced_reason=None)
        elif self._dispatch is not None:
            evidence = ("Whole schedules supply new self-generated prefixes for "
                        "resource-order proposals in later rounds.")
            query.update(choice="dispatch", forced_reason=None)
        t_th = time.time()
        if pure_search or self.intention_on:
            # Production path.  The round-level free-text judgement is replaced by the
            # intention; the suffix prompt carries the relation set instead.
            thought = {"ok": False, "reason": "production path: no free-text judgement",
                       "thought_id": "", "plan": None, "evidence": []}
            self.thought = None
        else:
            thought = self._write_thought(r, query)
            self.thought = thought
            if not thought.get("ok"):
                print(f"[r{r:02d}] no valid round-level judgement: "
                      f"{thought.get('reason')}", flush=True)
        t_mod = time.time()
        budget = self._adaptive_budget()
        # A structural channel with nothing to work on must not hold slots hostage.
        # ``_has_material`` is false in round 1 (no two routes share a timed state yet) and
        # the tree has no templates until a route is published; on those rounds the budget
        # moves to generation, and it moves back as soon as the material exists.
        forced_reason = None
        generation_arm = "anchor" if self._ordinary_anchor_enabled() else "free"
        if not pure_search and not self._has_material():
            budget[generation_arm] = (int(budget.get(generation_arm, 0))
                                      + int(budget.get("compose", 0)))
            budget["compose"] = 0
            forced_reason = "no_junction_between_two_routes"
        replay_limit = len(self._replay_templates) if self.replay_backend == REPLAY_TREE else 0
        replay_unfilled = max(0, int(budget["replay"]) - replay_limit)
        if replay_unfilled:
            budget[generation_arm] = int(budget.get(generation_arm, 0)) + replay_unfilled
        budget["replay"] = int(budget["replay"]) - replay_unfilled
        n = self.n_slots
        n_compose = int(budget["compose"])
        n_replay = int(budget["replay"])
        n_gen = max(1, n - n_compose - n_replay)
        dispatch_targets = []
        if self._dispatch is not None:
            limit = max(0, n_gen - max(2, n_gen // 4))
            dispatch_targets = self._dispatch.targets(r, limit, before)
        dispatch_slots = list(range(n_gen - len(dispatch_targets), n_gen))
        fork, fork_stats, fork_slots = None, {}, []
        if self.cfg.own_fork_slots:
            available = max(0, min(self.cfg.own_fork_slots, n_gen - 2))
            if available >= 2:
                fork_started = time.perf_counter()
                calls_before = self.cost["model_calls"]
                fork, fork_stats = select_own_fork(self, r)
                fork_stats["selection_seconds"] = round(time.perf_counter() - fork_started, 3)
                fork_stats["selection_model_calls"] = self.cost["model_calls"] - calls_before
                if fork is not None:
                    fork_slots = list(range(n_gen - 2 * (available // 2), n_gen))
            else:
                fork_stats = {"reason": "fewer than two spare generation slots"}
        ordinary = n_gen - len(fork_slots) - len(dispatch_slots)
        # Keep two whole-plan slots when the ordinary generation budget permits.
        n_anchor = min(int(budget["anchor"]), max(1, ordinary - 2))
        anchor_slots = list(range(n_anchor))
        free_slots = list(range(n_anchor, ordinary))
        cmp_slots = list(range(n_gen, n_gen + n_compose))
        replay_slots = list(range(n_gen + n_compose, n))
        # Which schedule this round's edits rewrite.  ``--parent-mode stratified`` samples
        # it from the archive (rank 1..parent_rank_hi): editing only the record makes
        # "beat the parent" a once-in-500 event, and an advantage that is zero on 99% of
        # the data teaches nothing.  The record is still the schedule a *record* must
        # beat, and still what the final operator is applied to.
        self._round_parent = self._edit_parent(r) if n_anchor else None
        # The positions are chosen before the intention so the relation evidence can be
        # read at the state the round will actually edit.  Reading it at the retrieval
        # episode's address instead is why every round abstained with
        # ``no_same_state_contrast``: that address need not be any position the proposer
        # can cut.
        local_intention = self.replay_backend == REPLAY_TREE
        global_pairing = self.intention_on and not local_intention
        n_cuts = (len(anchor_slots) + 1) // 2 if global_pairing else len(anchor_slots)
        self._picked_positions = self._choose_positions(n_cuts)
        # A tree intention needs one spare slot to compare guided and open at its cut.
        eligible_cuts = (self._picked_positions[:max(0, len(anchor_slots) - 1)]
                         if local_intention else self._picked_positions)
        intention_sel = self._intention_select(r, query, positions=eligible_cuts)
        self.intention = intention_sel.get("h")
        # With no relation set the guided and open prompts are byte-identical, so running
        # both would sample the same distribution twice and halve the distinct proposals.
        self._paired = bool(self.intention_on and self.intention is not None)
        if not self._paired and n_cuts < len(anchor_slots):
            self._picked_positions = self._choose_positions(len(anchor_slots))
        t_int = time.time()
        structural_mode = RECOMBINE if self.cfg.recombine != "off" else COMPOSE
        modes = [GENERATE] * n_gen + [structural_mode] * n_compose + [REPLAY] * n_replay
        mode_info = {"prompt_sha": "", "options": [GENERATE, structural_mode, REPLAY],
                     "choices": [0] * n_gen + [1] * n_compose + [2] * n_replay,
                     "modes": list(modes), "forced_reason": forced_reason,
                     "allowed": [0, 1], "budget": dict(budget),
                     "anchor": int(n_anchor), "free": len(free_slots),
                     "compose": int(n_compose), "replay": int(n_replay),
                     "arm": self._round_arm,
                     "budget_note": dict(self._round_budget_note)}
        if self.cfg.own_fork_slots:
            mode_info["own_fork"] = len(fork_slots)
        t_mode = time.time()
        gen_slots = anchor_slots + free_slots
        behaviour_version = self.policy.version
        digests = {i: hashlib.sha1(f"{r}|{i}|{behaviour_version}".encode()).hexdigest()[:8]
                   for i in gen_slots}
        if self._system is not None:
            rows = sample_system_rollouts(self, r, list(range(n_gen)), behaviour_version)
        else:
            rows = self._run_generate(r, anchor_slots, free_slots, evidence, query,
                                      digests, positions=self._picked_positions,
                                      paired_cut=intention_sel.get("paired_cut"),
                                      behaviour_version=behaviour_version)
        if fork is not None:
            rows.extend(sample_own_fork(self, r, fork_slots, fork, fork_stats))
        if dispatch_targets:
            rows.extend(sample_dispatch_proposals(self, r, dispatch_slots, dispatch_targets,
                                                  behaviour_version))
        mode_info["arm"] = self._round_arm
        mode_info["positions"] = len(self._round_positions)
        mode_info["positions_picked"] = sum(1 for p in self._round_positions
                                            if p.get("picked"))
        episode = query.pop("anchored_evidence", None)
        if episode is not None:
            query["anchor"] = {"address": episode.address, "depth": len(episode.prefix),
                               "clock": episode.start.clock,
                               "fallback": query.get("anchor_fallback"),
                               "completions": [{"source": ref, "remaining_J": cost}
                                               for ref, cost, _ in episode.completions]}
        t_gen = time.time()
        if str(getattr(self.cfg, "recombine", "off")) != "off":
            rows.extend(self._run_recombine(r, cmp_slots, evidence, query))
        else:
            rows.extend(self._run_compose(r, cmp_slots, evidence, query))
        t_cmp = time.time()
        rows.extend(self._replay_candidates(r, query, replay_slots))
        # Reclaim empty slots by identity, including slots reserved for a structural arm.
        if self._system is None:
            self._reclaim_slots(r, rows, modes, mode_info, evidence, query)
        elif sorted(int(x["slot"]) for x in rows) != list(range(n_gen)):
            raise RuntimeError("system generation must record one outcome for every slot")
        t_rep = time.time()
        rollout, rollout_stats = self._run_prefix_rollouts(r)
        if rollout is not None:
            rows.append(rollout)
        t_rollout = time.time()
        rows.sort(key=lambda x: int(x["slot"]))
        self.cost["plans"] += len(rows)

        # One settlement in slot order: the two branches above only produce candidates, so the
        # record cannot depend on which branch ran first.
        settled = self._settle(rows, r, before)
        t_settle = time.time()
        if not pure_search:
            meta = self._meta_update(r, rows, settled)
            sat = self._observe_saturation(r, rows)
        else:
            meta, sat = {}, {}
        intention_fb = self._intention_feedback(r, rows, intention_sel)
        self.intention_round = intention_fb
        t_fb = time.time()
        metrics = self._metrics_v2(rows, settled, modes, mode_info)
        metrics["positions"] = self._round_positions
        metrics["meta"] = meta
        metrics["slots"] = dict(getattr(self, "_slot_note", {}) or {})
        if self.cfg.own_fork_slots:
            finish_fork_metrics(fork_stats, rows, before)
            metrics["own_fork"] = fork_stats
        if self._system is not None:
            roots = [row for row in rows if row["system"]["root"]]
            repairs = [row for row in rows if not row["system"]["root"]]
            verified_branches = {}
            for row in repairs:
                info = row["system"]
                if row["rss_proposed"] and info["branch_actions"]:
                    verified_branches.setdefault(info["branch_group"], set()).add(
                        tuple(info["branch_actions"]))
            selected = {row["system"]["start_group"] for row in repairs}
            coverage_roots = [row for row in roots if row["system"].get("portfolio") == "coverage"]
            open_roots = [row for row in roots if row["system"].get("portfolio") == "open"]
            metrics["system"] = dict(self._system.observe(r, rows, before),
                                     fresh_quality=open_quality(roots, roots[0]["system"]["fresh_references"]
                                                                if roots else fresh_references(self.store.con, r)),
                                     agent_case_pairs=sum(len(row["system"]["archive_cases"]) == 2 for row in rows
                                                          if row["slot"] == row["system"]["start_group"]),
                                     experience_through=r - 1,
                                     policy_version=behaviour_version,
                                     root_slots=len(roots), repair_slots=len(repairs),
                                     coverage_slots=len(coverage_roots),
                                     replay_groups=len(selected),
                                     replay_kinds={"agent_selected": len(selected)},
                                     distinct_branch_groups=sum(
                                         len(paths) >= 2 for paths in verified_branches.values()),
                                     verified_distinct_branches=sum(map(len, verified_branches.values())),
                                     root_best=min((x["J"] for x in roots if x["rss_proposed"]),
                                                   default=None),
                                     repair_best=min((x["J"] for x in repairs
                                                      if x["rss_proposed"]), default=None),
                                     segments=sum(len(((row.get("anchor") or {}).get("system")
                                                       or {}).get("segments", ())) for row in rows),
                                     max_reused_prefix=max((len(row["anchor"]["prefix"])
                                                            for row in repairs), default=0))
            portfolio = {}
            for name, proposals in (("open", open_roots), ("coverage", coverage_roots),
                                    ("replay", repairs)):
                exact = [row for row in proposals if row["rss_proposed"]]
                families = {row["system"].get("opening_family") for row in exact}
                portfolio[name] = {"proposals": len(proposals), "exact": len(exact),
                                   "opening_families": len(families - {None}),
                                   "median": float(np.median([row["J"] for row in exact])) if exact else None,
                                   "best": min((row["J"] for row in exact), default=None)}
            metrics["system"]["portfolio"] = portfolio
            root_scores = [row["J"] for row in roots if row.get("exact") and row.get("replay_ok")
                           and row["J"] is not None]
            offers, supported = self.store.con.execute(
                "select count(*),sum(verdict='supported') from system_resource_proposal where round_id=?",
                (r,)).fetchone()
            shown, followed = self.store.con.execute(
                "select count(*),sum(followed) from system_resource_use where round_id=?", (r,)).fetchone()
            metrics["system"].update(root_median=float(np.median(root_scores)) if root_scores else None,
                                     resource_proposals=offers, source_supported=supported or 0,
                                     rule_prompts=shown, rule_followed=followed or 0)
            for wave in (1, 2):
                draws = [row for row in rows if row["system"]["wave"] == wave]
                scores = [row["J"] for row in draws if row["rss_proposed"]]
                metrics["system"][f"wave_{wave}"] = {
                    "slots": len(draws), "verified": len(scores), "best": min(scores, default=None)}
            metrics["system"]["lessons_added"] = self.store.con.execute(
                "select count(*) from system_lesson where round_id=?", (r,)).fetchone()[0]
        if self._dispatch is not None:
            dispatch_stats = self._dispatch.observe(r, rows, before)
            metrics["dispatch"] = dict(dispatch_stats, experience_through=r - 1,
                                       policy_version=behaviour_version,
                                       scheduled=len(dispatch_targets),
                                       attempts=sum(bool(row.get("dispatch")) for row in rows),
                                       transferred=sum((row.get("dispatch") or {}).get("support", 0)
                                                       > 0 for row in rows),
                                       record_wins=sum(bool(row.get("dispatch")
                                                            and row.get("is_record"))
                                                       for row in rows))
        if self._prefix_rollouts is not None:
            metrics["prefix_rollout"] = rollout_stats
        if self._edit_replay is not None:
            t_edits = time.perf_counter()
            metrics["edit_replay"] = self._edit_replay.collect(rows, rollout_stats, r)
            metrics["edit_replay"]["seconds"] = round(time.perf_counter() - t_edits, 3)
        metrics["saturation"] = sat
        recap = recap_rows(rows, settled, thought.get("observation") or {}, before,
                           self.ledger.best_J)
        recap["round"] = int(r)
        metrics["recap"] = recap
        metrics["thought"] = thought
        metrics["retrieval"] = {"reads": query.get("reads") or [],
                                "materials": query.get("materials") or [],
                                "position": query.get("position"),
                                "forced_reason": query.get("forced_reason"),
                                "prompt_shas": query.get("prompt_shas") or []}
        metrics["replay"] = dict(query.get("replay") or {})
        metrics["replay"]["backend"] = self.replay_backend
        metrics["replay"]["forced_reason"] = query.get("forced_reason")
        metrics["intention"] = intention_fb
        metrics["intention_choice"] = {
            "kind": intention_sel.get("kind"),
            "reason": intention_sel.get("reason"),
            "pool": intention_sel.get("pool"),
            "candidates": len(intention_sel.get("menu") or []),
            "prompt_sha": intention_sel.get("prompt_sha"),
            "evidence": intention_sel.get("evidence") or [],
            "scope": intention_sel.get("scope"),
            "anchor": episode.address if episode is not None else None,
            "probs": ((intention_sel.get("choice") or {}).get("probs") or []),
            "picked": ((intention_sel.get("choice") or {}).get("index")),
            "logp": ((intention_sel.get("choice") or {}).get("logp"))}
        if self._replay is not None:
            metrics["replay"]["stats"] = dict(self._replay.stats)
        metrics["timing"] = {"retrieve": round(t_th - t_ret, 2),
                             "thought": round(t_mod - t_th, 2),
                             "intention": round(t_int - t_mod, 2),
                             "modes": round(t_mode - t_int, 2),
                             "generate": round(t_gen - t_mode, 2),
                             "compose": round(t_cmp - t_gen, 2),
                             "replay": round(t_rep - t_cmp, 2),
                             "prefix_rollout": round(t_rollout - t_rep, 2),
                             "settle": round(t_settle - t_rollout, 2),
                             "feedback": round(t_fb - t_settle, 2)}
        seconds = time.time() - t0
        self.store.con.execute(
            "insert or replace into round(round_id, published_through, evidence_json, "
            "claim_json, selector_json, metrics_json, incumbent_before, incumbent_after, "
            "seconds, update_json, created) values (?,?,?,?,?,?,?,?,?,?,?)",
            (r, published, json.dumps({"evidence_id": query["evidence_id"],
                                       "kind": "library_retrieval",
                                       "snapshot_id": query["snapshot_id"],
                                       "thought_id": thought["thought_id"],
                                       "text": evidence}),
             json.dumps(thought),
             json.dumps(mode_info), json.dumps(metrics), before, self.ledger.best_J,
             seconds, None, time.time()))
        for row in rows:
            self._commit_draw(row, r)
            if row.get("mode") == REPLAY:
                self._commit_replay(row, r, query)
            else:
                self._commit_decision_v2(row, r, mode_info, query)
        self.store.con.commit()

        update = None
        t_update = time.time()
        every = int(self.cfg.update_every)
        if every > 0 and r % every == 0:
            block_id = r // every
            self.store.con.execute(
                "insert or replace into block(block_id, status, rounds_json, policy_version, "
                "stats_json, started, finished) values (?,?,?,?,?,?,?)",
                (block_id, "pending",
                 json.dumps(list(range(max(1, r - every + 1), r + 1))),
                 self.policy.version, "{}", time.time(), None))
            self.store.con.commit()
            update = self._update_block(r)
            if self._edit_replay is not None:
                update["edit_replay"] = self._distill_replayed_edits(r)
                update["policy_version_after"] = self.policy.version
                if r < int(self.cfg.rounds):
                    update["next_block_first_version"] = self.policy.version
            self.store.con.execute(
                "update block set status=?, stats_json=?, finished=? where block_id=?",
                ("done" if update and update.get("updated") else "skipped",
                 json.dumps(update or {}, default=str), time.time(), block_id))
            self.store.con.execute("update round set update_json=? where round_id=?",
                                   (json.dumps(update, default=str), r))
            self.store.con.commit()

        t_publish = time.time()
        snapshot = self._publish_graph(r, rows)
        feedback = build_round_feedback({"round": r, "metrics": metrics, "modes": modes,
                                         "rows": rows, "query": query,
                                         "incumbent_after": self.ledger.best_J,
                                         "policy_version": self.policy.version})
        feedback["thought_id"] = thought["thought_id"]
        feedback["thought"] = {"plan": thought["plan"], "evidence": thought["evidence"],
                               "observation": thought.get("observation")}
        feedback["recap"] = recap
        feedback["recap_text"] = recap_text(recap, r)
        metrics["feedback"] = feedback
        metrics["graph"] = snapshot
        metrics["graph_query"] = query
        metrics["timing"]["update"] = round(t_publish - t_update, 2)
        metrics["timing"]["publish"] = round(time.time() - t_publish, 2)
        seconds = time.time() - t0
        self.cost["seconds"] += seconds
        self.store.con.execute("update round set metrics_json=?, seconds=? where round_id=?",
                               (json.dumps(metrics), seconds, r))
        self.store.con.commit()
        self.last_feedback = feedback
        self.last_recap = recap
        # Every number this figure needs is committed by now, so it is rewritten per round
        # instead of at the end of the run: the point is to watch the mechanism move.
        if bool(getattr(self.cfg, "live_plot", True)):
            try:
                from rss.report.live import write_live

                path = write_live(self)
                if path:
                    print(f"[plot] {path} (r{r})", flush=True)
            except Exception as exc:                # noqa: BLE001 - never stop a round
                print(f"[plot] failed: {exc!r}", flush=True)
        rec = {"round": r, "metrics": metrics, "update": update, "query": query,
               "thought": thought,
               "seconds": round(seconds, 2), "modes": modes, "mode_info": mode_info,
               "incumbent_before": before, "incumbent_after": self.ledger.best_J,
               "rows": [{k: v for k, v in row.items()
                         if k in ("slot", "mode", "draw_id", "J", "replay_ok",
                                  "duplicate_of", "training_protocol", "group_key",
                                   "rss_proposed", "fail_reason")} for row in rows]}
        self.rows.append(rec)
        self._print_round_v2(rec)
        return rec

    def _adaptive_budget(self) -> dict:
        """Reserve the round's slots, moving one away from a channel that has gone idle.

        The recommendation is applied at most once per round and at most once per channel
        per window. Recommendations return slots to the ordinary generation budget.
        """
        b = dict(self._slot_budget)
        self._round_budget_note = {}
        if not self.meta_on or not self._meta_round:
            return b
        for arm in ("compose", "replay"):
            self.budget.observe(arm,
                                gain=float(self._meta_round.get(f"{arm}_gain") or 0.0),
                                n=int(self._meta_round.get(f"{arm}_n") or 0),
                                round_idx=int(self._meta_round.get("round") or 0))
        rec = self.budget.recommend(b)
        if rec and int(b.get(rec["from"], 0)) > 0:
            b[rec["from"]] = int(b[rec["from"]]) - int(rec["slots"])
            recipient = "anchor" if self._ordinary_anchor_enabled() else "free"
            b[recipient] = int(b.get(recipient, 0)) + int(rec["slots"])
            self._slot_budget = dict(b)
            self._round_budget_note = dict(rec, to=recipient)
        # A channel whose best proposal has not beaten its parent for a whole window is at
        # its fixed point: on Huang 4444 the recombination ceiling over the final archive was
        # exactly the incumbent, so no menu choice could have helped and every slot it got
        # was spent re-deriving it.  Those slots move to the channel with the best measured
        # yield this round, not to a fixed default.
        moved = self.saturation.release(b, recipient=self._best_yield_channel())
        if moved["moved"]:
            self._slot_budget = dict(b)
            self._round_budget_note = dict(self._round_budget_note or {},
                                          saturation=moved)
        return b

    def _best_yield_channel(self) -> str:
        """The channel with the lowest best makespan in the last observed round."""
        last = getattr(self, "_last_channel_best", {}) or {}
        cands = [(j, a) for a, j in last.items()
                 if j is not None and not self.saturation.saturated(a)]
        if not cands:
            return "anchor" if self._ordinary_anchor_enabled() else "free"
        return min(cands)[1]

    def _observe_saturation(self, r: int, rows: Sequence[dict]) -> dict:
        """Feed this round's per-channel best into the saturation window."""
        by: Dict[str, List[dict]] = {}
        for row in rows:
            proto, lane = row.get("training_protocol"), row.get("mode")
            if row.get("own_fork"):
                arm = "own_fork"
            elif proto == "anchor_suffix":
                arm = "anchor"
            elif lane in (COMPOSE, RECOMBINE):
                arm = "compose"
            elif lane == REPLAY:
                arm = "replay"
            else:
                continue
            by.setdefault(arm, []).append(row)
        best_map: Dict[str, Optional[float]] = {}
        for arm, mine in by.items():
            vals = [x for x in mine
                    if x.get("exact") and x.get("replay_ok") and x.get("J") is not None]
            best = min((float(x["J"]) for x in vals), default=None)
            pairs = [x for x in vals if x.get("parent_J") is not None]
            matched = max(pairs, key=lambda x: float(x["parent_J"]) - float(x["J"]), default=None)
            if arm in self._slot_budget:
                best_map[arm] = best
            self.saturation.observe(arm, best=(float(matched["J"]) if matched else best),
                                    parent=(float(matched["parent_J"]) if matched else None),
                                    exact=len(pairs), n=len(mine), round_idx=int(r))
        self._last_channel_best = best_map
        return self.saturation.report()

    def _reclaim_slots(self, r: int, rows: List[dict], modes: List[str], mode_info: dict,
                       evidence: str, query: dict) -> None:
        """Give slots that produced no proposal back to whole-plan generation.

        A structural channel that finds nothing (no junction in the band, no reusable
        template, an empty menu) used to spend the round's budget on nothing.  A lost slot
        is recorded rather than silently absorbed: a run whose channels keep returning
        nothing has a broken input, and the report has to show it.
        """
        used = {int(x["slot"]) for x in rows}
        free = [s for s in range(len(modes)) if s not in used]
        self._slot_note = {"lost_total": len(free), "lost": len(free), "reclaimed": 0}
        if not free:
            return
        digests = {i: hashlib.sha1(f"{r}|{i}|reclaim|{self.policy.version}".encode()
                                  ).hexdigest()[:8] for i in free}
        got = self._run_generate(r, [], free, evidence, query, digests, positions=[])
        rows.extend(got)
        for row in got:
            slot = int(row["slot"])
            modes[slot] = GENERATE
            mode_info["choices"][slot] = 0
        mode_info["modes"] = list(modes)
        self._slot_note.update(reclaimed=len(got), reason="channel returned fewer proposals than slots")

    def _meta_update(self, r: int, rows: Sequence[dict], settled: dict) -> dict:
        """Credit the position arm and the two structural channels with what they produced."""
        rec: dict = {"round": int(r)}
        arm = self._round_arm
        exact = [x for x in rows
                 if x.get("training_protocol") == "anchor_suffix" and x.get("exact")
                 and x.get("replay_ok") and x.get("J") is not None and not x.get("own_fork")]
        if self.meta_on and arm:
            better = sum(1 for x in exact if x.get("parent_J") is not None
                         and float(x["J"]) < float(x["parent_J"]))
            rec.update(self.bandit.update(arm, better, len(exact), round_idx=r))
            a, b = self.bandit.counts.get(arm, [1.0, 1.0])
            rec["bandit_alpha"], rec["bandit_beta"] = float(a), float(b)
            rec["arm"] = str(arm)
        for lane, key in ((COMPOSE, "compose"), (REPLAY, "replay")):
            accepted_modes = (COMPOSE, RECOMBINE) if lane == COMPOSE else (REPLAY,)
            mine = [x for x in rows if x.get("mode") in accepted_modes]
            gain = sum(float(x.get("delta_J") or 0.0) for x in mine
                       if x.get("is_record"))
            rec[f"{key}_n"] = len(mine)
            rec[f"{key}_gain"] = float(gain)
        rec["exact"] = sum(1 for x in rows if x.get("exact"))
        rec["n"] = len(rows)
        rec["records"] = len(settled.get("records") or [])
        rec["edits_in_memory"] = int(self.edits.state().get("entries") or 0)
        rec["budget"] = dict(self._slot_budget)
        rec["budget_note"] = dict(self._round_budget_note)
        self._meta_round = rec
        return rec

    def _settle(self, rows: Sequence[dict], r: int, before: Optional[float]) -> dict:
        """Archive verified execution and attribute RSS records in slot order."""
        prev = before
        improved, records, seen = [], [], set(self.view.by_content.values())
        for row in rows:
            row["rss_proposed"] = False
            row["is_record"] = False
            if row.get("J") is None or not row.get("replay_ok"):
                continue
            cid = content_id(self.net.name, row["actual"])
            known = cid in seen
            if known:
                row["duplicate_of"] = row["duplicate_of"] or cid
            seen.add(cid)
            # ``exact`` gates the *update*, not the search.  A schedule the decoder reached
            # by reordering is still a verified schedule and may become the incumbent; it
            # just must not be trained on, because its makespan came from firings the policy
            # did not write.  A window edit is attributed by its head alone: the tail is the
            # incumbent's own continuation, so the model's contribution is the window.
            if self.cfg.search_policy != "legacy":
                plan_attributed = bool(row.get("exact") and not row.get("inserted")
                                       and not row.get("moved")
                                       and list(row.get("plan") or []) == list(row["actual"]))
            elif row.get("window"):
                plan_attributed = bool(row.get("exact"))
            else:
                plan_attributed = (bool(row.get("plan")) and not row.get("inserted")
                                   and Counter(row["plan"]) == Counter(row["actual"]))
            if row["mode"] == GENERATE:
                choice = (row.get("dispatch") or {}).get("choice")
                row["rss_proposed"] = plan_attributed and bool(row.get("label_ids") or choice)
                if row.get("own_fork"):
                    row["rss_proposed"] = row["rss_proposed"] and bool(row["own_fork_novel"])
            elif row["mode"] == RECOMBINE:
                # The schedule was assembled from recorded segments; the model chose the
                # junction and the two sides, so a new cross-route content is its proposal.
                row["rss_proposed"] = bool(row.get("exact")) and not known
            elif row["mode"] in (COMPOSE, REPLAY):
                exact_reuse = row["mode"] == COMPOSE or bool((row.get("reuse") or {})
                                                              .get("verified"))
                row["rss_proposed"] = plan_attributed and not known and exact_reuse
            if self.cfg.search_policy == "legacy" or row["rss_proposed"]:
                self._register_route(row, r)
            search_proposed = row["mode"] == PREFIX_ROLLOUT and row.get("exact")
            if not (row["rss_proposed"] or search_proposed):
                continue
            submit = self.ledger.submit(row["trace"], f"r{r:02d}-{row['mode']}",
                                        roller=self._roll(), round_idx=r,
                                        kind="search" if search_proposed else "model")
            row["improved"] = bool(submit["improved"])
            row["delta_J"] = (None if row.get("parent_J") in (None, 0)
                              else float(row["parent_J"]) - float(row["J"]))
            if row["improved"]:
                old_J = prev
                row["is_record"] = True
                # ``before`` is None on the first record of a run that started without an
                # incumbent; the record row stores NULL for old_J, so the delta is NULL too
                # rather than a crash.
                row["delta_J"] = (None if old_J is None
                                  else float(old_J) - float(row["J"]))
                self._write_record(row, r, old_J)
                prev = row["J"]
                # The KL anchor for the rest of the run becomes the policy that just
                # produced this record.  Anchoring to the post-SFT weights constrains the
                # run toward the policy that writes a median 3745-makespan order, which is
                # a constraint toward the failure, not away from it.
                if not search_proposed and str(getattr(self.cfg, "kl_ref", "record")) == "record":
                    try:
                        self.policy.snapshot_improvement_reference()
                    except Exception:      # noqa: BLE001 - a missing hook must not stop a run
                        pass
                records.append({"round": r, "slot": row["slot"], "draw_id": row["draw_id"],
                                "old_J": old_J, "new_J": row["J"], "source": row["mode"]})
                improved.append(row["draw_id"])
                # The edit memory is the harness changing without a gradient step: only an
                # exact edit that shortened the incumbent is worth showing the next round.
                if (self.meta_on and row.get("exact")
                        and row.get("position") is not None and old_J is not None):
                    try:
                        self.edits.add(round_idx=r,
                                       parent_draw=str(row.get("parent_draw")
                                                       or row.get("anchor_label") or ""),
                                       position=int(row["position"]),
                                       heuristic=str(row.get("heuristic") or ""),
                                       lcp=int(row.get("lcp") or 0),
                                       old_J=float(row["parent_J"] if search_proposed else old_J),
                                       new_J=float(row["J"]),
                                       exact=True)
                    except Exception:          # noqa: BLE001 - memory must not break a run
                        pass
            if row["improved"]:
                records[-1].update(route_id=cid,
                                   changed_positions=int(row.get("moved") or 0),
                                   inserted=int(row.get("inserted") or 0))
        self.ledger.end_round(int(r), decided_n=len(rows), decision_source="agent",
                              reason="v2 settle in slot order")
        return {"improved": improved, "records": records}

    def _rebuild_state(self) -> None:
        super()._rebuild_state()
        if self._prefix_rollouts is not None:
            rounds = self.store.rounds()
            if rounds:
                latest = rounds[-1].get("metrics") or {}
                self._prefix_rollouts.restore((latest.get("prefix_rollout") or {}).get("state", {}))
        # Two ledgers, restored separately: the rules that seeded the search, and the best
        # proposal the model itself produced.  Reading only ``rss_proposed`` rows here used
        # to drop the seed on resume, so a continued run silently started from the model's
        # 3382 instead of the seeded 1325.
        seed = min((r for r in self.view.routes.values()
                    if str(r.origin).startswith("rule:")), key=lambda r: float(r.J),
                   default=None)
        proposals = [d for d in self.store.draws()
                     if d.get("rss_proposed") and d.get("replay_ok") and d["J"] is not None]
        best = min(proposals, key=lambda d: d["J"], default=None)
        search = min((d for d in self.store.draws() if d.get("lane") == PREFIX_ROLLOUT
                      and d.get("is_record") and d.get("replay_ok") and d["J"] is not None),
                     key=lambda d: d["J"], default=None)
        if self.bootstrap_is_incumbent:
            initial = self.store.con.execute(
                "select draw_id from draw where round_id=0 and training_protocol='self_distillation' "
                "and exact and replay_ok order by J,slot limit 1").fetchone()
            if initial:
                self.ledger.begin_source = initial[0]
                witness = self.witness.traces[initial[0]]
                seed = RouteRef(route_id=content_id(self.net.name, witness.actions), draw_id=initial[0],
                                round=0, origin=initial[0], J=float(witness.J), trace=witness)
        self.ledger.seed_best_J = float(seed.J) if seed else None
        self.ledger.seed_best_trace = seed.trace if seed else None
        self.ledger.seed_best_source = str(seed.origin) if seed else ""
        if best is not None:
            self.ledger.rss_best_J = float(best["J"])
            self.ledger.rss_best_source = str(best["draw_id"])
            self.ledger.rss_best_round = int(best["round"])
            self.ledger.rss_best_trace = self.witness.traces.get(best["draw_id"])
        options = [(self.ledger.seed_best_J, self.ledger.seed_best_trace,
                    self.ledger.seed_best_source, 0),
                   (self.ledger.rss_best_J, self.ledger.rss_best_trace,
                    self.ledger.rss_best_source, self.ledger.rss_best_round)]
        if search is not None:
            options.append((search["J"], self.witness.traces.get(search["draw_id"]),
                            search["draw_id"], search["round"]))
        options = [o for o in options if o[0] is not None and o[1] is not None]
        if options:
            J, trace, source, rnd = min(options, key=lambda o: float(o[0]))
            self.ledger.best_J = float(J)
            self.ledger.best_trace = trace
            self.ledger.best_source = str(source)
            self.ledger.best_round = rnd
            if self.ledger.rows:
                self.ledger.rows[-1].end_J = self.ledger.best_J

    def _commit_decision_v2(self, row: dict, r: int, mode_info: dict, query: dict) -> None:
        stage = (row.get("compose") or {})
        steps = list(stage.get("stages") or [])
        picked = (row.get("dispatch") or {}).get("choice")
        if picked and picked.get("prompt_sha"):
            self.store.put_choice_step(row["draw_id"], 0, picked["prompt_sha"], picked["label"],
                                       picked["menu"], picked["logq"])
            steps.append(picked)
        prompt_shas = [s["prompt_sha"] for s in steps if s.get("prompt_sha")]
        if row.get("training_protocol") == SYSTEM_TOKENS:
            segments = ((row.get("anchor") or {}).get("system") or {}).get("segments", ())
            prompt_shas.extend(s["prompt_sha"] for s in segments)
        if picked or not prompt_shas:
            prompt_shas.append(row.get("context_sha", ""))
        choices = list(mode_info.get("choices") or [0] * self.n_slots)
        slot = int(row["slot"])
        choice = int(choices[slot]) if 0 <= slot < len(choices) else 0
        self.store.con.execute(
            "insert or replace into proposal_decision(draw_id, round_id, slot, mode, "
            "mode_prompt_sha, mode_options_json, mode_choice, mode_forced, pointer_json, "
            "segments_json, prompt_shas_json, training_protocol, group_id, thought_id, "
            "created) values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (row["draw_id"], int(r), slot, row.get("mode", ""),
             mode_info.get("prompt_sha", ""), json.dumps(mode_info.get("options") or []),
             choice,
             mode_info.get("forced_reason") or "",
             json.dumps(steps, default=str),
             json.dumps(stage.get("segments") or []),
             json.dumps(prompt_shas),
             row.get("training_protocol", ""), (row.get("group_id") or ""),
             ((getattr(self, "thought", None) or {}).get("thought_id") or ""),
             time.time()))

    # ------------------------------------------------------------------ metrics
    def _metrics_v2(self, rows: Sequence[dict], settled: dict, modes: Sequence[str],
                    mode_info: dict) -> dict:
        ok = [x for x in rows if x.get("J") is not None and x.get("replay_ok")]
        gen = [x for x in ok if x["mode"] == GENERATE]
        cmp_ = [x for x in ok if x["mode"] in (COMPOSE, RECOMBINE)]
        rec_ = [x for x in ok if x["mode"] == RECOMBINE]
        rep = [x for x in ok if x["mode"] == REPLAY]
        best = min(ok, key=lambda x: x["J"]) if ok else None
        new_routes = sum(1 for x in cmp_
                         if (x.get("compose") or {}).get("cross_route"))
        return {"round_best": (best["J"] if best else None),
                "round_best_draw": (best["draw_id"] if best else None),
                "round_best_lane": (best["mode"] if best else None),
                "generate_best": (min(x["J"] for x in gen) if gen else None),
                "compose_best": (min(x["J"] for x in cmp_) if cmp_ else None),
                "replay_best": (min(x["J"] for x in rep) if rep else None),
                "n_generate": sum(1 for m in modes if m == GENERATE),
                "n_compose": sum(1 for m in modes if m == COMPOSE),
                "n_recombine": sum(1 for m in modes if m == RECOMBINE),
                "recombine_best": (min(x["J"] for x in rec_) if rec_ else None),
                "recombine_exact": sum(1 for x in rec_ if x.get("exact")),
                "recombine_decisions": sum(len(x.get("steps") or [])
                                           for x in rows if x["mode"] == RECOMBINE),
                "recombine_junction_depth": [x.get("position") for x in rec_],
                # the reuse counters are the mechanism's own audit: how many candidates
                # were executed, and how many of those actually took the recorded suffix
                "n_reuse": len([x for x in rows if x["mode"] == REPLAY]),
                "n_reuse_verified": sum(1 for x in rows
                                        if (x.get("reuse") or {}).get("verified")),
                "n_reuse_cross": sum(1 for x in rows
                                     if (x.get("reuse") or {}).get("verified")
                                     and (x.get("reuse") or {}).get("cross_prefix")),
                "mode_forced_reason": mode_info.get("forced_reason"),
                "n_completed": len(ok), "n_plans": len(rows),
                "n_failed": sum(1 for x in rows if x["J"] is None),
                "n_duplicate": sum(1 for x in rows if x.get("duplicate_of")),
                # Exact execution is the gate for training, so it is reported as a
                # first-class rate: a low value means most of the sampling budget was
                # spent on plans the decoder had to rewrite.
                "n_exact": sum(1 for x in rows if x.get("exact")),
                "exact_rate": ((sum(1 for x in rows if x.get("exact")) / len(rows))
                               if rows else None),
                "n_beats_parent": sum(
                    1 for x in rows
                    if x["mode"] != PREFIX_ROLLOUT and x.get("exact")
                    and x.get("parent_J") is not None
                    and x.get("J") is not None
                    and float(x["J"]) < float(x["parent_J"])),
                "arm": mode_info.get("arm"),
                "positions_picked": mode_info.get("positions_picked"),
                "n_new_routes": new_routes,
                "n_dropped_closures": int(self._closure_dropped),
                "backtracks": sum(1 for x in rows if any(
                    (s or {}).get("step") == "backtrack"
                    for s in ((x.get("compose") or {}).get("stages") or []))),
                "round_median_completed": (float(np.median([x["J"] for x in ok]))
                                           if ok else None),
                "incumbent": self.ledger.best_J,
                "improved": bool(settled["improved"]),
                "records": settled["records"],
                "new_junctions": junctions(self.view, "new", size=1).total,
                "replay_problems": sum(0 if x.get("replay_ok") else 1 for x in rows)}

    def _print_round_v2(self, rec: dict) -> None:
        m = rec["metrics"]
        star = "*" if m["improved"] else " "
        reuse = ""
        if self.replay_backend == REPLAY_TREE:
            reuse = (f"｜ 复用 {m.get('n_reuse_verified', 0)}/{m.get('n_reuse', 0)}"
                     f"(跨前缀 {m.get('n_reuse_cross', 0)}) 最优 "
                     f"{m.get('replay_best') if m.get('replay_best') is not None else '-'}")
        intent = ""
        seg = ""
        if m.get("n_recombine"):
            seg = (f"｜ 重组 {m.get('recombine_exact', 0)}/{m.get('n_recombine', 0)} 最优 "
                   f"{m.get('recombine_best') if m.get('recombine_best') is not None else '-'}"
                   f" 决策 {m.get('recombine_decisions', 0)}")
        if self.intention_on:
            f = m.get("intention") or {}
            if f.get("applied"):
                intent = (f"｜ 意图 {f.get('n_relations')}条 G{f.get('guided')}/"
                          f"O{f.get('open')} 兑现 {f.get('fulfilled')}/"
                          f"{f.get('applicable')} Δ{(f.get('delta') or 0.0):+.3f} "
                          f"z{(f.get('z') or 0.0):+.3f}")
            else:
                intent = f"｜ 意图 abstain（{f.get('reason') or '-'}）"
        if "dispatch" in m:
            d = m["dispatch"]
            intent = (f"｜ 资源决策 {d['exact_attempts']}/{d['attempts']} 精确完工，"
                      f"同态胜出 {d['local_wins']}，条件 {d['patterns']} 种")
        if "system" in m:
            system = m["system"]
            intent = (f"｜ 初态 {system['root_slots']} 条 / 历史续排 {system['repair_slots']} 条，"
                      f"自选案例对照 {system.get('agent_case_pairs', 0)} 组，"
                      f"同态异分叉 {system['distinct_branch_groups']}/{system['replay_groups']} 组，"
                      f"状态续写 {system['segments']} 段，"
                      f"最长复用前缀 {system['max_reused_prefix']} 步")
        thought = ""
        if "dispatch" not in m and "system" not in m:
            record = m.get("thought") or {}
            label = record.get("thought_id") or ("意图臂" if self.intention_on else "无有效判断")
            evidence = record.get("evidence") or []
            thought = f"｜ {label} 读了 {len(evidence)} 份({','.join(evidence) or '-'}) "
        print(f"[r{rec['round']:02d}/{self.cfg.rounds}]{star} 本轮最低 "
              f"{m['round_best'] if m['round_best'] is not None else 'NA'}"
              f"（{m['round_best_lane'] or '-'}, {m['round_best_draw'] or '-'}）｜ "
              f"{rec['incumbent_before']} → {rec['incumbent_after']} ｜ "
              f"G{m['n_generate']}/C{m['n_compose']} 生成 {m['generate_best']} 组合 "
              f"{m['compose_best']} 新路线 {m['n_new_routes']}{reuse}{seg}{intent} ｜ "
              f"{m.get('arm') or '-'} 精确 {m.get('n_exact', 0)}/{m.get('n_plans', 0)} "
              f"超父 {m.get('n_beats_parent', 0)} ｜ 完工 "
              f"{m['n_completed']}/{m['n_plans']} 重复 {m['n_duplicate']} "
              f"{thought}｜ {rec['seconds']}s",
              flush=True)

    # ------------------------------------------------------------------- update
    def _distill_replayed_edits(self, r: int) -> dict:
        if not hasattr(self.policy, "masked_distributions"):
            return {"updated": False, "reason": "policy cannot score masked edit pairs"}
        pending = self._edit_replay.pending(limit=4)
        if not pending:
            return {"updated": False, "reason": "no new verified edit pair"}

        from rss.distill.edit_preferences import PreferenceExample, preference_step

        examples = []
        for key, pair in pending:
            state = State(**pair["state"])
            window = len(pair["negative"]) if self.cfg.edit_window > 0 else 0
            budget = (window if window else remaining_bound(self.net, state.marking))
            spec = self._anchor_spec(
                f"edit@{len(pair['prefix'])}", pair["prefix"], state, budget, "edit replay",
                extra={"J": pair["parent_J"], "window": window})
            # The pair shares one prompt and physical mask. Outcomes and alternative
            # continuations only appear as targets, never as prompt evidence.
            (ids, _), _guided = self.encode_replay_anchor_prompts(spec, "", "")
            allowed = self._grammar(state.marking, physical=True)
            examples.append(PreferenceExample(ids, pair["positive"], pair["negative"],
                                               allowed, pair["parent_J"] - pair["edited_J"]))
        t_update = time.perf_counter()
        stats = preference_step(
            self.policy, examples, self.net.n_t, label_ids=self.labels,
            lr=float(self.cfg.lr) * 0.25, temperature=float(self.cfg.temperature),
            target_kl_per_token=float(self.cfg.target_kl_per_token))
        stats["seconds"] = round(time.perf_counter() - t_update, 3)
        stats["pair_ids"] = [key for key, _ in pending]
        self._edit_replay.mark_attempted(stats["pair_ids"], r, bool(stats.get("updated")))
        return stats

    def _dispatch_choice_sample(self, draw: dict, policy_version: str) -> Optional[dict]:
        """Recover the sampled choice made before an exact, self-generated suffix."""
        anchor = draw.get("anchor") or {}
        decision = anchor.get("dispatch") or {}
        plan = draw.get("plan") or []
        baseline, score = draw.get("parent_J"), draw.get("J")
        if (not draw.get("exact") or not draw.get("replay_ok") or not draw.get("rss_proposed")
                or draw.get("terminal") != "completed" or draw.get("policy_id") != policy_version
                or plan != draw.get("actual") or draw.get("moved") or draw.get("inserted")
                or baseline is None or not math.isfinite(baseline)
                or score is None or not math.isfinite(score)):
            return None
        cut = decision.get("cut")
        actions = decision.get("actions") or []
        action = decision.get("action")
        state_key = decision.get("state_key")
        if (not isinstance(cut, int) or not 0 <= cut < len(plan)
                or not state_key or action != plan[cut] or action not in actions
                or list(anchor.get("prefix") or []) != plan[:cut + 1]):
            return None
        recorded = self.store.con.execute(
            "select prompt_sha, label, menu_size, logq from choice_step "
            "where draw_id=? and step=0", (str(draw["draw_id"]),)).fetchone()
        if recorded is None:
            return None
        sha, label, menu, logq = recorded
        idx = actions.index(action)
        ids = self.store.prompt_ids(sha)
        if (not ids or not 2 <= menu <= self.net.n_t or menu != len(actions)
                or label != int(self.labels[idx]) or not math.isfinite(logq)):
            return None
        return {"draw_id": f"{draw['draw_id']}#dispatch", "unit": draw["draw_id"],
                "prompt_ids": ids, "label_ids": [int(label)], "plan": [idx],
                "temperature": draw["temperature"], "logq_old": float(logq),
                "J": score, "parent_J": baseline, "outcome": "completed", "repairs": 0,
                "allowed": _MenuMask(menu), "token_mask": [1.0],
                "training_protocol": "dispatch_choice",
                "update_key": (int(draw["round"]), f"dispatch:{state_key}:{baseline}",
                               policy_version, float(draw["temperature"]), "anchor_suffix")}

    def _update_block(self, r: int) -> Optional[dict]:
        """One on-policy update over the exact draws of the last ``update_every`` rounds.

        Two filters decide what can be learned from, and both are on explicit fields:

        * ``exact`` -- the plan the model wrote is the plan that ran.  A repaired or
          reordered plan earned its makespan from the decoder's fallback, so its advantage
          would be credited to tokens that were overwritten.
        * ``parent_J`` -- an anchored draw is scored against the schedule it rewrites, not
          against its siblings.  Whole-plan draws have no parent and keep the group form.
        """
        every = max(1, int(self.cfg.update_every))
        lo = max(1, r - every + 1)
        draws = self.store.draws(upto=r, since=lo)
        gen = [d for d in draws
               if d.get("training_protocol") in (PLAN_TOKENS, "anchor_suffix",
                                                 SEGMENT_CHOICES, SYSTEM_TOKENS)]
        inexact = [d["draw_id"] for d in gen if not d.get("exact")]
        groups: Dict[tuple, List[dict]] = {}
        skipped: List[dict] = []
        dispatch_choices: Dict[str, dict] = {}
        system_rows: List[dict] = []
        system_masks = {}
        record_gains = {
            draw: (old, new) for draw, old, new in self.store.con.execute(
                "select draw_id,old_J,new_J from record where round_id between ? and ? "
                "and old_J is not null and new_J<old_J and replay_ok=1", (lo, r))
        }
        record_credit = {}
        fresh_thresholds = {}
        policy_version = self.policy.version
        for d in gen:
            if not d.get("exact"):
                continue
            if d.get("training_protocol") == SYSTEM_TOKENS:
                segments = system_samples(self, d, policy_version, system_masks)
                if segments and d["anchor"]["system"].get("root"):
                    rr = int(d["round"])
                    system = d["anchor"]["system"]
                    reference = system.get("fresh_references")
                    if reference is None:
                        # A resumed update block can include draws from an older checkpoint.
                        if rr not in fresh_thresholds:
                            fresh_thresholds[rr] = fresh_references(self.store.con, rr)
                        reference = fresh_thresholds[rr]
                    # The existing key includes round, behaviour version and temperature.
                    # A legacy draw without an identifiable cohort can only compare to history.
                    cohort = (system.get("wave"), system.get("start_group"))
                    if None in cohort:
                        cohort = ("unpaired", d["draw_id"])
                    for segment in segments:
                        segment["fresh_reference"] = reference["training"]
                        segment["update_key"] += (cohort,)
                if segments and d["draw_id"] in record_gains:
                    old, new = record_gains[d["draw_id"]]
                    if new == d["J"]:
                        gain = (old - new) / max(1.0, abs(old))
                        for segment in segments:
                            segment["record_advantage"] = gain
                        record_credit[d["draw_id"]] = dict(previous=old, makespan=new, advantage=gain)
                if not segments:
                    skipped.append({"reason": "incomplete system rollout behaviour",
                                    "draw": d["draw_id"]})
                system_rows.extend(segments)
                continue
            if d.get("lane") == "dispatch":
                choice = self._dispatch_choice_sample(d, policy_version)
                anchor = d.get("anchor") or {}
                continuation = d["plan"][len(anchor.get("prefix") or []):]
                labels = d.get("label_ids") or []
                if (choice is None
                        or (continuation and (not d.get("prompt_ids")
                                              or d.get("logq") is None
                                              or not math.isfinite(d["logq"])))
                        or any(not 0 <= t < self.net.n_t for t in continuation)
                        or [int(self.labels[t]) for t in continuation] != labels):
                    skipped.append({"reason": "incomplete dispatch decision or suffix record",
                                    "draw": d["draw_id"]})
                    continue
                dispatch_choices[d["draw_id"]] = choice
                groups.setdefault(choice["update_key"], []).append(d)
                continue
            if d.get("training_protocol") == SEGMENT_CHOICES:
                # One row per menu choice, built by ``_recombine_samples``; the draw row
                # has no plan-token prompt to score.
                continue
            if (d["J"] is None or not math.isfinite(d["J"]) or not d.get("replay_ok")
                    or not d.get("prompt_ids") or not d.get("label_ids")
                    or d.get("logq") is None or not math.isfinite(d["logq"])):
                skipped.append({"reason": "incomplete reward or token record",
                                "draw": d["draw_id"]})
                continue
            suffix = d["training_protocol"] == "anchor_suffix"
            anchor = d.get("anchor")
            if (suffix and d.get("lcp") is not None and d.get("label_ids")
                    and int(d["lcp"]) >= len(d["label_ids"])):
                # The generated window reproduces the parent's own continuation exactly.
                # It decides nothing and it is never an improvement; it is also the move
                # the old objective rewarded when every candidate lost.
                skipped.append({"reason": "exact copy of the parent",
                                "draw": d["draw_id"]})
                continue
            if suffix and not anchor:
                skipped.append({"reason": "anchored draw has no continuation context",
                                "draw": d["draw_id"]})
                continue
            if suffix and (d.get("parent_J") is None or not math.isfinite(d["parent_J"])):
                skipped.append({"reason": "anchored draw has no finite parent makespan",
                                "draw": d["draw_id"]})
                continue
            if suffix:
                # One group per (round, parent).  ``group_id`` (guided/open) is deliberately
                # NOT in the key: it is the paired sub-contrast the intention layer measures
                # on, and leaving it in the key split the pair into two groups of one, which
                # the block then dropped as singletons -- the anchored channel trained on
                # 11 rows or none.  The parent baseline is what the advantage is about, and
                # it is the same parent for both halves.
                key = (int(d["round"]),
                       str(d.get("parent_draw") or d.get("anchor_label") or ""),
                       str(d.get("policy_id") or ""), float(d.get("temperature") or 0.0),
                       "anchor_suffix")
            else:
                # Whole-plan draws have no parent, so they need a group of at least two to
                # have any advantage at all.  Keying on the prompt sha (guided and open use
                # different prompts) made every round two singletons, which is why the only
                # channel that can invent a new order never received a gradient.
                key = (int(d["round"]), str(d.get("policy_id") or ""),
                       float(d.get("temperature") or 0.0), "plan_tokens")
            groups.setdefault(key, []).append(d)
        samples: List[dict] = []
        singles = 0
        masks: Dict[tuple, object] = {}

        def grammar_for(d: dict):
            # The suffix grammar is a function of the timed state the prefix reaches, so
            # it is cached per marking: two rows at the same state share one closure, which
            # lets them batch together instead of one forward pass per row.
            key = tuple(int(x) for x in (d.get("anchor") or {}).get("marking") or [])
            if key not in masks:
                masks[key] = self._grammar(key) if key else self.allowed
            return masks[key]

        for key, members in sorted(groups.items()):
            suffix = key[-1] == "anchor_suffix"
            # An anchored singleton still has a measured baseline. A parentless plan
            # needs at least one peer to compute its relative advantage.
            if not suffix and len(members) < 2:
                singles += 1
                continue
            if suffix:
                parents = [m.get("parent_J") for m in members]
                if any(p != parents[0] for p in parents):
                    skipped.append({"group": key,
                                    "reason": "anchored group does not share one parent",
                                    "members": len(members),
                                    "parents": [p for p in parents][:4]})
                    continue
            samples.extend({**m, "repairs": int(m.get("inserted") or 0),
                            "logq_old": m["logq"],
                            "parent_J": m.get("parent_J"),
                            "allowed": grammar_for(m) if suffix else None,
                            # Dispatch executed its changed decision before this suffix;
                            # a copied-looking suffix is still a sample at the new state.
                            "token_mask": (None if m.get("lane") == "dispatch"
                                           else m.get("token_mask")),
                            "update_key": key}
                           for m in members if m.get("label_ids"))
        focus_stats = {}
        if self._system is not None:
            focus_stats.update(apply_feasibility_credit(self, gen, system_rows, policy_version, lo, r))
        deferred = {}
        retried_fresh_credit = []
        if self._system is not None:
            # Keep the selected menu and both outcomes observable. Only executed
            # scheduling decisions may enter this path's optimizer batch.
            focus_stats["start_audit"] = start_choice_audit(self, gen, policy_version)
            previous = self.store.con.execute(
                "select stats_json from block where block_id=? and status='skipped'", (r // every - 1,)
            ).fetchone()
            prior = json.loads(previous[0]) if previous else {}
            if prior.get("policy_version") == policy_version:
                pending = prior.get("deferred_records") or {}
                if pending:
                    prior_fresh = {entry["draw"]: entry for entry in prior.get("fresh_credit", ())}
                    for draw in self.store.draws(since=max(1,lo-every), upto=lo-1):
                        key = draw["draw_id"]
                        if key not in pending:
                            continue
                        parts = system_samples(self, draw, policy_version, system_masks)
                        for part in parts:
                            part.update(record_advantage=pending[key]["advantage"],
                                        update_key=("deferred_record", key))
                        if parts:
                            deferred[key] = pending[key]
                            if key in prior_fresh:
                                retried_fresh_credit.append(dict(prior_fresh[key], record_override=True,
                                                                 record_retry=True, advantage=parts[0]["record_advantage"]))
                            samples.extend(parts)
            focus_stats["record_retry"] = list(deferred)
        samples.extend(dispatch_choices.values())
        samples.extend(system_rows)
        samples.extend(self._recombine_samples(gen))
        positives = len({s.get("unit") or s["draw_id"] for s in samples
                        if s.get("parent_J") is not None and s.get("J") is not None
                        and float(s["J"]) < float(s["parent_J"]) - 1e-9})
        system_groups = {}
        for row in system_rows:
            system_groups.setdefault(row["update_key"], set()).add(row["unit"])
        stats = {"block": int(r // every), "rounds": list(range(lo, r + 1)),
                 "policy_version": policy_version, "slots_total": len(draws),
                 "generated": len(gen), "inexact": len(inexact),
                 "exact_rate": (sum(1 for d in gen if d.get("exact")) / len(gen)
                                if gen else None),
                 "anchor_suffix_rows": sum(d["training_protocol"] == "anchor_suffix"
                                           for d in gen),
                 "anchor_suffix_samples": sum(s["training_protocol"] == "anchor_suffix"
                                              for s in samples),
                 "dispatch_proposals": len(dispatch_choices),
                 "system_proposals": len({row["unit"] for row in system_rows}),
                 "system_segments": len(system_rows),
                 "system_pg_segments_selected": len(system_rows),
                 "system_record_credit": record_credit,
                 "composed": sum(1 for d in draws
                                 if d.get("training_protocol") == SEGMENT_REFS),
                 "recombine_rows": sum(d.get("training_protocol") == SEGMENT_CHOICES
                                       for d in gen),
                 "recombine_samples": sum(s["training_protocol"] == SEGMENT_CHOICES
                                          for s in samples),
                 "group_sizes": sorted({len(m) for m in groups.values()}
                                       | {len(units) for units in system_groups.values()}),
                 "groups": len(groups) + len(system_groups), "singletons": singles,
                 "skipped": skipped,
                 "positives": int(positives),
                 "with_parent": sum(1 for s in samples if s.get("parent_J") is not None),
                 "masked_tokens": sum(sum(1 for w in (s.get("token_mask") or []) if w == 0)
                                      for s in samples),
                 **focus_stats}
        if not samples:
            stats.update(updated=False, samples=0,
                         reason="no exact training draw with a parent or peer comparison")
            self.block_log.append(stats)
            return stats
        block = build_plan_block(samples, self.sigma, group_key=lambda s: s["update_key"],
                                 variant="v2", fail_scale=float(self.cfg.fail_scale))
        focus_stats["fresh_credit"] = block.fresh_credit + retried_fresh_credit
        main = str(self.cfg.update_mode) == "pg"
        kl_coef = float(self.cfg.kl_coef or 0.0)
        kl_mode = str(self.cfg.kl_mode)
        if not hasattr(self.policy, "reference_schedule_tokens"):
            # The CPU mechanics policy has no frozen anchor; a KL term against itself
            # would be silently zero, so it is removed and the fact is recorded.
            stats["kl_disabled"] = "policy has no frozen reference"
            kl_coef = 0.0
        ref = None
        if kl_coef and kl_mode in ("sample_corrected", "on_policy"):
            _release_cuda()
            # Preserve the exact row order and selection used by plan_block_step.
            scored = [row for row in block.rows if row.J is not None or row.feasibility_credit is not None]
            ref = reference_plan_logps(self.policy, scored, self.allowed, self.net.n_t,
                                       batch_size=max(1, min(int(self.cfg.micro_batch), 8)),
                                       label_ids=self.labels, return_tokens=(kl_mode == "on_policy"))
        _release_cuda()
        t0 = time.time()

        def _step(batch: int) -> dict:
            return plan_block_step(self.policy, block, self.allowed, self.net.n_t,
                                   clip=self.cfg.clip, kl_coef=kl_coef,
                                   batch_size=batch, lr=self.cfg.lr,
                                   label_ids=self.labels, kl_mode=kl_mode,
                                   ref_logq=ref, kl_seed=int(self.cfg.seed or 0) + int(r),
                                   denom_mode=str(self.cfg.denom_mode),
                                   update_mode=str(self.cfg.update_mode),
                                   target_kl_per_token=(float(self.cfg.target_kl_per_token)
                                                        if main else None),
                                   max_shrinks=int(self.cfg.max_shrinks),
                                   record_backtracks=2 if record_credit or deferred else 0)

        batch = max(1, int(self.cfg.micro_batch))
        fallback = 0
        try:
            out = _step(batch)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            # A smaller batch changes only the accumulation order, not the objective, and the
            # fallback is recorded rather than hidden: a block that needed it is not the same
            # block as one that did not, and a reader has to be able to see which one ran.
            _release_cuda()
            fallback = max(1, batch // 4)
            out = _step(fallback)
            out["batch_fallback"] = int(fallback)
        _release_cuda()
        out["seconds"] = round(time.time() - t0, 2)
        out.update({k: stats[k] for k in ("block", "rounds", "slots_total", "generated",
                                          "composed", "group_sizes", "groups",
                                          "singletons", "skipped", "policy_version",
                                          "anchor_suffix_rows", "anchor_suffix_samples",
                                          "dispatch_proposals",
                                          "system_proposals", "system_segments",
                                          "system_pg_segments_selected", "system_record_credit",
                                          "recombine_rows", "recombine_samples",
                                          "positives")})
        out.update(focus_stats)
        if not out.get("updated") and str(out.get("reason", "")).startswith("every step exceeded"):
            out["deferred_records"] = record_credit
        out["policy_version_after"] = self.policy.version
        out["next_block_first_version"] = (self.policy.version if r < int(self.cfg.rounds)
                                           else "none (last block of this run)")
        self.block_log.append(out)
        return out

    # ------------------------------------------------------------------- reports
    def summary(self) -> dict:
        """The arm is part of the result: two runs are comparable only if it matches."""
        out = super().summary()
        out.update(search_policy=self.cfg.search_policy, replay=self.replay_backend,
                   rss_best_J=self.ledger.best_J,
                   rss_best_source=str(self.ledger.best_source or ""),
                   seed_best_J=self.ledger.seed_best_J,
                   seed_best_source=str(self.ledger.seed_best_source or ""),
                   model_best_J=self.ledger.rss_best_J,
                   model_best_round=self.ledger.rss_best_round,
                   saturation=self.saturation.report(),
                   slots=dict(getattr(self, "_slot_note", {}) or {}),
                   rule_seed=dict(getattr(self, "_rule_seed", {}) or {}),
                   anchor_mode=str(self.cfg.anchor_mode),
                   slot_budget=dict(self._slot_budget),
                   position_bandit=self.bandit.state(),
                   edit_memory=self.edits.state(),
                   budget_adapter=self.budget.state(),
                   last_meta=dict(self._meta_round),
                   archive_best_J=min((route.J for route in self.view.routes.values()),
                                      default=None),
                   replay_templates=len(self.replay_rows),
                   replay_verified=sum(1 for x in self.replay_rows if x["verified"]),
                   replay_stats=(dict(self._replay.stats) if self._replay else {}),
                   intention=self.cfg.intention,
                   intention_stats={
                       "guided_slots": int(self.cfg.guided_slots),
                       "relation_budget": int(self.cfg.relation_budget),
                       "candidate_sets": int(self.cfg.candidate_sets),
                       "fb_window": int(self.cfg.fb_window),
                       "fb_prior": float(self.cfg.fb_prior),
                       "subgroup_size": int(self.cfg.subgroup_size),
                       "epsilon": float(self.cfg.intention_epsilon),
                       "relations_seen": len(self.posterior.rows()),
                        "anchored_states": len(self.anchored_posteriors),
                        "tested_anchor_sets": sum(len(p.rows())
                                                  for p in self.anchored_posteriors.values()),
                       "last_round": self.intention_round},
                   recombine=(self._recombine_stats() if self.cfg.search_policy == "legacy" else {}))
        return out

    def _recombine_stats(self) -> dict:
        """What the recombination channel actually did, including where its menus pointed."""
        draws = [d for d in self.store.draws() if d.get("lane") == RECOMBINE]
        steps = list(self.store.con.execute(
            "select count(*), avg(s.menu_size), count(distinct s.draw_id) from choice_step s "
            "join draw d on d.draw_id=s.draw_id where d.lane=?", (RECOMBINE,)))
        chosen = [d for d in draws if d.get("J") is not None]
        best = min(chosen, key=lambda d: d["J"], default=None)
        buckets = {"head": 0, "middle": 0, "tail": 0}
        for d in chosen:
            p = d.get("position")
            if p is None:
                continue
            frac = float(p) / max(1, int(self.net.H))
            buckets["head" if frac < 0.34 else ("middle" if frac < 0.67 else "tail")] += 1
        return {"mode": str(getattr(self.cfg, "recombine", "off")),
                "proposals": len(draws),
                "exact": sum(1 for d in draws if d.get("exact")),
                "with_J": len(chosen),
                "best_J": (float(best["J"]) if best else None),
                "best_draw": (best["draw_id"] if best else ""),
                "best_position": (best.get("position") if best else None),
                "menu_steps": int(steps[0][0] or 0),
                "menu_size_mean": (float(steps[0][1]) if steps[0][1] is not None else None),
                "proposals_with_menu": int(steps[0][2] or 0),
                "junction_band": buckets,
                "pivot_fraction": float(getattr(self.cfg, "pivot_fraction", 0.0))}

    def write_reports(self, *, posthoc: bool = False) -> None:
        from rss.report.report import write_agent_report_v2
        try:
            write_agent_report_v2(self, posthoc=posthoc)
        except Exception as exc:
            with open(os.path.join(self.cfg.out_dir, "report_error.txt"), "w") as f:
                f.write(repr(exc) + "\n")


def _short_fb(fb: dict) -> dict:
    keys = ("round", "query", "completed", "duplicates", "round_best",
            "round_best_source", "round_best_kind", "failures", "new_junctions")
    return {k: fb.get(k) for k in keys if fb.get(k) is not None}


def write_offline_pass(runner) -> dict:
    """Post-run, read-only measurement: what the observed history could have produced.

    It runs after every round is committed, so no online decision can depend on it.  This is
    what the v1 loop computed inside ``round_once``.
    """
    rows = list(runner.store.con.execute(
        "select round_id, draw_id, witness_json, rss_proposed from draw where replay_ok=1 and "
        "terminal='completed' and J is not null order by round_id, slot"))
    graph = ObservedGraph(runner._roll().pn)
    out: List[dict] = []
    best_agent = None
    by_round: Dict[int, List] = {}
    for rr, tid, payload, proposed in rows:
        by_round.setdefault(int(rr), []).append((tid, payload, bool(proposed)))
    for rr in sorted(by_round):
        for tid, payload, proposed in by_round[rr]:
            w = json.loads(payload)
            graph.add(type("T", (), {"trace_id": tid, "J": w.get("J"),
                                     "outcome": w.get("outcome"),
                                     "actions": w["actions"], "deltas": w["deltas"],
                                     "states": w["states"], "rs": w["rs"]})())
            if w.get("J") is not None and proposed:
                best_agent = w["J"] if best_agent is None else min(best_agent, w["J"])
        shortest = graph.solve()
        out.append({"round": rr, "agent_best": best_agent,
                    "observed_graph_best": (shortest["J"] if shortest else None),
                    "gap": ((best_agent - shortest["J"]) if shortest and best_agent
                            is not None else None),
                    "note": "offline only; produced after the run, never read online"})
    path = os.path.join(runner.cfg.out_dir, "offline_observed_best_by_round.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row) + "\n")
    runner.offline_rows = out
    return {"rounds": len(out),
            "observed_best": (out[-1]["observed_graph_best"] if out else None),
            "agent_best": (out[-1]["agent_best"] if out else None)}
