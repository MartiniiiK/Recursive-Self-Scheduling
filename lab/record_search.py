"""``record_search``: the production profile that delivers one replayable record schedule.

The question this loop answers is not "does the distribution move" but "which schedule is
the deliverable, when was it found, and does it replay".  It therefore differs from the
earlier micro-round loop in three places, and only three:

1. **Guided proposals use agent-selected graph evidence and a witness pair.** Two
   completed routes with a stated difference (``lab.witness``/``lab.evidence``), including a
   window around the steps that actually differ, never a fixed "first ten labels".
2. **The judgement is chosen, and remembered.**  A small set of drafts with resolvable
   operands is scored by the model, combined with a cross-round table of what each predicate
   predicted and what happened, and one option is sampled (``lab.hypothesis``).  The
   learning signal is that table; the 4B model's plan loss is untouched.
3. **Every candidate is replayed by the production verifier before it can enter the
   ledger.**  ``lab.exec.verify_trace`` re-runs ``core.PN`` from the initial marking, and
   ``lab.ledger.InstanceLedger`` accepts only a strict improvement, so "the record" is a
   checked object rather than the smallest number seen in a log.

Budget, tolerances and the round structure are fixed in advance: 48 rounds x 16 plans, 8
guided + 8 open, one feedback publication per round, a plan-only GRPO block every 8 rounds.
Nothing stops early and nothing is retried with another seed.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .evidence import EvidencePacket, build_round_evidence
from .exec import Trace, verify_trace
from .full_schedule import Net, as_trace, build_index, decode
from .hypothesis import (Hypothesis, HypothesisDraft, HypothesisSelector,
                         bounded_utility, claim_allowed, claim_from_tokens,
                         drafts_from_evidence, evaluate_relation, round_weak_feedback)
from .ledger import InstanceLedger
from .observed_graph import ObservedGraph
from .schedule_grpo import build_plan_block, plan_block_step
from .witness import WitnessIndex, WitnessTrace


@dataclass
class RecordConfig:
    instance: str
    rounds: int = 48
    plans_per_round: int = 16
    guided_plans: int = 8
    publish_every: int = 1
    update_every: int = 8
    temperature: float = 0.9
    lr: float = 2e-4
    sft_lr: float = 2e-4
    clip: float = 0.2
    kl_coef: float = 0.02
    micro_batch: int = 16
    seed: Optional[int] = None
    init_ckpt: str = ""
    out_dir: str = ""
    resume: bool = False
    bootstrap_pool: int = 0
    bootstrap_keep: int = 64
    bootstrap_epochs: int = 10
    #: fraction of the distinct admissible orders kept; 1.0 keeps them all
    bootstrap_fraction: float = 0.5
    #: write the adapter produced by the bootstrap SFT to this path; used to
    #: chain several instances into one starting adapter
    save_bootstrap: str = ""
    register_seed_library: str = "runs/full/seed_library.json"
    #: Verified traces to register as round-zero witnesses before the pool is drawn.  Each is
    #: replayed from the initial marking and must reproduce the makespan it claims; a composed
    #: route found by the observed graph is exactly such a witness.
    register_traces: List[str] = field(default_factory=list)
    model: str = "/home/kyle/models/Qwen3-4B-Instruct-2507"
    token_budget: int = 2600
    #: Whether to write the per-block LoRA adapters.  Each is ~66 MB and none of them is
    #: needed to read, verify or reproduce a reported number: the ledger, the draws, the
    #: prompts and the delivered routes are all in the store.  ``never`` is the default so a
    #: 48-round run costs a few MB instead of 400.
    save_adapters: str = "never"                  # never | best | always
    tau: Optional[float] = None
    profiles: str = "record_search"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _rng(seed: int, *parts) -> np.random.Generator:
    key = "|".join(str(x) for x in (seed,) + parts).encode()
    return np.random.default_rng(abs(hash(key)) % (2 ** 63))


class Store:
    """Append-only record of the run, one transaction per round.

    Everything the report shows is rebuilt from these tables, so a claim in ``report.md`` can
    always be traced to a committed row.  ``prompt`` is content-addressed: 768 draws share a
    handful of contexts, and the text that produced a draw must be recoverable exactly.
    """

    TABLES = """
    create table if not exists run(
        run_id text primary key, instance text, config_json text, seed integer,
        started real, init_ckpt text, init_sha text, fingerprint text);
    create table if not exists prompt(
        sha text primary key, kind text, text text, n_tokens integer, ids_json text);
    create table if not exists round(
        round_id integer primary key, published_through integer,
        evidence_json text, claim_json text, selector_json text, metrics_json text,
        incumbent_before real, incumbent_after real, seconds real,
        update_json text, created real);
    create table if not exists draw(
        round_id integer, slot integer, draw_id text, lane text, policy_id text,
        hyp_id text, evidence_id text, context_sha text, origin_reason text,
        plan_json text, actual_json text, witness_json text, terminal text,
        replay_ok integer, J real, moved integer, inserted integer, logq real,
        relation_json text, duplicate_of text, label_json text,
        primary key (round_id, slot));
    create table if not exists record(
        seq integer primary key autoincrement, round_id integer, slot integer,
        draw_id text, old_J real, new_J real, prev_record text, source text,
        actions_json text, replay_ok integer, evidence_id text, hyp_id text,
        created real);
    create table if not exists proposal_decision(
        draw_id text primary key, round_id integer, slot integer, mode text,
        mode_prompt_sha text, mode_options_json text, mode_choice integer,
        mode_forced text, pointer_json text, segments_json text,
        prompt_shas_json text, training_protocol text, group_id text, created real);
    create table if not exists route(
        route_id text primary key, instance text, draw_id text, round_id integer,
        slot integer, origin text, J real, actions_json text, deltas_json text,
        parents_json text, sources_json text, created real);
    create table if not exists block(
        block_id integer primary key, status text, rounds_json text,
        policy_version text, stats_json text, started real, finished real);
    """

    #: Columns added after the first schema; ``draw`` predates the two-mode profile.
    DRAW_EXTRA = (("training_protocol", "text"), ("group_id", "text"))

    def __init__(self, path: str, create: bool = True,
                 cfg_temperature: float = 0.9) -> None:
        self.path = path
        self.cfg_temperature = float(cfg_temperature)
        self.con = sqlite3.connect(path)
        self.con.execute("pragma journal_mode=wal")
        if create:
            self.con.executescript(self.TABLES)
            self._migrate()
            self.con.commit()

    def _migrate(self) -> None:
        """Add columns that post-date an existing database, without touching its rows."""
        have = {row[1] for row in self.con.execute("pragma table_info(draw)")}
        for name, kind in self.DRAW_EXTRA:
            if name not in have:
                self.con.execute(f"alter table draw add column {name} {kind}")

    # ------------------------------------------------------------------ prompts
    def put_prompt(self, kind: str, text: str, n_tokens: int,
                   ids: Optional[Sequence[int]] = None) -> str:
        """Store the text and the exact token ids, so training can rebuild the prompt."""
        sha = _sha(kind + "\x00" + text)
        self.con.execute("insert or replace into prompt(sha, kind, text, n_tokens, ids_json) "
                         "values (?,?,?,?,?)",
                         (sha, kind, text, int(n_tokens),
                          json.dumps([int(x) for x in ids]) if ids else None))
        return sha

    def prompt_ids(self, sha: str) -> List[int]:
        row = self.con.execute("select ids_json from prompt where sha = ?",
                              (sha,)).fetchone()
        if row is None or row[0] is None:
            return []
        return [int(x) for x in json.loads(row[0])]

    def prompt_text(self, sha: str) -> str:
        row = self.con.execute("select text from prompt where sha = ?", (sha,)).fetchone()
        return "" if row is None else str(row[0])

    # -------------------------------------------------------------------- reads
    def last_round(self) -> int:
        row = self.con.execute("select max(round_id) from round").fetchone()
        return int(row[0]) if row and row[0] is not None else 0

    def rounds(self) -> List[dict]:
        out = []
        for r in self.con.execute("select round_id, published_through, evidence_json, "
                                  "claim_json, selector_json, metrics_json, "
                                  "incumbent_before, incumbent_after, seconds, update_json "
                                  "from round order by round_id"):
            out.append({"round": r[0], "published_through": r[1],
                        "evidence": json.loads(r[2]) if r[2] else None,
                        "claim": json.loads(r[3]) if r[3] else None,
                        "selector": json.loads(r[4]) if r[4] else None,
                        "metrics": json.loads(r[5]) if r[5] else None,
                        "incumbent_before": r[6], "incumbent_after": r[7],
                        "seconds": r[8],
                        "update": json.loads(r[9]) if r[9] else None})
        return out

    def draws(self, upto: Optional[int] = None) -> List[dict]:
        q = ("select round_id, slot, draw_id, lane, policy_id, hyp_id, evidence_id, "
             "context_sha, origin_reason, plan_json, actual_json, witness_json, terminal, "
             "replay_ok, J, moved, inserted, logq, relation_json, duplicate_of, label_json, "
             "training_protocol, group_id from draw")
        args: Tuple = ()
        if upto is not None:
            q += " where round_id <= ?"
            args = (int(upto),)
        q += " order by round_id, slot"
        out = []
        for r in self.con.execute(q, args):
            out.append({"round": r[0], "slot": r[1], "draw_id": r[2], "lane": r[3],
                        "policy_id": r[4], "hyp_id": r[5], "evidence_id": r[6],
                        "context_sha": r[7], "origin_reason": r[8],
                        "plan": json.loads(r[9]) if r[9] else [],
                        "actual": json.loads(r[10]) if r[10] else [],
                        "witness": json.loads(r[11]) if r[11] else None,
                        "terminal": r[12], "replay_ok": bool(r[13]), "J": r[14],
                        "moved": r[15], "inserted": r[16], "logq": r[17],
                        "relation": json.loads(r[18]) if r[18] else None,
                        "duplicate_of": r[19],
                        "label_ids": [int(x) for x in json.loads(r[20])] if r[20] else [],
                        "training_protocol": r[21], "group_id": r[22],
                        "logq_old": r[17],
                        "prompt_ids": self.prompt_ids(r[7]),
                        "temperature": self.cfg_temperature})
        return out

    def records(self) -> List[dict]:
        out = []
        for r in self.con.execute("select seq, round_id, slot, draw_id, old_J, new_J, "
                                  "prev_record, source, actions_json, replay_ok, "
                                  "evidence_id, hyp_id from record order by seq"):
            out.append({"seq": r[0], "round": r[1], "slot": r[2], "draw_id": r[3],
                        "old_J": r[4], "new_J": r[5], "prev_record": r[6],
                        "source": r[7], "actions": json.loads(r[8]) if r[8] else [],
                        "replay_ok": bool(r[9]), "evidence_id": r[10], "hyp_id": r[11]})
        return out

    def run_row(self) -> Optional[dict]:
        row = self.con.execute("select run_id, instance, config_json, seed, started, "
                               "init_ckpt, init_sha, fingerprint from run").fetchone()
        if row is None:
            return None
        return {"run_id": row[0], "instance": row[1], "config": json.loads(row[2]),
                "seed": row[3], "started": row[4], "init_ckpt": row[5],
                "init_sha": row[6], "fingerprint": row[7]}


class RecordSearchRunner:
    """One instance, 48 rounds, one deliverable."""

    def __init__(self, policy, net: Net, index, cfg: RecordConfig) -> None:
        self.policy = policy
        self.net = net
        self.index = index
        self.cfg = cfg
        os.makedirs(cfg.out_dir, exist_ok=True)
        self.store = Store(os.path.join(cfg.out_dir, "record.sqlite"),
                           cfg_temperature=cfg.temperature)
        self.labels = policy.schedule_labels(net.n_t)
        self.sigma = float(sum(float(x) for x in np.asarray(net.op_time).ravel()))
        self.tau = float(cfg.tau if cfg.tau is not None else self.sigma)
        self.allowed = self._grammar()
        self.witness = WitnessIndex(net)
        self.ledger = InstanceLedger(net.name)
        self.selector = HypothesisSelector()
        self.rng = np.random.default_rng(int(cfg.seed or 0))
        self.evidence_count = 0
        self.last_feedback: Optional[dict] = None
        self.claim: Optional[Hypothesis] = None
        self.claim_history: List[dict] = []
        self.verified: Dict[str, Trace] = {}
        self._boot_slot = 0
        self.iqr_value: float = 0.05
        self._any_record_last_round = False
        self.rows: List[dict] = []
        self.block_log: List[dict] = []
        self.prompt_log: List[dict] = []
        self.cost = {"model_calls": 0, "plans": 0, "sim_firings": 0, "seconds": 0.0}
        self.t_start = time.time()
        self.roller = None
        self.graph = ObservedGraph(self._roll().pn)
        self.published_graph = {}
        self.graph_menu = []

    # ------------------------------------------------------------------ grammar
    def _grammar(self):
        from .full_schedule import abstract_enabled, abstract_fire, job_marking

        def allowed(prefix):
            jm = job_marking(self.net, self.net.start)
            for t in prefix:
                jm = abstract_fire(self.net, jm, int(t))
            return [int(x) for x in np.nonzero(abstract_enabled(self.net, jm))[0]]
        return allowed

    def _roll(self):
        if self.roller is None:
            from rsi.rollout import Roller
            self.roller = Roller(self.net.name)
        return self.roller

    # ------------------------------------------------------------------ prompts
    def _instance_line(self) -> str:
        if self.net.flexible:
            return (f"Instance {self.net.name}: {self.net.n_t} transitions, "
                    f"{self.net.H} to {self.net.H_bound} firings to finish, "
                    "depending on the route chosen for each job.")
        return (f"Instance {self.net.name}: {self.net.n_t} transitions, "
                f"{self.net.H} firings to finish.")

    def _emit_line(self) -> str:
        if self.net.flexible:
            return ("Emit the complete firing sequence: one transition label per "
                    "firing, between "
                    f"{self.net.H} and {self.net.H_bound} labels according to the "
                    "route you choose for each job, in the order the transitions "
                    "should fire.")
        return ("Emit the complete firing sequence: one transition label per firing, "
                f"exactly {self.net.H} labels, in the order the transitions should fire.")

    def guided_messages(self, packet: EvidencePacket, claim: Optional[Hypothesis],
                        r: int) -> List[dict]:
        parts = [self._instance_line(),
                 f"# Evidence (published through round {r - 1})",
                 packet.text]
        if claim is not None and claim.is_claim():
            parts.append("# Judgement to test this round (soft: it states the relation to "
                         "check, it does not remove any firing from the grammar)\n"
                         + claim.render())
        else:
            parts.append("# Judgement to test this round\nnone (no claim available); "
                         "propose freely.")
        parts.append(self._emit_line())
        return [{"role": "system", "content": "You schedule jobs on a timed Petri net."},
                {"role": "user", "content": "\n\n".join(parts)}]

    def legacy_open_messages(self, r: int) -> List[dict]:
        """The open channel exactly as the validated version ran it.

        The open lane is the control: no witness pair, no claim, only the same short summary
        of published makespans the previous successful loop used.  Deviating from it here
        would make the lane contrast uninterpretable.
        """
        done = [d for d in self.store.draws() if d["J"] is not None]
        lines = [f"# Published results (rounds 1..{r - 1})",
                 f"verified plans: {len(self.store.draws())}; completed: {len(done)}"]
        if done:
            best = min(done, key=lambda d: d["J"])
            worst = max(done, key=lambda d: d["J"])
            lines.append(f"best verified: J={best['J']:.0f} at round {best['round']} "
                         f"(plan {' '.join('T%d' % t for t in best['plan'][:10])})")
            lines.append(f"worst verified: J={worst['J']:.0f}")
            recent = done[-6:]
            lines.append("recent: " + "; ".join(f"{d['draw_id']} J={d['J']:.0f} "
                                               f"repairs={d['inserted']}" for d in recent))
        else:
            lines.append("no verified plan yet")
        parts = [self._instance_line(), "\n".join(lines), self._emit_line()]
        return [{"role": "system", "content": "You schedule jobs on a timed Petri net."},
                {"role": "user", "content": "\n\n".join(parts)}]

    def _encode(self, messages: List[dict], kind: str) -> Tuple[List[int], str]:
        ids = self.policy.encode_schedule_prompt(messages)
        text = json.dumps(messages, ensure_ascii=False)
        if len(ids) > int(self.cfg.token_budget):
            # The design's rule: drop cases before dropping required fields.
            msgs = [dict(m) for m in messages]
            user = msgs[-1]["content"]
            cut = max(400, len(user) - (len(ids) - int(self.cfg.token_budget)) * 3)
            msgs[-1]["content"] = user[:cut] + "\n(evidence truncated to fit)"
            ids = self.policy.encode_schedule_prompt(msgs)
            text = json.dumps(msgs, ensure_ascii=False)
        sha = self.store.put_prompt(kind, text, len(ids), ids)
        self.prompt_log.append({"kind": kind, "sha": sha, "n_tokens": len(ids)})
        return ids, sha

    # ------------------------------------------------------------------ judgement
    def choose_claim(self, packet: EvidencePacket, r: int) -> dict:
        drafts = drafts_from_evidence(packet, self.net, claim=self.claim)
        if not drafts:
            drafts = [HypothesisDraft(draft_id="d1", kind="novel",
                                      evidence_ids=[packet.evidence_id],
                                      rationale="no witness yet; explore"),
                      HypothesisDraft(draft_id="d2", kind="abstain",
                                      evidence_ids=[packet.evidence_id],
                                      rationale="no claim")]
        prompt_ids, sha = self._encode(
            [{"role": "system", "content": "You choose one falsifiable claim about resource "
                                           "order for the next batch of schedules."},
             {"role": "user", "content": "\n\n".join([
                 self._instance_line(), f"# Evidence\n{packet.text}",
                 "# Options (choose the one to test)\n" +
                 "\n".join(d.render() for d in drafts),
                 "Answer with one option label only."])}], "judge")
        lab_ids = self.policy.schedule_labels(len(drafts))
        pick = self.selector.choose(self.policy, prompt_ids, drafts, self.rng, r, lab_ids)
        info = {"prompt_sha": sha, "info": pick["info"]}
        draft = pick["draft"]
        if draft is not None and draft.kind == "novel":
            claim = self._novel_claim(packet, r, sha)
            info["novel"] = {"valid": bool(claim is not None and claim.is_claim()),
                             "claim": (claim.to_dict() if claim is not None else None)}
        elif draft is not None and draft.kind == "abstain":
            claim = Hypothesis(hypothesis_id=f"h{r:03d}", revision="abandon",
                               validity="abstain", raw="abstain")
        else:
            claim = draft.to_hypothesis(f"h{r:03d}",
                                        parent_id=(self.claim.hypothesis_id
                                                   if self.claim else None),
                                        evidence_ids=[packet.evidence_id])
        assert claim is not None
        return {"draft": draft, "claim": claim, "info": info}

    def _novel_claim(self, packet: EvidencePacket, r: int,
                     sha: str) -> Optional[Hypothesis]:
        """Sample one legal claim through the masked three-token channel.

        ``novel`` means "an order the evidence has not tested", not "any text at all": the
        operands still come from the grammar, so the result is either legal or nothing.
        """
        try:
            n_lab = max(int(self.net.n_t),
                        max(self.net.resource_places, default=0) + 1)
            labels = self.policy.schedule_labels(n_lab)
            out = self.policy.sample_schedule_batch(
                [self._encode(self.guided_messages(packet, None, r), "novel_prompt")[0]],
                lambda pref: claim_allowed(self.net, pref), 3, n_lab,
                temperature=self.cfg.temperature, label_ids=labels, batch_size=1)[0]
            claim = claim_from_tokens(self.net, out["plan"], hid=f"h{r:03d}",
                                      parent_id=(self.claim.hypothesis_id
                                                 if self.claim else None),
                                      temperature=self.cfg.temperature)
            claim.evidence_ids = [packet.evidence_id]
            return claim if claim.is_claim() else None
        except Exception as exc:
            self.claim_history.append({"round": r, "novel_error": str(exc)[:160]})
            return None

    # ------------------------------------------------------------------- sampling
    def sample_plans(self, prompts: Sequence[List[int]], lanes: Sequence[str],
                     slots: Sequence[int], r: int) -> List[dict]:
        out = self.policy.sample_schedule_batch(
            list(prompts), self.allowed, self.net.H_bound, self.net.n_t,
            temperature=self.cfg.temperature, batch_size=max(1, len(prompts)),
            label_ids=self.labels)
        self.cost["model_calls"] += 1
        logps = self.policy.score_schedule_tokens(
            [d["prompt_ids"] for d in out], [d["label_ids"] for d in out],
            self.allowed, self.net.n_t, temperature=self.cfg.temperature,
            batch_size=max(1, len(out)), label_ids=self.labels)
        draws = []
        for i, d in enumerate(out):
            plan = [int(t) for t in d["plan"]]
            draws.append({"slot": int(slots[i]), "lane": str(lanes[i]), "plan": plan,
                          "label_ids": [int(x) for x in d["label_ids"]],
                          "prompt_ids": [int(x) for x in d["prompt_ids"]],
                          "logq": float(logps[i].sum().detach()),
                          "temperature": float(self.cfg.temperature),
                          "draw_id": f"r{r:02d}-{lanes[i]}-{slots[i]}"})
        return draws

    # ----------------------------------------------------------------- execution
    def execute(self, draw: dict, r: int) -> dict:
        plan = list(draw["plan"])
        dec = decode(self.net, plan, self.index) if all(t >= 0 for t in plan) else None
        logq = float(draw.get("logq") or 0.0)
        if dec is None:
            return {**draw, "J": None, "outcome": "rejected", "replay_ok": False,
                    "moved": 0, "inserted": 0, "logq": logq, "actual": [],
                    "witness": None, "relation": None}
        trace = as_trace(dec, self.net.name, work_total=self.sigma)
        problems = verify_trace(trace, self._roll())
        self.cost["sim_firings"] += len(dec.actions)
        rel = (evaluate_relation(self.claim, plan, dec.actions, replay=dec.actions)
               if self.claim is not None and self.claim.is_claim() else None)
        wt = self.witness.add_decoded(draw["draw_id"], r, draw["lane"], plan, dec,
                                      policy_id=self.policy.version)
        dup = self.witness.duplicate_of(dec.actions)
        submit = self.ledger.submit(trace, f"r{r:02d}-{draw['lane']}",
                                    roller=self._roll(), round_idx=r)
        return {**draw, "J": (None if dec.J is None else float(dec.J)),
                "outcome": dec.outcome, "replay_ok": not problems,
                "replay_problems": problems, "moved": int(dec.reordered),
                "inserted": int(dec.repairs), "logq": logq,
                "actual": [int(t) for t in dec.actions], "witness": wt, "relation": rel,
                "trace": trace, "improved": bool(submit["improved"]),
                "duplicate_of": (None if dup is None or dup == draw["draw_id"] else dup)}

    def _publish_graph(self, r, traces):
        for trace in traces:
            self.graph.add(trace)
        snapshot, menu = self.graph.publish(r)
        # Legacy profile: it reports the observed optimum beside the model's proposals, so it
        # asks the offline solver for it.  The ``agent_proposal`` profile must not do this --
        # there the combination is something the agent has to specify itself.
        shortest = self.graph.solve()
        if shortest:
            snapshot["best_J"] = shortest["J"]
        if r % max(1, self.cfg.publish_every) == 0:
            self.published_graph = snapshot
            self.graph_menu = menu
        return snapshot

    def _query_graph(self, packet, r):
        """One bounded model choice, shared by all guided proposals in this round."""
        snapshot = self.published_graph
        options = self.graph_menu
        query = {"through": snapshot.get("round"), "choice": None}
        if not options:
            return query, None
        if snapshot["round"] >= r:
            raise RuntimeError("Future evidence in graph prompt")
        titles = [item["title"] for item in options] + ["Review the previous route comparison"]
        menu = "\n".join(f"{chr(65+i)}) {title}" for i, title in enumerate(titles))
        previous = (self.last_feedback or {}).get("summary", "no previous judgement")
        messages = [{"role": "system", "content": "Choose which historical evidence to inspect "
                     "before proposing complete schedules with a shorter makespan."},
                    {"role": "user", "content": f"{self._instance_line()}\n"
                     f"Through round {snapshot['round']}: verified graph best J={snapshot['best_J']:g}; "
                     f"{snapshot['states']} observed states, {snapshot['edges']} edges.\n"
                     f"Previous feedback: {previous}\n{menu}\nEmit one option label."}]
        ids, sha = self._encode(messages, "graph_query")
        n = len(titles)
        picked = self.policy.sample_schedule_batch(
            [ids], lambda prefix: list(range(n)), 1, n,
            temperature=self.cfg.temperature, batch_size=1, label_ids=self.policy.schedule_labels(n))
        i = picked[0]["plan"][0]
        if not 0 <= i < n:
            raise ValueError("Invalid graph query selection")
        self.cost["model_calls"] += 1
        item = options[i] if i < len(options) else None
        query.update(prompt_sha=sha, options=titles, selected=i, title=titles[i],
                     choice=item["kind"] if item else "previous_comparison",
                     result=item)
        if item:
            packet.text = (f"# Requested graph evidence through round {snapshot['round']}\n"
                           f"{item['text']}\nUse this evidence to propose a complete order "
                           "from the initial state. You may change any part of it.\n\n" + packet.text)
        return query, item

    # --------------------------------------------------------------------- round
    def round_once(self, r: int) -> dict:
        t0 = time.time()
        self.ledger.start_round()
        before = self.ledger.best_J
        published = self.last_published(r)
        incumbent_id = (self.ledger.best_source or
                        (self.ledger.best_trace.tag if self.ledger.best_trace else None))
        packet = build_round_evidence(
            self.witness, incumbent_id,
            self.last_feedback, claim=self.claim, snapshot_id=f"r{published:02d}",
            evidence_id=f"ev{r:03d}", net=self.net, roller=self._roll(),
            want_critical=(r == 1 or self._any_record_last_round))
        query, anchor = self._query_graph(packet, r)
        picked = self.choose_claim(packet, r)
        self.claim = picked["claim"]

        half = max(1, int(self.cfg.guided_plans))
        open_n = max(1, int(self.cfg.plans_per_round) - half)
        g_ids, g_sha = self._encode(self.guided_messages(packet, self.claim, r), "guided")
        o_ids, o_sha = self._encode(self.legacy_open_messages(r), "open")
        prompts = [g_ids] * half + [o_ids] * open_n
        lanes = ["guided"] * half + ["open"] * open_n
        slots = list(range(half)) + [half + k for k in range(open_n)]
        raw = self.sample_plans(prompts, lanes, slots, r)

        rows: List[dict] = []
        self._any_record_last_round = False
        for draw in raw:
            draw["context_sha"] = g_sha if draw["lane"] == "guided" else o_sha
            draw["origin_reason"] = ("model proposal conditioned on the witness pair and "
                                     "this round's judgement" if draw["lane"] == "guided"
                                     else "model proposal on the open channel (no judgement)")
            if anchor and draw["lane"] == "guided":
                draw["origin_reason"] += f"; requested {query['choice']} through round {query['through']}"
            best_before = self.ledger.best_J
            row = self.execute(draw, r)
            rows.append(row)
            if row.get("improved"):
                self._any_record_last_round = True
                self._write_record(row, r, best_before)
        self.cost["plans"] += len(rows)

        feedback = round_weak_feedback(
            [x for x in rows if x["lane"] == "guided"],
            [x for x in rows if x["lane"] == "open"],
            self.claim, self.tau, self.iqr_value)
        hashes = [hashlib.sha256(",".join(str(t) for t in x["actual"]).encode()).hexdigest()[:16]
                  for x in rows if x["J"] is not None]
        recorded = self.selector.record(picked["draft"], feedback, r, actual_hashes=hashes)
        feedback["summary"] = (f"claim {self.claim.hypothesis_id} "
                               f"{self.claim.short_reason or self.claim.validity}; "
                               f"fulfilled {feedback['fulfilled']}/{feedback['applicable']}; "
                               f"guided best4 {feedback['guided_best4']:.3f} vs open "
                               f"{feedback['open_best4']:.3f}; d={feedback['d']:+.3f} -> "
                               f"weak {feedback['weak']:+.3f}"
                               + ("" if feedback["evaluable"] else " (unevaluable)"))
        feedback["selector"] = recorded
        feedback["selector_state"] = self.selector.state()
        feedback["used_trace_ids"] = [x["draw_id"] for x in
                                      sorted([y for y in rows if y["J"] is not None],
                                             key=lambda y: y["J"])[:3]]
        self.last_feedback = feedback

        end = self.ledger.end_round(r, decided_n=len(rows),
                                    decision_source="agent",
                                    reason=str(picked["info"].get("draft_id", "")))
        metrics = self._metrics(rows, end)
        accepted = [x for x in rows if x["replay_ok"] and x["outcome"] == "completed"
                    and x["J"] is not None]
        if anchor:
            query["match_criterion"] = ("identical_full_execution" if anchor["kind"] == "whole_route"
                                        else "same_state_and_action")
            query["matching_draw_ids"] = [
                x["draw_id"] for x in accepted if self.graph.followed(x["witness"], anchor)]
        graph_start = time.perf_counter()
        metrics["graph"] = self._publish_graph(r, (x["witness"] for x in accepted))
        metrics["graph"]["seconds"] = time.perf_counter() - graph_start
        metrics["graph_query"] = query
        metrics["feedback"] = feedback
        update = None
        if r % max(1, int(self.cfg.update_every)) == 0:
            update = self._update_block(r)
        seconds = time.time() - t0
        self.cost["seconds"] += seconds
        self.store.con.execute(
            "insert or replace into round(round_id, published_through, evidence_json, "
            "claim_json, selector_json, metrics_json, incumbent_before, incumbent_after, "
            "seconds, update_json, created) values (?,?,?,?,?,?,?,?,?,?,?)",
            (r, published, json.dumps(_packet_json(packet)),
             json.dumps(self.claim.to_dict()), json.dumps(picked["info"]),
             json.dumps(metrics), before, self.ledger.best_J, seconds,
             json.dumps(update) if update else None, time.time()))
        for row in rows:
            self._commit_draw(row, r)
        self.store.con.commit()
        rec = {"round": r, "evidence": _packet_json(packet), "claim": self.claim.to_dict(),
               "pick": picked["info"], "metrics": metrics, "feedback": feedback,
               "update": update, "seconds": round(seconds, 2),
               "incumbent_before": before, "incumbent_after": self.ledger.best_J,
               "rows": [{k: v for k, v in row.items()
                         if k in ("slot", "lane", "draw_id", "J", "outcome", "moved",
                                  "inserted", "replay_ok", "improved", "logq",
                                  "duplicate_of")} for row in rows]}
        self.rows.append(rec)
        self._print_round(rec)
        return rec

    def last_published(self, r: int) -> int:
        """Only committed rounds are visible, on the publication schedule."""
        every = max(1, int(self.cfg.publish_every))
        return ((r - 1) // every) * every

    # ------------------------------------------------------------------ metrics
    def _metrics(self, rows: Sequence[dict], end_row) -> dict:
        vals = [x["J"] for x in rows if x["J"] is not None]
        g = [x["J"] for x in rows if x["lane"] == "guided" and x["J"] is not None]
        o = [x["J"] for x in rows if x["lane"] == "open" and x["J"] is not None]
        exact = [x["J"] for x in rows if x["J"] is not None
                 and x["moved"] == 0 and x["inserted"] == 0
                 and list(x["plan"]) == list(x["actual"])]
        feasible = [x for x in rows if x["J"] is not None and x["replay_ok"]]
        return {"round_best": (min(vals) if vals else None),
                "round_best_draw": (min(feasible, key=lambda x: x["J"])["draw_id"]
                                    if feasible else None),
                "round_best_lane": (min(feasible, key=lambda x: x["J"])["lane"]
                                    if feasible else None),
                "guided_best": (min(g) if g else None),
                "open_best": (min(o) if o else None),
                "model_exact_best": (min(exact) if exact else None),
                "round_median_completed": (float(np.median(vals)) if vals else None),
                "n_completed": len(feasible), "n_plans": len(rows),
                "incumbent": self.ledger.best_J,
                "cumulative_candidates": self.ledger.n_candidates,
                "begin_J": end_row.begin_J, "end_J": end_row.end_J,
                "improved": bool(end_row.improved),
                "replay_problems": sum(0 if x.get("replay_ok") else 1 for x in rows)}

    def _write_record(self, row: dict, r: int, before: Optional[float]) -> None:
        prev = self.store.con.execute("select draw_id from record order by seq desc "
                                      "limit 1").fetchone()
        self.store.con.execute(
            "insert into record(round_id, slot, draw_id, old_J, new_J, prev_record, source, "
            "actions_json, replay_ok, evidence_id, hyp_id, created) "
            "values (?,?,?,?,?,?,?,?,?,?,?,?)",
            (r, row["slot"], row["draw_id"], before, row["J"],
             (prev[0] if prev else None), row["lane"],
             json.dumps([int(t) for t in row["actual"]]),
             1 if row.get("replay_ok") else 0,
             f"ev{r:03d}", self.claim.hypothesis_id if self.claim else None, time.time()))
        self._write_best(row, r)

    def _write_best(self, row: dict, r: int) -> None:
        trace = row.get("trace")
        payload = {"draw_id": row["draw_id"], "round": r, "lane": row["lane"],
                   "J": row["J"], "actions": [int(t) for t in row["actual"]],
                   "plan": [int(t) for t in row["plan"]],
                   "moved": row["moved"], "inserted": row["inserted"],
                   "replay_ok": bool(row.get("replay_ok")),
                   "replay_problems": row.get("replay_problems") or [],
                   "deltas": ([float(x) for x in trace.deltas] if trace else []),
                   "steps": (trace.steps if trace else []),
                   "policy_id": self.policy.version,
                   "hypothesis": (self.claim.to_dict() if self.claim else None)}
        with open(os.path.join(self.cfg.out_dir, "best_trace.json"), "w") as f:
            json.dump(payload, f, indent=1)

    def _commit_draw(self, row: dict, r: int) -> None:
        wt = row.get("witness")
        witness = ({"actions": wt.actions, "plan": wt.plan, "deltas": wt.deltas,
                    "g": wt.g, "states": [list(s) for s in wt.states],
                    "rs": [list(x) for x in wt.rs], "J": wt.J,
                    "outcome": wt.outcome} if wt is not None else None)
        self.store.con.execute(
            "insert or replace into draw(round_id, slot, draw_id, lane, policy_id, hyp_id, "
            "evidence_id, context_sha, origin_reason, plan_json, actual_json, witness_json, "
            "terminal, replay_ok, J, moved, inserted, logq, relation_json, duplicate_of, "
            "label_json, training_protocol, group_id) "
            "values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r, row["slot"], row["draw_id"], row["lane"], self.policy.version,
             self.claim.hypothesis_id if self.claim else None, f"ev{r:03d}",
             row.get("context_sha", ""), row.get("origin_reason", ""),
             json.dumps([int(t) for t in row["plan"]]),
             json.dumps([int(t) for t in row.get("actual") or []]),
             json.dumps(witness) if witness else None, str(row.get("outcome", "")),
             1 if row.get("replay_ok") else 0, row.get("J"), int(row.get("moved", 0)),
             int(row.get("inserted", 0)), row.get("logq"),
             json.dumps(row.get("relation")) if row.get("relation") else None,
             row.get("duplicate_of"),
             json.dumps([int(x) for x in row.get("label_ids") or []]),
             row.get("training_protocol"), row.get("group_id")))

    # ------------------------------------------------------------------- update
    def _update_block(self, r: int) -> Optional[dict]:
        lo = max(1, r - max(1, int(self.cfg.update_every)) + 1)
        samples = self.store.draws(upto=r)
        samples = [s for s in samples if s["round"] >= lo and s["logq"] is not None]
        if not samples:
            return {"updated": False, "reason": "no samples"}
        block = build_plan_block(samples, self.sigma, group_key=lambda s: (s["round"], s["lane"]))
        t0 = time.time()
        stats = plan_block_step(self.policy, block, self.allowed, self.net.n_t,
                                clip=self.cfg.clip, kl_coef=self.cfg.kl_coef,
                                batch_size=self.cfg.micro_batch, lr=self.cfg.lr,
                                label_ids=self.labels)
        stats["seconds"] = round(time.time() - t0, 2)
        stats["block"] = int(r // max(1, int(self.cfg.update_every)))
        mode = str(self.cfg.save_adapters or "never").lower()
        keep = (mode == "always" or
                (mode == "best" and any(x.get("improved") for x in self.rows[-1:]))
                or mode == "best")
        if keep:
            ckpt = os.path.join(self.cfg.out_dir, f"adapter_block{stats['block']}.pt")
            try:
                self.policy.save(ckpt)
                stats["checkpoint"] = ckpt
            except Exception as exc:
                stats["checkpoint"] = f"save failed: {exc}"
        else:
            # Record that the weights were deliberately not written, so nobody later wonders
            # whether a checkpoint went missing.
            stats["checkpoint"] = None
            stats["checkpoint_skipped"] = mode
        self.block_log.append(stats)
        return stats

    # -------------------------------------------------------------------- print
    def _print_round(self, rec: dict) -> None:
        m = rec["metrics"]
        best = m["round_best"]
        before, after = rec["incumbent_before"], rec["incumbent_after"]
        arrow = f"{before if before is not None else 'NA'} → {after if after is not None else 'NA'}"
        star = "*" if m["improved"] else " "
        print(f"[r{rec['round']:02d}/{self.cfg.rounds}]{star} 本轮最低 "
              f"{best if best is not None else 'NA'}"
              f"（{m['round_best_lane'] or '-'}, {m['round_best_draw'] or '-'}）｜ "
              f"历史最低 {arrow} ｜ guided {m['guided_best']} / open {m['open_best']} ｜ "
              f"完工 {m['n_completed']}/{m['n_plans']} 中位 {m['round_median_completed']} ｜ "
              f"判断 {rec['claim']['hypothesis_id']} {rec['claim']['validity']} ｜ "
              f"ev {rec['evidence']['evidence_id']}({rec['evidence']['kind']}) ｜ "
              f"已验证的图组合 {m['graph']['best_J']} ｜ 查询 {m['graph_query']['choice']} ｜ "
              f"{rec['seconds']}s", flush=True)
        if m["improved"]:
            print(f"    新纪录 J={after:g}，来自 {m['round_best_draw']}（"
                  f"{m['round_best_lane']}）；判断 {rec['claim']['short_reason']}"
                  f"；证据 {rec['evidence']['evidence_id']}: "
                  f"{rec['evidence']['kind']} {rec['evidence']['trace_ids']}", flush=True)

    # --------------------------------------------------------------------- loop
    def run(self) -> dict:
        cfg = self.cfg
        start = self.store.last_round() + 1 if cfg.resume else 1
        if not cfg.resume:
            self._register_bootstrap()
        else:
            self._rebuild_state()
        # Reproduce the state IDs, tie breaks and last published menu using committed
        # observations in their original order. No model calls or synthetic draws.
        historical = {}
        for rr, tid in self.store.con.execute(
                "select round_id, draw_id from draw where replay_ok=1 and terminal='completed' "
                "and J is not null and round_id < ? order by round_id, slot", (start,)):
            historical.setdefault(rr, []).append(self.witness.traces[tid])
        for rr in range(start):
            self._publish_graph(rr, historical.get(rr, ()))
        for r in range(start, int(cfg.rounds) + 1):
            self.round_once(r)
            if r % max(1, int(cfg.update_every)) == 0 or r == int(cfg.rounds):
                self.write_reports()
        self.write_reports()
        return self.summary()

    # ---------------------------------------------------------------- bootstrap
    def _register_bootstrap(self) -> None:
        """Register everything already available at launch, then set B0.

        Two sources, both replayed before they count: the seed library's verified witness and
        a freshly drawn pool from the pre-micro checkpoint.  A witness is registered only if
        its action sequence exists and replays; a checkpoint with no stored sequence is not a
        witness and is never reported as one.
        """
        reg: List[dict] = []
        init_sha = ""
        if self.cfg.init_ckpt and os.path.exists(self.cfg.init_ckpt):
            h = hashlib.sha256()
            with open(self.cfg.init_ckpt, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            init_sha = h.hexdigest()
            reg.append({"source": "init_ckpt", "path": self.cfg.init_ckpt,
                        "sha256": init_sha,
                        "note": "pre-micro self-distilled adapter; only its weights are "
                                "loaded, its stored sequences are not used as witnesses"})
        for path in (self.cfg.register_traces or []):
            try:
                with open(path) as f:
                    payload = json.load(f)
                wr = self._register_actions(list(payload["actions"]),
                                            f"trace-{os.path.basename(path)[:24]}",
                                            "bootstrap",
                                            expect_J=float(payload.get("J")))
                reg.append({"source": "register_trace", "path": path,
                            "result": wr})
            except Exception as exc:
                reg.append({"source": "register_trace", "path": path,
                            "error": str(exc)[:160]})
        library = self.cfg.register_seed_library
        lib = library
        if lib and os.path.exists(lib):
            try:
                with open(lib) as f:
                    entries = json.load(f).get("entries", [])
                mine = [e for e in entries if str(e.get("instance", "")).startswith(
                    self.net.name) and e.get("outcome") == "completed"
                    and e.get("action_seq")]
                mine.sort(key=lambda e: float(e.get("makespan") or 1e9))
                for e in mine[:3]:
                    wr = self._register_actions(list(e["action_seq"]),
                                                f"seedlib-{e.get('eid')}", "bootstrap",
                                                expect_J=float(e.get("makespan")))
                    if wr:
                        reg.append(wr)
            except Exception as exc:
                reg.append({"source": "seed_library", "error": str(exc)[:160]})
        if int(self.cfg.bootstrap_pool) > 0:
            reg.append(self._reconstruct_pool())
        usable = [d for d in self.store.draws() if d["J"] is not None]
        b0 = min(usable, key=lambda d: d["J"]) if usable else None
        self.ledger.begin_J = None
        self.ledger.best_J = None
        self.ledger.best_trace = None
        self.ledger.rows.clear()
        self.ledger.n_candidates = 0
        if b0 is not None:
            wt = self.witness.traces.get(b0["draw_id"])
            trace = self.verified.get(b0["draw_id"])
            if wt is not None and trace is not None:
                trace.tag = b0["draw_id"]
                self.ledger.seed_baseline(trace, b0["draw_id"], round_idx=0,
                                          roller=self._roll())
                self.ledger.log_seed_row(0, b0["draw_id"])
                self.ledger.best_source = b0["draw_id"]
                payload = {"draw_id": b0["draw_id"], "round": 0, "lane": "bootstrap",
                           "J": float(wt.J), "actions": [int(t) for t in wt.actions],
                           "plan": [int(t) for t in wt.plan], "moved": 0, "inserted": 0,
                           "replay_ok": True, "replay_problems": [],
                           "deltas": [float(x) for x in wt.deltas],
                           "source": "bootstrap:" + str(b0["lane"]),
                           "note": "initialisation witness (round zero), not a formal draw"}
                with open(os.path.join(self.cfg.out_dir, "init_witness.json"), "w") as f:
                    json.dump(payload, f, indent=1)
                # The deliverable exists from round zero, so best_trace.json must exist too;
                # otherwise a run that never beats its own bootstrap would report no schedule.
                with open(os.path.join(self.cfg.out_dir, "best_trace.json"), "w") as f:
                    json.dump(payload, f, indent=1)
        self.iqr_value = self._iqr_from_bootstrap()
        with open(os.path.join(self.cfg.out_dir, "bootstrap.json"), "w") as f:
            json.dump({"registered": reg, "init_sha": init_sha,
                       "B0": (b0["J"] if b0 else None),
                       "B0_draw": (b0["draw_id"] if b0 else None),
                       "iqr": self.iqr_value}, f, indent=1, default=str)

    def _register_actions(self, actions: Sequence[int], tag: str,
                          source: str, expect_J: Optional[float] = None) -> Optional[dict]:
        """Replay one stored action sequence and register it as a witness.

        A trace is registered only if the independent replay terminates at the goal **and**
        reproduces the makespan the trace claims.  The second condition is not pedantry: the
        archived seed library stores action sequences in the old position-dependent label
        encoding, so reading them as transition ids yields a real, replayable schedule that is
        simply not the one the library says it is (one entry claims 46 and replays at 101).
        Without this check the loop would start from a fabricated round-zero witness.
        """
        try:
            dec = decode(self.net, [int(t) for t in actions], self.index)
            trace = as_trace(dec, self.net.name, work_total=self.sigma)
            problems = verify_trace(trace, self._roll())
            if problems or dec.J is None:
                return {"trace": tag, "rejected": problems[:2] or ["did not complete"]}
            if expect_J is not None and abs(float(dec.J) - float(expect_J)) > 1e-6:
                return {"trace": tag, "rejected": (
                    "replayed makespan %g != recorded %g (encoding mismatch)"
                    % (float(dec.J), float(expect_J)))}
            trace.tag = tag
            self.verified[tag] = trace
            wt = self.witness.add_decoded(tag, 0, source, actions, dec, source=source)
            self._boot_slot -= 1
            self._commit_draw({"slot": self._boot_slot, "lane": "bootstrap", "draw_id": tag,
                               "plan": [int(t) for t in actions],
                               "actual": wt.actions, "witness": wt, "J": wt.J,
                               "outcome": wt.outcome, "moved": 0, "inserted": 0,
                               "logq": None, "replay_ok": True, "relation": None,
                               "context_sha": "", "origin_reason":
                               "available at launch; replayed before registration"}, 0)
            return {"trace": tag, "J": wt.J, "registered": True}
        except Exception as exc:
            return {"trace": tag, "error": str(exc)[:160]}

    def _reconstruct_pool(self) -> dict:
        """Re-draw the recorded bootstrap pool from the pre-micro checkpoint."""
        try:
            from .schedule_sft import bootstrap_pool, select_sft_examples, train_examples
            t0 = time.time()
            ids, _sha = self._encode(
                [{"role": "system", "content": "You schedule jobs on a timed Petri net."},
                 {"role": "user", "content": self._instance_line() + "\n" + self._emit_line()}],
                "bootstrap")
            pool = bootstrap_pool(self.policy, self.net, self.index, ids,
                                  int(self.cfg.bootstrap_pool), self.allowed,
                                  temperature=self.cfg.temperature, batch_size=16)
            # The SFT targets are chosen on the whole eligible pool: deduplicate on the
            # realised firing order, keep the faster half, and only then truncate.  The
            # old order (truncate to ``bootstrap_keep`` first) filled the quota with
            # repeats of the same schedule and never trained at all.
            kept, sel = select_sft_examples(pool, self.net, self.index,
                                            max_repairs=0,
                                            fraction=float(self.cfg.bootstrap_fraction),
                                            cap=int(self.cfg.bootstrap_keep) or None)
            Js = [p["J"] for p in pool if p["J"] is not None]
            best = min((p for p in pool if p["J"] is not None), key=lambda p: p["J"],
                       default=None)
            reg = {"source": "reconstructed_pool", "pool": len(pool),
                   "completed": len(Js), "J_best": (min(Js) if Js else None),
                   "J_median": (float(np.median(Js)) if Js else None),
                   "kept": len(kept), "selection": sel,
                   "seconds": round(time.time() - t0, 1)}
            epochs = int(self.cfg.bootstrap_epochs)
            if epochs > 0 and kept:
                before = str(self.policy.version)
                t1 = time.time()
                reg["sft"] = train_examples(
                    self.policy, kept, self.allowed, self.net.n_t, epochs=epochs,
                    lr=float(self.cfg.sft_lr),
                    batch_size=max(1, int(self.cfg.micro_batch)),
                    label_ids=self.labels)
                reg["sft"].update(adapter_before=before,
                                  adapter_after=str(self.policy.version),
                                  seconds=round(time.time() - t1, 1),
                                  optimizer=self.policy.reset_optimizer(),
                                  targets=len(kept), epochs=int(epochs))
            else:
                reg["sft"] = {"epochs": 0, "reason": "disabled or no usable target",
                              "optimizer": self.policy.reset_optimizer()}
            if self.cfg.save_bootstrap:
                try:
                    self.policy.save(str(self.cfg.save_bootstrap))
                    reg["adapter_path"] = str(self.cfg.save_bootstrap)
                    reg["adapter_sha"] = str(self.policy.version)
                except Exception as exc:
                    reg["adapter_path"] = f"save failed: {exc}"
            if best is not None:
                r = self._register_actions(list(best["plan"]), "boot-pool-best", "bootstrap")
                reg["registered"] = r
            return reg
        except Exception as exc:
            return {"source": "reconstructed_pool", "error": str(exc)[:200]}

    def _iqr_from_bootstrap(self) -> float:
        vals = [bounded_utility(d["J"], self.tau) for d in self.store.draws(upto=0)
                if d["J"] is not None]
        if len(vals) < 4:
            return 0.05
        q75, q25 = np.percentile(vals, 75), np.percentile(vals, 25)
        return float(max(q75 - q25, 0.05))

    def _rebuild_state(self) -> None:
        """Resume: rebuild witnesses and the ledger from committed rows."""
        for d in self.store.draws():
            w = d.get("witness")
            if not w:
                continue
            self.witness.add(WitnessTrace(
                trace_id=d["draw_id"], round_idx=d["round"], lane=d["lane"],
                actions=list(w["actions"]), plan=list(w["plan"]),
                deltas=list(w["deltas"]), g=list(w["g"]),
                states=[tuple(x) for x in w["states"]],
                rs=[tuple(x) for x in w["rs"]], J=w.get("J"),
                outcome=w.get("outcome", "completed"), moved=d.get("moved", 0),
                inserted=d.get("inserted", 0), source=d.get("lane", "model")))
        path = os.path.join(self.cfg.out_dir, "init_witness.json")
        if os.path.exists(path):
            with open(path) as f:
                init = json.load(f)
            self.ledger.begin_J = init.get("J")
            self.ledger.best_J = init.get("J")
            self.ledger.log_seed_row(0, str(init.get("draw_id", "init")))
        for d in self.store.draws():
            if d["J"] is not None and (self.ledger.best_J is None
                                       or d["J"] < self.ledger.best_J):
                self.ledger.best_J = d["J"]
                self.ledger.best_source = d["draw_id"]
        self.iqr_value = self._iqr_from_bootstrap()
        # Restore the judgement chain, the last feedback and the selector's experience, so a
        # resumed round is not a cold start with the same seed.
        rounds = self.store.rounds()
        if rounds:
            last = rounds[-1]
            c = last.get("claim") or {}
            if c.get("validity") == "valid" and c.get("resource_id") is not None:
                self.claim = Hypothesis(
                    hypothesis_id=c.get("hypothesis_id", ""),
                    parent_id=c.get("parent_id"), revision=c.get("revision", "new"),
                    evidence_ids=list(c.get("evidence_ids") or []),
                    resource_id=c.get("resource_id"),
                    event_left=tuple(c["event_left"]) if c.get("event_left") else None,
                    event_right=tuple(c["event_right"]) if c.get("event_right") else None,
                    guard=c.get("guard"),
                    expected_effect=c.get("expected_effect", "unknown"),
                    short_reason=c.get("short_reason", ""), validity="valid",
                    raw=c.get("raw", ""))
            fb = (last.get("metrics") or {}).get("feedback") or {}
            if fb:
                self.last_feedback = dict(fb)
                self.selector.load_state(fb.get("selector_state") or {})

    # ------------------------------------------------------------------ reports
    def summary(self) -> dict:
        recs = self.store.records()
        rounds = self.store.rounds()
        Js = [d["J"] for d in self.store.draws()
              if d["J"] is not None and int(d["round"]) >= 1]
        first = recs[0] if recs else None
        return {"instance": self.net.name, "seed": self.cfg.seed,
                "rounds": len(rounds),
                "draws": len([d for d in self.store.draws() if int(d["round"]) >= 1]),
                "B0": self.ledger.begin_J, "final_J": self.ledger.best_J,
                "records": recs,
                "record_rounds": sorted({int(r["round"]) for r in recs}),
                "first_record": first, "round_rows": rounds,
                "median_all": (float(np.median(Js)) if Js else None),
                "best_all": (min(Js) if Js else None),
                "blocks": self.block_log, "cost": dict(self.cost),
                "selector": self.selector.state(),
                "claim_history": self.claim_history,
                "wall_seconds": round(time.time() - self.t_start, 1)}

    def write_reports(self) -> None:
        from .report import write_record_report
        try:
            write_record_report(self)
        except Exception as exc:              # a report failure must not lose the run
            with open(os.path.join(self.cfg.out_dir, "report_error.txt"), "w") as f:
                f.write(str(exc))


def _packet_json(packet: EvidencePacket) -> dict:
    """Packet plus the exact text shown, so the report can quote it later."""
    d = packet.to_dict()
    d["text"] = packet.text
    return d


def _hash_actions(actions: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(x)) for x in actions).encode()).hexdigest()[:16]
