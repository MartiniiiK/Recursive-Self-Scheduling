"""Micro-round loop: one judgement, two lanes, sixteen whole plans, feedback on a schedule.

The unit that repeats is a *micro-round*: one model judgement about resource order, then
eight plans conditioned on it and eight plans generated without it, all sixteen decoded and
verified.  Eight micro-rounds form one *block* that shares a behaviour policy version, and a
block ends with at most one plan-only GRPO update over its 128 draws.

Feedback is published on a schedule chosen by the caller (``publish_every``), not
immediately: a micro-round may only read what has been *published*, so the difference between
``publish_every=1`` and ``publish_every=8`` is exactly how early the agent can read its own
results.  Everything a prompt can see -- the judgement prompt, the incumbent, the evidence
packet, the cached-answer messages -- goes through the same watermark.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .full_schedule import (Net, abstract_enabled, abstract_fire, build_index, decode,
                            job_marking)
from .hypothesis import (Hypothesis, assess, claim_allowed, claim_from_tokens,
                         parse_hypothesis)
from .schedule_grpo import build_plan_block, plan_block_step, utility


@dataclass
class MicroConfig:
    instance: str
    micro_rounds: int = 48
    plans_per_micro: int = 16
    guided_plans: int = 8
    update_every: int = 8
    publish_every: int = 1
    temperature: float = 0.9
    lr: float = 1e-4
    sft_lr: float = 1e-4
    clip: float = 0.2
    kl_coef: float = 0.02
    micro_batch: int = 8
    seed: int = 0
    sigma: Optional[float] = None
    sft_ckpt: Optional[str] = None
    bootstrap_pool: int = 0          # >0 runs a self-distillation stage first
    bootstrap_keep: int = 48
    bootstrap_epochs: int = 3
    out_dir: str = ""
    resume: bool = False


def _rng(seed: int, *parts) -> np.random.Generator:
    key = "|".join(str(x) for x in (seed,) + parts).encode()
    return np.random.default_rng(zlib.crc32(key) ^ int(seed))


class Store:
    """One SQLite file, one commit per micro-round, publication by watermark."""

    def __init__(self, path: str):
        self.con = sqlite3.connect(path)
        self.con.execute("pragma journal_mode=wal")
        self.con.executescript("""
        create table if not exists run(
            run_id text primary key, instance text, cfg text, started real,
            fingerprint text);
        create table if not exists micro(
            micro_id integer primary key, block_id integer, policy_id text,
            read_snapshot integer, published_through integer,
            hypothesis text, evidence text, seconds real, cost text);
        create table if not exists draw(
            micro_id integer, slot integer, lane text, draw_id text,
            hash_plan text, hash_actual text, plan text, J real, outcome text,
            repairs integer, logq real, judge text, primary key (micro_id, slot));
        create table if not exists block(
            block_id integer primary key, micro_lo integer, micro_hi integer,
            policy_id text, update_json text, checkpoint text, seconds real);
        create table if not exists publish(
            seq integer primary key, through_micro integer, at real);
        """)
        self.con.commit()

    def published_through(self) -> int:
        row = self.con.execute("select max(through_micro) from publish").fetchone()
        return int(row[0]) if row and row[0] is not None else 0

    def publish(self, micro: int) -> None:
        self.con.execute("insert into publish(through_micro, at) values (?, ?)",
                         (int(micro), time.time()))
        self.con.commit()

    def draws(self, upto: Optional[int] = None) -> List[dict]:
        q = ("select micro_id, slot, lane, draw_id, plan, J, outcome, repairs, logq, judge "
             "from draw")
        args: Tuple = ()
        if upto is not None:
            q += " where micro_id <= ?"
            args = (int(upto),)
        q += " order by micro_id, slot"
        return [{"micro": r[0], "slot": r[1], "lane": r[2], "draw_id": r[3],
                 "plan": json.loads(r[4]), "J": r[5], "outcome": r[6],
                 "repairs": r[7], "logq": r[8], "judge": r[9]}
                for r in self.con.execute(q, args)]

    def hypotheses(self, upto: Optional[int] = None) -> List[dict]:
        q = "select micro_id, hypothesis from micro"
        args: Tuple = ()
        if upto is not None:
            q += " where micro_id <= ?"
            args = (int(upto),)
        return [{"micro": r[0], "hypothesis": json.loads(r[1]) if r[1] else None}
                for r in self.con.execute(q, args)]


class MicroRunner:
    def __init__(self, policy, net: Net, index, cfg: MicroConfig):
        self.policy = policy
        self.net = net
        self.index = index
        self.cfg = cfg
        os.makedirs(cfg.out_dir, exist_ok=True)
        self.store = Store(os.path.join(cfg.out_dir, "micro.sqlite"))
        self.labels = policy.schedule_labels(net.n_t)
        self.sigma = float(cfg.sigma if cfg.sigma is not None
                           else max(sum(int(x) for x in net.op_time), 1.0))
        self.micro_log: List[dict] = []
        self.block_log: List[dict] = []
        self.samples: List[dict] = []
        self.t_start = time.time()
        self.started_micro = 0
        if cfg.resume:
            row = self.store.con.execute("select max(micro_id) from micro").fetchone()
            self.started_micro = int(row[0]) if row and row[0] is not None else 0

    # ------------------------------------------------------------------ grammar
    def allowed(self, prefix: Sequence[int]) -> List[int]:
        jm = job_marking(self.net, self.net.start)
        for t in prefix:
            jm = abstract_fire(self.net, jm, int(t))
        return [int(x) for x in np.nonzero(abstract_enabled(self.net, jm))[0]]

    # ----------------------------------------------------------------- evidence
    def evidence_text(self, through: int) -> Tuple[str, List[str]]:
        """A bounded packet built only from published rows."""
        rows = [d for d in self.store.draws(through) if d["J"] is not None]
        ids: List[str] = []
        lines = [f"# Published results (micro-rounds 1..{through})",
                 f"verified plans: {len(self.store.draws(through))}; "
                 f"completed: {len(rows)}"]
        if rows:
            best = min(rows, key=lambda d: d["J"])
            worst = max(rows, key=lambda d: d["J"])
            lines.append(f"best verified: J={best['J']:.0f} at micro {best['micro']} "
                         f"(plan {self._plan_str(best['plan'])})")
            lines.append(f"worst verified: J={worst['J']:.0f} at micro {worst['micro']}")
            ids += [best["draw_id"], worst["draw_id"]]
            recent = rows[-6:]
            lines.append("recent: " + "; ".join(
                f"{d['draw_id']} J={d['J']:.0f} repairs={d['repairs']}" for d in recent))
            ids += [d["draw_id"] for d in recent]
        else:
            lines.append("no verified plan yet; nothing is known about resource order")
        return "\n".join(lines), ids

    def _plan_str(self, plan: Sequence[int]) -> str:
        return " ".join(f"T{int(t)}" for t in list(plan)[:10]) + (" ..." if len(plan) > 10
                                                                 else "")

    # ------------------------------------------------------------------- judge
    def claim_prompt(self, evidence: str) -> List[int]:
        """Ask for the claim in the same masked single-token channel as a firing."""
        msgs = [
            {"role": "system",
             "content": "You read verified schedules of a timed Petri net and pick the "
                        "resource order that matters most. You do not write schedules "
                        "in this step."},
            {"role": "user",
             "content": ("# Published evidence (only rounds already released to you)\n"
                         + evidence.strip()
                         + "\n\n# Task\nEmit three labels, one per step:\n"
                           "1. the resource (machine) that constrains the makespan most\n"
                           "2. the transition that should start on it first\n"
                           "3. the other transition that competes for it\n"
                           "Answer with the labels only.")},
        ]
        return self.policy.encode_schedule_prompt(msgs)

    def judge(self, evidence: str, hid: str, parent: Optional[str]) -> Hypothesis:
        """Draw one claim through the grammar; the claim is valid by construction."""
        try:
            prompt = self.claim_prompt(evidence)
            n_lab = max(int(self.net.n_t),
                        max(self.net.resource_places, default=0) + 1)
            labels = self.policy.schedule_labels(n_lab)
            out = self.policy.sample_schedule_batch(
                [prompt], lambda pref: claim_allowed(self.net, pref), 3, n_lab,
                temperature=self.cfg.temperature, label_ids=labels, batch_size=1)[0]
            h = claim_from_tokens(self.net, out["plan"], hid=hid, parent_id=parent,
                                  temperature=self.cfg.temperature)
            h.evidence_ids = list(self.evidence_ids)
            return h
        except Exception as exc:                  # a claim failure must not stop the run
            return Hypothesis(hypothesis_id=hid, parent_id=parent,
                              validity="abstain", raw=f"(claim failed: {exc})")

    # ------------------------------------------------------------------ prompts
    def plan_prompt(self, evidence: str, hypothesis: Optional[Hypothesis],
                    guided: bool) -> List[int]:
        if self.net.flexible:
            parts = [f"Instance {self.cfg.instance}: {self.net.n_t} transitions, "
                     f"{self.net.H} to {self.net.H_bound} firings to finish, "
                     "depending on the route chosen for each job.",
                     evidence,
                     "Emit the complete firing sequence: one transition label per "
                     f"firing, between {self.net.H} and {self.net.H_bound} labels "
                     "according to the route you choose for each job, in the order "
                     "the transitions should fire."]
        else:
            parts = [f"Instance {self.cfg.instance}: {self.net.n_t} transitions, "
                     f"{self.net.H} firings to finish.",
                     evidence,
                     "Emit the complete firing sequence: one transition label per "
                     "firing, "
                     f"exactly {self.net.H} labels, in the order the transitions "
                     "should fire."]
        if guided and hypothesis is not None and hypothesis.is_claim():
            parts.insert(2, "# Claim to test (from this round's judgement; soft, not a "
                            "constraint)\n" + hypothesis.render())
        msgs = [{"role": "system", "content": "You schedule jobs on a timed Petri net."},
                {"role": "user", "content": "\n\n".join(parts)}]
        return self.policy.encode_schedule_prompt(msgs)

    # -------------------------------------------------------------------- loop
    def run(self) -> dict:
        cfg = self.cfg
        half = max(1, int(cfg.guided_plans))
        open_n = max(1, int(cfg.plans_per_micro) - half)
        parent: Optional[str] = None
        for micro in range(self.started_micro + 1, int(cfg.micro_rounds) + 1):
            t0 = time.time()
            block_id = (micro - 1) // max(1, int(cfg.update_every))
            if not cfg.resume and micro == 1:
                self.store.con.execute(
                    "insert or replace into run(run_id, instance, cfg, started, fingerprint) "
                    "values (?,?,?,?,?)",
                    (hashlib.sha256(f"{cfg.instance}-{cfg.seed}".encode()).hexdigest()[:16],
                     cfg.instance, json.dumps(cfg.__dict__, default=str), time.time(),
                     self.net.fingerprint))
                self.store.con.commit()
            published = self.store.published_through()
            evidence, ev_ids = self.evidence_text(published)
            self.evidence_ids = list(ev_ids)
            h = self.judge(evidence, hid=f"h{micro:03d}", parent=parent)
            parent = h.hypothesis_id if h.is_claim() else parent

            prompts, lanes, slots = [], [], []
            p_guided = self.plan_prompt(evidence, h, guided=True)
            p_open = self.plan_prompt(evidence, h, guided=False)
            for k in range(half):
                prompts.append(p_guided); lanes.append("guided"); slots.append(k)
            for k in range(open_n):
                prompts.append(p_open); lanes.append("open"); slots.append(half + k)

            draws = self.policy.sample_schedule_batch(
                prompts, self.allowed, self.net.H_bound, self.net.n_t,
                temperature=cfg.temperature, batch_size=max(1, len(prompts)),
                label_ids=self.labels)

            rows, plans, actuals = [], 0, set()
            best = None
            for k, d in enumerate(draws):
                plan = [int(t) for t in d["plan"]]
                dec = decode(self.net, plan, self.index) if all(t >= 0 for t in plan) \
                    else None
                logq = float(self.policy.score_schedule_tokens(
                    [d["prompt_ids"]], [d["label_ids"]], self.allowed, self.net.n_t,
                    temperature=cfg.temperature, label_ids=self.labels)[0])
                a = assess(h, plan, dec.actions if dec else [], dec.markings if dec else [],
                           dec.outcome if dec else "rejected", dec.J if dec else None,
                           best_other=None) if h.is_claim() else None
                rows.append({"draw_id": f"m{micro:03d}-{lanes[k]}-{slots[k]}",
                             "slot": slots[k], "lane": lanes[k], "plan": plan,
                             "label_ids": d["label_ids"], "prompt_ids": d["prompt_ids"],
                             "J": dec.J if dec else None,
                             "outcome": dec.outcome if dec else "rejected",
                             "repairs": dec.repairs if dec else 0,
                             "actual": dec.actions if dec else [],
                             "logq_old": logq, "temperature": cfg.temperature,
                             "micro": micro, "judge": a.to_dict() if a else None})
                plans += 1
                if dec:
                    actuals.add(tuple(dec.actions))
                    if dec.J is not None and (best is None or dec.J < best):
                        best = dec.J

            # grade the claim once the batch's outcomes are known
            if h.is_claim():
                done = [r for r in rows if r["J"] is not None]
                if len(done) > 1:
                    for r in done:
                        others = [x["J"] for x in done if x is not r["J"]]
                        a = assess(h, r["plan"], r["actual"], [], r["outcome"], r["J"],
                                   best_other=float(np.median(others)))
                        r["judge"] = a.to_dict()

            seconds = round(time.time() - t0, 1)
            rec = {"micro": micro, "block": block_id, "published_through": published,
                   "J_best_micro": best, "plans": plans,
                   "unique_plans": len({tuple(r["plan"]) for r in rows}),
                   "unique_traces": len(actuals),
                   "repairs": sum(r["repairs"] for r in rows),
                   "hypothesis": h.to_dict(), "evidence_ids": ev_ids,
                   "seconds": seconds,
                   "cumulative_plans": len(self.samples) + len(rows)}
            self.micro_log.append(rec)
            self._commit_micro(micro, block_id, published, h, evidence, rows, seconds)
            self.samples.extend(rows)
            if micro % max(1, int(cfg.publish_every)) == 0:
                self.store.publish(micro)
            print(f"[micro {micro:02d}] J_best={best} unique_plans={rec['unique_plans']}"
                  f" traces={rec['unique_traces']} repairs={rec['repairs']} "
                  f"claim={(h.render() if h.is_claim() else h.validity)} "
                  f"published<={self.store.published_through()}"
                  f" {seconds}s", flush=True)
            if micro % max(1, int(cfg.update_every)) == 0:
                self._update_block(micro, block_id)
        out = self._report()
        with open(os.path.join(cfg.out_dir, "micro.json"), "w") as f:
            json.dump(out, f, indent=1, default=float)
        return out

    # ------------------------------------------------------------------ writes
    def _commit_micro(self, micro, block_id, published, h, evidence, rows, seconds):
        con = self.store.con
        con.execute("insert or replace into micro(micro_id, block_id, policy_id, "
                    "read_snapshot, published_through, hypothesis, evidence, seconds, cost) "
                    "values (?,?,?,?,?,?,?,?,?)",
                    (micro, block_id, self.policy.version, published,
                     self.store.published_through(), json.dumps(h.to_dict()),
                     evidence[:2000], seconds, json.dumps({"plans": len(rows)})))
        for r in rows:
            con.execute("insert or replace into draw(micro_id, slot, lane, draw_id, "
                        "hash_plan, hash_actual, plan, J, outcome, repairs, logq, judge) "
                        "values (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (micro, r["slot"], r["lane"], r["draw_id"],
                         hashlib.sha256(json.dumps(r["plan"]).encode()).hexdigest()[:16],
                         hashlib.sha256(json.dumps(r["actual"]).encode()).hexdigest()[:16],
                         json.dumps(r["plan"]), r["J"], r["outcome"], r["repairs"],
                         r["logq_old"], json.dumps(r["judge"])))
        con.commit()

    def _update_block(self, micro: int, block_id: int) -> None:
        cfg = self.cfg
        lo = block_id * int(cfg.update_every) + 1
        block = [s for s in self.samples if lo <= s["micro"] <= micro]
        t0 = time.time()
        blk = build_plan_block(block, self.sigma,
                               group_key=lambda s: (s["micro"], s["lane"]))
        upd = plan_block_step(self.policy, blk, self.allowed, self.net.n_t,
                              clip=cfg.clip, kl_coef=cfg.kl_coef,
                              batch_size=cfg.micro_batch, lr=cfg.lr,
                              label_ids=self.labels)
        upd.update(block=block_id, micro_lo=lo, micro_hi=micro, seconds=round(
            time.time() - t0, 1), draws=len(block))
        self.block_log.append(upd)
        ckpt = os.path.join(cfg.out_dir, f"adapter_block{block_id}.pt")
        try:
            self.policy.save(ckpt)
            upd["checkpoint"] = ckpt
        except Exception as exc:
            upd["checkpoint"] = f"save failed: {exc}"
        self.store.con.execute("insert or replace into block(block_id, micro_lo, micro_hi, "
                               "policy_id, update_json, checkpoint, seconds) "
                               "values (?,?,?,?,?,?,?)",
                               (block_id, lo, micro, self.policy.version,
                                json.dumps(upd, default=float), upd.get("checkpoint"),
                                upd["seconds"]))
        self.store.con.commit()
        with open(os.path.join(cfg.out_dir, "blocks.json"), "w") as f:
            json.dump(self.block_log, f, indent=1, default=float)
        print(f"[block {block_id}] update={upd.get('updated')} "
              f"reason={upd.get('reason', '')} draws={len(block)} "
              f"audit={ (upd.get('audit') or {}).get('ok') } {upd['seconds']}s", flush=True)

    # ------------------------------------------------------------------ report
    def _report(self) -> dict:
        rows = [s for s in self.samples if s["J"] is not None]
        Js = [s["J"] for s in rows]
        windows = []
        for lo in range(0, len(self.samples), 128):
            win = [s for s in self.samples[lo:lo + 128]]
            js = [s["J"] for s in win if s["J"] is not None]
            windows.append({"window": lo // 128 + 1, "draws": len(win),
                            "completed": len(js),
                            "J_best": min(js) if js else None,
                            "J_median": float(np.median(js)) if js else None,
                            "repairs": sum(s["repairs"] for s in win),
                            "unique_traces": len({tuple(s["actual"]) for s in win})})
        inc = []
        best = None
        for rec in self.micro_log:
            if rec["J_best_micro"] is not None and (best is None
                                                    or rec["J_best_micro"] < best):
                best = rec["J_best_micro"]
            inc.append({"micro": rec["micro"], "best_micro": rec["J_best_micro"],
                        "incumbent": best, "plans": rec["cumulative_plans"]})
        return {"instance": self.cfg.instance, "seed": self.cfg.seed,
                "sigma": self.sigma, "H": self.net.H,
                "config": self.cfg.__dict__, "micro": self.micro_log,
                "blocks": self.block_log, "windows": windows, "incumbent": inc,
                "J_best": min(Js) if Js else None,
                "J_median": float(np.median(Js)) if Js else None,
                "draws": len(self.samples),
                "unique_plans": len({tuple(s["plan"]) for s in self.samples}),
                "unique_traces": len({tuple(s["actual"]) for s in self.samples}),
                "seconds": round(time.time() - self.t_start, 1)}
