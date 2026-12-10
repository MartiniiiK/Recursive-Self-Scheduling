"""Run one intention-to-execution experiment on the verified RSS schedule archive."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from .agent_proposal import AgentProposalV2Config, AgentProposalV2Runner
from .composition import content_id, pn_state
from .dynamic_replay import DynamicReplay
from .exec import verify_trace
from .i2e import (EvidenceComparison, IntentionDomain, IntentionHistory,
                  feedback_scale, paired_feedback, render_intention)
from .record_search import _rng
from .replay_controller import LABELS, ReplayController
from .schedule_grpo import build_i2e_plan_block, i2e_plan_block_step, i2e_utility


PLAN_PROTOCOL = "i2e_plan_tokens"


@dataclass
class I2EConfig(AgentProposalV2Config):
    profile: str = "i2e"
    protocol: str = "rss/i2e-replay-v2"
    bootstrap_keep: Optional[int] = None
    subgroup_size: int = 4
    replay_budget: int = 8
    reuse_evals: int = 0
    policy_epochs: int = 2
    intention_enabled: bool = True
    policy_update_enabled: bool = True
    delta_min: float = 0.02


class I2ERunner(AgentProposalV2Runner):
    def __init__(self, policy, net, index, cfg: I2EConfig):
        if (cfg.subgroup_size < 2 or cfg.slots < 2 * cfg.subgroup_size or
                cfg.slots % (2 * cfg.subgroup_size)):
            raise ValueError("slots must be a multiple of twice subgroup size (at least two)")
        if not 0 <= cfg.replay_budget <= 32 or cfg.reuse_evals < 0:
            raise ValueError("invalid replay or suffix evaluation budget")
        if (cfg.update_every < 1 or cfg.policy_epochs < 1 or cfg.delta_min <= 0 or
                cfg.token_budget < 1):
            raise ValueError("invalid update interval, policy epochs, or utility floor")
        if index is not None and index.stats.get("truncated"):
            raise ValueError("I2E requires a complete goal-reachable marking index")
        super().__init__(policy, net, index, cfg)
        self.protocol, self.profile = cfg.protocol, cfg.profile
        roller = self._roll()
        self.replay = DynamicReplay(net.name, pn_state(roller.M0, roller.R0),
                                    inspection_limit=cfg.replay_budget)
        self.replay_controller = ReplayController(self.replay, self._option_draw,
                                                  self._instance_line(), LABELS[:net.n_t],
                                                  prompt_fits=self._prompt_fits)
        self.intentions = IntentionHistory()
        self.previous_intention = ()
        self.feedback = {}
        self.pending = []
        self.initial_utilities = []
        self.work_scale = max(1.0, self.sigma)
        self.delta_scale = cfg.delta_min
        self.out = Path(cfg.out_dir)

    @staticmethod
    def _messages(role, *sections):
        return [{"role": "system", "content": role},
                {"role": "user", "content": "\n\n".join(sections)}]

    def _labels(self, n):
        return self.policy.schedule_labels(n)

    def _grammar(self):
        from .full_schedule import abstract_enabled, abstract_fire, job_marking

        initial = job_marking(self.net, self.net.start)

        @lru_cache(maxsize=65536)
        def marking(prefix):
            return abstract_fire(self.net, marking(prefix[:-1]), prefix[-1]) if prefix else initial

        def allowed(prefix):
            return np.flatnonzero(abstract_enabled(self.net, marking(tuple(prefix)))).tolist()

        return allowed

    def _option_draw(self, messages, kind, steps, n, allowed):
        if kind.startswith("replay_") and not self._prompt_fits(messages):
            raise ValueError(f"token budget insufficient for the complete {kind} menu")
        ids, sha = self._encode(messages, kind)
        rows = self.policy.sample_schedule_batch([ids], allowed, steps, n,
                                                 temperature=self.cfg.temperature,
                                                 label_ids=self._labels(n), batch_size=1)
        self.cost["model_calls"] += 1
        return rows[0]["plan"], sha

    def _prompt_fits(self, messages):
        return len(self.policy.encode_schedule_prompt(messages)) <= self.cfg.token_budget

    def _bootstrap(self):
        super()._register_bootstrap()
        self._seed_views_from_bootstrap()
        for ref in self.view.routes.values():
            self.replay.insert(ref)
        self.delta_scale = feedback_scale(self.initial_utilities, self.cfg.delta_min)
        self.store.con.commit()

    def summary(self):
        summary = super().summary()
        summary.update(profile=self.profile, protocol=self.protocol, work_scale=self.work_scale,
                       initial_utility_iqr_scale=self.delta_scale)
        return summary

    def _reconstruct_pool(self):
        from .schedule_sft import (bootstrap_pool, select_unique_sft_examples,
                                   train_examples)

        ids, sha = self._encode(self._plan_messages("No prior evidence.", "", ""), "bootstrap")
        samples = bootstrap_pool(self.policy, self.net, self.index, ids,
                                 self.cfg.bootstrap_pool, self.allowed,
                                 temperature=self.cfg.temperature, batch_size=16)
        self.cost["model_calls"] += math.ceil(self.cfg.bootstrap_pool / 16)
        verified = []
        version = self.policy.version
        for sample in samples:
            dec = sample["dec"]
            if dec is not None:
                self.cost["sim_firings"] += len(dec.actions)
            good = bool(sample["replay_ok"] and sample["J"] is not None)
            self.initial_utilities.append(i2e_utility(sample["J"], self.work_scale,
                                                       verified_completed=good))
            if good:
                verified.append(sample)
        examples, sft_counts = select_unique_sft_examples(samples, self.net, self.index,
                                                         keep_best=self.cfg.bootstrap_keep)
        selected = {example.executed: example for example in examples}
        archive = {}
        for sample in sorted(verified, key=lambda item: item["J"]):
            order = tuple(sample["dec"].actions)
            archive.setdefault(order, sample)
            target = selected.get(order)
            if target is not None and (target.plan == sample["plan"] and
                                       target.label_ids == sample["label_ids"]):
                archive[order] = sample
        for i, (order, sample) in enumerate(archive.items()):
            dec = sample["dec"]
            tid = f"boot-pool-{i:04d}"
            trace = sample["trace"]
            trace.tag = tid
            self.verified[tid] = trace
            wt = self.witness.add_decoded(tid, 0, "bootstrap", sample["plan"], dec,
                                          source="bootstrap", policy_id=version)
            self._boot_slot -= 1
            self._commit_draw({"slot": self._boot_slot, "lane": "bootstrap", "draw_id": tid,
                               "plan": sample["plan"], "actual": dec.actions, "witness": wt,
                               "J": sample["J"], "outcome": "completed", "replay_ok": True,
                               "moved": dec.reordered, "inserted": dec.repairs,
                               "label_ids": sample["label_ids"], "context_sha": sha,
                               "policy_version": version,
                               "relation": {"selected_for_sft": order in selected},
                               "origin_reason": "verified initialization execution"}, 0)
        training = train_examples(self.policy, examples, self.allowed, self.net.n_t,
                                  epochs=self.cfg.bootstrap_epochs, lr=self.cfg.sft_lr,
                                  batch_size=self.cfg.micro_batch, label_ids=self.labels
                                  ) if self.cfg.bootstrap_epochs else {"epochs": 0}
        costs = [sample["J"] for sample in verified]
        return {"source": "i2e_bootstrap", "pool": len(samples), "completed": len(verified),
                "distinct_verified": len(archive), "J_best": min(costs, default=None),
                **sft_counts, "training": training,
                "policy_version_before": version, "policy_version_after": self.policy.version}

    def _retrieve_for_intention(self, r):
        routes = self.feedback.get("recent_routes", {})
        prior_routes = ", ".join(f"{ordinal} (J={cost:g})" for ordinal, cost in routes.items())
        return self.replay_controller.request(
            f"Round {r}. Incumbent makespan {self.ledger.best_J}.\n"
            f"Verified routes from the previous round: {prior_routes or 'none'}.\n"
            + self._feedback_text())

    def _comparisons(self, result):
        if result is None or not result.records:
            return []
        measured = {record.segment: record.cost for record in result.records}
        reference = self.replay.anchor_segment(result)
        if reference is not None:
            measured[reference] = self.replay.describe(result.node)["D"]
        segment = min(measured, key=measured.get)
        actions = self.replay.route(segment).actions
        return [EvidenceComparison(actions, self.replay.route(other).actions,
                                   segment.lo, other.lo, gap=cost - measured[segment])
                for other, cost in measured.items() if cost > measured[segment]]

    def _bounded_contexts(self, evidence, make_messages, *, report_lines=False):
        lines = evidence.splitlines()
        while True:
            contexts = make_messages("\n".join(lines))
            length = max(len(self.policy.encode_schedule_prompt(m)) for m in contexts.values())
            if length <= self.cfg.token_budget:
                return (contexts, len(lines)) if report_lines else contexts
            if not lines:
                raise ValueError("token budget is too small for the required schedule instructions")
            lines.pop()

    def _choose_intention(self, r, result, evidence):
        if not self.cfg.intention_enabled:
            return (), {"enabled": False}
        domain = IntentionDomain.from_evidence(self.net, self._comparisons(result),
                                               retained=(self.previous_intention,))
        prior = self._feedback_text() + f"\nLast tested: {render_intention(self.previous_intention)}"
        if self.previous_intention:
            prior += f" (history score {self.intentions.bonus(self.previous_intention):+.3f})"
        proposed, draft_sha = (), None
        if domain.relations:
            relation_menu = "\n".join(f"{LABELS[i+1]} = {render_intention((rel,))}"
                                      for i, rel in enumerate(domain.relations))
            messages = self._bounded_contexts(evidence, lambda text: {"draft": self._messages(
                "Formulate a coordinated resource-order hypothesis from measured schedules. "
                "Use the last tested hypothesis as a possible starting point.",
                text, prior, f"A = finish\n{relation_menu}",
                "Select compatible order preferences by label. Put A after your last preference.")}
            )["draft"]
            labels, draft_sha = self._option_draw(messages, "intention_draft",
                                                  domain.maximum_relations,
                                                  len(domain.relations) + 1,
                                                  domain.proposal_allowed)
            proposed = domain.from_labels(labels)
        candidates = domain.candidates(previous=self.previous_intention, proposed=proposed)
        if len(candidates) == 1:
            return (), {"enabled": True, "draft_prompt": draft_sha, "probabilities": [1.0]}
        options = "\n".join(f"{LABELS[i]} = {render_intention(h)}"
                            for i, h in enumerate(candidates))
        messages = self._bounded_contexts(evidence, lambda text: {"select": self._messages(
            "Select a testable scheduling intention, or abstain.", text, prior, options,
            "Answer with one option label only.")})["select"]
        ids, select_sha = self._encode(messages, "intention_select")
        tokens = self._labels(len(candidates))
        scores = self.policy.score_schedule_tokens(
            [ids] * len(tokens), [[token] for token in tokens],
            lambda prefix: list(range(len(tokens))), len(tokens), temperature=1.0,
            requires_grad=False, batch_size=self.cfg.micro_batch, label_ids=tokens)
        self.cost["model_calls"] += math.ceil(len(tokens) / self.cfg.micro_batch)
        probs = self.intentions.probabilities(candidates, [float(score.sum()) for score in scores])
        selection = int(_rng(self.cfg.seed or 0, r, "intention").choice(len(candidates), p=probs))
        return candidates[selection], {"enabled": True, "draft_prompt": draft_sha,
                                       "selection_prompt": select_sha, "selected_option": selection,
                                       "choices": [render_intention(h) for h in candidates],
                                       "probabilities": [float(p) for p in probs]}

    def _feedback_text(self):
        keys = ("round", "guided_best", "open_best", "guided_verified", "open_verified",
                "delta", "realization", "open_realization", "feedback", "incumbent",
                "executed_suffix_matches", "novel_suffix_executions")
        return "Recent execution: " + json.dumps({k: self.feedback[k] for k in keys
                                                    if k in self.feedback})

    def _plan_messages(self, evidence, feedback, guidance):
        resources = {t: [p for p in self.net.resource_places if self.net.minus[p, t] > 0]
                     for t in range(self.net.n_t)}
        catalog = ", ".join(f"{LABELS[t]}=T{t}" +
                            (f"/P{','.join(map(str, resources[t]))}" if resources[t] else "")
                            for t in range(self.net.n_t))
        return self._messages(
            "Schedule jobs on a timed Petri net. Minimize makespan. Treat a resource order "
            "as a soft preference. Count transition occurrences from zero, starting at the "
            "initial state. A recorded suffix starts at its reported timed state.",
            self._instance_line(), f"# Transition labels and acquired resources\n{catalog}",
            feedback, evidence, f"# Guidance\n{guidance}", self._emit_line())

    def _sample_channels(self, r, replay_context, intention):
        half = self.cfg.slots // 2
        # Trim evidence in lockstep so the two contexts differ only in the guidance field.
        guidance = render_intention(intention) if intention else ""
        template_lines = [self.replay_controller.render_template(t) for t in replay_context.selected]
        evidence = replay_context.evidence
        if template_lines:
            instructions = ("To adopt a template, you can emit its complete firing order or reach "
                            "the same timed state through another valid prefix before using the suffix.")
            evidence = "\n".join([*template_lines, instructions, evidence])
        contexts, kept = self._bounded_contexts(evidence, lambda text: {
            lane: self._plan_messages(text, self._feedback_text(), g)
            for lane, g in (("guided", guidance), ("open", ""))}, report_lines=True)
        provided = replay_context.selected[:min(len(template_lines), kept)]
        prompts = {lane: self._encode(messages, "i2e_proposal") for lane, messages in contexts.items()}
        lanes = [lane for _ in range(half) for lane in ("guided", "open")]
        batch = [prompts[lane][0] for lane in lanes]
        sample = getattr(self.policy, "sample_i2e_schedules", self.policy.sample_schedule_batch)
        proposals = sample(batch, self.allowed, self.net.H, self.net.n_t,
                           temperature=self.cfg.temperature, label_ids=self.labels,
                           batch_size=min(self.cfg.micro_batch, len(batch)))
        self.cost["model_calls"] += math.ceil(len(batch) / self.cfg.micro_batch)
        if any("logq_old" not in row for row in proposals):
            scores = self.policy.score_schedule_tokens(
                batch, [row["label_ids"] for row in proposals], self.allowed, self.net.n_t,
                temperature=self.cfg.temperature, requires_grad=False,
                batch_size=self.cfg.micro_batch, label_ids=self.labels)
            self.cost["model_calls"] += math.ceil(len(batch) / self.cfg.micro_batch)
            for row, score in zip(proposals, scores):
                row["logq_old"] = float(score.sum())
        if len(proposals) != len(lanes):
            raise RuntimeError("proposal sampler did not return one plan per requested slot")
        rows = []
        version = self.policy.version
        for slot, (lane, proposal) in enumerate(zip(lanes, proposals)):
            group = slot // (2 * self.cfg.subgroup_size)
            draw = {**proposal, "round": r, "slot": slot, "lane": lane, "mode": lane,
                    "context_sha": prompts[lane][1], "policy_version": version,
                    "draw_id": f"r{r:02d}-{lane}-{slot}", "subgroup": group,
                    "group_id": f"{lane}-{group}", "training_protocol": PLAN_PROTOCOL,
                    "temperature": float(proposal.get("temperature", self.cfg.temperature)),
                    "logq": float(proposal["logq_old"]), "parents": []}
            row = self._evaluate_plan(draw, r)
            if row["outcome"] != "completed" or not row["replay_ok"]:
                row["replay_ok"] = False
                row["J"] = None
            rows.append(row)
        return rows, provided

    def _register_route(self, row, r):
        ref, added = super()._register_route(row, r)
        if added:
            self.replay.insert(ref)
        return ref, added

    def _settle_round(self, rows, r):
        for row in rows:
            if not (row["outcome"] == "completed" and row["replay_ok"] and row["J"] is not None):
                continue
            cid = content_id(self.net.name, row["actual"])
            row["duplicate_of"] = cid if cid in self.view.by_content else None
            before = self.ledger.best_J
            # Candidate producers already ran the independent validator before admission.
            answer = self.ledger.submit(row["trace"], row["draw_id"], round_idx=r)
            if answer["improved"]:
                self._write_record(row, r, before)
            self._register_route(row, r)
        self.ledger.end_round(r, decided_n=len(rows), decision_source="i2e")

    def _recombine(self, r, replay_context, proposals):
        if not replay_context.selected or not self.cfg.reuse_evals:
            return []
        result = replay_context.result
        unique = {}
        already_evaluated = {tuple(row["actual"]) for row in proposals if row["replay_ok"]}
        for template in replay_context.selected:
            candidate = self.replay.candidate(result, template.record)
            if candidate is not None and tuple(candidate.actions) not in already_evaluated:
                unique.setdefault(tuple(candidate.actions), candidate)
        rows = []
        for slot, candidate in enumerate(list(unique.values())[:self.cfg.reuse_evals], self.n_slots):
            out = self.replay.verify_candidate(candidate, self._roll().pn, self.net.H,
                                                work_total=self.work_scale)
            raw = out["replay"]
            trace = out["trace"]
            ok, wt = bool(out["ok"]), None
            tid = f"r{r:02d}-reuse-{slot}"
            if raw is not None:
                self.cost["sim_firings"] += len(raw["actions"])
            if ok:
                from .full_schedule import Decoded

                dec = Decoded(actions=raw["actions"], markings=raw["markings"], J=raw["J"],
                              outcome="completed", repairs=0, reordered=0, first_deviation=None,
                              planned=list(candidate.actions), steps=raw["steps"],
                              deltas=raw["deltas"], rs=raw["rs"], g=raw["g"])
                problems = verify_trace(trace, self._roll(), timed_states=raw["rs"])
                ok = not problems
                if ok:
                    wt = self.witness.add_decoded(tid, r, "reuse", candidate.actions, dec,
                                                  source="exact_state_reuse")
                else:
                    out["reason"] = problems[0]
            rows.append({"slot": slot, "draw_id": tid, "mode": "reuse", "lane": "reuse",
                         "plan": list(candidate.actions), "actual": raw["actions"] if raw else [],
                         "J": wt.J if ok else None, "outcome": "completed" if ok else "rejected",
                         "moved": 0, "inserted": 0, "replay_ok": ok, "witness": wt, "trace": trace,
                         "policy_version": proposals[0]["policy_version"],
                         "parents": [ref.to_dict() for ref in candidate.parents],
                         "relation": {"expected_makespan": candidate.expected_cost,
                                      "replay_anchor": result.node,
                                      "parents": out["parents"],
                                      "verification_failure": out.get("reason")},
                         "training_protocol": "verified_reuse"})
        return rows

    def _measure_reuse(self, replay_context, provided, proposals):
        novel = set()
        generated_matches = raw_matches = cross_prefix = 0
        suffixes = [(template.record, self.replay.actions(template.record.segment))
                    for template in provided]
        for row in proposals:
            raw = [record.segment.to_dict() for record, actions in suffixes
                   if row["plan"][-len(actions):] == actions]
            verified = []
            for record, actions in suffixes:
                if not row["replay_ok"] or not self.replay.matches_suffix(
                        replay_context.result, record, row["witness"]):
                    continue
                segment = record.segment
                cut = len(row["actual"]) - len(actions)
                other_prefix = self.replay.route(segment).trace.actions[:segment.lo]
                verified.append({**segment.to_dict(), "cut": cut,
                                 "different_prefix": row["actual"][:cut] != other_prefix})
            is_novel = False
            if verified:
                order_id = content_id(self.net.name, row["actual"])
                is_novel = order_id not in self.view.by_content
                if is_novel:
                    novel.add(order_id)
            if raw or verified:
                row["relation"] = {**(row.get("relation") or {}), "raw_suffix_matches": raw,
                                   "verified_suffix_matches": verified, "novel_execution": is_novel}
            raw_matches += bool(raw)
            generated_matches += bool(verified)
            cross_prefix += any(match["different_prefix"] for match in verified)
        return {"selected": [t.to_dict() for t in replay_context.selected],
                "provided": [t.to_dict() for t in provided], "raw_matches": raw_matches,
                "generated_matches": generated_matches, "cross_prefix_matches": cross_prefix,
                "novel_executions": len(novel)}

    def _fit_block(self, r):
        samples = self.pending
        block = build_i2e_plan_block(samples, self.work_scale, subgroup_size=self.cfg.subgroup_size,
                                     group_size=self.cfg.slots // 2)
        stats = i2e_plan_block_step(self.policy, block, self.allowed, self.net.n_t,
                                    clip=self.cfg.clip, kl_coef=self.cfg.kl_coef,
                                    batch_size=self.cfg.micro_batch, lr=self.cfg.lr,
                                    epochs=self.cfg.policy_epochs, label_ids=self.labels)
        idx = len(self.block_log) + 1
        stats.update(block=idx, rounds=sorted({s["round"] for s in samples}),
                     policy_version_before=samples[0]["policy_version"],
                     policy_version_after=self.policy.version)
        self.block_log.append(stats)
        self.pending = []
        now = time.time()
        self.store.con.execute("insert into block values (?,?,?,?,?,?,?)",
                               (idx, "done" if stats.get("updated") else "skipped",
                                json.dumps(stats["rounds"]), stats["policy_version_before"],
                                json.dumps(stats), now, now))
        self.store.con.execute("update round set update_json=? where round_id=?",
                               (json.dumps(stats), r))
        self.store.con.commit()

    def round_once(self, r):
        start = time.monotonic()
        self.ledger.start_round()
        before = self.ledger.best_J
        prompt_start = len(self.prompt_log)
        replay_context = self._retrieve_for_intention(r)
        replay_prompts = self.prompt_log[prompt_start:]
        intention, selection = self._choose_intention(r, replay_context.result, replay_context.evidence)
        proposals, provided = self._sample_channels(r, replay_context, intention)
        guided = [row for row in proposals if row["lane"] == "guided"]
        open_ = [row for row in proposals if row["lane"] == "open"]
        feedback = paired_feedback(guided, open_, intention, self.work_scale, self.delta_scale,
                                   self.cfg.subgroup_size)
        if intention:
            self.intentions.record(intention, feedback)
            self.previous_intention = intention
        reuse_metrics = self._measure_reuse(replay_context, provided, proposals)
        reuse = self._recombine(r, replay_context, proposals)
        reuse_metrics.update(direct_evaluated=len(reuse),
                             direct_verified=sum(row["replay_ok"] for row in reuse))
        rows = proposals + reuse
        self.cost["plans"] += len(rows)
        self._settle_round(rows, r)
        history = self.intentions.state()
        serialized_intention = render_intention(intention)
        for row in rows:
            row["relation"] = {**(row.get("relation") or {}), "intention": serialized_intention,
                               "subgroup": row.get("subgroup")}
            self._commit_draw(row, r)
        for lane, group in (("guided", guided), ("open", open_), ("reuse", reuse)):
            costs = [row["J"] for row in group if row["replay_ok"] and row["J"] is not None]
            feedback[f"{lane}_best"] = min(costs, default=None)
            feedback[f"{lane}_verified"] = len(costs)
            feedback[f"{lane}_mean"] = float(np.mean(costs)) if costs else None
        feedback.update(round=r, incumbent=self.ledger.best_J, reuse_evaluated=len(reuse),
                        executed_suffix_matches=reuse_metrics["generated_matches"],
                        novel_suffix_executions=reuse_metrics["novel_executions"])
        feedback["recent_routes"] = {
            self.replay.route_ordinal(content_id(self.net.name, row["actual"])): row["J"]
            for row in rows if row["outcome"] == "completed" and row["replay_ok"]
        }
        self.feedback = feedback
        replay_metrics = replay_context.to_dict()
        replay_metrics.update(model_calls=len(replay_prompts),
                              prompt_tokens=sum(p["n_tokens"] for p in replay_prompts))
        metrics = {"feedback": feedback, "replay": replay_metrics, "reuse": reuse_metrics}
        seconds = time.monotonic() - start
        self.cost["seconds"] += seconds
        self.store.con.execute("insert into round values (?,?,?,?,?,?,?,?,?,?,?)",
                               (r, r - 1, json.dumps({"prompt": replay_context.request_prompt,
                                                     "text": replay_context.evidence}),
                                json.dumps({"intention": serialized_intention,
                                            "relations": [relation.to_dict() for relation in intention]}),
                                json.dumps({**selection, "history": history}), json.dumps(metrics),
                                before, self.ledger.best_J, seconds, None, time.time()))
        self.store.con.commit()
        if self.cfg.policy_update_enabled:
            self.pending.extend(proposals)
            if r % self.cfg.update_every == 0 or r == self.cfg.rounds:
                self._fit_block(r)
        print(f"[i2e r{r:02d}] guided={feedback['guided_best']} open={feedback['open_best']} "
              f"suffix_matches={reuse_metrics['generated_matches']} "
              f"direct={reuse_metrics['direct_verified']}/{len(reuse)} incumbent={self.ledger.best_J}", flush=True)

    def run(self):
        self.store.con.execute("insert into run(run_id, instance, config_json, seed, started, "
                               "init_ckpt, fingerprint) values (?,?,?,?,?,?,?)",
                               (self.protocol, self.net.name, json.dumps(self.cfg.__dict__),
                                self.cfg.seed, time.time(), self.cfg.init_ckpt, self.net.fingerprint))
        self._bootstrap()
        for r in range(1, self.cfg.rounds + 1):
            self.round_once(r)
        return self.summary()

    def write_reports(self):
        summary = self.summary()
        with (self.out / "rounds.jsonl").open("w", encoding="utf-8") as stream:
            for row in summary.pop("round_rows"):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (self.out / "report.md").write_text(
            f"# RSS I2E on {self.net.name}\n\n"
            f"- Initialization makespan {summary['B0']}\n"
            f"- Best verified makespan {summary['final_J']}\n"
            f"- Sampling rounds {summary['rounds']}\n"
            f"- Model proposals per round {self.cfg.slots}\n"
            f"- Additional exact-state evaluations per round at most {self.cfg.reuse_evals}\n"
            f"- Completed policy updates {sum(bool(b.get('updated')) for b in self.block_log)}\n\n"
            "See `rounds.jsonl` for per-channel results and `record.sqlite` for original plans, "
            "training cohorts, replay records and prompts.\n", encoding="utf-8")
