"""RSS backend for the pinned upstream RACE controller and sandbox evaluator."""
from dataclasses import asdict
import importlib
import json
import math
from pathlib import Path
import re
import sys
import time
from uuid import uuid4

from pn_env import fire, finished, menu, new_task, observation, report
from upstream import load_race

# Role markers are the same strings the upstream agents put in their prompts.
PROMPT_ROLES = (("must propose dispatching strategy plans", "planner"),
                ("Each feedback object", "critic"),
                ("optimized_priority", "coder"))


def role_of(prompt):
    for marker, role in PROMPT_ROLES:
        if marker in prompt:
            return role
    return "other"


def count_tokens(tokenizer, text):
    if tokenizer is None:
        return len(text.split())
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def repair_code(code):
    """Undo the malformed-output patterns the local model emits; report each."""
    repairs = []
    fixed = re.sub(r"\\+n", "\n", code)
    fixed = re.sub(r"\\+t", "\t", fixed)
    if fixed != code:
        repairs.append("json-double-escaped-whitespace")
    code, fixed = fixed, re.sub(r"\)\s*:\s*:", "):", fixed)
    if fixed != code:
        repairs.append("duplicated-signature-colon")
    lines = fixed.split("\n")
    if lines and lines[0].lstrip().startswith("def ") and not lines[0].rstrip().endswith(":"):
        lines[0] = lines[0].rstrip() + ":"
        fixed = "\n".join(lines)
        repairs.append("missing-signature-colon")
    return fixed, repairs


class PNPrompts:
    """Translate the environment contract; retain upstream role, history and output protocol."""
    def __init__(self, client, transcript=None):
        self.client = client
        self.transcript = transcript

    def generate(self, prompt, **kwargs):
        rewritten = self.rewrite(prompt)
        started = time.time()
        replies = self.client.generate(rewritten, **kwargs)
        if self.transcript is not None:
            tokenizer = getattr(self.client, "tokenizer", None)
            self.transcript.append(dict(
                index=len(self.transcript), role=role_of(rewritten),
                input_tokens=count_tokens(tokenizer, rewritten),
                output_tokens=[count_tokens(tokenizer, reply) for reply in replies],
                seconds=round(time.time() - started, 3),
                prompt=rewritten, replies=list(replies),
                kwargs={k: v for k, v in kwargs.items() if k != "prompt"}))
        return replies

    @staticmethod
    def rewrite(prompt):
        start = prompt.find("High-level scheduling objectives:")
        if start >= 0:
            end = prompt.find("Provided context samples:", start)
            if end < 0:
                end = prompt.index("Your task:", start)
            prompt = (prompt[:start] +
                      "RSS timed Petri net. Each candidate is one enabled transition. "
                      "The sole measured objective is makespan, the sum of RSS clock increments to completion. "
                      "Validation baseline_value and candidate_value are mean makespans across the same "
                      "instances. Only makespan is measured. Higher priority fires first. "
                      "Use obs and action for PN data. obs contains time, marking, remaining token times and ready_ops. "
                      "action contains transition, job_id, input_places, resources, op_t (processing time), "
                      "cp (remaining critical path), ops (remaining operations), jobrem (remaining job work), "
                      "delta (clock increment), slack, newly, kept, conflict, queued and fifo. "
                      "The action sample shows actual candidates and their baseline scores.\n\n" +
                      prompt[end:])
            prompt = re.sub(r"Valid metric keys: [^\n]*", "Valid metric keys: makespan", prompt)
            prompt = re.sub(r"- STATE_PROFILE is [^\n]*", "- STATE_PROFILE describes the observed PN state.", prompt)
            prompt = re.sub(r"- 'state_profile':[^\n]*", "- 'state_profile': summary of the observed PN state.", prompt)
            prompt = re.sub(r"- 'action_sample':[^\n]*", "- 'action_sample': eligible PN transitions and their features.", prompt)
        return prompt


def json_finite(data):
    if isinstance(data, dict):
        return {k: json_finite(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [json_finite(v) for v in data]
    if isinstance(data, float) and not math.isfinite(data):
        return None
    return data


def pn_observation(task, rows):
    obs = observation(task)
    obs["ready_ops"] = [dict(row, process_time=row["op_t"], remaining_work=row["jobrem"],
                             remaining_ops=row["ops"]) for row in rows]
    return obs


class UnfinishedRollout(Exception):
    """A PN deadlock or truncated episode has no makespan."""


class ValidationPool:
    def __init__(self, module, names, seed):
        self.cases = [module.JMSEvalInstance(Path(name), seed+i) for i, name in enumerate(names)]

    def acquire_for_eval(self, max_episodes):
        return self.cases[:max_episodes]


class PNRace:
    def __init__(self, client, validation, limit, interval, repository, *, sync_interval=0,
                 performance_trigger=True, seed=7, transcript_path=None):
        # The upstream evaluator imports its rollout function at module level. Isolate these
        # bindings per run so the JMS backend and simultaneous PN agents cannot affect each other.
        self.module = load_race("RacePN_" + uuid4().hex)
        module = self.module.__name__
        agent = importlib.import_module(module + ".agent")
        worker = importlib.import_module(module + ".async_worker")
        sandbox = importlib.import_module(module + ".sandbox_eval")
        self.cfg = cfg = agent.LLMCoderConfig(repository_path=str(repository))
        if interval is not None:
            cfg.max_steps_between_updates = interval
        cfg.force_sync_codegen_interval = sync_interval
        cfg.use_performance_trigger = performance_trigger
        self.validation = list(validation)
        if len(set(validation)) != len(validation) or len(validation) < cfg.eval_min_episodes:
            raise ValueError(f"Provide at least {cfg.eval_min_episodes} distinct PN validation instances")
        pool = ValidationPool(sandbox, validation, seed)
        self.evaluations = []
        self.applied_versions = []
        self.decision_sources = []
        self.transcript = []
        self.repairs = []
        self.transcript_path = transcript_path
        self.seed = seed
        self.summary = None

        class PNView(agent.DynaSchedEnv):
            # The author's controller selects its JSONL backend when model is None.
            def __init__(self):
                self.model = None

        self.view = PNView()

        def rollout(path, rule, max_steps, *, rollout_label, **unused):
            task = new_task(str(path), min(limit, max_steps))
            while not finished(task):
                rows = menu(task)
                chosen = agent.choose_action_by_rule(rule, pn_observation(task, rows), rows, self.view)
                fire(task, chosen)
            result = report(task)
            entry = {"instance": str(path), "role": rollout_label, "outcome": result["outcome"],
                     "makespan": result["makespan"]}
            self.evaluations[-1]["rollouts"].append(entry)
            if result["makespan"] is None:
                raise UnfinishedRollout
            return {"makespan": result["makespan"]}

        sandbox._run_single_rollout_jms = rollout

        def evaluate(*, model=None, **kwargs):
            candidate = kwargs["candidate_rule"]
            event = {"metric": "makespan", "code": getattr(candidate, "_pn_code", None),
                     "minimum_episodes": kwargs["cfg"].eval_min_episodes, "rollouts": [], "accepted": False}
            self.evaluations.append(event)
            try:
                result = sandbox.evaluate_candidate_rule_jms(**kwargs)
            except UnfinishedRollout:
                event["reason"] = "undefined makespan"
                return None
            if result is not None:
                event.update(asdict(result))
                if result.episodes_used < event["minimum_episodes"]:
                    event["reason"] = "minimum episode count not reached"
            return result

        agent.evaluate_candidate_rule_jms = evaluate
        worker.evaluate_candidate_rule = evaluate

        def repair_raw(raw):
            """Retry a rejected reply after undoing the model's formatting slips."""
            try:
                obj = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                return None
            code = obj.get("code") or obj.get("python_code")
            if not isinstance(code, str):
                return None
            fixed, repairs = repair_code(code)
            if not repairs:
                return None
            obj.pop("python_code", None)
            obj["code"] = fixed
            self.repairs.append(dict(repairs=repairs, before=code, after=fixed))
            return json.dumps(obj)

        class RecordedCoder(agent.LLMCoder):
            def _parse_and_compile(self, raw):
                parsed = super()._parse_and_compile(raw)
                if parsed is None:
                    text = repair_raw(raw)
                    if text is not None:
                        parsed = super()._parse_and_compile(text)
                if parsed is not None:
                    parsed.rule._pn_code = parsed.info["code"]
                return parsed

        agent.LLMCoder = worker.LLMCoder = RecordedCoder

        class PNWorker(worker.AsyncCoderWorker):
            def _loop(self):
                self.failure = None
                while True:
                    item = self._task_q.get()
                    if item is None:
                        return
                    try:
                        self._n_tasks_processed += 1
                        self._handle_task(item)
                    except Exception as error:
                        self.failure = error

            def finish(self):
                self._task_q.put(None)
                self._thread.join()
                if self.failure:
                    raise RuntimeError("RACE worker failed") from self.failure

        agent.AsyncCoderWorker = PNWorker
        outer = self

        class Controller(agent.AsyncDualStreamAgent):
            def _build_model_summary(self, model):
                return outer.summary

            def _get_or_create_jms_eval_pool(self, env):
                return pool

            def _build_state_profile(self, obs, env):
                profile = super()._build_state_profile(obs, env)
                profile.update(marking=obs["marking"], remaining=obs["remaining"])
                return profile

            def _build_action_sample(self, *, obs, legal_actions, env, baseline_rule, top_k):
                scored = [dict(row, baseline_score=float(baseline_rule(obs, row, env))) for row in legal_actions]
                scored.sort(key=lambda row: row["baseline_score"], reverse=True)
                return dict(top_k=top_k, num_legal_actions=len(scored), scored=True, actions=scored[:top_k])

            def _update_performance_signal(self, env, obs):
                if self._perf_trigger is not None:
                    self._perf_trigger.update(outer.completed / (obs["time"] or 1.))

        self.controller = Controller(PNPrompts(client, self.transcript), cfg)
        # A PN transition already includes its route; SPT must use that transition's own duration.
        self.controller._rules = agent.RuleManager(lambda obs, action, env: -action["op_t"], name="PN-SPT")
        if self.controller._worker:
            self.controller._worker._eval_events_pool = pool
        self.controller.reset({})

    def choose(self, task, rows):
        pn = task.roller.pn
        sinks = (pn.GoalM > 0) & (pn.StartM == 0)
        if self.summary is None:
            self.summary = dict(run_name=task.instance, num_jobs=int(pn.GoalM[sinks].sum()),
                                num_machines=int(task.roller.pf.is_res.sum()), seed=self.seed)
        self.completed = int(task.sim.M[sinks].sum())
        chosen = self.controller.act(pn_observation(task, rows), rows, self.view)
        rule = self.controller._rules.get_active_rule()
        self.applied_versions.append(rule.version)
        self.decision_sources.append("forced" if len(rows) == 1 else
                                     "initial" if rule.version == 0 else
                                     "generated" if self.controller._n_rule_switches or self.controller._n_force_sync_success
                                     else "repository")
        return chosen

    def close(self):
        try:
            if self.controller._worker:
                self.controller._worker.finish()
            self.stats = self.controller.get_stats()
        finally:
            if self.transcript_path is not None:
                self.transcript_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.transcript_path, "w", encoding="utf-8") as handle:
                    for entry in self.transcript:
                        handle.write(json.dumps(json_finite(entry)) + "\n")
            for name in list(sys.modules):
                if name == self.module.__name__ or name.startswith(self.module.__name__ + "."):
                    sys.modules.pop(name)
            self.module._source_directory.cleanup()

    def diagnostics(self):
        entries = self.transcript
        by_role = {}
        for entry in entries:
            counts = by_role.setdefault(entry["role"], dict(calls=0, input_tokens=0, output_tokens=0))
            counts["calls"] += 1
            counts["input_tokens"] += entry["input_tokens"]
            counts["output_tokens"] += sum(entry["output_tokens"])
        calls = len(entries)
        return json_finite(dict(
            protocol="upstream-race-pn-v3", validation=self.validation,
            config=asdict(self.cfg), upstream=self.stats,
            updates=self.evaluations, candidates_evaluated=len(self.evaluations),
            rule_version_by_decision=self.applied_versions,
            decision_source=self.decision_sources,
            generated_rule_decisions=self.decision_sources.count("generated"),
            model_calls_by_role=by_role if by_role else {},
            total_input_tokens=sum(e["input_tokens"] for e in entries),
            total_output_tokens=sum(sum(e["output_tokens"]) for e in entries),
            mean_input_tokens=(sum(e["input_tokens"] for e in entries) / calls) if calls else 0.,
            mean_output_tokens=(sum(sum(e["output_tokens"]) for e in entries) / calls) if calls else 0.,
            mean_seconds_per_call=(sum(e["seconds"] for e in entries) / calls) if calls else 0.,
            code_repairs=self.repairs,
            transcript=str(self.transcript_path) if self.transcript_path else None))
