"""Bridge the author's standalone agent to the public dsbx JMS backend."""
import ast
import json
import os
import random
from queue import Empty

from upstream import location


def gp_agent():
    from dsbx.Agents.GPAdapter import GPAgent
    # The reference CLI imports Unix resource, even to build this platform-independent agent.
    path = location("bench") / "src/dsbx/Agents/CLI.py"
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "rule_expr"
                                                 for t in node.targets):
            return GPAgent(ast.literal_eval(node.value))
    raise RuntimeError("Missing archived GP expression in pinned release")


def race_agent(client, cfg, path, validation, seed, log_dir):
    from dsbx.Agents.RacePaper import async_worker
    from dsbx.Agents.RacePaper.agent import AsyncDualStreamAgent
    from dsbx.Agents.RacePaper.sandbox_eval import JMSEvalInstance, evaluate_candidate_rule_jms
    with path.open(encoding="utf-8") as f:
        static = json.loads(f.readline())["static_info"]
    sources = sorted((validation or path.parent).glob("*.jsonl"))
    sources = [s for s in sources if s.resolve() != path.resolve()]
    random.Random(seed).shuffle(sources)
    instances = [JMSEvalInstance(s, seed+i) for i, s in enumerate(sources[:cfg.eval_pool_size])]
    if len(instances) < cfg.eval_min_episodes:
        raise ValueError("Provide --validation with enough separate JMS-format cases for paired validation")
    os.environ["DYNA_SCHEDBENCH_RUN_LOG_DIR"] = str(log_dir)

    class PublicPool:
        def acquire_for_eval(self, max_episodes):
            return instances[:max_episodes]

    pool = PublicPool()

    class PublicAgent(AsyncDualStreamAgent):
        def _build_model_summary(self, model):
            return {"num_jobs": static["num_jobs"], "num_machines": static["num_machines"],
                    "run_name": path.stem, "seed": seed}

        def _get_or_create_jms_eval_pool(self, env):
            return pool

        def _maybe_submit_task(self, env, obs, legal_actions):
            if self._worker is None:
                return
            if self._trigger.should_trigger(self._global_step) and (
                    self._perf_trigger is None or not self.cfg.use_performance_trigger
                    or self._perf_trigger.should_trigger(self._global_step)):
                rule = self._rules.get_active_rule()
                payload = self._build_obs_payload(obs=obs, legal_actions=legal_actions,
                                                  env=env, baseline_rule=rule.rule)
                task = async_worker.CoderTask(None, rule.rule, self._build_model_summary(None),
                                              payload, rule.name, self._global_step)
                self._n_codegen_triggers += 1
                self._n_codegen_submitted += int(self._worker.submit_task(task))

    class JMSWorker(async_worker.AsyncCoderWorker):
        def _loop(self):
            self.error = None
            while self._running:
                try:
                    task = self._task_q.get(timeout=.1)
                except Empty:
                    continue
                try:
                    self._n_tasks_processed += 1
                    self._handle_task(task)
                except Exception as exc:
                    self.error = exc
                finally:
                    self._task_q.task_done()

        def finish(self):
            self._task_q.join()
            self._running = False
            self._thread.join()
            if self.error:
                raise RuntimeError("Asynchronous rule evaluation failed") from self.error

    # Upstream sync dispatches to JMS but its async worker assumes an InputModel.
    # This module is freshly mounted in this process for this one run.
    def worker_evaluate(*, model, **kwargs):
        return evaluate_candidate_rule_jms(**kwargs)
    async_worker.evaluate_candidate_rule = worker_evaluate
    from dsbx.Agents.RacePaper import agent as agent_module
    agent_module.AsyncCoderWorker = JMSWorker
    agent = PublicAgent(client, cfg)
    if agent._worker:
        agent._worker._eval_events_pool = pool
    return agent
