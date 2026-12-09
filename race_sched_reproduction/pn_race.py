"""Two-stream RACE-Sched port with paired RSS rollouts on separate PN instances."""
import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import math

from pn_env import fire, finished, menu, new_task, observation, report
from upstream import load_race


def check_formula(code):
    """Accept only a single numeric priority expression over public PN features."""
    tree = ast.parse(code)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Expected one function")
    fn = tree.body[0]
    if (fn.name != "optimized_priority" or fn.decorator_list or fn.returns or getattr(fn, "type_params", ())
            or [arg.arg for arg in fn.args.args] != ["obs", "action", "env"]
            or any(arg.annotation for arg in fn.args.args) or fn.args.defaults or fn.args.kw_defaults
            or fn.args.vararg or fn.args.kwarg or fn.args.posonlyargs or fn.args.kwonlyargs
            or len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return)):
        raise ValueError("Expected optimized_priority(obs, action, env) with a single return")
    allowed = (ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.UnaryOp, ast.USub, ast.UAdd,
               ast.Constant, ast.Load, ast.Name, ast.Subscript, ast.Call, ast.IfExp, ast.Compare,
               ast.Lt, ast.Gt, ast.LtE, ast.GtE, ast.Eq, ast.NotEq)
    numeric = {"float", "min", "max", "abs"}
    for node in ast.walk(fn.body[0].value):
        if not isinstance(node, allowed):
            raise ValueError("Unsupported priority expression")
        if isinstance(node, ast.Name) and node.id not in numeric | {"action", "obs"}:
            raise ValueError("Unknown name in priority expression")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in numeric
                                              and not node.keywords):
            raise ValueError("Unsupported function in priority expression")


def pick(rule, task, rows):
    obs = observation(task)
    scores = [float(rule(obs, a, None)) for a in rows]
    if not all(math.isfinite(s) for s in scores) or getattr(rule, "_error_count", 0):
        raise ValueError("Invalid priority on a PN candidate")
    return rows[max(range(len(rows)), key=scores.__getitem__)]


class PNRace:
    def __init__(self, client, validation, limit, interval, repository):
        load_race()
        from dsbx.Agents.RacePaper.agentic import CriticAgent, PlannerAgent
        from dsbx.Agents.RacePaper.coder import LLMCoder
        from dsbx.Agents.RacePaper.config import LLMCoderConfig
        from dsbx.Agents.RacePaper.rules import RuleManager
        from dsbx.Agents.RacePaper.repository import RuleRepository

        class PetriCoder(LLMCoder):
            def _build_prompt_for_plan(self, model_summary, obs_example, baseline_name, plan, objective_metric=None):
                return ("Write a dispatch priority for a timed Petri net to minimize makespan. "
                        "Higher score fires first. Use only one return expression of numeric features "
                        "action['delta'] (clock advance), action['op_t'] (new processing time), "
                        "action['cp'] (remaining critical path), action['conflict'], action['queued'], "
                        "action['newly'], action['kept']. Arithmetic, min, max, abs are supported. "
                        "Return only JSON with field code, containing Python function "
                        "def optimized_priority(obs, action, env): followed by its return statement. "
                        f"Plan: {plan.description}. Example actions: {json.dumps(obs_example['action_sample'])}")

            def _parse_and_compile(self, raw):
                try:
                    obj = json.loads(raw)
                    check_formula(obj["code"])
                except (ValueError, TypeError, KeyError, SyntaxError, AttributeError):
                    return None
                return super()._parse_and_compile(raw)

        cfg = LLMCoderConfig(n_candidates=1, agentic_max_plans=1)
        self.manager = RuleManager(lambda obs, a, env: -a["op_t"], "PN-SPT")
        self.planner, self.coder, self.critic = PlannerAgent(client,cfg), PetriCoder(client,cfg), CriticAgent(client,cfg)
        self.repo = RuleRepository(str(repository)) if repository else None
        self.validation, self.limit, self.interval = validation, limit, interval
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.events, self.applied_versions = [], []
        self.summary = None

    def evaluate(self, rule):
        scores = []
        for name in self.validation:
            task = new_task(name, self.limit)
            while not finished(task):
                fire(task, pick(rule, task, menu(task)))
            scores.append(report(task)["makespan"])
        return scores

    def improve(self, payload, decision):
        base = self.manager.get_active_rule()
        before = self.evaluate(base.rule)
        accepted = False
        history = {}
        attempts = []
        for _ in range(2):
            plans = self.planner.plan_strategies(self.summary, payload, base.name, history=history)
            if not plans:
                attempts.append({"candidates": [], "reason": "no usable plan"})
                break
            candidates = self.coder.build_candidates_from_plans(self.summary, payload, base.name, plans)
            if not candidates:
                attempts.append({"candidates": [], "reason": "no usable priority formula"})
                break
            summaries = []
            winner = None
            for i, cand in enumerate(candidates):
                try:
                    after = self.evaluate(cand.rule)
                    better = (all(v is not None for v in after)
                              and (any(v is None for v in before) or sum(after) < sum(before)))
                except (ValueError, ArithmeticError) as err:
                    after, better = [], False
                    cand.info["invalid_on_validation"] = str(err)
                ev = dict(accepted=better, incumbent=before, candidate=after)
                summaries.append(dict(index=i, name=cand.name, code=cand.info["code"], eval=ev))
                if better and (winner is None or sum(after) < winner[0]):
                    winner = (sum(after), cand)
            critic = self.critic.analyze(base.name, self.summary, summaries)
            history = {"candidates": summaries, "feedback": [asdict(f) for f in critic.feedbacks]}
            attempts.append(history)
            if winner:
                best = winner[1]
                best.info["eval"] = summaries[candidates.index(best)]["eval"]
                self.manager.update_rule(best)
                if self.repo:
                    self.repo.add_from_rule(best, self.summary)
                accepted = True
            if accepted or not critic.continue_iterations:
                break
        return dict(submitted_at_decision=decision, validation=self.validation, accepted=accepted, attempts=attempts)

    def choose(self, task, rows):
        d = len(task.steps)
        payload = {"state_profile": observation(task), "action_sample": rows}
        if self.summary is None:
            self.summary = dict(run_name=task.instance, num_jobs=task.roller.pf.n_jobs,
                                num_machines=int(task.roller.pf.is_res.sum()), domain="RSS timed Petri net")
            if self.repo:
                warm = self.repo.find_best_for(self.summary)
                if warm:
                    self.manager.update_rule(warm)
            # Perform one validation before the short target run so a real model can influence dispatch.
            self.events.append(self.improve(payload, d))
        if self.future and self.future.done():
            self.events.append(self.future.result())
            self.future = None
        if d and d % self.interval == 0 and self.future is None:
            self.future = self.pool.submit(self.improve, payload, d)
        active = self.manager.get_active_rule()
        self.applied_versions.append(active.version)
        return pick(active.rule, task, rows)

    def close(self):
        try:
            if self.future:
                self.events.append(self.future.result())
        finally:
            self.pool.shutdown(wait=True)
