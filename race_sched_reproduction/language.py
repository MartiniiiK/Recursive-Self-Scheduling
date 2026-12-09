"""OpenAI-compatible transport, explicit test double and event-triggered reflection."""
from copy import deepcopy
import json
import heapq
import os
import random

from dispatch import apply, choices, priority


class Client:
    def __init__(self, model, fixture, base_url):
        self.calls = 0
        self.model = model
        self.fixture = fixture
        if not fixture:
            from openai import OpenAI
            if not model or not os.environ.get("OPENAI_API_KEY"):
                raise ValueError("Set --model and OPENAI_API_KEY, or explicitly use --fixture.")
            self.api = OpenAI(base_url=base_url or os.environ.get("OPENAI_BASE_URL"))

    def generate(self, prompt, n=1, temperature=0.0, top_p=1.0, **kwargs):
        self.calls += 1
        if self.fixture:
            if "must propose dispatching strategy plans" in prompt:
                value = {"plans": [{"name": "FIFO", "description": "Stable queue ordering",
                                    "focus_metrics": ["makespan"], "constraints": {}}]}
            elif "Each feedback object" in prompt:
                value = {"continue_iterations": False, "feedback": []}
            elif "optimized_priority" in prompt:
                field = "delta" if "timed Petri net" in prompt else "job_id"
                value = {"code": f"def optimized_priority(obs, action, env):\n    return -float(action['{field}'])"}
            elif "Strategic Experience" in prompt:
                value = {"advice": "Favor short operations when queues are similar."}
            else:
                value = {"action": 0}
            return [json.dumps(value)] * n
        result = self.api.chat.completions.create(model=self.model, messages=[{"role": "user", "content": prompt}],
                                                  n=n, temperature=temperature, top_p=top_p)
        return [choice.message.content or "" for choice in result.choices]


class LanguageDispatcher:
    def __init__(self, client, reflect, seed):
        self.client = client
        self.reflect = reflect
        self.rng = random.Random(seed)
        self.signature = None
        self.advice = ""
        self.reflections = 0

    def project(self, env, first, horizon):
        # Preserve visible processing and completions, suppress unknown future disturbances.
        scratch = deepcopy(env)
        sim = scratch._sim
        sim._event_heap = [event for event in sim._event_heap if event[2] == "op_complete"]
        heapq.heapify(sim._event_heap)
        sim.jobs = {k: j for k, j in sim.jobs.items() if j.status != "not_arrived"}
        sequence = []
        start = sim.time
        pick = first
        for _ in range(horizon):
            legal = choices(scratch)
            if not legal:
                break
            pick = pick or priority(self.rng.randrange(12), legal)
            sequence.append([pick.job, pick.machine])
            scratch.step({"job_id": pick.job, "machine_id": pick.machine})
            pick = None
        finish = max([sim.time] + list(sim.machine_busy_until))
        return {"elapsed": finish-start, "sequence": sequence}

    def choose(self, env, candidates):
        sim = env._sim
        visible = tuple(sorted(j.job_id for j in sim.jobs.values() if j.status != "not_arrived"))
        cancelled = tuple(sorted(j.job_id for j in sim.jobs.values() if j.status == "cancelled"))
        broken = tuple(sorted(m.machine_id for m in sim.machines.values() if m.is_down(sim.time)))
        signature = (visible, cancelled, broken)
        if self.reflect and signature != self.signature:
            for horizon in (12, 3):
                starts = [None] * 4 if horizon == 12 else candidates
                projections = [self.project(env, first, horizon) for first in starts]
                ordered = sorted(projections, key=lambda r: r["elapsed"])
                prompt = ("Distill Strategic Experience for dispatching. Compare the best and worst simulated "
                          "continuations; return JSON with a string advice field. " +
                          json.dumps({"prior": self.advice, "best": ordered[0], "worst": ordered[-1]}))
                self.advice = str(json.loads(self.client.generate(prompt)[0])["advice"])
            self.signature = signature
            self.reflections += 1
        prompt = ("Select one legal job-machine action to minimize makespan. Return JSON with integer "
                  "action (zero-based index). " + json.dumps({"time": sim.time, "advice": self.advice,
                  "actions": [vars(a) for a in candidates]}))
        result = json.loads(self.client.generate(prompt)[0])["action"]
        if type(result) is not int or not 0 <= result < len(candidates):
            raise ValueError(f"Invalid dispatch index: {result!r}")
        return candidates[result]
