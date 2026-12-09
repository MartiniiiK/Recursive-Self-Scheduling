"""Protocol regression against the pinned upstream controller on native RSS instances."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from loguru import logger

from language import Client
from pn_env import configure, finished, fire, menu, new_task, report
from pn_race import PNRace
from upstream import ROOT, activate


class RecordingClient(Client):
    def __init__(self):
        super().__init__(None, True, None)
        self.critiques = []
        self.code = ("def optimized_priority(obs, action, env):\n"
                     "    delay = float(action['delta'])\n    return -delay")

    def generate(self, prompt, n=1, **kwargs):
        if "Each feedback object" in prompt:
            history = json.loads(prompt.split("CONTEXT = ", 1)[1])
            self.critiques.append((prompt, history))
        if "optimized_priority" in prompt and "Each feedback object" not in prompt:
            self.calls += 1
            return [json.dumps({"code": self.code})] * n
        return super().generate(prompt, n=n, **kwargs)


class ProtocolTest(unittest.TestCase):
    def dispatch(self, instance, **options):
        client = RecordingClient()
        with tempfile.TemporaryDirectory() as tmp:
            actor = PNRace(client, ["ChenFig5_11", "ChenFig5_33", "ChenFig5_44"],
                           4000, options.pop("interval", None), Path(tmp)/"rules.json", **options)
            task = new_task(instance, 4000)
            try:
                while not finished(task):
                    fire(task, actor.choose(task, menu(task)))
            finally:
                actor.close()
            return report(task), actor.diagnostics(), client

    def test_default_async_dispatch(self):
        result, data, client = self.dispatch("ChenFig5_22")
        self.assertTrue(result["replay_verified"])
        self.assertEqual(result["makespan"], 48.)
        self.assertEqual((client.calls, data["candidates_evaluated"]), (0, 0))

    def test_sync_feedback_contract(self):
        result, data, client = self.dispatch("ChenFig5_22", sync_interval=8)
        self.assertTrue(result["replay_verified"])
        self.assertGreater(len(client.critiques), 0)
        prompt, context = client.critiques[0]
        self.assertNotIn("flow time", prompt.lower())
        self.assertEqual(context["objective_metric"], "makespan")
        self.assertEqual(context["history"]["remaining_iterations"], 1)
        self.assertEqual(data["updates"][0]["code"], client.code)
        ev = context["candidates"][0]["eval"]
        self.assertEqual(ev["baseline_value"], 65.)
        self.assertAlmostEqual(ev["candidate_value"], (21 + 54 + 70)/3)
        self.assertEqual(ev["episodes_used"], 3)
        self.assertFalse(ev["accepted"])
        self.assertEqual(data["generated_rule_decisions"], 0)

    def test_async_worker(self):
        _, data, client = self.dispatch("ChenFig5_22", interval=8, performance_trigger=False)
        self.assertGreater(client.calls, 0)
        self.assertGreater(data["upstream"]["worker"]["num_eval_calls"], 0)
        self.assertTrue(client.critiques)
        self.assertEqual(client.critiques[0][1]["history"]["remaining_iterations"], 1)


if __name__ == "__main__":
    repo = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else ROOT.parent
    configure(repo, ROOT/"pn_instances", None, "live")
    activate()
    logger.remove()
    unittest.main()
