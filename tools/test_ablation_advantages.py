"""CPU checks for trajectory averaging, paired GRPO and their update probes.

Optionally pass a saved RSS run to check every original Turn and its action
weight against the trajectory control. No new policy calls or rollouts.
"""
import json
import math
import sqlite3
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rss.distill.turn_absorption import attach_turn_absorption
from rss.evolve import turn_objective as obj


def sample(unit, index, start, mask, outcome, cost, prompt):
    return dict(unit=unit, start=start, turn_index=index, plan=[0]*len(mask), J=cost,
                outcome=outcome, token_mask=mask if not all(mask) else None,
                prompt_sha=prompt, pre_features=[1., start, float(start), 3., 1.])


def draw(unit, cost, start, wave=1):
    sha = f"prompt-{wave}-{start}"
    ok = cost is not None
    return dict(draw_id=unit, J=cost, exact=ok, replay_ok=ok, rss_proposed=ok,
                terminal="completed" if ok else "rejected", context_sha=sha,
                actual=[0], plan=[0], round=1, training_protocol="system_tokens",
                anchor=dict(system=dict(start_group=start, wave=wave, initial_prompt_sha=sha)))


def probes(samples):
    return {i: [dict(offset=k, delta_logp=.01*(i+1), logp_before=-1.,
                     logp_after=-1.+.01*(i+1), kl=.001)
                for k, m in enumerate(s["token_mask"] or [1]*len(s["plan"])) if m]
            for i, s in enumerate(samples)}


class AblationTests(unittest.TestCase):
    def test_captured_generation_scores(self):
        import torch
        from rss.policy.llm import StepScheduleMixin

        # The real adapter interface, with left padding, split batches,
        # one free action then a forced action and a stop label.
        class Model:
            config = SimpleNamespace(use_cache=False)
            def eval(self):
                pass
            def generate(self, input_ids, logits_processor, output_scores, **kwargs):
                assert output_scores
                ids, scores = input_ids, []
                for chosen in (4, 3, 5):
                    x = torch.tensor([[6., 0., 0., 0., math.log(3), 0.]]).repeat(len(ids), 1)
                    scores.append(logits_processor[0](ids, x))
                    ids = torch.cat((ids, torch.full((len(ids), 1), chosen)), dim=1)
                return SimpleNamespace(sequences=ids, scores=scores)

        p = StepScheduleMixin()
        p.device, p.tok, p.model = "cpu", SimpleNamespace(pad_token_id=0), Model()
        data = p.sample_schedule_batch([[8], [9, 8], [9]], lambda prefix: [[0,1], [0], []][len(prefix)],
                                       3, 2, label_ids=[3,4,5], batch_size=2,
                                       stop_label=2, capture_steps=True)
        self.assertEqual(len(data), 3)
        for item in data:
            self.assertEqual(item["plan"], [1,0])
            self.assertAlmostEqual(item["behaviour_logps"][0], math.log(.75))
            self.assertEqual(item["behaviour_logps"][1:], [0.])
        self.assertFalse(p.model.config.use_cache)

    def test_trajectory(self):
        # Free counts 2 and 1. The copy gap at actions 3..6 and the forced
        # action at 1 must have no influence on the signed sum or probe.
        parts = [sample("a", 0, 0, [1,0,1], "completed", 13., "a0"),
                 sample("a", 2, 7, [1], "completed", 13., "a2")]
        ref = dict(round_id=1, coefficients=[0., 1., 0., 0., 0.], scale=2.,
                   local_weight=.5, utility_cap=9.)
        entry = obj._annotate(draw("a", 13., 0), parts, 1., ref, 1, 1., .5)
        obj._broadcast_trajectory(entry, parts)
        self.assertEqual([t["raw_turn_advantage"] for t in entry["turns"]], [.75, -1.])
        self.assertEqual([s["turn_advantage"] for s in parts], [1./6]*2)
        self.assertEqual([t["advantage"] for t in entry["turns"]], [1./6]*2)
        stats = dict(turn_rounds=[ref], turn_credit=[entry], advantage_mode="trajectory",
                     updated=True, _turn_probes=probes(parts))
        attach_turn_absorption(stats, parts)
        obs = stats["turn_absorption"]
        self.assertAlmostEqual(obs["M_PG"], .04/6)
        self.assertAlmostEqual(obs["M_G"], .02)
        self.assertAlmostEqual(obs["M_U"], -.04/3)
        self.assertEqual(obs["free_actions"], 3)

    def test_group_reward_and_probe(self):
        # Same group id in two waves. Unequal, tied, deadlock, technical
        # failure and singleton groups should never borrow each other's data.
        batch = [draw("a", 9., 0), draw("b", 19., 0), draw("c", 21., 2),
                 draw("d", None, 2), draw("e", None, 4), draw("f", None, 4),
                 draw("g", 7., 0, 2), draw("h", 7., 0, 2), draw("i", 5., 2, 2),
                 draw("error", None, 2, 2), draw("odd", 10., 4, 2)]

        def verified_parts(runner, item, version, cache):
            unit, cost = item["draw_id"], item["J"]
            if unit == "error":
                return []
            label = "completed" if cost is not None else "physical_deadlock"
            parts = [sample(unit, 0, 0, [1,0,1], label, cost, item["context_sha"])]
            if unit == "a":
                parts.append(sample(unit, 1, 3, [1], label, cost, "later"))
            return parts

        con = sqlite3.connect(":memory:")
        self.addCleanup(con.close)
        con.executescript("""
            create table draw(round_id,training_protocol,terminal,exact,replay_ok,J);
            insert into draw values(0,'self_distillation','completed',1,1,20);
            create table round(round_id,incumbent_before,incumbent_after);
            insert into round values(1,20,5);
        """)
        runner = SimpleNamespace(store=SimpleNamespace(con=con), block_log=[],
                                 cfg=SimpleNamespace(rounds=1, slots=len(batch), ablation="grpo"))
        with patch.object(obj, "turn_samples", verified_parts), \
                patch.object(obj, "_values", side_effect=AssertionError), \
                patch.object(obj, "freeze", side_effect=AssertionError), \
                patch.object(obj, "delivery_gains", side_effect=AssertionError):
            samples, stats = obj.turn_block(runner, batch, 1, 1, "v", [])
        summary, = stats["turn_rounds"]
        self.assertEqual(summary["delta"], 15.)
        self.assertEqual(summary["grpo"], dict(
            groups=6, complete_groups=4, nonflat_groups=2, flat_groups=2, incomplete_groups=2,
            valid_proposals=8, nonzero_proposals=4, excluded_proposals=3, coverage=4/11))
        entries = stats["turn_credit"]
        self.assertEqual([d["grpo"]["advantage"] for d in entries], [1.,-1.,1.,-1.]+[0.]*7)
        self.assertAlmostEqual(entries[0]["grpo"]["mean"], .075)
        self.assertAlmostEqual(entries[0]["grpo"]["std"], .025)
        self.assertEqual(entries[3]["grpo"]["reward"], 0.)
        self.assertIsNone(entries[-2]["grpo"]["reward"])
        self.assertTrue(all(d["delivery_gain"] is None and d["utility"] is None for d in entries))
        for s in samples:
            self.assertTrue(s["grpo"])
            self.assertEqual(s["grpo_valid"], s["unit"] not in ("i", "odd"))
        stats.update(updated=True, pg_divisor=8., _turn_probes=probes(samples))
        attach_turn_absorption(stats, samples)
        obs = stats["turn_absorption"]
        expected = ((.01*2+.02)/3-.03+.04-.05)/8
        self.assertAlmostEqual(obs["M_PG"], expected)
        self.assertAlmostEqual(obs["probe_pg_before"]-obs["probe_pg_after"], expected)
        for key in ("M_G", "M_U"):
            self.assertIsNone(obs[key])
            self.assertIsNone(entries[0]["absorption"][key])
        json.dumps(stats, allow_nan=False)
        batch[0]["context_sha"] = batch[0]["anchor"]["system"]["initial_prompt_sha"] = "other"
        with self.assertRaisesRegex(ValueError, "different initial prompts"):
            obj._grpo_pairs(batch, [verified_parts(runner, d, "v", {}) for d in batch])

    def test_grpo_clipped_gradient(self):
        # Analytic token gradients for a positive draw with three decisions
        # across two Turns, its deadlocked sibling, a valid tie and a singleton.
        import torch
        from rss.distill.schedule_grpo import build_plan_block, plan_block_step

        class Policy:
            def __init__(self):
                self.model = torch.nn.Linear(6, 1, bias=False, dtype=torch.float64)
                self.weight = self.model.weight
                self.weight.data.zero_()
                self.opt = torch.optim.SGD(self.model.parameters(), lr=.12)

            def score_schedule_tokens(self, prompts, labels, *args, **kwargs):
                return [torch.nn.functional.logsigmoid(self.weight[0, seq]) for seq in labels]

        samples = []
        for unit, labels, mask, adv in [
                ("a", [0,1,2], [1,0,1], 1.), ("a", [2], None, 1.),
                ("b", [3], None, -1.), ("c", [4], None, 0.),
                ("d", [4], None, 0.), ("incomplete", [5], None, 0.)]:
            # The first action has ratio 1.8 so the positive branch is clipped.
            old = [-math.log(2.*(1.8 if i == 0 else 1.)) for i in labels]
            samples.append(dict(unit=unit, draw_id=unit, J=None if unit=="b" else 10.,
                                prompt_ids=[0], plan=labels, label_ids=labels, turn_round=1,
                                update_key=(1,), temperature=1., token_mask=mask,
                                turn_advantage=adv, grpo=True, grpo_valid=unit!="incomplete",
                                step_logps=old, logq_old=sum(old)))
        for size in (1, 4):
            p = Policy()
            block = build_plan_block(samples, 1., group_key=lambda s: s["update_key"])
            out = plan_block_step(p, block, None, 6, batch_size=size, update_mode="grpo",
                                  denom_mode="behaviour", clip=.2, kl_coef=0.,
                                  grad_clip=1e6, target_kl_per_token=None)
            self.assertTrue(out["updated"])
            self.assertEqual(out["pg_divisor"], 4)
            self.assertEqual(out["clip_tokens"], 4)
            self.assertAlmostEqual(out["clip_frac"], .25)
            # 0.12 * d_log_sigmoid(0) / four proposals * signed action fractions.
            for got, expected in zip(p.weight[0].tolist(), [0., 0., .01, -.015, 0., 0.]):
                self.assertAlmostEqual(got, expected)

    def test_grpo_real_probe(self):
        # Run the actual masked LoRA scorer, AdamW and trust check on CPU.
        from check_turn_absorption import LABELS, fixture, grammar, make_policy
        from rss.distill.schedule_grpo import build_plan_block, plan_block_step

        _, _, samples = fixture(False)
        samples = [s for s in samples if s["unit"] in ("a", "b")]
        parts = [[s for s in samples if s["unit"] == u] for u in ("a", "b")]
        batch = [draw("a", 80., 0), draw("b", None, 0)]
        for pair, d in zip(parts, batch):
            pair[0].update(prompt_sha=d["context_sha"], prompt_ids=[7, 7], temperature=1.)
        scores, counts = obj._grpo_pairs(batch, parts)
        entries = [obj._annotate(d, rows, None, None, 1, None, None, grpo=scores[d["draw_id"]])
                   for d, rows in zip(batch, parts)]
        p = make_policy()
        block = build_plan_block(samples, 1., group_key=lambda s: s["update_key"])
        out = plan_block_step(p, block, grammar, len(LABELS), batch_size=2,
                              label_ids=LABELS, update_mode="grpo", denom_mode="behaviour",
                              kl_coef=0., target_kl_per_token=1., max_shrinks=1)
        self.assertTrue(out["updated"])
        out.update(turn_credit=entries, turn_rounds=[dict(round_id=1, grpo=counts)],
                   advantage_mode="grpo")
        attach_turn_absorption(out, samples)
        audit = out["turn_absorption"]
        self.assertEqual(audit["measured_turns"], 3)
        self.assertEqual(audit["free_actions"], 4)
        expected = (entries[0]["absorption"]["delta_logp"]/3 -
                    entries[1]["absorption"]["delta_logp"])/2
        self.assertGreater(expected, 0.)
        self.assertAlmostEqual(audit["M_PG"], expected)


def verify_archive(path):
    from check_turn_samples import history_runner
    count = changed = actions = 0
    with history_runner(path) as runner:
        runner.block_log = []
        runner.cfg.ablation = "trajectory"
        for rr, raw in runner.store.con.execute(
                "select round_id,update_json from round where round_id>0 order by round_id"):
            batch = runner.store.draws(since=rr, upto=rr)
            version, = {d["policy_id"] for d in batch}
            _, stats = obj.turn_block(runner, batch, rr, rr, version, [])
            runner.block_log.append(dict(rounds=[rr], **stats))
            source = {x["draw_id"]: x for x in json.loads(raw)["turn_credit"]}
            for entry in stats["turn_credit"]:
                original = source.pop(entry["draw_id"])
                assert entry["delivery_gain"] == original["delivery_gain"]
                turns = entry["turns"]
                assert len(turns) == len(original["turns"])
                if not turns:
                    continue
                n = sum(t["active"] for t in original["turns"])
                mean = math.fsum(t["active"]*t["advantage"] for t in original["turns"])/n
                for old, new in zip(original["turns"], turns):
                    assert new["action_indices"] == old["action_indices"]
                    assert math.isclose(new["raw_turn_advantage"], old["advantage"], abs_tol=1e-10)
                    assert math.isclose(new["advantage"], mean, abs_tol=1e-10)
                    assert entry["J"] is not None or new["advantage"] <= 0.
                    count += 1
                    actions += new["active"]
                    changed += int(not math.isclose(old["advantage"], mean, abs_tol=1e-10))
            assert not source
    assert count
    print(f"Audited {count} Turns, {actions} free actions, {changed} changed Turn coefficients")


if __name__ == "__main__":
    for archive in sys.argv[1:]:
        verify_archive(archive)
    unittest.main(argv=[sys.argv[0]])
