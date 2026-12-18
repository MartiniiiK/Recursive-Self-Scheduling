"""Read-only accounting and gradient checks for system Turn training.

Use one or more existing result folders or .sqlite[.xz] files. The horizon
is a counterfactual training budget, not a claim about a new policy's results.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from statistics import median

from check_turn_samples import history_runner  # loads rss before torch
import numpy as np

from rss.distill.schedule_grpo import build_plan_block, plan_block_step, system_pg_weights
from rss.evolve.turn_objective import _values, delivery_gains, freeze, turn_block


def check_ledger(path, horizon):
    with history_runner(path) as runner:
        con = runner.store.con
        runner.block_log = []
        runner.cfg.rounds = horizon
        runner.cfg.slots = con.execute("select count(*) from draw where round_id=1").fetchone()[0]
        boot = [j for j, in con.execute("select J from draw where round_id=0 and replay_ok and "
                                        "terminal='completed' and J is not null")]
        origin = incumbent = min(boot)
        references = [median(boot)]
        counts = Counter()
        paid = 0.
        history = []
        for rr in range(1, horizon + 1):
            draws = runner.store.draws(upto=rr, since=rr)
            (version,) = {d["policy_id"] for d in draws}
            skipped = []
            rows, stats = turn_block(runner, draws, rr, rr, version, skipped)
            # Exercise real SQLite serialization, including skipped blocks.
            runner.block_log.append(dict(rounds=[rr], **json.loads(json.dumps(stats, allow_nan=False))))
            (summary,) = stats["turn_rounds"]
            valid = [d["J"] for d in draws if d["J"] is not None and d["replay_ok"]]
            best = min([incumbent] + valid)
            delta = incumbent - best
            assert delta == summary["delta"] and summary["round_best"] == min(valid, default=None)
            assert summary["references"] == references
            paid += delta
            assert -origin + paid == -best == summary["absolute_return"]
            lam = (horizon - rr)/(horizon - 1) if horizon > 1 else 0.
            assert summary["lambda"] == lam
            if sum(j == best for j in valid) > 1 and delta:
                counts["tied_record_rounds"] += 1

            # Independent literal empirical integral and weighted regression
            # using only already observed proposals. Do not reuse stored labels.
            def utility(j):
                if j is None:
                    return 0.
                return sum(max(0., x - max(incumbent, j)) for x in references)/len(references)

            peak = utility(incumbent)
            labels = [utility(j) for j, _ in history]
            scale = math.sqrt(sum(y*y for y in labels)/len(history)) if history else 0.
            scale = scale or 1.
            np.testing.assert_allclose(summary["scale"], scale)
            x, y = [], []
            for (_, features), label in zip(history, labels):
                for f in features:
                    x.append(np.array(f) / math.sqrt(len(features)))
                    y.append(label / math.sqrt(len(features)))
            beta = np.linalg.lstsq(x, y, rcond=None)[0] if x else np.zeros(5)
            entries = stats["turn_credit"]
            assert len(draws) == len(entries)
            assert math.isclose(math.fsum(d["delivery_gain"] for d in entries), delta)
            levels = sorted(set([incumbent] + [j for j in valid if j < incumbent]))
            counts["rounds"] += 1
            for d, item in zip(draws, entries):
                assert d["draw_id"] == item["draw_id"] and d["J"] == item["J"]
                sys = d["anchor"]["system"]
                segments = [s for s in sys["segments"] if any(len(m)>1 for m in s["offered_menus"])]
                if d["J"] is None and not sys.get("physical_deadlock"):
                    assert not item["turns"] and item["utility"] is None
                    counts["rejected"] += 1
                    continue
                j = d["J"]
                # Integrate over absolute makespan thresholds, independently
                # of the implementation's sorted improvement sweep.
                gain = sum((hi-lo)/sum(c<=lo for c in valid) for lo, hi in zip(levels, levels[1:])
                           if j is not None and j <= lo)
                assert math.isclose(gain, item["delivery_gain"])
                assert len(segments) == len(item["turns"]), d["draw_id"]
                u = utility(j)
                assert math.isclose(u, item["utility"], abs_tol=1e-9)
                counts[item["outcome"]] += 1
                counts["positive_utility"] += int(u > 0)
                features, residuals = [], []
                for seg, turn in zip(segments, item["turns"]):
                    off = seg["start"]
                    assert off == turn["start"]
                    indices = [off+k for k, menu in enumerate(seg["offered_menus"]) if len(menu)>1]
                    assert turn["action_indices"] == indices
                    if not off:
                        elapsed, timers = 0., runner._roll().R0
                    elif j is None:
                        step = sys["failed_steps"][off - len(d["anchor"]["prefix"])]
                        elapsed, timers = step["clock"], step["residual"]
                    else:
                        elapsed, timers = d["witness"]["g"][off-1], d["witness"]["rs"][off-1]
                    timers = np.asarray(timers).reshape(runner._roll().R0.shape)
                    f = [1., off, elapsed, int(runner.net.enabled(np.array(seg["marking"])).sum()),
                         int((timers[runner.net.job_places]>0).sum())]
                    assert f == turn["pre_features"]
                    baseline = min(peak, max(0., float(np.dot(beta, f))))
                    residual = u - baseline
                    advantage = (gain + lam*residual/len(draws))/scale
                    np.testing.assert_allclose([turn["baseline"], turn["residual"], turn["advantage"]],
                                               [baseline, residual, advantage], atol=1e-8)
                    features.append(f)
                    residuals.append(residual)
                    counts["turns"] += 1
                    counts["active"] += len(indices)
                    if j is None:
                        assert turn["advantage"] <= 0. and gain == 0. and residual <= 0.
                        counts["deadlock_turns"] += 1
                        counts["positive_deadlock_turns"] += int(turn["advantage"] > 0.)
                        counts["would_have_been_positive"] += int(delta + lam*residual/len(draws) > 0.)
                history.append((j, features))
                if j is not None and residuals and min(residuals)<-1e-6 and max(residuals)>1e-6:
                    counts["both_residual_signs"] += 1
                    if rr < horizon and not gain:
                        counts["both_advantage_signs"] += 1
            block = build_plan_block(rows, 1., group_key=lambda s: s["update_key"])
            scored = block.scored_rows()
            assert not block.fresh_credit and len(scored) == len(rows)
            by_id = {(d["draw_id"], t["start"]): t for d in entries for t in d["turns"]}
            for sample, weights in zip(rows, system_pg_weights(scored)):
                t = by_id[sample["unit"], sample["start"]]
                assert list(weights) == [t["advantage"] if sample["start"]+k in t["action_indices"]
                                         else 0. for k in range(len(sample["label_ids"]))]
                if sample["J"] is None:
                    assert np.all(weights <= 0.)
            if valid:
                references.append(min(valid))
            incumbent = best
        print(path, dict(counts, initial=origin, delivered=incumbent), flush=True)


def check_gradient():
    import torch
    # Verify the actual optimizer input, including the sign on a failed
    # draw, across unequal masks, segment counts and microbatch boundaries.
    class Policy:
        def __init__(self):
            self.model = torch.nn.Linear(4, 1, bias=False, dtype=torch.float64)
            self.weight = self.model.weight
            self.weight.data.zero_()
            self.opt = torch.optim.SGD(self.model.parameters(), lr=0.1)

        def score_schedule_tokens(self, prompts, labels, *args, **kw):
            return [torch.nn.functional.logsigmoid(self.weight[0, seq]) for seq in labels]

    samples = []
    for unit, labels, mask, adv, j in [("a", [0, 1, 2], [1, 0, 1], 2., 18.),
                                       ("a", [2], [1], -0.5, 18.), ("b", [3], [1], -1., None)]:
        samples.append(dict(unit=unit, draw_id=unit, J=j, prompt_ids=[0], plan=labels, turn_round=2,
                            update_key=(2,), temperature=1., token_mask=mask, turn_advantage=adv,
                            label_ids=labels, logq_old=-math.log(2.)*len(labels),
                            step_logps=[-math.log(2.)]*len(labels)))
    for mode in ("pg", "ppo"):
        for size in (1, 3):
            policy = Policy()
            block = build_plan_block(samples, 0.5, group_key=lambda s: s["update_key"])
            stats = plan_block_step(policy, block, None, 4, batch_size=size, update_mode=mode,
                                    kl_coef=0., grad_clip=1e6, target_kl_per_token=None)
            assert stats["updated"] and stats["pg_divisor"] == 1
            np.testing.assert_allclose(policy.weight.detach().numpy(), [[.1, 0., .075, -.05]])
    np.testing.assert_allclose(_values([None, 2, 10, 15, 101], [10., 20.], 10.), [0., 5., 5., 2.5, 0.])
    assert delivery_gains([95., 91., 91., None, 101., 98.], 98.) == [1., 3., 3., 0., 0., 0.]
    assert delivery_gains([None, 9.], None) == [0., 0.]
    assert delivery_gains([None, 100.], 95.) == [0., 0.]
    block.rows[-1].advantage = .01
    try:
        system_pg_weights(block.scored_rows())
    except ValueError as exc:
        assert "uncompleted" in str(exc)
    else:
        raise AssertionError("a positive failure reached the optimizer")
    assert freeze([], [], None)["scale"] == 1.
    print("PG / PPO optimizer gradients and empirical utility passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*")
    parser.add_argument("--rounds", type=int, default=48)
    args = parser.parse_args()
    check_gradient()
    for archive in args.archives:
        check_ledger(archive, args.rounds)
