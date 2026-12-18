"""Verify Turn absorption with the actual masked scorer, optimizer and KL gate on CPU.

The tiny decoder below has an analytic output, so its selected-action probabilities
can be checked after the real step without another forward or any rollout.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rss  # noqa: E402,F401  (must precede torch)
import torch
from rss.distill.schedule_grpo import build_plan_block, plan_block_step, reference_plan_logps
from rss.distill.turn_absorption import attach_turn_absorption
from rss.evolve.turn_objective import _annotate
from rss.policy.llm import LoRAConfig, LoRALinear, StepLoRAPolicy

LABELS = [13, 4, 10, 2]  # transition ids, token ids and support offsets all differ


def grammar(prefix):
    return {(): [3, 0, 2], (0,): [1], (0, 1): [3, 0]}[tuple(prefix)]


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, input_ids, attention_mask, use_cache):
        self.calls.append((self.training, len(input_ids)))
        assert not use_cache
        return SimpleNamespace(last_hidden_state=(1. + input_ids.float() / 16).unsqueeze(-1))


def make_policy():
    p = StepLoRAPolicy.__new__(StepLoRAPolicy)
    p.cfg = LoRAConfig(r=1, alpha=1)
    p.device = "cpu"
    p.tok = SimpleNamespace(pad_token_id=0)
    p.model = torch.nn.Module()
    p.model.model = Decoder()
    head = LoRALinear(torch.nn.Linear(1, 16, bias=False), r=1, alpha=1)
    with torch.no_grad():
        head.base.weight.zero_()
        head.lora_A.fill_(1.)
    p.model.lm_head = head
    p.model.eval()
    p.reset_optimizer(lr=.25)
    p.snapshot_reference()
    return p


def fixture(zero):
    # Two generation rounds in one update. The first draw skips segment 1 and
    # resumes after an explicit copy. One neutral Turn can still change likelihood.
    rounds, entries, samples = [], [], []
    for r, b, scale, local, draws in [
        (2, 84., 2., .375, [
            ("a", 80., 4., [(0, 2, [0, 1, 0], 1., 1.), (2, 8, [0], 1., 2.)]),
            ("b", None, 0., [(0, 0, [3], .8, 2.)])]),
        (3, 80., 1., .25, [
            ("c", 85., .75, [(0, 0, [2], .8, .75)]),
            ("d", 84., 1., [(0, 0, [3], 1.1, .5)])]),
    ]:
        if zero:
            b, local = 79., 0.
        fit = dict(coefficients=[0., 0., 1., 0., 0.], utility_cap=4., scale=scale)
        best = min([b] + [j for _, j, _, _ in draws if j is not None])
        rounds.append(dict(fit, round_id=r, proposals=len(draws), B_before=b, B_after=best,
                           delta=b-best, local_weight=local))
        for unit, j, utility, segments in draws:
            parts, actual = [], []
            for i, start, plan, temp, clock in segments:
                actual.extend([1] * (start-len(actual)) + plan)
                widths = [len(grammar(plan[:k])) for k in range(len(plan))]
                # Slight sampling/replay discrepancy. P0 must use the old KL probe.
                old = [-math.log(n) + .002 if n > 1 else 0. for n in widths]
                parts.append(dict(unit=unit, draw_id=f"{unit}#system-{i}", turn_index=i,
                                  prompt_sha=f"prompt-{unit}-{i}", prompt_ids=[7] * (1+i) + [ord(unit)-90],
                                  start=start, plan=plan, label_ids=[LABELS[t] for t in plan],
                                  allowed=grammar, temperature=temp, step_logps=old, logq_old=sum(old),
                                  token_mask=[int(n > 1) for n in widths] if 1 in widths else None,
                                  pre_features=[1., start, clock, 3., 1.], J=j,
                                  outcome="completed" if j is not None else "physical_deadlock"))
            draw = dict(draw_id=unit, J=j, terminal="completed" if j is not None else "rejected",
                        exact=j is not None, replay_ok=j is not None, rss_proposed=True,
                        actual=actual, plan=actual, anchor=dict(system=dict(root=unit != "a")))
            gain = max(0., b-j) if j is not None else 0.
            entries.append(_annotate(draw, parts, utility, fit, r, gain, local))
            samples.extend(parts)
    return rounds, entries, samples


def run_step(budget, status, attempts, *, zero=False, lr=.25):
    rounds, entries, samples = fixture(zero)
    p = make_policy()
    before = p.version
    block = build_plan_block(samples, 1., group_key=lambda s: s["update_key"])
    block.info["turn_round_count"] = len(rounds)
    ref = None if zero else reference_plan_logps(
        p, block.scored_rows(), grammar, len(LABELS), batch_size=2, label_ids=LABELS, return_tokens=True)
    out = plan_block_step(p, block, grammar, len(LABELS), batch_size=2, lr=lr,
                          label_ids=LABELS, ref_logq=ref, kl_mode="on_policy",
                          update_mode="pg", target_kl_per_token=budget, max_shrinks=1)
    out.update(turn_credit=entries, turn_rounds=rounds, policy_version=before,
               policy_version_after=p.version, rounds=[2, 3])
    attach_turn_absorption(out, samples)
    audit = out["turn_absorption"]
    assert audit["status"] == status, (status, audit)
    assert len(out.get("attempts", [])) == attempts
    # One reference, one backward scorer, one pre-probe plus one post-probe
    # per actual attempt. No probe exists on the uninstrumented training path.
    passes = [] if zero else [False, True] + ([False] * (1+attempts) if budget is not None else [])
    calls = p.model.model.calls
    assert calls == [(train, size) for train in passes for size in (2, 2, 1)], calls
    print(status, "KL attempts", attempts, "decoder forwards", len(calls), "extra forwards 0")
    assert out["updated"] == (status in ("accepted", "unavailable"))
    assert (p.version != before) == (out["updated"] and lr > 0)
    assert all(int(state["step"]) == 1 for state in p.opt.state.values())
    assert bool(p.opt.state) == out["updated"]
    json.dumps(out, allow_nan=False)
    return p, out, samples


def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=1e-6, abs_tol=3e-7), (actual, expected)


def verify(p, out, samples):
    """Independent oracle from the stored rank-one factors, without a model call."""
    audit = out["turn_absorption"]
    status = audit["status"]
    entries = out["turn_credit"]
    pairs = [(d, t) for d in entries for t in d["turns"]]
    assert len(pairs) == audit["turns"] == 5 and audit["pg_divisor"] == 2
    if status in ("skipped", "unavailable"):
        assert not audit["measured_turns"] and audit["M_PG"] is None
        for _, t in pairs:
            obs = t["absorption"]
            assert obs["direction"] == "unmeasured" and obs["status"] == status
            assert obs["delta_logp"] is None and obs["actions"] is None
        return

    head = p.model.lm_head
    coeff = (head.lora_B.detach().flatten() * head.lora_A.item()).tolist()
    expected = Counter()
    for s, (draw, turn) in zip(samples, pairs):
        obs = turn["absorption"]
        assert obs["status"] == status
        assert [a["index"] for a in obs["actions"]] == turn["action_indices"]
        before = after = free_kl = 0.
        for a in obs["actions"]:
            j = a["index"] - s["start"]
            m = grammar(s["plan"][:j])
            chosen = s["plan"][j]
            assert len(m) > 1 and (a["transition"], a["label_id"]) == (chosen, LABELS[chosen])
            prev = s["label_ids"][j-1] if j else s["prompt_ids"][-1]
            logits = [(1.+prev/16) * coeff[LABELS[k]] / s["temperature"] for k in m]
            normalizer = math.log(sum(math.exp(z) for z in logits))
            old = -math.log(len(m))
            new = logits[m.index(chosen)] - normalizer
            kl = old + normalizer - sum(logits)/len(m)
            for key, value in (("logp_before", old), ("logp_after", new),
                               ("delta_logp", new-old), ("kl", kl)):
                close(a[key], value)
            before += old
            after += new
            free_kl += kl
        delta = after - before
        ref = out["turn_rounds"][s["turn_round"] - 2]
        g = draw["delivery_gain"] / ref["scale"]
        u = ref["local_weight"] * turn["residual"] / ref["scale"]
        close(turn["advantage"], g + u)
        for key, value in dict(logp_before=before, logp_after=after, delta_logp=delta,
                               mean_delta_logp=delta/turn["active"], free_kl=free_kl/turn["active"],
                               advantage_G=g, advantage_U=u, M_PG=(g+u)*delta, M_G=g*delta,
                               M_U=u*delta, likelihood_ratio=math.exp(delta)).items():
            close(obs[key], value)
        expected["probe_pg_before"] -= (g+u)*before/2
        expected["probe_pg_after"] -= (g+u)*after/2
        expected["M_G"] += g*delta/2
        expected["M_U"] += u*delta/2
        expected["free_kl"] += free_kl/6
        if s["J"] is None:
            expected["deadlock_delta_logp"] += delta
        if (g+u) != 0:
            expected["M_positive" if (g+u) > 0 else "M_negative"] += (g+u)*delta/2
    for key, value in expected.items():
        close(audit[key], value)
    for draw in entries:
        delta = sum(t["absorption"]["delta_logp"] for t in draw["turns"])
        close(draw["absorption"]["likelihood_ratio"], math.exp(delta))
    close(audit["M_PG"], audit["probe_pg_before"] - audit["probe_pg_after"])
    close(audit["M_PG"], audit["M_G"] + audit["M_U"])
    assert audit["free_actions"] == 6 and audit["measured_turns"] == 5
    if status == "accepted":
        close(out["pg_loss"], audit["probe_pg_before"])  # deterministic decoder
        projection = out["turn_projection"]
        close(projection["step_norm"], math.sqrt(sum(c*c for c in coeff)))
        close(projection["ascent_dot_step"], -sum(
            c*g for c, g in zip(coeff, head.lora_B.grad.flatten().tolist())))
    else:
        assert out["post_kl_per_token"] > 0 and audit["free_kl"] == 0

    directions = [t["absorption"]["direction"] for _, t in pairs]
    if out["policy_version"] == out["policy_version_after"]:
        assert directions == ["unchanged"]*3 + ["neutral", "unchanged"]
    else:
        assert directions == ["aligned"]*3 + ["neutral", "opposed"]
        assert entries[2]["turns"][0]["absorption"]["delta_logp"] < 0
    for key in ("aligned", "opposed", "neutral", "unchanged"):
        assert audit[key] == directions.count(key)


def main():
    verify(*run_step(1., "accepted", 1))
    verify(*run_step(.04, "accepted", 2))  # first step rejected, half rate accepted
    verify(*run_step(0., "rolled_back", 2))
    verify(*run_step(1., "accepted", 1, lr=0.))
    verify(*run_step(1., "skipped", 0, zero=True))
    verify(*run_step(None, "unavailable", 0))
    print("Verified action probabilities, Turn signs, block loss identity and KL rollback on CPU.")


if __name__ == "__main__":
    main()
