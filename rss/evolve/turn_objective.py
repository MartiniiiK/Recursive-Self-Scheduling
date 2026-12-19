"""Online Turn credit for the absolute best verified makespan.

Only executed policy decisions enter the score. Each verified improvement
is shared among the proposals that achieved it. Only the auxiliary utility
is averaged over proposals. No gradients flow through the archive or baseline.
"""
import json
import math
from statistics import median

import numpy as np

from rss.evolve.system_training import turn_samples

PROTOCOL = "absolute_makespan_turn_v2"
UTILITY_MODE = "min_of_two_with_replacement"
FEATURES = ("intercept", "fired_before", "elapsed_before", "enabled_before",
            "active_before")


def _verified(draw):
    j = draw.get("J")
    return (j is not None and math.isfinite(j) and j >= 0 and draw.get("exact")
            and draw.get("terminal") == "completed" and draw.get("rss_proposed")
            and draw.get("replay_ok") and not draw.get("moved") and not draw.get("inserted")
            and draw.get("actual") == draw.get("plan"))


def _values(costs, references, best):
    """E[(min(X1,X2) - max(best,J))_+] for the frozen empirical references.

    X1 and X2 are independent draws with replacement. Integrate the squared
    survival function exactly, using only sorted intervals and counts. This
    includes ties and diagonal pairs without sampling or storing any pairs.
    A deadlock has zero utility. Strict improvements below best earn their
    extra credit only in delivery_gains.
    """
    if best is None or len(references) == 0:
        return np.zeros(len(costs), dtype=np.float64)
    x = np.sort(np.asarray(references, dtype=np.float64))
    # On [x[j-1], x[j]) exactly (m-j)^2 of the m^2 ordered pairs exceed
    # the threshold. Integrate differences to avoid subtracting large sums.
    pairs = np.arange(len(x), 0, -1, dtype=np.float64)**2
    areas = np.diff(x) * pairs[1:]
    suffix = np.r_[np.cumsum(areas[::-1])[::-1], 0.]
    capped = np.asarray([max(best, c) if c is not None else x[-1] for c in costs])
    # The last knot also handles all zero-utility cases above the support.
    pos = np.minimum(np.searchsorted(x, capped, side="right"), len(x)-1)
    partial = np.maximum(0., x[pos] - capped) * pairs[pos]
    return (partial + suffix[pos]) / len(x)**2


def delivery_gains(costs, best):
    """Allocate the measured drop once, with zero for noncontributors.

    Split each interval of improved makespan equally between the completed
    proposals reaching that threshold. This is the Shapley allocation for
    v(S)=max_{i in S}(best-J_i)_+. One sort and a sweep suffice.
    """
    gains = [0.] * len(costs)
    if best is None:
        return gains
    improvements = sorted((best - j, i) for i, j in enumerate(costs)
                          if j is not None and j < best)
    previous = share = 0.
    for k, (amount, i) in enumerate(improvements):
        share += (amount - previous) / (len(improvements) - k)
        gains[i] = share
        previous = amount
    return gains


def freeze(history, references, best):
    """Fit E[U | pre-Turn facts] with mass one per historical proposal."""
    prior = [item for item in history if item["outcome"] in ("completed", "physical_deadlock")]
    labels = _values([d["J"] for d in prior], references, best)
    peak = float(_values([best], references, best)[0])
    scale = math.sqrt(float(np.mean(labels**2))) if labels.size else 0.
    beta = np.zeros(len(FEATURES))
    x, y, weight = [], [], []
    rank = 0
    for d, u in zip(prior, labels):
        k = len(d["turns"])
        for t in d["turns"]:
            x.append(t["pre_features"])
            y.append(u)
            weight.append(1. / math.sqrt(k))
    if x and peak:
        w = np.asarray(weight)
        beta, _, rank, _ = np.linalg.lstsq(np.asarray(x) * w[:, None],
                                           np.asarray(y) * w, rcond=None)
    if not np.isfinite(beta).all() or not math.isfinite(scale):
        raise ArithmeticError("invalid historical Turn fit")
    return {"features": list(FEATURES), "coefficients": beta.tolist(), "rank": int(rank),
            "history_proposals": len(prior), "history_turns": len(x),
            "utility_mode": UTILITY_MODE, "reference_pairs": len(references)**2,
            "references": list(references), "utility_cap": peak,
            "rms": scale, "scale": scale or 1.}


def _past_blocks(runner, lo):
    # The checkpoint stores block_log. Rebuild from the compact credit records
    # on a database-only restart, without decoding any old prompts or witnesses.
    expected = list(range(1, lo))
    blocks = [b for b in runner.block_log if b.get("rounds") and max(b["rounds"]) < lo]
    if [r for b in blocks for r in b["rounds"]] != expected:
        blocks = [json.loads(row[0]) for row in runner.store.con.execute(
            "select stats_json from block where status in ('done','skipped') "
            "and json_extract(rounds_json,'$[#-1]')<? order by block_id", (lo,))]
    if ([r for b in blocks for r in b["rounds"]] != expected
            or any(b.get("turn_protocol") != PROTOCOL for b in blocks)):
        raise ValueError("missing or incompatible Turn history; start a new evolve run")
    return blocks


def _annotate(draw, parts, utility, fit, r, gain, local_weight, *, grpo=None):
    complete = _verified(draw)
    outcome = "completed" if complete else ("physical_deadlock" if parts else "unscored")
    system = (draw.get("anchor") or {}).get("system") or {}
    entry = dict(round_id=r, draw_id=draw["draw_id"], root=system.get("root"),
                 parent_draw=system.get("parent_draw"), J=draw["J"] if complete else None,
                 outcome=outcome, delivery_gain=gain,
                 utility=utility if outcome != "unscored" else None, turns=[])
    if grpo is not None:
        entry["grpo"] = grpo
    occupied = set()
    for s in parts:
        if s["outcome"] != outcome or s["unit"] != draw["draw_id"] or s["J"] != entry["J"]:
            raise ValueError(f"inconsistent Turn source {draw['draw_id']}")
        f = s["pre_features"]
        if grpo is None:
            baseline = float(np.clip(np.dot(f, fit["coefficients"]), 0., fit["utility_cap"]))
            residual = utility - baseline
            advantage = (gain + local_weight * residual) / fit["scale"]
        else:
            baseline = residual = None
            advantage = grpo["advantage"]
            s.update(grpo=True, grpo_valid=grpo["valid"])
        if not complete and (gain or utility or advantage > 0.):
            raise ArithmeticError("a failed proposal cannot earn positive Turn credit")
        indices = [s["start"] + k for k, w in enumerate(s["token_mask"] or [1]*len(s["plan"])) if w]
        if not indices or occupied.intersection(indices) or not math.isfinite(advantage):
            raise ValueError(f"invalid or duplicate score in {s['unit']}")
        occupied.update(indices)
        s.update(turn_round=r, turn_advantage=advantage, update_key=(r, PROTOCOL))
        if grpo is not None:
            s["update_key"] = (r, "grpo", grpo["wave"], grpo["start_group"])
        entry["turns"].append(dict(start=s["start"], index=s["turn_index"],
                                   active=len(indices), action_indices=indices,
                                   prompt_sha=s["prompt_sha"], pre_features=list(f),
                                   baseline=baseline, residual=residual, advantage=advantage))
    return entry


def _broadcast_trajectory(entry, parts):
    """Replace only the variation of A across Turns of one proposal.

    The RSS score sums over free actions. Preserve its signed coefficient
    mass, including cancellations, before multiplying by log probabilities.
    Keep the original state baseline and residual for each Turn for audit.
    """
    turns = entry["turns"]
    if len(turns) != len(parts):
        raise ValueError("trajectory samples and ledger do not match")
    if not turns:
        return
    active = sum(t["active"] for t in turns)
    before = math.fsum(t["active"] * t["advantage"] for t in turns)
    mean = before / active
    entry["trajectory_residual"] = math.fsum(t["active"] * t["residual"] for t in turns) / active
    for turn, sample in zip(turns, parts):
        turn["raw_turn_advantage"] = sample["raw_turn_advantage"] = turn["advantage"]
        turn["advantage"] = sample["turn_advantage"] = mean
    after = math.fsum(t["active"] * t["advantage"] for t in turns)
    if not math.isclose(before, after, rel_tol=1e-12, abs_tol=1e-12):
        raise ArithmeticError("trajectory averaging changed signed action credit")


def _grpo_pairs(batch, parts_by_draw):
    """Normalize verified outcomes only within the actual sibling pair.

    A technical failure is missing evidence, never a zero-reward opponent.
    A valid tie has zero advantage but stays in the proposal denominator.
    Prompts at later Turns are naturally different after the schedules split.
    """
    groups, scores = {}, {}
    for draw, parts in zip(batch, parts_by_draw):
        system = (draw.get("anchor") or {}).get("system") or {}
        wave, start = system.get("wave"), system.get("start_group")
        if wave is None or start is None:
            raise ValueError("missing GRPO sibling identity")
        sha = system.get("initial_prompt_sha")
        if parts and (not sha or sha != draw.get("context_sha")):
            raise ValueError("GRPO initial prompt does not match the executed context")
        reward = None
        if parts:
            if _verified(draw):
                reward = 1. / (1. + draw["J"])
            elif parts[0]["outcome"] == "physical_deadlock":
                reward = 0.
            else:
                raise ValueError("unexpected GRPO training outcome")
        active = sum(sum(s["token_mask"]) if s["token_mask"] is not None
                     else len(s["plan"]) for s in parts)
        d = draw["draw_id"]
        scores[d] = dict(start_group=start, wave=wave, initial_prompt_sha=sha,
                         reward=reward, active=int(active))
        groups.setdefault((wave, start), []).append(d)
    valid = nonflat = 0
    for members in groups.values():
        if len(members) > 2:
            raise ValueError("more than two proposals in a GRPO sibling pair")
        group = [scores[d] for d in members]
        mean = std = None
        paired = len(group) == 2 and all(item["reward"] is not None for item in group)
        if paired:
            if group[0]["initial_prompt_sha"] != group[1]["initial_prompt_sha"]:
                raise ValueError("GRPO siblings received different initial prompts")
            a, b = (item["reward"] for item in group)
            mean = (a+b) / 2.
            # Exact population standard deviation for n=2. Evaluate the
            # centered numerator as half the difference to avoid cancellation.
            std = abs(a-b) / 2.
            valid += 1
            nonflat += int(std > 0.)
        for i, item in enumerate(group):
            z = (item["reward"] - group[1-i]["reward"]) / (2.*std) if std else 0.
            item.update(valid=paired, members=members, mean=mean, std=std, advantage=z,
                        reason="incomplete" if not paired else "paired" if std else "tie")
    counts = dict(groups=len(groups), complete_groups=valid, nonflat_groups=nonflat,
                  flat_groups=valid-nonflat, incomplete_groups=len(groups)-valid,
                  valid_proposals=2*valid, nonzero_proposals=2*nonflat,
                  excluded_proposals=len(batch)-2*valid, coverage=2*nonflat/len(batch))
    return scores, counts


def turn_block(runner, draws, lo, hi, policy_version, skipped):
    """Read only pre-round evidence for baseline, scale and reference values.

    Process a multi-round update in chronological order, even though all its
    proposals were sampled under the same policy. The round table is an
    independent cross-check of the absolute, once-per-round delivery ledger.
    """
    con = runner.store.con
    mode = getattr(runner.cfg, "ablation", "rss")
    grpo = mode == "grpo"
    boot = [float(j) for j, in con.execute(
        "select J from draw where round_id=0 and training_protocol='self_distillation' "
        "and terminal='completed' and exact=1 and replay_ok=1 and J is not null")]
    best = min(boot, default=None)
    initial = best
    refs = [float(median(boot))] if boot and not grpo else []
    history = []
    for block in _past_blocks(runner, lo):
        if block.get("advantage_mode", "rss") != (mode if mode in ("grpo", "trajectory") else "rss"):
            raise ValueError("incompatible ablation credit history")
        if not grpo:
            history.extend(block["turn_credit"])
        for prev in block["turn_rounds"]:
            if prev["B_before"] != best:
                raise ValueError("inconsistent prior delivery ledger")
            best = prev["B_after"]
            if initial is None:
                initial = best
            if not grpo and prev["round_best"] is not None:
                refs.append(prev["round_best"])
    horizon = int(runner.cfg.rounds)
    if not 1 <= lo <= hi <= horizon:
        raise ValueError("Turn block outside configured run horizon")
    samples, credit, summaries = [], [], []
    cache = {}
    for r in range(lo, hi + 1):
        batch = [d for d in draws if int(d["round"]) == r]
        n = len(batch)
        if (n != int(runner.cfg.slots) or n == 0 or len({d["draw_id"] for d in batch}) != n
                or any(d.get("training_protocol") != "system_tokens" for d in batch)):
            raise ValueError(f"round {r} has an incomplete or mixed proposal ledger")
        costs = [float(d["J"]) if _verified(d) else None for d in batch]
        round_best = min((j for j in costs if j is not None), default=None)
        after = min((j for j in (best, round_best) if j is not None), default=None)
        recorded = con.execute("select incumbent_before,incumbent_after from round where round_id=?",
                               (r,)).fetchone()
        if recorded is None or tuple(recorded) != (best, after):
            raise ValueError(f"verified costs disagree with round {r} incumbents {best}, {after}")
        # If bootstrap failed, first delivery establishes the origin. No
        # fictitious infinite saving or finite penalty for an unsolved instance.
        if initial is None:
            initial = after
        delta = best - after if best is not None else 0.
        parts_by_draw = [turn_samples(runner, d, policy_version, cache) for d in batch]
        if grpo:
            groups, counts = _grpo_pairs(batch, parts_by_draw)
            fit = dict(grpo=counts, scale=None, utility_mode=None)
            lam = local = None
            gains = utilities = [None] * n
        else:
            fit = freeze(history, refs, best)
            lam = (horizon - r) / (horizon - 1) if horizon > 1 else 0.
            local = lam / n
            gains = delivery_gains(costs, best)
            if not math.isclose(math.fsum(gains), delta, rel_tol=1e-12, abs_tol=1e-12):
                raise ArithmeticError("proposal delivery gains must sum to the verified drop")
            utilities = list(map(float, _values(costs, refs, best)))
        summary = dict(fit, round_id=r, horizon=horizon, proposals=n, round_best=round_best,
                       B_before=best, B_after=after, initial=initial, delta=delta,
                       absolute_return=-after if after is not None else None,
                       local_weight=local,
                       contributors=sum(j is not None and best is not None and j < best for j in costs))
        summary["lambda"] = lam
        summaries.append(summary)
        for d, parts, u, gain in zip(batch, parts_by_draw, utilities, gains):
            if not parts:
                skipped.append({"reason": "no verified freely sampled system Turn",
                                "draw": d["draw_id"]})
            entry = _annotate(d, parts, u, fit, r, gain, local,
                              grpo=groups[d["draw_id"]] if grpo else None)
            if mode == "trajectory":
                _broadcast_trajectory(entry, parts)
            samples.extend(parts)
            credit.append(entry)
            if not grpo:
                history.append(entry)
        if not grpo and round_best is not None:
            refs.append(round_best)
        best = after
    stats = dict(turn_protocol=PROTOCOL, turn_rounds=summaries, turn_credit=credit)
    if mode in ("grpo", "trajectory"):
        stats["advantage_mode"] = mode
    return samples, stats
