"""Measure immediate policy change on the same executed Turn prefixes.

Only read distributions already evaluated by the trust check. In particular
the sampling log-probability and the training forward are not the old probe.
"""
import math


def _ratio(delta):
    # The log ratio remains the authoritative field for very long sequences.
    try:
        return math.exp(delta)
    except OverflowError:
        return None


def probe_actions(rows, before, after):
    """Keep just the executed free actions, keyed by original sample offset."""
    if not len(rows) == len(before) == len(after):
        raise ValueError("incomplete Turn probes")
    probes = {}
    for row, old, new in zip(rows, before, after):
        if (row.sample in probes or row.turn_round is None or
                not len(row.plan) == len(row.label_ids) == len(old) == len(new)):
            raise ValueError(f"inconsistent Turn probe for {row.draw_id}")
        actions = []
        for j, ((support, lp), (other, lq)) in enumerate(zip(old, new)):
            if (list(support) != list(other) or len(set(support)) != len(support)
                    or not len(lp) == len(lq) == len(support)):
                raise ValueError("inconsistent Turn menu")
            # Support entries are transition indices, not vocabulary token IDs.
            transition = row.plan[j]
            pos = list(support).index(transition)
            if row.token_mask is not None and not row.token_mask[j]:
                continue
            if len(support) < 2:
                raise ValueError("a forced action received Turn credit")
            a, b = float(lp[pos]), float(lq[pos])
            # Retain the same old || new KL convention as the trust check,
            # but report it only over free positions, without changing the gate.
            kl = float((lp.exp() * (lp - lq)).sum())
            if not all(map(math.isfinite, (a, b, kl))):
                raise ValueError("non-finite retained Turn probe")
            actions.append(dict(offset=j, transition=transition, label_id=row.label_ids[j],
                                logp_before=a, logp_after=b, delta_logp=b-a, kl=kl))
        probes[row.sample] = actions
    return probes


def parameter_projection(policy, snapshot):
    """Compare the clipped ascent direction with the actual stored LoRA step.

    Work one tensor at a time on CPU. This observes AdamW and parameter rounding
    together, without a trial update or modification of gradient/moment buffers.
    """
    dot = grad_sq = step_sq = 0.
    if not snapshot:
        return None
    for name, param in policy.model.named_parameters():
        if name not in snapshot or not param.requires_grad:
            continue
        step = param.detach().cpu().double() - snapshot[name].double()
        step_sq += float(step.square().sum())
        if param.grad is not None:
            grad = param.grad.detach().cpu().double()
            grad_sq += float(grad.square().sum())
            dot -= float((grad * step).sum())  # optimizer minimizes loss
    norm = math.sqrt(grad_sq * step_sq)
    return dict(ascent_dot_step=dot, cosine=dot/norm if norm else None,
                clipped_grad_norm=math.sqrt(grad_sq), step_norm=math.sqrt(step_sq))


def _measure(turn, actions, status, gain, auxiliary, *, pg_weight=None):
    a = turn["advantage"] if pg_weight is None else pg_weight
    if gain is not None and not math.isclose(a, gain + auxiliary, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("inconsistent Turn advantage decomposition")
    result = dict(status=status, advantage_G=gain, advantage_U=auxiliary,
                  actions=actions, direction="unmeasured", logp_before=None,
                  logp_after=None, delta_logp=None, mean_delta_logp=None,
                  likelihood_ratio=None, M_PG=None, M_G=None, M_U=None, free_kl=None)
    if pg_weight is not None:
        result["pg_weight"] = pg_weight
    if actions is None:
        return result
    if not actions or len(actions) != turn["active"]:
        raise ValueError("missing free actions in Turn probe")
    for action in actions:
        action["index"] = turn["start"] + action.pop("offset")
    if [action["index"] for action in actions] != turn["action_indices"]:
        raise ValueError("probe and credit disagree on executed positions")
    delta = math.fsum(x["delta_logp"] for x in actions)
    score = a * delta
    direction = ("neutral" if a == 0. else "aligned" if score > 0. else
                 "opposed" if score < 0. else "unchanged")
    result.update(direction=direction, delta_logp=delta, mean_delta_logp=delta/len(actions),
                  logp_before=math.fsum(x["logp_before"] for x in actions),
                  logp_after=math.fsum(x["logp_after"] for x in actions),
                  likelihood_ratio=_ratio(delta), M_PG=score,
                  free_kl=math.fsum(x["kl"] for x in actions)/len(actions))
    if gain is not None:
        result.update(M_G=gain*delta, M_U=auxiliary*delta)
    return result


def attach_turn_absorption(stats, samples):
    """Join probes to the original ledger and aggregate with the PG denominator."""
    summaries = {r["round_id"]: r for r in stats["turn_rounds"]}
    grpo = stats.get("advantage_mode") == "grpo"
    expected = (max(1, sum(r["grpo"]["valid_proposals"] for r in summaries.values()))
                if grpo else len(summaries))
    divisor = stats.get("pg_divisor", expected)
    if not summaries or divisor != expected:
        raise ValueError("PG denominator does not match the credit ledger")
    metrics = ("M_PG",) if grpo else ("M_PG", "M_G", "M_U")
    probes = stats.pop("_turn_probes", None)
    if probes is None:
        status = "unavailable" if stats["updated"] else "skipped"
    else:
        status = "accepted" if stats["updated"] else "rolled_back"
    positions = {(s["turn_round"], s["unit"], s["turn_index"]): i
                 for i, s in enumerate(samples)}
    if len(positions) != len(samples):
        raise ValueError("duplicate Turn identity")
    measured = []
    for credit in stats["turn_credit"]:
        rr = credit["round_id"]
        ref = summaries[rr]
        gain = None if grpo else credit["delivery_gain"] / ref["scale"]
        if grpo and credit["grpo"]["active"] != sum(t["active"] for t in credit["turns"]):
            raise ValueError("GRPO free-action count disagrees with the credit ledger")
        draw_measures = []
        for turn in credit["turns"]:
            idx = positions.pop((rr, credit["draw_id"], turn["index"]))
            sample = samples[idx]
            if (sample["start"] != turn["start"] or sample["prompt_sha"] != turn["prompt_sha"]
                    or sample["turn_advantage"] != turn["advantage"]):
                raise ValueError("Turn sample and ledger do not match")
            if grpo:
                # A sibling z-score contributes once per proposal. The
                # probe measures weighted log-probability movement, not
                # the change of the clipped training objective.
                auxiliary = None
                weight = turn["advantage"] / credit["grpo"]["active"]
            else:
                residual = credit.get("trajectory_residual", turn["residual"])
                auxiliary = ref["local_weight"] * residual / ref["scale"]
                weight = None
            actions = None if probes is None else probes.pop(idx)
            obs = _measure(turn, actions, status, gain, auxiliary, pg_weight=weight)
            turn["absorption"] = obs
            if actions is not None:
                measured.append((turn, obs))
                draw_measures.append(obs)
        if draw_measures:
            delta = math.fsum(o["delta_logp"] for o in draw_measures)
            credit["absorption"] = dict(status=status, delta_logp=delta,
                                        likelihood_ratio=_ratio(delta), M_G=None, M_U=None)
            credit["absorption"].update({k: math.fsum(o[k] for o in draw_measures)
                                         for k in metrics})
    if positions or probes:
        raise ValueError("unmatched Turn samples or probes")
    out = dict(status=status, pg_divisor=divisor, turns=len(samples),
               measured_turns=len(measured), M_PG=None, M_G=None, M_U=None,
               probe_pg_before=None, probe_pg_after=None, free_kl=None)
    stats["turn_absorption"] = out
    for direction in ("aligned", "opposed", "unchanged", "neutral"):
        out[direction] = sum(o["direction"] == direction for _, o in measured)
    if not measured:
        return
    for key in metrics:
        out[key] = math.fsum(o[key] for _, o in measured) / divisor
    for side in ("before", "after"):
        out["probe_pg_"+side] = -math.fsum(
            o.get("pg_weight", t["advantage"]) * o["logp_"+side] for t, o in measured) / divisor
    for sign, key in ((1, "M_positive"), (-1, "M_negative")):
        out[key] = math.fsum(o["M_PG"] for t, o in measured
                             if sign*t["advantage"] > 0.) / divisor
    out["deadlock_delta_logp"] = math.fsum(
        c["absorption"]["delta_logp"] for c in stats["turn_credit"]
        if c["outcome"] == "physical_deadlock" and c["turns"])
    out["free_actions"] = sum(t["active"] for t, _ in measured)
    out["free_kl"] = math.fsum(t["active"] * o["free_kl"] for t, o in measured) / out["free_actions"]
