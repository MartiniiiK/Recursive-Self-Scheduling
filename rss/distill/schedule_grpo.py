"""Plan-only GRPO: one terminal utility per complete schedule, two terms of advantage.

The unit of learning is the whole plan.  There is no per-decision credit here and no
execution randomness: a plan decodes deterministically, so a draw *is* its schedule, and the
only stochasticity left in the loop is which plan the policy wrote.

Advantage has two terms, fixed before any run:

    A_i = 0.5 * (U_i - mean_{j != i, same group of 8} U_j)
        + 0.5 * 4 * max(0, U_i - max_{k != i, same pre-assigned 4} U_k)

The first term is the usual leave-one-out comparison and keeps signal among the runners-up.
The second is four times a sample's marginal contribution to its own four's maximum, which is
the policy gradient of a best-of-four objective at the sampling point; the factor four makes
averaging over the four samples recover that term without bias.  The four are fixed by the
pre-drawn slot, never by sorting on the outcome: sorting would compare a sample against
samples chosen because they were good.

Utility is linear in the makespan, ``U = -J / sigma``, because on these nets the grammar and
the live set make every drawn plan decodable to a complete schedule, so there is no failure
to fold into the scale.  ``sigma`` is fixed per instance before the first rollout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

GROUP_SIZE = 8            # draws per comparison group (one micro-round, one lane)
SUBGROUP_SIZE = 4         # fixed by pre-drawn slot, inside a group


def forward_kl_per_token(old, new) -> float:
    """Mean over plans of the per-token forward KL ``KL(p_old || p_new)``.

    Both arguments are :meth:`masked_distributions` output: per plan, per step, the masked
    support and the log-probabilities over it.  Forward KL cannot be read off the
    log-probability of the sampled token: a step may leave that token's probability alone
    while moving mass to another candidate.

    A step whose support changed is skipped rather than compared on an intersection, since
    the two distributions would then be defined on different objects. An empty probe
    returns ``nan``.
    """
    if len(old) != len(new):
        raise ValueError("different plan counts in the pre-step and post-step KL probes")
    total, plans = 0.0, 0
    for o_steps, n_steps in zip(old, new):
        k = len(o_steps)
        if k != len(n_steps):
            raise ValueError("different plan lengths in the pre-step and post-step KL probes")
        if k <= 0:
            continue
        acc = 0.0
        for (keep_o, lp_o), (keep_n, lp_n) in zip(o_steps, n_steps):
            if list(keep_o) != list(keep_n):
                raise ValueError("different grammar support in the pre-step and post-step KL probes")
            acc += float((lp_o.exp() * (lp_o - lp_n)).sum())
        total += acc / k
        plans += 1
    return (total / plans) if plans else float("nan")


def _cpu_snapshot(policy):
    """LoRA weights and AdamW state on CPU, so a rejected step can be undone exactly."""
    import copy

    w = {k: v.detach().to("cpu", copy=True)
         for k, v in policy.model.state_dict().items() if "lora_" in k}
    state = policy.opt.state_dict()
    cpu_state = {
        key: {name: (value.detach().to("cpu", copy=True) if hasattr(value, "detach")
                     else copy.deepcopy(value)) for name, value in entry.items()}
        for key, entry in state["state"].items()
    }
    return w, {"state": cpu_state, "param_groups": copy.deepcopy(state["param_groups"])}


def _cpu_restore(policy, snap) -> None:
    import copy
    import torch

    w, o = snap
    with torch.no_grad():
        sd = policy.model.state_dict()
        for k, v in w.items():
            sd[k].copy_(v.to(sd[k].device, sd[k].dtype))
    policy.opt.load_state_dict(copy.deepcopy(o))


def utility(J: Optional[float], sigma: float) -> float:
    """``-J / sigma``; a missing makespan cannot be scored and is excluded upstream."""
    if J is None:
        return 0.0
    return -float(J) / float(sigma)


def plan_advantages(utilities: Sequence[float], variant: str = "v1") -> List[float]:
    """Advantage for one comparison group, indexed by position inside it.

    ``v1`` is the original two-term form over fixed groups of eight.  ``v2`` drops the fixed
    subgroup: the group is whatever was generated under identical conditions, and the second
    term averages a positive part over *every* triple of the other members,

        B_i = u_i - mean_{j != i} u_j
        T_i = 4 * mean_{S ⊂ others, |S| = 3} max(0, u_i - max_{j in S} u_j)
        A_i = B_i          for n in {2, 3}
        A_i = (B_i + T_i)/2  for n >= 4

    so the weight a sample gives to beating the best of a triple does not depend on how many
    slots the model happened to spend on GENERATE that round.
    """
    n = len(utilities)
    if n == 0:
        return []
    u = np.asarray(utilities, dtype=np.float64)
    if n == 1:
        return [0.0]
    if float(u.max() - u.min()) < 1e-12:
        return [0.0] * n
    total = float(u.sum())
    if variant == "v1":
        out = []
        for i in range(n):
            others = (total - u[i]) / (n - 1)
            base = float(u[i]) - others
            lo = (i // SUBGROUP_SIZE) * SUBGROUP_SIZE
            hi = min(lo + SUBGROUP_SIZE, n)
            peers = [float(u[k]) for k in range(lo, hi) if k != i]
            tail = (SUBGROUP_SIZE * max(0.0, float(u[i]) - max(peers))) if peers else 0.0
            out.append(0.5 * base + 0.5 * tail)
        return out
    out = []
    for i in range(n):
        base = float(u[i]) - (total - u[i]) / (n - 1)
        if n < 4:
            out.append(base)
            continue
        peers = [float(u[k]) for k in range(n) if k != i]
        acc, cnt = 0.0, 0
        if len(peers) == 3:
            acc += max(0.0, float(u[i]) - max(peers))
            cnt = 1
        else:
            for a in range(len(peers)):
                for b in range(a + 1, len(peers)):
                    for c in range(b + 1, len(peers)):
                        acc += max(0.0, float(u[i]) - max(peers[a], peers[b], peers[c]))
                        cnt += 1
        tail = 4.0 * (acc / cnt) if cnt else 0.0
        out.append(0.5 * (base + tail))
    return out


def enumerate_triples(n: int) -> int:
    """Number of 3-subsets of ``n`` items; used to keep the v2 term explainable."""
    return (n * (n - 1) * (n - 2)) // 6


@dataclass
class PlanRow:
    """One drawn plan, with everything needed to rebuild its behaviour law."""
    draw_id: str
    sample: int                     # index into the block's sample list
    prompt_ids: List[int]
    label_ids: List[int]            # the emitted label tokens, in order
    plan: List[int]                 # transition ids decoded from those labels
    temperature: float
    logq_old: float                 # sum of token log-probabilities at sampling time
    J: Optional[float]
    outcome: str
    repairs: int
    advantage: float = 0.0
    allowed: Optional[Callable[[Sequence[int]], Sequence[int]]] = None


@dataclass
class PlanBlock:
    rows: List[PlanRow] = field(default_factory=list)
    groups: List[List[int]] = field(default_factory=list)   # row indices per group
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.rows)


def build_plan_block(samples: Sequence[dict], sigma: float,
                     group_key=lambda s: (s["micro"], s["lane"]),
                     variant: str = "v1") -> PlanBlock:
    """Group the block's samples and attach the two-term advantage.

    Groups are keyed by generation context -- micro-round and lane -- so two plans that
    answered different evidence, or one that saw this round's hypothesis and one that did
    not, never share a baseline.
    """
    blk = PlanBlock()
    buckets: Dict[tuple, List[int]] = {}
    for s in samples:
        blk.rows.append(PlanRow(
            draw_id=s["draw_id"], sample=len(blk.rows),
            prompt_ids=list(s["prompt_ids"]), label_ids=list(s["label_ids"]),
            plan=list(s["plan"]), temperature=float(s["temperature"]),
            logq_old=float(s["logq_old"]), J=s.get("J"),
            outcome=str(s.get("outcome", "")), repairs=int(s.get("repairs", 0)),
            allowed=s.get("allowed")))
        buckets.setdefault(group_key(s), []).append(len(blk.rows) - 1)
    n_flat = 0
    for key, idx in buckets.items():
        us = [utility(blk.rows[i].J, sigma) for i in idx]
        adv = plan_advantages(us, variant=variant)
        if all(abs(a) < 1e-12 for a in adv):
            n_flat += 1
        for i, a in zip(idx, adv):
            blk.rows[i].advantage = float(a)
        blk.groups.append(list(idx))
    blk.info = {"groups": len(blk.groups), "flat_groups": n_flat,
                "samples": len(blk.rows),
                "group_sizes": sorted({len(g) for g in blk.groups}),
                "J_best": min([r.J for r in blk.rows if r.J is not None], default=None)}
    return blk


def _scoring_batches(rows: Sequence[PlanRow], allowed, batch_size: int):
    """Keep row order while scoring only compatible grammars in a model batch."""
    size = max(1, int(batch_size))
    start = 0
    while start < len(rows):
        first = rows[start]
        mask = first.allowed if first.allowed is not None else allowed
        end = start + 1
        while end < min(start + size, len(rows)):
            row = rows[end]
            row_mask = row.allowed if row.allowed is not None else allowed
            if row_mask is not mask or row.temperature != first.temperature:
                break
            end += 1
        yield rows[start:end], mask, first.temperature
        start = end


def plan_logps(policy, rows: Sequence[PlanRow], allowed, n_trans: int,
               *, requires_grad: bool, batch_size: int = 8,
               label_ids: Optional[Sequence[int]] = None):
    """Rebuild ``log P(plan)`` from the persisted label tokens, under the same mask."""
    out = []
    for chunk, mask, temperature in _scoring_batches(rows, allowed, batch_size):
        got = policy.score_schedule_tokens(
            [r.prompt_ids for r in chunk], [r.label_ids for r in chunk],
            mask, n_trans, temperature=temperature,
            requires_grad=requires_grad, batch_size=len(chunk),
            label_ids=label_ids)
        out.extend(got)
    return out


def reference_plan_logps(policy, rows: Sequence[PlanRow], allowed, n_trans: int,
                         *, batch_size: int = 8,
                         label_ids: Optional[Sequence[int]] = None) -> List[float]:
    """Scalar plan log-probability under the frozen SFT adapter.

    ``plan_logps(..., requires_grad=False)`` only switches off autograd; it still reads the
    *live* LoRA, so it cannot serve as the KL anchor.  This goes through
    ``StepLoRAPolicy.reference_schedule_tokens``, which swaps in the adapter frozen by
    ``snapshot_reference`` and restores the live one afterwards.
    """
    if not hasattr(policy, "reference_schedule_tokens"):
        # This used to fall back to ``plan_logps(requires_grad=False)``, which still reads
        # the *live* adapter: the KL then compares the policy with itself and reports 0 for
        # every block.  A missing frozen scorer is a wiring error, not a reason to fall back.
        raise AttributeError(
            "policy has no reference_schedule_tokens; the frozen SFT anchor cannot be "
            "scored, so the KL term would be meaningless")
    out: List[float] = []
    for chunk, mask, temperature in _scoring_batches(rows, allowed, batch_size):
        got = policy.reference_schedule_tokens(
            [r.prompt_ids for r in chunk], [r.label_ids for r in chunk], mask, n_trans,
            temperature=temperature, batch_size=len(chunk), label_ids=label_ids)
        out.extend(float(x) for x in got)
    return out


def kl_term(l: "torch.Tensor", b: float, f: float) -> "torch.Tensor":
    """One plan's contribution to ``KL(pi_theta || pi_ref)``, corrected for sampling.

    With ``d = l - f`` and ``rho = exp(l - b)`` the quantity

        rho * (expm1(-d) + d)

    is non-negative for every sample, has expectation ``KL(pi_theta || pi_ref)`` when the
    sample is drawn from the behaviour policy that produced ``b``, and reduces to ``0`` when
    the current policy equals the reference.  ``b`` and ``f`` are constants here; the gradient
    flows through ``l`` (and through ``rho``), which is exactly the reweighting the off-policy
    estimate needs.
    """
    import torch

    l64 = l.double()
    d = l64 - float(f)
    rho = torch.exp(l64 - float(b))
    return rho * (torch.expm1(-d) + d)


def plan_block_step(policy, block: PlanBlock, allowed, n_trans: int, *,
                    clip: float = 0.2, kl_coef: float = 0.02,
                    batch_size: int = 8, lr: Optional[float] = None,
                    grad_clip: float = 1.0, tol: float = 0.05,
                    median_tol: float = 0.02, kl_max_rows: int = 256,
                    label_ids: Optional[Sequence[int]] = None,
                    kl_mode: str = "v1",
                    ref_logq: Optional[Sequence[float]] = None,
                    kl_seed: int = 0,
                    denom_mode: str = "behaviour",
                    update_mode: str = "pg",
                    target_kl_per_token: Optional[float] = None,
                    max_shrinks: int = 2) -> dict:
    """One optimisation of the plan block.

    Two things changed relative to v1, both of which alter the actual gradient:

    * **Gradient accumulation.**  Every chunk's contribution is already normalised by the
      block's own denominator (``N`` plans, ``n_kl`` sampled plans), so it is back-propagated
      as is and the optimiser takes exactly **one** step after the last chunk.  The v1 code
      divided each chunk by ``n_chunks`` as well, which made the gradient scale depend on
      ``micro_batch``.
    * **KL.**  ``kl_mode="v1"`` keeps the old term (live-vs-live, kept for the old profile).
      ``kl_mode="sample_corrected"`` uses :func:`kl_term` with a frozen-SFT reference supplied
      by the caller as ``ref_logq`` and the recorded behaviour log-probability, which is the
      plan-level, sampling-corrected estimate.

    An out-of-memory failure is handled by discarding the gradients accumulated so far and
    restarting the whole block with half the chunk size: a chunk that died inside ``backward``
    cannot be assumed to have contributed nothing.

    ``denom_mode`` decides what the importance ratio is measured against.  The recorded
    behaviour log-probability (``row.logq_old``) is the correct denominator because it is the
    law that produced the plan.  ``"live"`` reproduces the archived behaviour, which took the
    denominator from the *same* forward pass, so ``ratio = exp(lp - lp) = 1`` identically, the
    clip window was never entered, and the objective degenerated into a REINFORCE step with a
    group-relative baseline.  That was invisible in the logs because ``clip_frac`` was
    structurally zero; ``tools/check_plan_step.py`` is the regression test for it.
    """
    import torch

    if denom_mode not in ("behaviour", "live"):
        raise ValueError(f"denom_mode must be 'behaviour' or 'live', got {denom_mode!r}")
    if update_mode not in ("pg", "ppo"):
        raise ValueError(f"update_mode must be 'pg' or 'ppo', got {update_mode!r}")

    stats = {"updated": False, "reason": "", "samples": len(block.rows),
             "groups": len(block.groups), "kl_mode": kl_mode,
             "denom_mode": denom_mode, "update_mode": update_mode}
    rows = [r for r in block.rows if r.J is not None]
    if not rows:
        stats["reason"] = "no scored plan in the block"
        return stats
    if all(abs(r.advantage) < 1e-12 for r in rows):
        stats["reason"] = "every advantage is zero in this block"
        return stats

    if lr is not None and hasattr(policy, "opt"):
        for g in policy.opt.param_groups:
            g["lr"] = float(lr)

    n_rows = len(rows)
    N = float(n_rows)
    # KL is estimated on a subset when the block is larger than the row budget; the subset is
    # drawn uniformly without replacement from a seed the caller controls, and the ids are
    # recorded so the estimate can be reproduced.
    if not kl_coef:
        kl_rows = []
    elif kl_max_rows and kl_max_rows < n_rows:
        rng = np.random.default_rng(int(kl_seed))
        kl_rows = sorted(int(i) for i in rng.choice(n_rows, size=int(kl_max_rows),
                                                    replace=False))
    else:
        kl_rows = list(range(n_rows))
    kl_set = set(kl_rows)
    n_kl = float(max(1, len(kl_rows)))
    stats["kl_rows"] = len(kl_rows)
    stats["kl_draw_ids"] = [rows[i].draw_id for i in kl_rows[:64]]

    ref_v1 = {}
    if kl_coef and kl_mode == "v1" and kl_rows:
        sub = [rows[i] for i in kl_rows]
        for i, lp in zip(kl_rows, plan_logps(
                policy, sub, allowed, n_trans, requires_grad=False,
                batch_size=max(1, len(sub)), label_ids=label_ids)):
            ref_v1[i] = lp
    ref_frozen = {}
    if kl_coef and kl_mode == "sample_corrected":
        if ref_logq is None:
            raise ValueError("kl_mode='sample_corrected' needs ref_logq from the frozen SFT")
        for i in kl_rows:
            ref_frozen[i] = float(ref_logq[i])

    def one_pass(attempt: int, state: dict) -> None:
        pos = 0
        while pos < n_rows:
            part = list(range(pos, min(pos + attempt, n_rows)))
            chunk = [rows[i] for i in part]
            lp = plan_logps(policy, chunk, allowed, n_trans, requires_grad=True,
                            batch_size=len(chunk), label_ids=label_ids)
            pgs, kls, clips = [], [], []
            for i, r, lp_i in zip(part, chunk, lp):
                live = float(lp_i.detach())
                n_tok = max(1, len(r.label_ids))
                if state["denom"][i] is None:
                    # The denominator is the law that produced the plan.  Taking it from
                    # this pass would make every ratio exactly one, which disables the
                    # clip and turns the objective into plain REINFORCE.
                    state["denom"][i] = (float(r.logq_old) if denom_mode == "behaviour"
                                         else live)
                    # The audit is about the *pass* against the recorded law, so it stays
                    # the same quantity whichever denominator is used; otherwise it would
                    # be zero by construction in one of the two modes and could never gate.
                    state["audit"]["abs"].append(abs(live - r.logq_old) / n_tok)
                    state["audit"]["signed"].append((live - r.logq_old) / n_tok)
                    state["audit"]["total"].append(abs(live - r.logq_old))
                a = float(r.advantage)
                if update_mode == "pg":
                    # One on-policy gradient evaluated at the behaviour policy.  The PPO
                    # ratio is identically one at that point, so the clipped objective
                    # reduces to ``-A * log p`` exactly; writing it this way drops the
                    # ratio (and the clip derived from it) instead of faking a window that
                    # nothing can fall outside of.
                    pgs.append(-(a * lp_i))
                    continue
                ratio = torch.exp(lp_i - state["denom"][i])
                pgs.append(-torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a))
                clips.append(((ratio - 1).abs() > clip).float())
                if i in kl_set:
                    if kl_mode == "v1":
                        kls.append(torch.exp(ref_v1[i]) * (ref_v1[i] - lp_i))
                    else:
                        kls.append(kl_term(lp_i, r.logq_old, ref_frozen[i]))
            pg = torch.stack(pgs).sum() / N
            kl = (torch.stack(kls).sum().double() / n_kl) if kls else torch.zeros((),
                                                                                 dtype=torch.float64)
            if kl_coef and kl_mode == "sample_corrected":
                loss = pg.double() + float(kl_coef) * kl
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("non-finite KL term")
            else:
                loss = pg + float(kl_coef) * kl.to(pg.dtype)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite plan loss")
            loss.backward()                     # accumulate; one step after the last chunk
            with torch.no_grad():
                state["agg"]["pg"] += float(pg.detach())
                state["agg"]["kl"] += float(kl.detach())
                # A count, not a mean: averaging per-chunk fractions would weight a
                # short final chunk as much as a full one, and summing them (the archived
                # behaviour) produced numbers above one that read like a fraction.
                # ``pg`` mode has no ratio, so there is nothing to clip and the count
                # stays empty.
                if clips:
                    state["agg"]["clip"] += float(torch.stack(clips).sum())
                state["agg"]["rows"] += float(len(chunk))
                state["agg"]["tokens"] += sum(len(x.label_ids) for x in chunk)
            pos += len(part)

    attempt = max(1, int(batch_size))
    while True:
        state = {"denom": [None] * n_rows,
                 "audit": {"abs": [], "signed": [], "total": []},
                 "agg": {"pg": 0.0, "kl": 0.0, "clip": 0.0, "rows": 0.0,
                         "tokens": 0}}
        if hasattr(policy, "opt"):
            policy.opt.zero_grad(set_to_none=True)
        try:
            one_pass(attempt, state)
            break
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            stats["chunk_halvings"] = stats.get("chunk_halvings", 0) + 1
            if attempt <= 1:
                raise
            # A chunk that failed inside backward may have written part of its gradient, so
            # the partial accumulation is discarded and the block restarts from its first row.
            attempt = max(1, attempt // 2)
            stats["restarts"] = stats.get("restarts", 0) + 1
            continue
        except FloatingPointError as exc:
            if hasattr(policy, "opt"):
                policy.opt.zero_grad(set_to_none=True)
            stats["reason"] = f"non-finite loss ({exc})"
            return stats

    audit, agg = state["audit"], state["agg"]
    d = sorted(audit["abs"])
    worst = d[-1] if d else 0.0
    med = d[len(d) // 2] if d else 0.0
    signed = float(np.mean(audit["signed"])) if audit["signed"] else 0.0
    ok = bool(abs(signed) <= tol and med <= median_tol)
    stats["audit"] = {"checked": len(d), "max_abs_delta": float(worst),
                      "median_abs_delta": float(med), "mean_signed_delta": signed,
                      "units": "nats_per_token",
                      "max_abs_plan_total": (max(audit["total"])
                                             if audit.get("total") else 0.0),
                      "tol": float(tol), "median_tol": float(median_tol), "ok": ok}
    if not ok:
        if hasattr(policy, "opt"):
            policy.opt.zero_grad(set_to_none=True)
        stats["reason"] = (f"plan law mismatch: mean {signed:+.3g} and median {med:.3g} "
                           f"nats/token over {len(d)} plans")
        return stats

    if hasattr(policy, "opt"):
        gn = torch.nn.utils.clip_grad_norm_(
            [p for p in policy.model.parameters() if p.requires_grad], float(grad_clip))
        stats["grad_norm"] = float(gn)
        if (update_mode == "pg" and target_kl_per_token is not None
                and hasattr(policy, "masked_distributions")):
            # Acceptance instead of a KL penalty: take the step, measure how far the label
            # distribution moved on the same prefixes, and keep the step only if it stayed
            # inside the budget.  A rejected step is undone together with the optimiser
            # state, so the retry starts from exactly the same weights and moments.
            budget = float(target_kl_per_token)
            pbatch = max(1, min(int(batch_size), 8))

            def probe_distributions():
                out = []
                for chunk, mask, temperature in _scoring_batches(rows, allowed, pbatch):
                    out.extend(policy.masked_distributions(
                        [r.prompt_ids for r in chunk], [r.label_ids for r in chunk],
                        mask, n_trans, temperature=temperature,
                        batch_size=len(chunk), label_ids=label_ids))
                return out

            old = probe_distributions()
            base_lr = (float(lr) if lr is not None
                       else float(policy.opt.param_groups[0]["lr"]))
            snap = _cpu_snapshot(policy)
            attempts, accepted = [], False
            for k in range(max(0, int(max_shrinks)) + 1):
                eff = base_lr / (2 ** k)
                for grp in policy.opt.param_groups:
                    grp["lr"] = eff
                try:
                    policy.opt.step()
                    kl = forward_kl_per_token(old, probe_distributions())
                except Exception:
                    _cpu_restore(policy, snap)
                    raise
                good = bool(np.isfinite(kl)) and kl <= budget
                attempts.append({"attempt": int(k), "lr": float(eff),
                                 "kl_per_token": (None if not np.isfinite(kl)
                                                  else float(kl)),
                                 "accepted": bool(good)})
                if good:
                    accepted = True
                    break
                _cpu_restore(policy, snap)
            stats["attempts"] = attempts
            stats["target_kl_per_token"] = budget
            stats["lr_effective"] = attempts[-1]["lr"]
            stats["post_kl_per_token"] = attempts[-1]["kl_per_token"]
            if not accepted:
                stats["reason"] = (f"every step exceeded {budget:g} nats/token "
                                   f"(last {attempts[-1]['kl_per_token']})")
                return stats
        else:
            policy.opt.step()
    stats.update(updated=True, pg_loss=agg["pg"], kl=agg["kl"],
                 clip_frac=(agg["clip"] / max(1.0, agg["rows"])),
                 tokens=agg["tokens"], chunk_size=int(attempt),
                 advantage_abs=float(np.mean([abs(r.advantage) for r in rows])),
                 advantage_max=float(np.max([abs(r.advantage) for r in rows])),
                 nonzero_advantages=int(sum(1 for r in rows if abs(r.advantage) > 1e-12)),
                 ratio_note=("rho starts at 1 by construction (denominator from the same "
                             "forward pass), so clip_frac=0 is not evidence of a frozen "
                             "policy"))
    return stats
