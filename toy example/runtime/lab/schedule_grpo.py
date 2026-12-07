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
from itertools import groupby
from typing import Dict, List, Optional, Sequence

import numpy as np

GROUP_SIZE = 8            # draws per comparison group (one micro-round, one lane)
SUBGROUP_SIZE = 4         # fixed by pre-drawn slot, inside a group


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
            outcome=str(s.get("outcome", "")), repairs=int(s.get("repairs", 0))))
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


def plan_logps(policy, rows: Sequence[PlanRow], allowed, n_trans: int,
               *, requires_grad: bool, batch_size: int = 8,
               label_ids: Optional[Sequence[int]] = None):
    """Rebuild ``log P(plan)`` from the persisted label tokens, under the same mask."""
    out = []
    for s in range(0, len(rows), batch_size):
        chunk = rows[s:s + batch_size]
        got = policy.score_schedule_tokens(
            [r.prompt_ids for r in chunk], [r.label_ids for r in chunk],
            allowed, n_trans, temperature=chunk[0].temperature,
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
    for s0 in range(0, len(rows), max(1, batch_size)):
        chunk = rows[s0:s0 + batch_size]
        got = policy.reference_schedule_tokens(
            [r.prompt_ids for r in chunk], [r.label_ids for r in chunk], allowed, n_trans,
            temperature=chunk[0].temperature, batch_size=len(chunk), label_ids=label_ids)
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
                    kl_seed: int = 0) -> dict:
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
    """
    import torch

    stats = {"updated": False, "reason": "", "samples": len(block.rows),
             "groups": len(block.groups), "kl_mode": kl_mode}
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
                if state["denom"][i] is None:
                    d = float(lp_i.detach())
                    state["denom"][i] = d
                    n_tok = max(1, len(r.label_ids))
                    state["audit"]["abs"].append(abs(d - r.logq_old) / n_tok)
                    state["audit"]["signed"].append((d - r.logq_old) / n_tok)
                    state["audit"]["total"].append(abs(d - r.logq_old))
                ratio = torch.exp(lp_i - state["denom"][i])
                a = float(r.advantage)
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
                state["agg"]["clip"] += float(torch.stack(clips).mean())
                state["agg"]["tokens"] += sum(len(x.label_ids) for x in chunk)
            pos += len(part)

    attempt = max(1, int(batch_size))
    while True:
        state = {"denom": [None] * n_rows,
                 "audit": {"abs": [], "signed": [], "total": []},
                 "agg": {"pg": 0.0, "kl": 0.0, "clip": 0.0, "tokens": 0}}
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
        policy.opt.step()
        stats["grad_norm"] = float(gn)
    stats.update(updated=True, pg_loss=agg["pg"], kl=agg["kl"], clip_frac=agg["clip"],
                 tokens=agg["tokens"], chunk_size=int(attempt),
                 advantage_abs=float(np.mean([abs(r.advantage) for r in rows])),
                 advantage_max=float(np.max([abs(r.advantage) for r in rows])),
                 nonzero_advantages=int(sum(1 for r in rows if abs(r.advantage) > 1e-12)),
                 ratio_note=("rho starts at 1 by construction (denominator from the same "
                             "forward pass), so clip_frac=0 is not evidence of a frozen "
                             "policy"))
    return stats


def i2e_utility(J: Optional[float], work_scale: float, *, verified_completed: bool) -> float:
    """Bounded execution utility shared by intention feedback and policy training."""
    from .i2e import execution_utility

    return execution_utility(J, work_scale, replay_ok=verified_completed)


def build_i2e_plan_block(samples: Sequence[dict], work_scale: float, *,
                         subgroup_size: int = 4,
                         group_size: Optional[int] = None) -> PlanBlock:
    """Keep intact fixed guided/open cohorts, scoring unsuccessful model draws as zero.

    The caller assigns subgroup IDs before evaluation and supplies all model draws.
    A draw without recoverable behavior likelihood makes its entire cohort untrainable.
    """
    if (subgroup_size < 2 or (group_size is not None and
                            (group_size < subgroup_size or group_size % subgroup_size))):
        raise ValueError("I2E cohorts must contain full subgroups of at least two draws")
    block = PlanBlock()
    cohorts = {}
    versions = set()
    draw_ids = set()
    for sample in samples:
        lane = sample["lane"]
        if lane not in {"guided", "open"}:
            raise ValueError("I2E training accepts only guided/open model draws")
        draw_id = sample["draw_id"]
        if draw_id in draw_ids:
            raise ValueError(f"duplicate I2E draw ID {draw_id!r}")
        draw_ids.add(draw_id)
        versions.add(sample["policy_version"])
        cohorts.setdefault((sample["round"], lane), []).append(sample)
    if len(versions) > 1:
        raise ValueError("I2E sampling block contains more than one behavior policy")

    skipped = []
    flat_groups = 0
    for (round_id, lane), cohort in cohorts.items():
        subgroups = {}
        for i, sample in enumerate(cohort):
            subgroups.setdefault(sample["subgroup"], []).append(i)
        context = {(tuple(s["prompt_ids"]), float(s["temperature"])) for s in cohort}
        if (len(context) != 1
                or (group_size is not None and len(cohort) != group_size)
                or any(len(subgroup) != subgroup_size for subgroup in subgroups.values())):
            skipped.append({"round": round_id, "lane": lane, "reason": "invalid fixed cohort"})
            continue
        if any(not s["prompt_ids"] or not s["label_ids"]
               or len(s["label_ids"]) != len(s["plan"])
               or any(t < 0 for t in s["plan"]) or s["logq_old"] is None
               or not math.isfinite(float(s["logq_old"]))
               or not math.isfinite(float(s["temperature"])) or s["temperature"] <= 0
               for s in cohort):
            skipped.append({"round": round_id, "lane": lane, "reason": "missing behavior law"})
            continue
        utilities = [i2e_utility(s.get("J"), work_scale, verified_completed=(
            s.get("outcome") == "completed" and bool(s.get("replay_ok")))) for s in cohort]
        total = sum(utilities)
        advantages = [0.5 * (u - (total - u) / (len(cohort) - 1)) for u in utilities]
        for subgroup in subgroups.values():
            for i in subgroup:
                peer_best = max(utilities[j] for j in subgroup if j != i)
                advantages[i] += 0.5 * subgroup_size * max(0.0, utilities[i] - peer_best)
        flat_groups += int(all(abs(a) < 1e-12 for a in advantages))
        group = []
        for sample, advantage in zip(cohort, advantages):
            group.append(len(block.rows))
            block.rows.append(PlanRow(
                draw_id=sample["draw_id"], sample=len(block.rows),
                prompt_ids=list(sample["prompt_ids"]), label_ids=list(sample["label_ids"]),
                plan=list(sample["plan"]), temperature=float(sample["temperature"]),
                logq_old=float(sample["logq_old"]), J=sample.get("J"),
                outcome=str(sample.get("outcome", "")),
                repairs=int(sample.get("repairs", sample.get("inserted", 0))),
                advantage=advantage))
        block.groups.append(group)
    block.info = {"groups": len(block.groups), "samples": len(block.rows),
                  "flat_groups": flat_groups, "skipped": skipped,
                  "group_sizes": sorted({len(group) for group in block.groups}),
                  "subgroup_size": subgroup_size,
                  "policy_version": next(iter(versions), None)}
    return block


def i2e_plan_block_step(policy, block: PlanBlock, allowed, n_trans: int, *,
                        clip: float = 0.2, kl_coef: float = 0.02,
                        batch_size: int = 8, lr: Optional[float] = None,
                        epochs: int = 2, grad_clip: float = 1.0,
                        tol: float = 0.05, median_tol: float = 0.02,
                        label_ids: Optional[Sequence[int]] = None) -> dict:
    """Optimize on the fixed block-old samples with a per-token forward KL estimate.

    With r = q_live(plan) / q_old(plan), both E_old[-log(r)] and
    E_old[r - 1 - log(r)] equal KL(q_old || q_live). The latter has zero
    first derivative at equality on each sample. Dividing by plan length
    keeps the strength of the penalty comparable across instances.
    """
    import torch

    if not (0 < clip < 1 and kl_coef >= 0 and epochs >= 1 and batch_size >= 1):
        raise ValueError("invalid I2E optimizer settings")
    rows = block.rows
    stats = {**block.info, "updated": False, "reason": "", "steps": 0,
             "samples": len(rows), "groups": len(block.groups),
             "kl_mode": "block_old_forward_mc_per_token", "epochs": []}
    if not rows or all(abs(row.advantage) < 1e-12 for row in rows):
        stats["reason"] = "no I2E advantage in this block"
        return stats
    if not hasattr(policy, "opt"):
        stats["reason"] = "policy has no optimizer"
        return stats
    if lr is not None:
        for group in policy.opt.param_groups:
            group["lr"] = float(lr)
    params = [p for p in policy.model.parameters() if p.requires_grad]
    attempt = int(batch_size)
    for epoch in range(int(epochs)):
        while True:
            policy.opt.zero_grad(set_to_none=True)
            audit = []
            pg_total = kl_total = clipped = 0.0
            oom = False
            try:
                # A chunk must be homogeneous in temperature for teacher forcing.
                for _, same_temp in groupby(rows, key=lambda row: row.temperature):
                    group = list(same_temp)
                    for start in range(0, len(group), attempt):
                        chunk = group[start:start + attempt]
                        token_scores = plan_logps(
                            policy, chunk, allowed, n_trans, requires_grad=True,
                            batch_size=len(chunk), label_ids=label_ids)
                        lp = torch.stack([score.sum() for score in token_scores]).double()
                        log_ratio = lp - lp.new_tensor([row.logq_old for row in chunk])
                        lengths = lp.new_tensor([len(row.label_ids) for row in chunk])
                        if epoch == 0:
                            audit.extend((log_ratio.detach() / lengths).tolist())
                        ratio = torch.exp(log_ratio)
                        advantages = lp.new_tensor([row.advantage for row in chunk])
                        pg = -torch.minimum(
                            ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages
                        ).sum() / len(rows)
                        kl = ((torch.expm1(log_ratio) - log_ratio) / lengths).sum() / len(rows)
                        loss = pg + kl_coef * kl
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError("non-finite I2E loss")
                        loss.backward()
                        pg_total += float(pg.detach())
                        kl_total += float(kl.detach())
                        clipped += int(((ratio.detach() - 1).abs() > clip).sum())
            except torch.OutOfMemoryError:
                oom = True
            except (FloatingPointError, ValueError) as exc:
                policy.opt.zero_grad(set_to_none=True)
                stats["reason"] = str(exc)
                return stats
            if not oom:
                break
            policy.opt.zero_grad(set_to_none=True)
            if attempt <= 1:
                raise torch.OutOfMemoryError("I2E optimization exhausted memory at batch size one")
            torch.cuda.empty_cache()
            attempt = max(1, attempt // 2)
            stats["restarts"] = stats.get("restarts", 0) + 1
        if epoch == 0:
            abs_delta = np.abs(audit)
            worst = float(np.max(abs_delta))
            med = float(np.median(abs_delta))
            ok = worst <= tol and med <= median_tol
            stats["audit"] = {"checked": len(audit), "units": "nats_per_token",
                              "max_abs_delta": worst, "median_abs_delta": med,
                              "mean_signed_delta": float(np.mean(audit)), "ok": ok,
                              "initial_clip_frac": clipped / len(rows),
                              "tol": float(tol), "median_tol": float(median_tol)}
            if not ok:
                policy.opt.zero_grad(set_to_none=True)
                stats["reason"] = "recorded sampling likelihood failed the teacher-forcing audit"
                return stats
        gn = torch.nn.utils.clip_grad_norm_(params, float(grad_clip))
        if not bool(torch.isfinite(gn)):
            policy.opt.zero_grad(set_to_none=True)
            stats["reason"] = "non-finite I2E gradient"
            return stats
        policy.opt.step()
        result = {"pg_loss": pg_total, "kl": kl_total, "grad_norm": float(gn),
                  "clip_frac": clipped / len(rows), "chunk_size": attempt}
        stats.update(updated=True, steps=epoch + 1, **result)
        stats["epochs"].append(result)
    return stats
