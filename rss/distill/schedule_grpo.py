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
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from rss.policy.batching import bounded_forward
from rss.distill.turn_absorption import parameter_projection, probe_actions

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


def improvement_advantages(utilities: Sequence[float],
                           parent_utility: Optional[float],
                           variant: str = "v1",
                           fail_scale: float = 0.25) -> List[float]:
    """Advantages that reward beating the *parent*, not beating the batch.

    The group-relative form rewards a candidate for being the best of a slow batch: at an
    incumbent of 39, a group of 52/55/57/60 still gives 52 a positive advantage, and a
    measured run showed exactly that failure -- the median generation improved from 58 to
    51 while only one of 768 proposals reached the incumbent.  With a parent baseline the
    only way to earn a positive advantage is to be faster than the schedule being edited,
    which is the behaviour the search needs.

    The group term can adjust the magnitude by up to 25% of the parent-relative change.
    A tie therefore has zero credit, and other samples cannot reverse the direction of
    an improvement or regression. Whole-plan generation keeps the group-relative form.

    The parent-relative term is *not* renormalised by the group's own span.  The earlier
    version did that, and it made a 1-unit improvement and a 3000-unit improvement carry
    the same advantage whenever both were the group maximum -- exactly backwards for a
    search that has to find large jumps.  ``build_plan_block`` feeds this function the
    relative improvement ``(J_parent - J) / J_parent``, so the delta is the fraction of the
    parent's makespan that was saved and is comparable across rounds.  It is clipped to
    ``[-1, 1]`` so one catastrophic draw cannot dominate a block. When nobody beats the
    parent, the group contributes no gradient. ``fail_scale`` is accepted for compatibility
    with existing run configurations.
    """
    if parent_utility is None:
        return plan_advantages(utilities, variant)
    u = np.asarray(utilities, dtype=np.float64)
    delta = u - float(parent_utility)
    if not np.any(delta > 0.0):
        # No member beat the parent.  There is no positive example in the group, and
        # ranking the failures is not neutral: the exact copy has delta = 0 and is the
        # least-bad member, so a ranking update raises the probability of copying the
        # parent.  That is precisely the collapse measured on Huang 4444 (rounds 41-48:
        # every group lost, duplicates rose to 10/16, and the makespan stopped moving).
        # A failed group therefore contributes no gradient at all.
        return [0.0] * len(delta)
    base = np.asarray(plan_advantages(utilities, variant))
    adjustment_limit = 0.25 * np.abs(delta)
    adjustment = np.clip(0.25 * base, -adjustment_limit, adjustment_limit)
    return np.clip(delta + adjustment, -1.0, 1.0).tolist()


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
    #: makespan of the schedule this row was derived from (the incumbent or the
    #: anchor it edited).  ``None`` means whole-plan generation, which keeps the
    #: original group-relative objective.
    parent_J: Optional[float] = None
    #: Per-token weight in ``[0, 1]``.  A suffix that reproduces the parent's own
    #: continuation has no credit in the reproduced prefix, so those tokens are zeroed
    #: (:func:`longest_common_prefix` at the call site).  ``None`` means all ones.
    token_mask: Optional[List[float]] = None
    #: The proposal a row belongs to.  A plan is one row, a multi-segment recombination is
    #: several rows (one per menu choice), all sharing one makespan.  Advantages are
    #: computed per unit and copied to every row of that unit, so a proposal with more
    #: choices does not outvote a proposal with fewer.
    unit: Optional[str] = None
    #: Optional system-rollout credit for a verified short branch. All rows of the
    #: proposal share the advantage and only the short branch has a decision mask.
    menu_vocab: Optional[List[int]] = None
    start_advantage: Optional[float] = None
    feasibility_credit: Optional[tuple] = None
    step_logps: Optional[list] = None
    length_weighted: bool = False
    turn_round: Optional[int] = None
    grpo: bool = False
    grpo_valid: bool = False


@dataclass
class PlanBlock:
    rows: List[PlanRow] = field(default_factory=list)
    groups: List[List[int]] = field(default_factory=list)   # row indices per group
    info: dict = field(default_factory=dict)
    fresh_credit: List[dict] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.rows)

    def scored_rows(self):
        """One row order for the frozen reference, gradient and trust check."""
        return [r for r in self.rows if r.turn_round is not None or r.J is not None
                or r.feasibility_credit is not None or r.start_advantage is not None]


def fresh_proposal_credit(outcomes, reference, sigma, variant):
    """One terminal score per completed draw in a single fresh start group."""
    if reference is None:
        relative = plan_advantages([utility(j, sigma) for j in outcomes.values()], variant)
    else:
        margins = {draw: (reference - j) / (max(reference, j) or 1.)
                   for draw, j in outcomes.items()}

    credit = {}
    for index, (draw, j) in enumerate(outcomes.items()):
        peers = [{"draw": other, "J": cost} for other, cost in outcomes.items() if other != draw]
        margin = peer_mean = None
        if reference is None:
            advantage = relative[index]
        else:
            margin = margins[draw]
            if peers:
                peer_mean = sum(margins[p["draw"]] for p in peers) / len(peers)
            advantage = margin - 0.5 * min(0., peer_mean or 0.)
        credit[draw] = dict(draw=draw, J=j, reference=reference, peers=peers,
                            history_margin=margin, peer_mean_margin=peer_mean,
                            fresh_advantage=float(advantage))
    return credit


def build_plan_block(samples: Sequence[dict], sigma: float,
                     group_key=lambda s: (s["micro"], s["lane"]),
                     variant: str = "v1",
                     fail_scale: float = 0.25) -> PlanBlock:
    """Group the block's samples and attach the two-term advantage.

    Groups are keyed by generation context -- micro-round and lane -- so two plans that
    answered different evidence, or one that saw this round's hypothesis and one that did
    not, never share a baseline.
    """
    blk = PlanBlock()
    buckets: Dict[tuple, List[int]] = {}
    turns = any("turn_round" in s for s in samples)
    for s in samples:
        if turns and (s.get("turn_round") is None or not math.isfinite(s["turn_advantage"])
                      or any(s.get(k) is not None for k in (
                          "feasibility_credit", "start_advantage", "record_advantage", "fresh_reference"))):
            raise ValueError("inconsistent or mixed Turn credit")
        blk.rows.append(PlanRow(
            draw_id=s["draw_id"], sample=len(blk.rows),
            prompt_ids=list(s["prompt_ids"]), label_ids=list(s["label_ids"]),
            plan=list(s["plan"]), temperature=float(s["temperature"]),
            logq_old=float(s["logq_old"]), J=s.get("J"),
            outcome=str(s.get("outcome", "")), repairs=int(s.get("repairs", 0)),
            allowed=s.get("allowed"),
            parent_J=s.get("parent_J"),
            token_mask=s.get("token_mask"),
            unit=s.get("unit") or s["draw_id"],
            menu_vocab=s.get("menu_vocab"), start_advantage=s.get("start_advantage"),
            feasibility_credit=s.get("feasibility_credit"),
            step_logps=s.get("step_logps"),
            length_weighted=bool(s.get("length_weighted")),
            turn_round=s.get("turn_round"), grpo=s.get("grpo", False),
            grpo_valid=s.get("grpo_valid", False)))
        buckets.setdefault(group_key(s), []).append(len(blk.rows) - 1)
    n_flat = 0
    for key, idx in buckets.items():
        if turns:
            for i in idx:
                blk.rows[i].advantage = float(samples[i]["turn_advantage"])
            n_flat += int(all(blk.rows[i].advantage == 0 for i in idx))
            blk.groups.append(list(idx))
            continue
        # One utility per *unit* (a whole proposal), not per row.  A recombination is
        # several menu choices with one makespan; scoring each choice against the others
        # inside the same proposal would give a flat group, and weighting by the number of
        # choices would let a four-step proposal outvote a one-step plan.
        units: Dict[str, List[int]] = {}
        for i in idx:
            units.setdefault(blk.rows[i].unit or blk.rows[i].draw_id, []).append(i)
        ukeys = list(units)
        parents = [blk.rows[units[u][0]].parent_J for u in ukeys]
        fresh = {}
        if all("fresh_reference" in samples[units[u][0]] for u in ukeys):
            refs = {samples[i]["fresh_reference"] for i in idx}
            if len(refs) != 1:
                raise ValueError("fresh peers have different frozen references")
            outcomes = {u: blk.rows[units[u][0]].J for u in ukeys}
            fresh = fresh_proposal_credit(outcomes, refs.pop(), sigma, variant)
            adv = [fresh[u]["fresh_advantage"] for u in ukeys]
        elif (parents and parents[0] is not None
                and all(p == parents[0] for p in parents)):
            # Utilities are *relative improvements over the parent*, not ``-J/sigma``.
            # ``J`` is a makespan in the thousands while ``sigma`` is total work, so
            # ``-J/sigma`` has a spread large enough that the [-1, 1] clip saturates every
            # member of the group: the advantage then says "faster or slower" but not "by
            # how much", which is exactly the property the parent-relative term exists to
            # keep.  Dividing by the parent puts a 600-unit gain at J=3000 on 0.20.
            anchor = float(parents[0])
            scale = max(1.0, abs(anchor))
            us = [(anchor - float(blk.rows[units[u][0]].J)) / scale for u in ukeys]
            if all(samples[i].get("training_protocol") == "system_tokens" for i in idx):
                # An anchored proposal has a frozen, observed completion reference,
                # even when every newly sampled continuation is slower.
                adv = np.clip(us, -1., 1.)
            else:
                adv = improvement_advantages(us, 0.0, variant, fail_scale=fail_scale)
        else:
            us = [utility(blk.rows[units[u][0]].J, sigma) for u in ukeys]
            adv = plan_advantages(us, variant=variant)
        for u, a in zip(ukeys, adv):
            for i in units[u]:
                # A verified online record has its own whole-schedule baseline.
                blk.rows[i].advantage = float(samples[i].get("start_advantage", samples[i].get("record_advantage", a)))
            if fresh:
                first = units[u][0]
                sample = samples[first]
                blk.fresh_credit.append(dict(**fresh[u], advantage=blk.rows[first].advantage,
                                             record_override="record_advantage" in sample,
                                             first_sampled_segment=sample["start"]))
        if all(abs(blk.rows[i].advantage) < 1e-12 for i in idx):
            n_flat += 1
        blk.groups.append(list(idx))
    blk.info = {"groups": len(blk.groups), "flat_groups": n_flat,
                "samples": len(blk.rows),
                "units": len({r.unit or r.draw_id for r in blk.rows}),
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
            if row_mask is not mask or row.temperature != first.temperature or row.menu_vocab != first.menu_vocab:
                break
            end += 1
        yield rows[start:end], mask, first.temperature
        start = end


def plan_logps(policy, rows: Sequence[PlanRow], allowed, n_trans: int,
               *, requires_grad: bool, batch_size: int = 8,
               label_ids: Optional[Sequence[int]] = None,
               return_tokens: bool = False):
    """Rebuild ``log P(plan)`` from the persisted label tokens, under the same mask.

    With ``return_tokens`` the result is one tensor per plan holding the per-token
    log-probabilities; the caller can then apply a token mask and still audit the unmasked
    total from the same forward pass.  Without it the result is the plan total, which is
    what the KL-v1 probe wants.
    """
    out = []
    for chunk, mask, temperature in _scoring_batches(rows, allowed, batch_size):
        got = policy.score_schedule_tokens(
            [r.prompt_ids for r in chunk], [r.label_ids for r in chunk],
            mask, n_trans, temperature=temperature,
            requires_grad=requires_grad, batch_size=len(chunk),
            label_ids=chunk[0].menu_vocab or label_ids, return_tokens=return_tokens)
        out.extend(got)
    return out


def reference_plan_logps(policy, rows: Sequence[PlanRow], allowed, n_trans: int,
                         *, batch_size: int = 8,
                         label_ids: Optional[Sequence[int]] = None,
                         return_tokens: bool = False) -> list:
    """Scores under the frozen SFT adapter, as per-token vectors or masked means.

    ``plan_logps(..., requires_grad=False)`` only switches off autograd; it still reads the
    *live* LoRA, so it cannot serve as the KL anchor.  This goes through
    ``StepLoRAPolicy.reference_schedule_tokens``, which swaps in the adapter frozen by
    ``snapshot_reference`` and restores the live one afterwards.

    The archived importance-corrected mode takes a mean over the active tokens.
    On-policy score-function KL needs the individual sampled-token values.
    """
    if not hasattr(policy, "reference_schedule_tokens"):
        # This used to fall back to ``plan_logps(requires_grad=False)``, which still reads
        # the *live* adapter: the KL then compares the policy with itself and reports 0 for
        # every block.  A missing frozen scorer is a wiring error, not a reason to fall back.
        raise AttributeError(
            "policy has no reference_schedule_tokens; the frozen SFT anchor cannot be "
            "scored, so the KL term would be meaningless")
    out: list = []
    for chunk, mask, temperature in _scoring_batches(rows, allowed, batch_size):
        def score(part):
            return policy.reference_schedule_tokens(
                [r.prompt_ids for r in part], [r.label_ids for r in part], mask, n_trans,
                temperature=temperature, batch_size=len(part), label_ids=part[0].menu_vocab or label_ids,
                return_tokens=True)

        got = bounded_forward(chunk, batch_size, score)
        for row, tok in zip(chunk, got):
            if return_tokens:
                out.append(tok.detach().cpu() if hasattr(tok, "detach") else tok)
                continue
            if hasattr(tok, "detach"):
                w = token_weights(row).to(tok.device)
                out.append(float((tok.detach().double() * w).sum()))
            else:
                # A test stub may return one scalar per plan instead of the per-token
                # vector.  Treat it as the mean so the KL term still has the right shape.
                out.append(float(tok))
    return out


def token_weights(row: PlanRow):
    """Normalised per-token weights: ``None`` becomes all ones, and the sum is 1.

    Normalising here means a 90-token suffix and a 20-token suffix contribute on the same
    scale.  Without it a long suffix carries a larger gradient simply because it has more
    tokens, which the old plan-total objective did.
    """
    import torch

    n = max(1, len(row.label_ids))
    mask = row.token_mask
    if mask is None:
        w = torch.ones(n, dtype=torch.float64)
    else:
        if len(mask) != len(row.label_ids):
            raise ValueError(f"{row.draw_id}: token mask has {len(mask)} entries for "
                             f"{len(row.label_ids)} label tokens")
        w = torch.tensor([float(x) for x in mask], dtype=torch.float64)
    total = float(w.sum())
    if total <= 0.0:
        # A mask that zeroes everything would silently remove the plan from the gradient;
        # keep it in with all ones so the caller sees a real update rather than a no-op.
        w = torch.ones(n, dtype=torch.float64)
        total = float(w.sum())
    return w / total


def _objective_scales(rows):
    # The optimizer divides by the number of units in the block. Normalize the two
    # empirical objectives separately so failed trajectories do not dilute makespan credit.
    units = {r.unit or r.draw_id for r in rows}
    scored = {r.unit or r.draw_id for r in rows if r.J is not None}
    compared = {r.unit or r.draw_id for r in rows if r.feasibility_credit is not None}
    return len(units) / max(1, len(scored)), len(units) / max(1, len(compared))


def system_pg_weights(rows):
    """A Turn multiplies its score sum. Legacy units share terminal credit."""
    if any(r.turn_round is not None for r in rows):
        weights = []
        for row in rows:
            if row.J is None and row.advantage > 0:
                raise ValueError(f"uncompleted Turn with positive advantage: {row.draw_id}")
            mask = np.asarray(row.token_mask if row.token_mask is not None
                              else np.ones(len(row.label_ids)), dtype=np.float64)
            if (row.turn_round is None or mask.shape != (len(row.label_ids),)
                    or not np.isin(mask, (0., 1.)).all() or not mask.any()):
                raise ValueError(f"invalid Turn mask for {row.draw_id}")
            weights.append(mask * row.advantage)
        if any(row.grpo for row in rows):
            lengths = Counter()
            for row in rows:
                if not row.grpo or (not row.grpo_valid and row.advantage != 0):
                    raise ValueError("mixed or invalid GRPO weights")
                lengths[row.unit] += sum(row.token_mask) if row.token_mask is not None else len(row.label_ids)
            weights = [w / lengths[row.unit] for row, w in zip(rows, weights)]
        return weights
    whole = {}
    whole_sizes = Counter()
    for i, row in enumerate(rows):
        if not row.length_weighted:
            continue
        unit = row.unit or row.draw_id
        base = np.asarray(row.token_mask if row.token_mask is not None
                          else np.ones(len(row.label_ids)), dtype=np.float64)
        whole[i] = base
        whole_sizes[unit] += float(base.sum())
    speed_scale, feasibility_scale = _objective_scales(rows)
    weights = [None] * len(rows)
    for i, base in whole.items():
        row = rows[i]
        unit = row.unit or row.draw_id
        weights[i] = row.advantage * base / max(1., whole_sizes[unit])
        weights[i] *= speed_scale
        if row.feasibility_credit is not None:
            k, advantage, _ = row.feasibility_credit
            weights[i][k] += feasibility_scale * advantage
    return weights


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


def on_policy_kl(logp: "torch.Tensor", reference, weights: "torch.Tensor") -> "torch.Tensor":
    """Estimate conditional KL at sampled prefixes with a score-function gradient.

    For a fixed prefix, E_p[log(p/q)] is the KL value. Its gradient is
    E_p[log(p/q) * grad log p], because the expected score is zero. The
    surrogate reports the sampled log ratio and differentiates its score.
    """
    import torch

    live = logp.double()
    ref = torch.as_tensor(reference, dtype=live.dtype, device=live.device).detach()
    if ref.ndim == 0:
        # Preserve callers of the old plan-level mean reference API.
        live = (weights * live).sum()
        weights = 1.0
    elif ref.shape != live.shape:
        raise ValueError("reference token log-probabilities do not match the sampled plan")
    ratio = live.detach() - ref
    return (weights * (ratio + ratio * (live - live.detach()))).sum()


def plan_block_step(policy, block: PlanBlock, allowed, n_trans: int, *,
                    clip: float = 0.2, kl_coef: float = 0.02,
                    batch_size: int = 8, lr: Optional[float] = None,
                    grad_clip: float = 1.0, tol: float = 0.05,
                    median_tol: float = 0.02, kl_max_rows: int = 256,
                    label_ids: Optional[Sequence[int]] = None,
                    kl_mode: str = "v1",
                    ref_logq: Optional[Sequence] = None,
                    kl_seed: int = 0,
                    denom_mode: str = "behaviour",
                    update_mode: str = "pg",
                    target_kl_per_token: Optional[float] = None,
                    max_shrinks: int = 2, record_backtracks: int = 0) -> dict:
    """One optimisation of the plan block.

    Two things changed relative to v1, both of which alter the actual gradient:

    * **Gradient accumulation.**  Every chunk's contribution is already normalised by the
      block's own denominator (rounds for Turn PG, units for legacy PG and
      sampled unit mass for KL), so it is back-propagated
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
    if update_mode not in ("pg", "ppo", "grpo"):
        raise ValueError(f"unknown update_mode {update_mode!r}")

    stats = {"updated": False, "reason": "", "samples": len(block.rows),
             "groups": len(block.groups), "kl_mode": kl_mode,
             "denom_mode": denom_mode, "update_mode": update_mode}
    rows = block.scored_rows()
    if not rows:
        stats["reason"] = "no scored plan in the block"
        return stats
    task = system_pg_weights(rows)
    if any(row.grpo != (update_mode == "grpo") for row in rows):
        raise ValueError("mismatched training objective and samples")
    if update_mode in ("ppo", "grpo"):
        if any(r.turn_round is not None and r.step_logps is None for r in rows):
            raise ValueError("Turn PPO requires per-firing behaviour probabilities")
        task = [w if r.step_logps is not None else None for w, r in zip(task, rows)]
    eligible = [i for i, (row, weights) in enumerate(zip(rows, task))
                if ((abs(row.advantage) >= 1e-12 or row.feasibility_credit is not None) if weights is None
                    else np.any(np.abs(weights) >= 1e-12))]
    if not eligible:
        stats["reason"] = "every advantage is zero in this block"
        return stats

    if lr is not None and hasattr(policy, "opt"):
        for g in policy.opt.param_groups:
            g["lr"] = float(lr)

    n_rows = len(rows)
    unit_keys = [r.unit or r.draw_id for r in rows]
    unit_sizes = Counter(unit_keys)
    row_weights = [1.0 / unit_sizes[u] for u in unit_keys]
    # Delivery credit already sums to the improvement over proposals. Only
    # the auxiliary residual contains 1 / proposal count. Average across
    # rounds, including empty rounds in a multi-round block.
    turn_rounds = {r.turn_round for r in rows if r.turn_round is not None}
    if update_mode == "grpo":
        # The paired objective is a mean over proposals, with a mean over
        # freely sampled actions within each. Invalid pairs carry no weight.
        pg_divisor = float(len({row.unit for row in rows if row.grpo_valid}))
        if not pg_divisor or denom_mode != "behaviour":
            raise ValueError("GRPO requires valid siblings and their behaviour log probabilities")
    elif turn_rounds:
        pg_divisor = float(block.info.get("turn_round_count", len(turn_rounds)))
        if pg_divisor < len(turn_rounds):
            raise ValueError("inconsistent Turn round count")
        speed_scale, feasibility_scale = 1., 1.
    else:
        pg_divisor = float(len(unit_sizes))
        speed_scale, feasibility_scale = _objective_scales(rows)
    stats["pg_divisor"] = pg_divisor
    stats["units"] = len(unit_sizes)
    # KL is estimated on a subset when the block is larger than the row budget; the subset is
    # drawn uniformly without replacement from a seed the caller controls, and the ids are
    # recorded so the estimate can be reproduced.
    if not kl_coef:
        kl_rows = []
    else:
        # Constrain only where a gradient exists.  A KL term on a row whose advantage is
        # zero contributes ``kl_coef * (log p - log p_ref)`` with nothing opposing it, which
        # is not a trust region -- it is a pull back toward the reference applied to exactly
        # the samples that taught the block nothing.  In the measured run 38 of 48 blocks
        # had no positive advantage at all, so that pull was the only force present.
        if kl_max_rows and int(kl_max_rows) < len(eligible):
            rng = np.random.default_rng(int(kl_seed))
            kl_rows = sorted(int(i) for i in rng.choice(eligible, size=int(kl_max_rows),
                                                       replace=False))
        else:
            kl_rows = list(eligible)
    kl_set = set(kl_rows)
    n_kl = sum(row_weights[i] for i in kl_rows) if kl_rows else 1.0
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
    if kl_coef and kl_mode in ("sample_corrected", "on_policy"):
        if ref_logq is None:
            raise ValueError(f"kl_mode={kl_mode!r} needs ref_logq from the frozen SFT")
        for i in kl_rows:
            ref_frozen[i] = ref_logq[i]

    kl_scale = (float(getattr(policy, "_kl_scale", 1.0) or 1.0)
                if target_kl_per_token and kl_rows else 1.0)

    def one_pass(attempt: int, state: dict) -> None:
        pos = 0
        while pos < n_rows:
            part = list(range(pos, min(pos + attempt, n_rows)))
            chunk = [rows[i] for i in part]
            toks = plan_logps(policy, chunk, allowed, n_trans, requires_grad=True,
                              batch_size=len(chunk), label_ids=label_ids,
                              return_tokens=True)
            pgs, kls, clips = [], [], []
            for i, r, tok_i in zip(part, chunk, toks):
                w = token_weights(r).to(tok_i.device)
                # The differentiated quantity is the *mean* log-probability over the
                # tokens that carry credit, so a long suffix and a short one contribute
                # on the same scale.  Tokens before the parent's longest common prefix
                # carry weight zero: they reproduce the parent and decide nothing.
                lp_active = (tok_i.double() * w).sum()
                # The PPO ratio must be measured on the same object as the recorded
                # behaviour log-probability, which is the plan total.  Keeping both from
                # one forward pass is why ``score_schedule_tokens`` can return tokens.
                lp_plan = tok_i.sum()
                live = float(tok_i.detach().double().sum())
                n_tok = max(1, len(r.label_ids))
                if state["denom"][i] is None:
                    # The denominator is the law that produced the plan.  Taking it from
                    # this pass would make every ratio exactly one, which disables the
                    # clip and turns the objective into plain REINFORCE.
                    state["denom"][i] = (float(r.logq_old) if denom_mode == "behaviour"
                                         else live)
                    # The audit is about the *pass* against the recorded law, so it stays
                    # the unmasked total whichever denominator is used; otherwise it would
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
                    # nothing can fall outside of.  The KL term is *not* dropped: the
                    # ``continue`` that used to sit here skipped it, which is why every
                    # archived block reported kl = 0.
                    if task[i] is None:
                        pgs.append(-(a * lp_active) * row_weights[i])
                    else:
                        credit = torch.as_tensor(task[i], dtype=torch.float64, device=tok_i.device)
                        pgs.append(-(tok_i.double() * credit).sum())
                elif update_mode == "grpo":
                    credit = torch.as_tensor(task[i], dtype=torch.float64, device=tok_i.device)
                    old = torch.as_tensor(r.step_logps, dtype=torch.float64, device=tok_i.device)
                    if old.shape != tok_i.shape or not bool(torch.isfinite(old).all()):
                        raise ValueError("missing or malformed per-action behaviour probabilities")
                    active = credit != 0.
                    ratio = (tok_i.double()[active] - old[active]).exp()
                    term = torch.minimum(ratio * credit[active],
                                         ratio.clamp(1-clip, 1+clip) * credit[active])
                    pgs.append(-term.sum())
                    clips.append(((ratio-1).abs() > clip).sum())
                    state["agg"]["clip_tokens"] += ratio.numel()
                elif task[i] is not None:
                    credit = tok_i.new_tensor(task[i])
                    ratio = torch.exp(tok_i - tok_i.new_tensor(r.step_logps))
                    pgs.append(-torch.minimum(ratio*credit,ratio.clamp(1-clip,1+clip)*credit).sum())
                    clips.append(((ratio-1).abs() > clip).float().mean())
                else:
                    ratio = torch.exp(lp_plan - state["denom"][i])
                    pgs.append(-torch.min(ratio * a,
                                          torch.clamp(ratio, 1 - clip, 1 + clip) * a)
                               * row_weights[i] * (1.0 if r.start_advantage is not None else speed_scale))
                    if r.feasibility_credit is not None:
                        k, value, old = r.feasibility_credit
                        local_ratio = torch.exp(tok_i[k] - old)
                        pgs.append(-feasibility_scale * torch.min(local_ratio*value, local_ratio.clamp(1-clip,1+clip)*value))
                    clips.append(((ratio - 1).abs() > clip).float())
                if i in kl_set and kl_coef:
                    if kl_mode == "v1":
                        penalty = torch.exp(ref_v1[i]) * (ref_v1[i] - lp_active)
                    elif kl_mode == "sample_corrected":
                        penalty = kl_term(lp_active, float(r.logq_old) / n_tok,
                                          ref_frozen[i])
                    else:
                        penalty = on_policy_kl(tok_i, ref_frozen[i], w)
                    kls.append(penalty * row_weights[i])
            pg = torch.stack(pgs).sum() / pg_divisor
            kl = (torch.stack(kls).sum().double() / n_kl) if kls else torch.zeros((),
                                                                                 dtype=torch.float64)
            if kl_coef and kl_mode in ("sample_corrected", "on_policy"):
                loss = pg.double() + float(kl_coef) * kl_scale * kl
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
                 "agg": {"pg": 0.0, "kl": 0.0, "clip": 0.0, "clip_tokens": 0, "rows": 0.0,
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
    stats["kl_mean"] = agg["kl"]
    if target_kl_per_token and kl_rows:
        stats["kl_scale"] = kl_scale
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
        if not math.isfinite(stats["grad_norm"]):
            policy.opt.zero_grad(set_to_none=True)
            stats["reason"] = "non-finite plan gradient"
            return stats
        if (update_mode in ("pg", "grpo") and target_kl_per_token is not None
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
                    def score(part):
                        return policy.masked_distributions(
                            [r.prompt_ids for r in part], [r.label_ids for r in part],
                            mask, n_trans, temperature=temperature,
                            batch_size=len(part), label_ids=part[0].menu_vocab or label_ids)

                    out.extend(bounded_forward(chunk, pbatch, score))
                return out

            old = probe_distributions()
            base_lr = (float(lr) if lr is not None
                       else float(policy.opt.param_groups[0]["lr"]))
            snap = _cpu_snapshot(policy)
            attempts, accepted = [], False
            eff = base_lr
            for k in range(max(0, int(max_shrinks)) + 1 + record_backtracks):
                for grp in policy.opt.param_groups:
                    grp["lr"] = eff
                try:
                    policy.opt.step()
                    new = probe_distributions()
                    kl = forward_kl_per_token(old, new)
                    good = bool(np.isfinite(kl)) and kl <= budget
                    if turn_rounds and good:
                        # Record only the step we keep. Diagnostics run inside
                        # the snapshot guard so an exception cannot double-step.
                        stats["_turn_probes"] = probe_actions(rows, old, new)
                        stats["turn_projection"] = parameter_projection(policy, snap[0])
                    del new
                except Exception:
                    _cpu_restore(policy, snap)
                    raise
                attempts.append({"attempt": int(k), "lr": float(eff),
                                 "kl_per_token": (None if not np.isfinite(kl)
                                                  else float(kl)),
                                 "accepted": bool(good)})
                if good:
                    accepted = True
                    break
                _cpu_restore(policy, snap)
                factor = 0.5
                if k >= max_shrinks and np.isfinite(kl) and kl > 0:
                    factor = min(0.8, 0.8 * np.sqrt(budget / kl))
                eff *= factor
            stats["attempts"] = attempts
            stats["target_kl_per_token"] = budget
            stats["lr_effective"] = attempts[-1]["lr"]
            stats["post_kl_per_token"] = attempts[-1]["kl_per_token"]
            if not accepted:
                if turn_rounds:
                    # All candidate steps and optimizer states were restored.
                    stats["_turn_probes"] = probe_actions(rows, old, old)
                stats["reason"] = (f"every step exceeded {budget:g} nats/token "
                                   f"(last {attempts[-1]['kl_per_token']})")
                return stats
        else:
            policy.opt.step()
    if target_kl_per_token and kl_rows:
        # Set the next block's scale from the complete estimate. Retrying or
        # repartitioning this block must not change its objective.
        target = float(target_kl_per_token)
        next_scale = kl_scale
        if agg["kl"] > 1.5 * target:
            next_scale = min(8.0, kl_scale * 1.5)
        elif agg["kl"] < 0.33 * target:
            next_scale = max(0.25, kl_scale * 0.7)
        policy._kl_scale = next_scale
        stats["kl_scale_next"] = next_scale
    stats.update(updated=True, pg_loss=agg["pg"], kl=agg["kl"],
                 clip_frac=(agg["clip"] / max(1.0, agg["rows"])),
                 tokens=agg["tokens"], chunk_size=int(attempt),
                 advantage_abs=float(np.mean([abs(r.advantage) for r in rows])),
                 advantage_max=float(np.max([abs(r.advantage) for r in rows])),
                 nonzero_advantages=len(eligible),
                 ratio_note=("rho starts at 1 by construction (denominator from the same "
                             "forward pass), so clip_frac=0 is not evidence of a frozen "
                             "policy"))
    if update_mode == "grpo":
        stats.update(clip_tokens=agg["clip_tokens"],
                     clip_frac=agg["clip"] / max(1, agg["clip_tokens"]),
                     ratio_note="Per free action vs recorded behaviour, nonzero advantages only")
    return stats
