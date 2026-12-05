"""Trajectory-level GRPO: compare complete schedules, update the generator.

This is the learning half of the free-rollout loop, and it differs from the
proposal-table loop in one essential way: the unit of credit is a *complete
trajectory*, not a row of a table.  A group is ``K`` complete samples taken from
the same frozen graph, the same adapter and the same round context; they are
ranked by their verified makespan, and the rank becomes a terminal advantage that
is applied to every decision that trajectory actually sampled.

Two invariants make the ratio trustworthy, and both are checked rather than
assumed:

1. **The law is rebuilt, not re-derived.**  ``q_new`` and ``q_old`` are both
   computed from the persisted token ids through ``lab.dist.explore_logp_t``.  A
   prompt that is re-rendered later may differ by a token and then the ratio
   silently measures the wrong thing.
2. **The denominator is global.**  ``N`` (trajectories with distinguishable
   returns) and the KL denominator (decisions) are computed once for the whole
   optimisation batch, so splitting the batch into microbatches changes only the
   gradient accumulation order, never the objective.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .dist import explore_logp_t, explore_mix_np


# --------------------------------------------------------------------- credit
def sigma_from_work(work_total: float, floor: float = 1.0) -> float:
    """The reward scale of one instance: a positive constant fixed per task.

    It is built from the instance's own processing work, so it exists before any
    rollout and never depends on a reference method's makespan.
    """
    return max(float(work_total), float(floor))


def utility(J: Optional[float], outcome: str, sigma: float) -> float:
    """``1 + sigma/(sigma+J)`` for a verified completion, ``0`` otherwise.

    The ordering this preserves is the only one the schedule objective has: any
    completion beats any failure, and a shorter completion beats a longer one.
    """
    if outcome != "completed" or J is None:
        return 0.0
    return 1.0 + sigma / (sigma + float(J))


def group_advantages(done: Sequence[dict], sigma: float,
                     require_mixed: bool = True) -> Tuple[List[float], dict]:
    """``A_i = U_i - mean_{j != i} U_j`` with a leave-one-out mean.

    Leave-one-out rather than "group mean" keeps a group of two informative: with
    the plain mean, ``U = 5, 5`` gives zero and so does ``U = 0, 5`` for the winner
    in a two-sample group, and the second case is exactly the signal a hard task
    produces.  A group whose utilities are all equal carries no comparison and is
    reported as flat so the caller can skip the update instead of training on noise.
    """
    u = [utility(e.get("J"), e.get("outcome", ""), sigma) for e in done]
    n = len(u)
    if n == 0:
        return [], {"flat": True, "n": 0, "mean_u": 0.0}
    mean_u = float(np.mean(u))
    adv = [0.0] * n
    if n > 1:
        total = float(np.sum(u))
        for i in range(n):
            others = (total - u[i]) / (n - 1)
            adv[i] = float(u[i] - others)
    flat = bool(max(u) - min(u) < 1e-12) if require_mixed else False
    return adv, {"flat": flat, "n": n, "mean_u": mean_u,
                 "min_u": float(min(u)), "max_u": float(max(u)),
                 "n_completed": sum(1 for x in u if x > 0.0)}


# ---------------------------------------------------------------------- batch
@dataclass
class DecisionRow:
    episode: int
    ids: List[int]
    n_cands: int
    selected: int
    weights: Optional[List[float]]
    eps: float
    temperature: float
    logq_old: float                     # denominator of the ratio (rebound)
    logq_sampled: Optional[float] = None  # diagnostic only, see bind_old()
    advantage_override: Optional[float] = None  # proposal steps: intent-level credit


@dataclass
class IntentRow:
    """One proposal: what the agent decided to try, before it started acting."""
    intent: int
    advantage: float
    prompt_ids: List[int]
    cont_ids: List[int]
    temperature: float
    logq_old: float                      # denominator of the ratio (rebound)
    logq_sampled: Optional[float] = None
    text: str = ""


@dataclass
class Batch:
    rows: List[DecisionRow] = field(default_factory=list)
    episode_adv: List[float] = field(default_factory=list)
    n_episodes: int = 0
    info: dict = field(default_factory=dict)
    intent_rows: List[IntentRow] = field(default_factory=list)
    intent_adv: List[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.rows)


def intent_advantages(means: Sequence[float]) -> List[float]:
    """Leave-one-out comparison at the level of intentions.

    One intention is executed several times; its score is the *mean* over those
    executions, so a single lucky continuation cannot hand a whole intention a large
    positive advantage.  With fewer than two intentions there is nothing to compare
    and every advantage is zero.
    """
    n = len(means)
    if n < 2:
        return [0.0] * n
    out = []
    for i, m in enumerate(means):
        others = [m2 for j, m2 in enumerate(means) if j != i]
        out.append(float(m) - float(sum(others) / len(others)))
    return out


def build_batch(packets: Sequence[dict], observations: Dict[str, List[int]],
                sigma: float, *, require_mixed: bool = True,
                plan_rows: Optional[Sequence[dict]] = None) -> Batch:
    """Turn verified episodes plus their decisions into one optimisation batch.

    Two comparisons are built here, and they are kept separate on purpose.

    *Actions* are compared inside their **group**: each trajectory's utility against
    the leave-one-out mean of the other trajectories in the same group.  Comparing
    across groups would mix different graph snapshots and different sampling
    configurations into one baseline, which the group key forbids.

    *Intentions* are compared inside their group as well, but at the level of the
    intention: the mean utility over its rollouts against the leave-one-out mean of the
    other intentions' means in the same group.

    Episodes whose verdict is neither a completion nor a proven dead end carry no
    terminal information about the instance; they stay in the feasibility statistics but
    do not enter either comparison.
    """
    used = [p for p in packets
            if p.get("outcome") in ("completed", "deadlock")]
    b = Batch(n_episodes=len(used), info={"n_input": len(packets)})
    if not used:
        b.info["flat"] = True
        return b

    groups: Dict[str, List[int]] = {}
    for i, p in enumerate(used):
        groups.setdefault(str(p.get("group_id", "")), []).append(i)

    adv = [0.0] * len(used)
    n_flat = 0
    spreads = []
    for gid, idx in groups.items():
        sub = [used[i] for i in idx]
        a, info = group_advantages(sub, sigma, require_mixed=require_mixed)
        if info.get("flat"):
            n_flat += 1
        for k, i in enumerate(idx):
            adv[i] = float(a[k])
        spreads.append(float(info.get("max_u", 0.0))
                       - float(info.get("min_u", 0.0)))

    # intention means inside each group
    b.intent_adv = []
    b.intent_rows = []
    intent_index: Dict[tuple, int] = {}
    means: List[float] = []
    buckets: List[List[int]] = []
    for gid, idx in groups.items():
        per_intent: Dict[str, List[int]] = {}
        for i in idx:
            zid = str(used[i].get("intent_id") or "")
            per_intent.setdefault(zid, []).append(i)
        order = sorted(per_intent)
        local_means = []
        for zid in order:
            mem = per_intent[zid]
            us = [utility(used[i].get("J"),
                          str(used[i].get("outcome") or ""), sigma) for i in mem]
            local_means.append(float(np.mean(us)) if us else 0.0)
            buckets.append(mem)
        local_adv = intent_advantages(local_means)
        for zid, m, av in zip(order, local_means, local_adv):
            key = (gid, zid)
            intent_index[key] = len(means)
            means.append(m)
            b.intent_adv.append(av)

    b.info["flat"] = (n_flat == len(groups))
    b.info["groups"] = len(groups)
    b.info["intent_mean_spread"] = float(np.max(spreads) - np.min(spreads)) \
        if spreads else 0.0
    if b.info["flat"]:
        return b

    for i, p in enumerate(used):
        b.episode_adv.append(adv[i])
        for d in p.get("decisions") or ():
            if d.get("forced"):
                continue
            oid = d.get("observation_id")
            ids = observations.get(oid)
            if ids is None:
                continue
            q = float(d["logq_old_selected"])
            b.rows.append(DecisionRow(
                episode=i, ids=list(ids), n_cands=int(len(d["enabled_ids"])),
                selected=int(d["selected_idx"]),
                weights=(list(d["explore_weights"]) if d.get("explore_weights")
                         else None),
                eps=float(d.get("epsilon", 0.0)),
                temperature=float(d.get("temperature", 1.0)),
                logq_old=q, logq_sampled=q))

    # one row per distinct intention, credited by its intention-level advantage
    seen = set()
    for (gid, zid), pos in intent_index.items():
        if (gid, zid) in seen:
            continue
        seen.add((gid, zid))
        for i in buckets[pos]:
            p = used[i]
            cont = list(p.get("intent_ids") or [])
            prompt = list(p.get("intent_prompt_ids") or [])
            if not cont or not prompt:
                continue
            q = p.get("intent_logq")
            b.intent_rows.append(IntentRow(
                intent=pos, advantage=float(b.intent_adv[pos]),
                prompt_ids=prompt, cont_ids=cont,
                temperature=float(p.get("intent_temperature") or 0.9),
                logq_old=float(q) if q is not None else 0.0,
                logq_sampled=(float(q) if q is not None else None),
                text=str(p.get("intent_text") or "")))
            break
    # proposals written as opening plans: their steps are ordinary decisions whose
    # credit is the intention-level advantage, so the same clipping and the same audit
    # apply without a second code path
    if plan_rows:
        for pr in plan_rows:
            a = float(pr.get("advantage", 0.0))
            for r in pr.get("rows") or ():
                b.rows.append(DecisionRow(
                    episode=-1, ids=list(r["ids"]), n_cands=int(r["n_cands"]),
                    selected=int(r["selected"]), weights=None, eps=0.0,
                    temperature=float(r.get("temperature", 1.0)),
                    logq_old=float(r["logq"]), logq_sampled=float(r["logq"]),
                    advantage_override=a))
    b.info["intents"] = len(b.intent_rows) + len(plan_rows or ())
    b.info["plan_steps"] = sum(len(pr.get("rows") or ()) for pr in (plan_rows or ()))
    return b


# -------------------------------------------------------------------- checking
def behaviour_logps(policy, rows: Sequence[DecisionRow], *, requires_grad: bool,
                    batch_size: int = 8):
    """The behaviour law of every row, rebuilt from its persisted ids."""
    import torch

    out = []
    for s in range(0, len(rows), batch_size):
        chunk = rows[s:s + batch_size]
        lp = policy.choice_logprobs_ids([r.ids for r in chunk],
                                        [r.n_cands for r in chunk],
                                        temperature=(chunk[0].temperature
                                                     if chunk else 1.0),
                                        requires_grad=requires_grad,
                                        batch_size=len(chunk))
        for r, one in zip(chunk, lp):
            out.append(explore_logp_t(one, r.weights, r.eps))
    return out


def obs_key(r: DecisionRow):
    """Identity of the behaviour law a row asks for.

    Two decisions that share this key have the same law, so every forward pass over
    them is redundant.  In a 256-episode round the same state recurs many times, and
    the frozen reference adapter never changes, so caching on this key removes most of
    the update-time cost without changing a single number.
    """
    w = tuple(round(float(x), 6) for x in r.weights) if r.weights else ()
    return (tuple(r.ids), int(r.n_cands), round(float(r.temperature), 6),
            round(float(r.eps), 6), w)


def reference_logps(policy, rows: Sequence[DecisionRow], batch_size: int = 8,
                    cache: Optional[dict] = None):
    out: list = [None] * len(rows)
    todo = []
    for i, r in enumerate(rows):
        k = obs_key(r)
        if cache is not None and k in cache:
            out[i] = cache[k]
        else:
            todo.append(i)
    for s in range(0, len(todo), batch_size):
        idx = todo[s:s + batch_size]
        chunk = [rows[i] for i in idx]
        lp = policy.reference_choice_logprobs_ids(
            [r.ids for r in chunk], [r.n_cands for r in chunk],
            temperature=chunk[0].temperature, batch_size=len(chunk))
        for i, r, one in zip(idx, chunk, lp):
            v = explore_logp_t(one, r.weights, r.eps)
            out[i] = v
            if cache is not None:
                cache[obs_key(r)] = v
    return out


def bind_old(policy, batch: Batch, *, tol: float = 0.05,
             median_tol: float = 0.02, batch_size: int = 8) -> dict:
    """Rebind the ratio denominator at update time and audit it.

    Two different jobs live here, and conflating them cost a whole run once.

    The *denominator* of ``rho = q_theta / q_old`` has to be evaluated by the same
    code, on the same batch, as the numerator, otherwise ``rho`` is not one even at
    unchanged weights.  The base model runs in bf16, and a forward pass whose batch
    composition differs from the sampling pass moves the logits by ~1e-2 (measured: max
    0.022, median 0.012 across batch shapes; 0.0 across repeats of the same shape).
    So ``logq_old_selected`` recorded during sampling cannot be the denominator -- it is
    a *measurement*, not the value the gradient needs.  We recompute it here with the
    training chunking and overwrite it.

    The *audit* is what the recorded value is good for: comparing it against the
    rebound one catches a genuine reconstruction bug (wrong mixture, a temperature
    applied on one side only), which shows up as deviations of order 0.1-1 rather than
    the 1e-2 numerical floor.  Hence the default tolerances are set to that floor and
    not to machine precision.
    """
    if not batch.rows:
        return {"checked": 0, "max_abs_delta": 0.0, "median_abs_delta": 0.0,
                "n_over_tol": 0, "tol": float(tol), "ok": True, "rebound": 0}
    lp = behaviour_logps(policy, batch.rows, requires_grad=False,
                         batch_size=batch_size)
    deltas, signed_all = [], []
    for r, one in zip(batch.rows, lp):
        got = float(one[r.selected].detach().float().cpu())
        ref = r.logq_sampled if r.logq_sampled is not None else r.logq_old
        deltas.append(abs(got - ref))
        signed_all.append(got - ref)
        r.logq_old = got
    deltas.sort()
    worst = deltas[-1] if deltas else 0.0
    med = deltas[len(deltas) // 2] if deltas else 0.0
    signed = float(np.mean(signed_all)) if signed_all else 0.0
    bad = sum(1 for d in deltas if d > tol)
    # Which statistic to gate on matters.  A reconstruction bug (wrong mixture, a
    # temperature applied on one side) shifts *every* decision the same way, so the
    # signed mean catches it.  bf16 batch-shape noise is symmetric and zero-mean, and
    # with thousands of decisions per round its maximum grows while its mean does not.
    # Gating on the maximum would therefore reject healthy rounds for being large.
    ok = bool(abs(signed) <= tol and med <= median_tol)
    return {"checked": len(batch.rows), "max_abs_delta": float(worst),
            "median_abs_delta": float(med), "mean_signed_delta": signed,
            "n_over_tol": int(bad), "tol": float(tol),
            "median_tol": float(median_tol), "ok": ok,
            "rebound": len(batch.rows)}


def ratio_check(policy, batch: Batch, *, tol: float = 0.05,
                median_tol: float = 0.02, batch_size: int = 8) -> dict:
    """Audit the behaviour law against sampling, then bind the denominator.

    Kept as the public name used by the round runner; see :func:`bind_old` for why the
    tolerance is a numerical floor rather than machine precision.
    """
    return bind_old(policy, batch, tol=tol, median_tol=median_tol,
                    batch_size=batch_size)


# ------------------------------------------------------------- proposal scoring
def intent_logps(policy, rows: Sequence[IntentRow], *, requires_grad: bool,
                 batch_size: int = 8):
    """``log P(z | G_r)`` for every proposal, rebuilt from its persisted ids."""
    out = []
    for s in range(0, len(rows), batch_size):
        chunk = rows[s:s + batch_size]
        got = policy.intent_logprobs_ids(
            [r.prompt_ids for r in chunk], [r.cont_ids for r in chunk],
            temperature=chunk[0].temperature, requires_grad=requires_grad,
            batch_size=len(chunk))
        out.extend(got)
    return out


def intent_reference_logps(policy, rows: Sequence[IntentRow],
                           batch_size: int = 8):
    out = []
    for s in range(0, len(rows), batch_size):
        chunk = rows[s:s + batch_size]
        got = policy.reference_intent_logprobs_ids(
            [r.prompt_ids for r in chunk], [r.cont_ids for r in chunk],
            temperature=chunk[0].temperature, batch_size=len(chunk))
        out.extend(got)
    return out


# ---------------------------------------------------------------------- update
def trajectory_grpo_step(policy, batch: Batch, *, clip: float = 0.2,
                         kl_coef: float = 0.02, epochs: int = 1,
                         batch_size: int = 8, lr: Optional[float] = None,
                         grad_clip: float = 1.0,
                         ref_cache: Optional[dict] = None,
                         kl_max_rows: int = 256,
                         tol: float = 0.05, median_tol: float = 0.02) -> dict:
    """One optimisation of the terminal-advantage objective.

    ``L = -1/N * sum_i sum_t min(rho_it A_i, clip(rho_it) A_i)
         + beta * mean_t KL(q_theta(.|h_t) || q_SFT(.|h_t))``

    Three cost decisions live here, and each one is a measurement rather than a
    preference.

    1. **The denominator comes from the gradient pass itself.** ``rho`` is
       ``q_theta / q_theta.detach()`` evaluated in the same forward, so it is exactly one
       at the first epoch without a separate binding pass. The sampling-time value is kept
       only to audit the reconstruction (see :func:`bind_old`).
    2. **KL is estimated on a subsample.** It is a mean over decisions, so an evenly
       spaced subsample is unbiased; computing it on every decision tripled the round
       cost for a number whose standard error was already tiny.
    3. **Rows are ordered by prompt length** before chunking, so a microbatch pads to the
       length of its own longest member instead of the length of an arbitrary one. The
       objective is a sum over decisions, so the order cannot change it.
    """
    import torch

    stats = {"updated": False, "reason": "", "episodes": batch.n_episodes,
             "decisions": len(batch.rows), "epochs": max(1, int(epochs))}
    if batch.info.get("flat"):
        stats["reason"] = "flat group: every utility equal"
        return stats
    if not batch.rows:
        stats["reason"] = "no sampled decision to learn from"
        return stats

    N = float(len(batch.episode_adv))
    adv = np.asarray(batch.episode_adv, dtype=np.float64)
    if lr is not None and hasattr(policy, "opt"):
        for g in policy.opt.param_groups:
            g["lr"] = float(lr)

    # ---- the proposal term -------------------------------------------------
    # One sequence-level ratio per intention, credited by the intention-level
    # advantage.  The denominator is this pass's own detached value, exactly as for
    # actions, and the sampling-time log-probability is kept for the audit only.
    int_rows = list(batch.intent_rows)
    int_ref = {}
    if int_rows and kl_coef:
        for r, lp in zip(int_rows,
                         intent_reference_logps(policy, int_rows,
                                                batch_size=max(1, len(int_rows)))):
            int_ref[id(r)] = lp

    rows = sorted(batch.rows, key=lambda r: len(r.ids))
    n_rows = len(rows)
    kl_idx = set(range(n_rows))
    if kl_coef and kl_max_rows and kl_max_rows < n_rows:
        stride = n_rows / float(kl_max_rows)
        kl_idx = {int(k * stride) for k in range(int(kl_max_rows))}
    n_kl = float(max(1, len(kl_idx)))

    ref_map = {}
    if kl_coef and kl_idx:
        sub = [rows[i] for i in sorted(kl_idx)]
        got = reference_logps(policy, sub, batch_size=batch_size,
                              cache=ref_cache)
        ref_map = dict(zip(sorted(kl_idx), got))

    denom: List[Optional[float]] = [None] * n_rows
    audit = {"abs": [], "signed": []}
    agg = {"pg": 0.0, "kl": 0.0, "clip": 0.0, "entropy": 0.0, "chunks": 0}
    n_chunks = max(1, math.ceil(n_rows / max(1, batch_size)))
    int_denom: List[Optional[float]] = [None] * len(int_rows)
    int_audit = {"abs": [], "signed": []}
    int_agg = {"pg": 0.0, "kl": 0.0, "rows": 0}
    n_int = float(max(1, len(int_rows)))
    for ep in range(max(1, int(epochs))):
        if hasattr(policy, "opt"):
            policy.opt.zero_grad(set_to_none=True)
        if int_rows:
            got = intent_logps(policy, int_rows, requires_grad=True,
                               batch_size=max(1, len(int_rows)))
            ipgs, ikls = [], []
            for k, (r, lp) in enumerate(zip(int_rows, got)):
                if int_denom[k] is None:
                    d = float(lp.detach())
                    int_denom[k] = d
                    ref_z = r.logq_sampled if r.logq_sampled is not None \
                        else r.logq_old
                    int_audit["abs"].append(abs(d - ref_z))
                    int_audit["signed"].append(d - ref_z)
                a = float(r.advantage)
                ratio = torch.exp(lp - int_denom[k])
                ipgs.append(-torch.min(ratio * a,
                                       torch.clamp(ratio, 1 - clip, 1 + clip) * a))
                ref_lp = int_ref.get(id(r))
                if ref_lp is not None:
                    ikls.append((torch.exp(ref_lp) * (ref_lp - lp)).sum() / n_int)
            ipg = torch.stack(ipgs).sum() / n_int
            ikl = torch.stack(ikls).sum() if ikls else torch.zeros(())
            iloss = ipg + float(kl_coef) * ikl
            if not torch.isfinite(iloss):
                stats["reason"] = "non-finite proposal loss"
                if hasattr(policy, "opt"):
                    policy.opt.zero_grad(set_to_none=True)
                return stats
            (iloss / max(1, int(epochs))).backward()
            with torch.no_grad():
                int_agg["pg"] += float(ipg.detach())
                int_agg["kl"] += float(ikl.detach())
                int_agg["rows"] += len(int_rows)

        def one_chunk(idx: List[int]) -> None:
            """Forward, backward and statistics for one microbatch of decision rows."""
            chunk = [rows[i] for i in idx]
            lp = behaviour_logps(policy, chunk, requires_grad=True,
                                 batch_size=len(chunk))
            pgs, kls, clips, ents = [], [], [], []
            for i, r, new_lp in zip(idx, chunk, lp):
                sel = r.selected
                if denom[i] is None:
                    d = float(new_lp[sel].detach())
                    denom[i] = d
                    ref_sampled = (r.logq_sampled if r.logq_sampled is not None
                                   else r.logq_old)
                    audit["abs"].append(abs(d - ref_sampled))
                    audit["signed"].append(d - ref_sampled)
                a = (float(r.advantage_override)
                     if r.advantage_override is not None
                     else float(adv[r.episode]))
                ratio = torch.exp(new_lp[sel] - denom[i])
                pgs.append(-torch.min(ratio * a,
                                      torch.clamp(ratio, 1 - clip, 1 + clip) * a))
                clips.append(((ratio - 1).abs() > clip).float())
                ents.append(-(torch.exp(new_lp) * new_lp).sum())
                if i in ref_map:
                    ref_lp = ref_map[i]
                    kls.append((torch.exp(ref_lp) * (ref_lp - new_lp)).sum() / n_kl)
            pg = torch.stack(pgs).sum() / N
            kl = torch.stack(kls).sum() if kls else torch.zeros(())
            loss = pg + float(kl_coef) * kl
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            (loss / n_chunks).backward()
            with torch.no_grad():
                agg["pg"] += float(pg.detach())
                agg["kl"] += float(kl.detach()) if torch.is_tensor(kl) else 0.0
                agg["clip"] += float(torch.stack(clips).mean())
                agg["entropy"] += float(torch.stack(ents).mean())
            agg["chunks"] += 1

        for s0 in range(0, n_rows, batch_size):
            todo = list(range(s0, min(s0 + batch_size, n_rows)))
            # The objective does not depend on the chunking: each sub-chunk is scaled by
            # 1/n_chunks, where n_chunks comes from the configured batch size, so
            # splitting a chunk in half changes nothing but the memory profile.  That is
            # what lets an out-of-memory error be handled by halving rather than by
            # failing the round -- the graph and the prompts grow every round, and a batch
            # that fitted last round may not fit this one.
            pos, sub = 0, len(todo)
            while pos < len(todo):
                idx = todo[pos:pos + sub]
                try:
                    one_chunk(idx)
                    pos += len(idx)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if sub <= 1:
                        raise
                    sub = max(1, sub // 2)
                    stats["chunk_halvings"] = stats.get("chunk_halvings", 0) + 1
                except FloatingPointError:
                    stats["reason"] = "non-finite loss"
                    if hasattr(policy, "opt"):
                        policy.opt.zero_grad(set_to_none=True)
                    return stats

        # The audit runs after the first gradient pass but before any weight moves, so a
        # broken reconstruction costs one pass and leaves the adapter untouched.
        if ep == 0:
            deltas = sorted(audit["abs"])
            worst = deltas[-1] if deltas else 0.0
            med = deltas[len(deltas) // 2] if deltas else 0.0
            signed = float(np.mean(audit["signed"])) if audit["signed"] else 0.0
            nbad = sum(1 for d in deltas if d > tol)
            ok = bool(abs(signed) <= tol and med <= median_tol)
            stats["ratio_check"] = {
                "checked": len(deltas), "max_abs_delta": float(worst),
                "median_abs_delta": float(med), "mean_signed_delta": signed,
                "n_over_tol": int(nbad), "tol": float(tol),
                "median_tol": float(median_tol), "ok": ok, "bound": "in-pass"}
            ok_z = True
            if int_audit["abs"]:
                d_z = sorted(int_audit["abs"])
                m_z = d_z[len(d_z) // 2]
                s_z = float(np.mean(int_audit["signed"]))
                ok_z = bool(abs(s_z) <= tol and m_z <= median_tol)
                stats["intent_audit"] = {
                    "checked": len(d_z), "max_abs_delta": float(d_z[-1]),
                    "median_abs_delta": float(m_z), "mean_signed_delta": s_z,
                    "ok": ok_z}
            if not ok:
                if hasattr(policy, "opt"):
                    policy.opt.zero_grad(set_to_none=True)
                stats["reason"] = (
                    f"behaviour law mismatch: max |dlogq|={worst:.3g}, median "
                    f"{med:.3g}, mean {signed:+.3g} over {nbad} decisions")
                return stats
            if not ok_z:
                if hasattr(policy, "opt"):
                    policy.opt.zero_grad(set_to_none=True)
                stats["reason"] = (
                    "proposal law mismatch: mean |dlogP(z)|="
                    f"{stats['intent_audit']['mean_signed_delta']:+.3g}, median "
                    f"{stats['intent_audit']['median_abs_delta']:.3g}")
                return stats

        if hasattr(policy, "opt"):
            gn = torch.nn.utils.clip_grad_norm_(
                [p for p in policy.model.parameters() if p.requires_grad],
                float(grad_clip))
            policy.opt.step()
            stats["grad_norm"] = float(gn)

    if agg["chunks"] == 0:
        stats["reason"] = "no microbatch produced a gradient"
        return stats
    stats.update(updated=True, pg_loss=agg["pg"], kl=agg["kl"],
                 kl_rows=len(kl_idx),
                 intents=int(batch.info.get("intents", len(int_rows)) or 0),
                 plan_steps=int(batch.info.get("plan_steps", 0) or 0),
                 intent_pg=int_agg["pg"], intent_kl=int_agg["kl"],
                 clip_frac=agg["clip"] / max(1, epochs),
                 entropy=agg["entropy"] / max(1, epochs),
                 advantage_abs=float(np.mean(np.abs(adv))),
                 advantage_max=float(np.max(np.abs(adv))))
    return stats
