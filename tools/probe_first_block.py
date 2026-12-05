"""Three-arm probe on one archived block: frozen, original step, small step.

The question is narrow and answerable without a 48-round run.  Take the exact plans a run
already committed, freeze the starting adapter and the AdamW state, and ask three things:

1. **Numerical deviation.**  Before any step, how far is a fresh score of the same
   ``(prompt, labels)`` from the log-probability the plan was sampled with?  This is bf16
   re-scoring noise, not learning.
2. **Parameter drift.**  After one step, how far does the same plan's score move?  That
   difference, ``lp_after - lp_before``, is how far the step pushed the policy, and the
   fraction outside ``[1-clip, 1+clip]`` is the part a PPO objective would have refused.
3. **Frozen-prompt quality.**  On the block's own prompts, sampled with the same budget,
   did the step make the policy better or worse?

Weights and optimiser state are restored between arms, so the three numbers differ by the
step and nothing else.  The probe never touches the ledger, the replay index or the
intention machinery: it samples, decodes and verifies.

    python tools/probe_first_block.py \
        --run runs/fleet_2026_12_01/Chen2011Big_11112__off_2026_12_04 \
        --model /home/kyle/models/Qwen3-4B-Instruct-2507 \
        --init-ckpt runs/multi5/Chen2011Big_11112/sft.pt \
        --out runs/probe_first_block --upto-round 8
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lab  # noqa: E402,F401
import numpy as np  # noqa: E402


def quantiles(xs, ps=(0.5, 0.9, 0.95, 1.0)):
    if not len(xs):
        return {f"p{int(p * 100)}": None for p in ps}
    a = np.asarray(xs, dtype=float)
    return {f"p{int(p * 100)}": float(np.quantile(a, p)) for p in ps}


def snapshot(policy):
    """LoRA weights and AdamW state, detached, so a restore is exact."""
    w = {k: v.detach().clone() for k, v in policy.model.state_dict().items()
         if "lora_" in k}
    o = copy.deepcopy(policy.opt.state_dict())
    return w, o


def restore(policy, snap):
    import torch
    w, o = snap
    with torch.no_grad():
        sd = policy.model.state_dict()
        for k, v in w.items():
            sd[k].copy_(v)
    policy.opt.load_state_dict(o)


def score_all(policy, rows, allowed, n_trans, labels, temperature, batch=8):
    out = []
    for s in range(0, len(rows), batch):
        chunk = rows[s:s + batch]
        got = policy.score_schedule_tokens(
            [r["prompt_ids"] for r in chunk], [r["label_ids"] for r in chunk],
            allowed, n_trans, temperature=temperature, requires_grad=False,
            batch_size=len(chunk), label_ids=labels)
        out.extend(float(g.sum()) for g in got)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--upto-round", type=int, default=8)
    ap.add_argument("--lr-original", type=float, default=2e-4)
    ap.add_argument("--lr-small", type=float, default=2e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl", type=float, default=0.02)
    ap.add_argument("--probe-per-prompt", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from rsi.lora_lm import LoRAConfig, StepLoRAPolicy
    from lab.agent_proposal import AgentProposalV2Config, AgentProposalV2Runner
    from lab.full_schedule import Net, as_trace, build_index, decode
    from lab.exec import verify_trace
    from lab.schedule_grpo import build_plan_block, plan_block_step, reference_plan_logps

    db = os.path.join(args.run, "record.sqlite")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    prompts = {sha: json.loads(ids) for sha, ids in
               con.execute("select sha, ids_json from prompt where ids_json is not null")}
    raw = list(con.execute(
        "select round_id, slot, draw_id, policy_id, context_sha, label_json, logq, J, "
        "plan_json from draw where training_protocol='plan_tokens' and logq is not null "
        "and J is not null and round_id<=? order by round_id, slot",
        (int(args.upto_round),)))
    cfg = json.load(open(os.path.join(args.run, "record_config.json")))
    temperature = float(cfg.get("temperature") or 0.9)
    rows = []
    for rr, slot, did, pid, sha, ljson, logq, J, plan in raw:
        rows.append({"draw_id": did, "round": int(rr), "slot": int(slot),
                     "prompt_ids": prompts[sha], "label_ids": json.loads(ljson),
                     "plan": json.loads(plan), "temperature": temperature,
                     "logq_old": float(logq), "J": float(J), "outcome": "completed",
                     "repairs": 0, "group_id": ""})
    print(f"[probe] block: {len(rows)} plans from {args.run}, rounds<={args.upto_round}")

    policy = StepLoRAPolicy(args.model, LoRAConfig(
        r=16, lr=args.lr_original, max_prompt_tokens=int(cfg.get("token_budget") or 3072)))
    policy.load(args.init_ckpt)
    # The KL anchor must be this adapter, exactly as the runner does it.  Without the
    # snapshot the reference pass silently falls back to the base model, the KL term jumps
    # from ~0.01 to tens of nats per plan, and the step optimises "return to the base model"
    # instead of "improve the schedule".
    policy.snapshot_reference()
    print(f"[probe] adapter {args.init_ckpt} version={policy.version}")
    stored = sorted({str(r[3]) for r in raw})
    if stored != [str(policy.version)]:
        print(f"[probe] REFUSED: block produced by {stored}, adapter is {policy.version}")
        return 3

    net = Net.read(cfg["instance"])
    index = build_index(net, cap=2_000_000)
    tmp = os.path.join(args.out, "_runner")
    os.makedirs(tmp, exist_ok=True)
    runner = AgentProposalV2Runner(policy, net, index, AgentProposalV2Config(
        instance=cfg["instance"], out_dir=tmp, seed=int(cfg.get("seed") or 0),
        token_budget=int(cfg.get("token_budget") or 3072), intention="off"))
    allowed, labels, n_t = runner.allowed, runner.labels, net.n_t
    sigma = float(sum(float(x) for x in np.asarray(net.op_time).ravel()))

    base = snapshot(policy)
    lp_pre = score_all(policy, rows, allowed, n_t, labels, temperature, args.batch)
    dev = [a - r["logq_old"] for a, r in zip(lp_pre, rows)]
    dev_tok = [d / max(1, len(r["label_ids"])) for d, r in zip(dev, rows)]
    print(f"[probe] numerical deviation (recomputed - sampled): "
          f"per-token |d| {quantiles([abs(x) for x in dev_tok])}")

    block = build_plan_block(
        [{**r, "logq": r["logq_old"]} for r in rows], sigma,
        group_key=lambda s: (s["round"], s.get("group_id", "")), variant="v2")
    ref = reference_plan_logps(policy, block.rows, allowed, n_t,
                               batch_size=min(args.batch, 8), label_ids=labels)

    arms = [("frozen", None), ("behaviour_lr_original", args.lr_original),
            ("behaviour_lr_small", args.lr_small)]
    results = []
    for name, lr in arms:
        restore(policy, base)
        t0 = time.time()
        stats = {}
        if lr is not None:
            stats = plan_block_step(policy, block, allowed, n_t, clip=args.clip,
                                    kl_coef=args.kl, batch_size=args.batch, lr=lr,
                                    label_ids=labels, kl_mode="sample_corrected",
                                    ref_logq=ref, kl_seed=int(cfg.get("seed") or 0),
                                    denom_mode="behaviour")
        lp_post = score_all(policy, rows, allowed, n_t, labels, temperature, args.batch)
        drift = [b - a for a, b in zip(lp_pre, lp_post)]
        drift_tok = [d / max(1, len(r["label_ids"])) for d, r in zip(drift, rows)]
        window = float(args.clip)
        outside = sum(1 for d in drift if abs(np.exp(d) - 1.0) > window)
        print(f"[probe] {name}: updated={stats.get('updated')} "
              f"grad={stats.get('grad_norm')} clip_before={stats.get('clip_frac')} "
              f"kl={stats.get('kl')} drift|p50|={quantiles([abs(x) for x in drift])['p50']:.4f} "
              f"outside={outside}/{len(drift)} ({time.time() - t0:.0f}s)")

        # frozen-prompt probe: one prompt per round of the block, same budget each.  The
        # block drew one generate prompt per round, so this bank is exactly the set of
        # contexts the archived run used, and it is identical for all three arms.
        by_round = {}
        for r in rows:
            by_round.setdefault(int(r["round"]), r["prompt_ids"])
        bank = [by_round[k] for k in sorted(by_round)]
        js, ok, tried = [], 0, 0
        for ids in bank:
            prompts_batch = [ids] * int(args.probe_per_prompt)
            draws = policy.sample_schedule_batch(
                prompts_batch, allowed, net.H, n_t, temperature=temperature,
                batch_size=max(1, len(prompts_batch)), label_ids=labels)
            for d in draws:
                tried += 1
                plan = [int(x) for x in d["plan"]]
                dec = decode(net, plan, index) if all(t >= 0 for t in plan) else None
                if dec is None or dec.J is None:
                    continue
                tr = as_trace(dec, net.name, work_total=sigma)
                if verify_trace(tr, runner._roll()):
                    continue
                ok += 1
                js.append(float(dec.J))
        results.append({
            "arm": name, "lr": lr, "step": {k: stats.get(k) for k in
                                            ("updated", "grad_norm", "clip_frac", "kl",
                                             "pg_loss", "samples", "chunk_size")},
            "audit": stats.get("audit"),
            "deviation_token_abs": quantiles([abs(x) for x in dev_tok]),
            "drift_abs": quantiles([abs(x) for x in drift]),
            "drift_token_abs": quantiles([abs(x) for x in drift_tok]),
            "outside_window": outside, "plans": len(drift),
            "probe": {"tried": tried, "verified": ok, "median": (float(np.median(js))
                                                                 if js else None),
                      "p25": (float(np.quantile(js, 0.25)) if js else None),
                      "best": (min(js) if js else None),
                      "le42": sum(1 for j in js if j <= 42),
                      "le40": sum(1 for j in js if j <= 40), "n": len(js)}})
        print(f"[probe] {name}: probe n={len(js)} verified={ok}/{tried} "
              f"median={results[-1]['probe']['median']} p25={results[-1]['probe']['p25']} "
              f"best={results[-1]['probe']['best']} "
              f"J<=42:{results[-1]['probe']['le42']} J<=40:{results[-1]['probe']['le40']}")

    restore(policy, base)
    json.dump({"run": args.run, "upto_round": args.upto_round,
               "adapter_version": str(base and policy.version),
               "temperature": temperature, "clip": args.clip, "kl": args.kl,
               "arms": results}, open(os.path.join(args.out, "probe.json"), "w"), indent=1)
    lines = ["| arm | lr | step grad | clip before | KL | drift p50 (nats) | drift p95 | "
             "outside window | probe n | median J | p25 J | best J | J<=42 | J<=40 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        st = r["step"] or {}
        lines.append(
            f"| {r['arm']} | {r['lr'] if r['lr'] else '-'} | "
            f"{st.get('grad_norm') if st.get('grad_norm') is None else round(float(st['grad_norm']), 3)} | "
            f"{st.get('clip_frac')} | {st.get('kl') if st.get('kl') is None else round(float(st['kl']), 4)} | "
            f"{r['drift_abs']['p50']:.4f} | {r['drift_abs']['p95']:.4f} | "
            f"{r['outside_window']}/{r['plans']} | {r['probe']['n']} | "
            f"{r['probe']['median']} | {r['probe']['p25']} | {r['probe']['best']} | "
            f"{r['probe']['le42']} | {r['probe']['le40']} |")
    open(os.path.join(args.out, "probe.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[probe] wrote {args.out}/probe.json and probe.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
