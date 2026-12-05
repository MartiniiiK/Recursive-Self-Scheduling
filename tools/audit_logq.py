"""Audit the behaviour log-probabilities a run recorded against a fresh recomputation.

The training block divides a new score by the log-probability the plan was sampled with.
If those two numbers do not come from the same distribution, every ratio in the block is
wrong before the first step, and no amount of KL tuning will fix it.  This tool answers
exactly that question, on plans a run already committed:

* load the adapter that produced the plans,
* re-score the stored ``(prompt_ids, label_ids)`` with the stored temperature and mask,
* report the per-plan and per-token difference from the stored ``logq``.

It refuses to compare across adapters: if the run's ``policy_id`` is not the loaded
policy's version, the plans came from different weights and the comparison is meaningless.
That guard exists because the archived runs saved no adapters after block one, and a
mismatched audit would look like a numerical bug.

    python tools/audit_logq.py --run runs/fleet_2026_12_01/Chen2011Big_11112__off_2026_12_04 \
        --model /home/kyle/models/Qwen3-4B-Instruct-2507 \
        --init-ckpt runs/multi5/Chen2011Big_11112/sft.pt --upto-round 8 --limit 120
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lab  # noqa: E402,F401  (must precede torch; preloads the conda libstdc++)
import numpy as np  # noqa: E402


def quantiles(xs, ps=(0.5, 0.95, 1.0)):
    if not len(xs):
        return {f"p{int(p * 100)}": None for p in ps}
    a = np.asarray(xs, dtype=float)
    return {f"p{int(p * 100)}": float(np.quantile(a, p)) for p in ps}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory containing record.sqlite")
    ap.add_argument("--model", required=True)
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--upto-round", type=int, default=8)
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    from rsi.lora_lm import LoRAConfig, StepLoRAPolicy
    from lab.agent_proposal import AgentProposalV2Config, AgentProposalV2Runner
    from lab.full_schedule import Net, build_index

    db = os.path.join(args.run, "record.sqlite")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    prompts = {sha: json.loads(ids) for sha, ids in
               con.execute("select sha, ids_json from prompt where ids_json is not null")}
    rows = list(con.execute(
        "select round_id, slot, draw_id, policy_id, context_sha, label_json, logq "
        "from draw where training_protocol='plan_tokens' and logq is not null "
        "and round_id<=? order by round_id, slot", (int(args.upto_round),)))
    if not rows:
        print("[audit] no plan-token draws in that range")
        return 2
    cfg = json.load(open(os.path.join(args.run, "record_config.json")))
    temperature = float(cfg.get("temperature") or 0.9)
    print(f"[audit] {args.run}: {len(rows)} draws, temperature={temperature}")

    policy = StepLoRAPolicy(args.model, LoRAConfig(r=16, lr=2e-4,
                                                   max_prompt_tokens=int(cfg.get("token_budget") or 3072)))
    policy.load(args.init_ckpt)
    print(f"[audit] loaded adapter version={policy.version}")
    stored_versions = sorted({str(r[3]) for r in rows})
    if stored_versions != [str(policy.version)]:
        print(f"[audit] REFUSED: stored policy_id {stored_versions} != loaded {policy.version}")
        print("[audit] these plans were not produced by this adapter; comparison invalid")
        return 3

    net = Net.read(cfg["instance"])
    index = build_index(net, cap=2_000_000)
    out = tempfile.mkdtemp(prefix="rss_audit_")
    runner = AgentProposalV2Runner(policy, net, index,
                                   AgentProposalV2Config(instance=cfg["instance"],
                                                         out_dir=out, seed=int(cfg.get("seed") or 0),
                                                         token_budget=int(cfg.get("token_budget") or 3072),
                                                         intention="off"))
    allowed = runner.allowed
    labels = runner.labels

    chosen, meta = [], []
    for rr, slot, did, _pid, sha, ljson, logq in rows[:int(args.limit)]:
        ids = prompts.get(sha)
        lab_ids = json.loads(ljson) if ljson else None
        if not ids or not lab_ids:
            continue
        chosen.append((ids, lab_ids))
        meta.append((rr, slot, did, float(logq), len(lab_ids)))

    per_plan, per_token = [], []
    for s0 in range(0, len(chosen), int(args.batch_size)):
        chunk = chosen[s0:s0 + int(args.batch_size)]
        scored = policy.score_schedule_tokens(
            [c[0] for c in chunk], [c[1] for c in chunk], allowed, net.n_t,
            temperature=temperature, requires_grad=False,
            batch_size=int(args.batch_size), label_ids=labels)
        for (ids, lab_ids), s in zip(chunk, scored):
            per_plan.append(float(s.sum()))
            per_token.append(float(s.mean()))

    diffs = [new - m[3] for new, m in zip(per_plan, meta)]
    per_tok = [d / max(1, m[4]) for d, m in zip(diffs, meta)]
    print(f"[audit] compared {len(diffs)} plans ({sum(m[4] for m in meta)} tokens)")
    print(f"[audit] plan-level |new-old| nats: {quantiles([abs(d) for d in diffs])}")
    print(f"[audit] per-token |new-old| nats: {quantiles([abs(d) for d in per_tok])}")
    print(f"[audit] signed mean nats/token: {float(np.mean(per_tok)):+.6f}")
    print(f"[audit] stored logq nats/token: "
          f"{quantiles([m[3] / max(1, m[4]) for m in meta])}")
    worst = int(np.argmax([abs(d) for d in diffs]))
    print(f"[audit] worst plan: {meta[worst][2]} round {meta[worst][0]} slot {meta[worst][1]} "
          f"|Δ|={abs(diffs[worst]):.6f} over {meta[worst][4]} tokens")
    json.dump({"run": args.run, "draws": len(diffs),
               "plan_abs": quantiles([abs(d) for d in diffs]),
               "token_abs": quantiles([abs(d) for d in per_tok]),
               "signed_token_mean": float(np.mean(per_tok))},
              open(os.path.join(args.run, "logq_audit.json"), "w"), indent=1)
    print(f"[audit] wrote {os.path.join(args.run, 'logq_audit.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
