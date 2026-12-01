"""Run one RSS experiment: the recursive self-scheduling loop on one instance.

Everything the loop needs is here and nothing else: the instance is read from ``env/PNfiles``,
the policy is the local instruction model with a LoRA delta, and the run writes one directory
of auditable artefacts.

Three supported ways to start:

* from a trained adapter      ``--init-ckpt weights/sft/adapter.pt``
* from the base model         omit ``--init-ckpt`` (zero LoRA, anchor = base model)
* on CPU, no model at all     ``--no-model`` (scripted policy; mechanics and reporting only)

    python tools/run_rss.py --instance Chen2011Big_11112 \\
        --init-ckpt weights/sft/adapter.pt --out runs/rss_run01

The output directory must not exist or must be empty: a run is never appended to another.
No weight file is written by this tool, by design; the adapter that enters the loop is the
only adapter that exists.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lab  # noqa: E402,F401  (must precede torch; preloads the conda libstdc++)


def build_policy(args):
    if args.no_model:
        from lab.scripted_policy import ScriptedPolicy
        print("[rss] no model: scripted policy, mechanics only", flush=True)
        return ScriptedPolicy(seed=int(args.seed or 0))
    from rsi.lora_lm import LoRAConfig, StepLoRAPolicy
    policy = StepLoRAPolicy(args.model, LoRAConfig(r=16, lr=args.lr,
                                                   max_prompt_tokens=3072))
    if args.init_ckpt and os.path.exists(args.init_ckpt):
        policy.load(args.init_ckpt)
        print(f"[rss] adapter {args.init_ckpt} lora={policy.n_lora} "
              f"version={policy.version}", flush=True)
    else:
        print("[rss] no adapter checkpoint: starting from the base model with a "
              "zero-initialised LoRA delta, so the frozen anchor is the base model",
              flush=True)
    # The anchor is a frozen copy of whatever the loop starts from; it never receives a
    # gradient and it is never re-snapshotted during the run.
    policy.snapshot_reference()
    return policy


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="Chen2011Big_11112")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", default="auto",
                    help="integer, or auto: drawn from the OS and persisted before the "
                         "first sampling")
    ap.add_argument("--model", default=(os.environ.get("RSS_MODEL")
                                        or "Qwen/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--init-ckpt", default="weights/sft/adapter.pt")
    ap.add_argument("--rounds", type=int, default=48)
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--publish-every", type=int, default=1)
    ap.add_argument("--update-every", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--kl", type=float, default=0.02)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl-mode", choices=("v1", "sample_corrected"),
                    default="sample_corrected")
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--token-budget", type=int, default=2600)
    ap.add_argument("--segment-cap", type=int, default=8)
    ap.add_argument("--max-segments", type=int, default=24)
    ap.add_argument("--max-choices", type=int, default=32)
    ap.add_argument("--bootstrap-pool", type=int, default=-1,
                    help="plans sampled at round zero (default 384, or 0 with --no-model)")
    ap.add_argument("--bootstrap-keep", type=int, default=48)
    ap.add_argument("--bootstrap-epochs", type=int, default=3)
    ap.add_argument("--register-seed-library", default="")
    ap.add_argument("--no-model", action="store_true",
                    help="CPU only: scripted policy, no weights, mechanics and reporting")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"[rss] refusing to write into a non-empty directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    auto = str(args.seed).lower() in ("auto", "-1", "none")
    args.seed = (int.from_bytes(os.urandom(4), "little") % 100000) if auto else int(args.seed)
    print(f"[rss] seed {args.seed}{' (drawn from the OS)' if auto else ''}", flush=True)

    from lab.agent_proposal import (AgentProposalV2Config, AgentProposalV2Runner,
                                    write_offline_pass)
    from lab.full_schedule import Net, build_index

    net = Net.read(args.instance)
    index = build_index(net)
    print(f"[rss] {args.instance}: H={net.H} transitions={net.n_t} "
          f"markings={index.stats['markings']} live={index.stats['live']}", flush=True)

    if int(args.bootstrap_pool) < 0:
        args.bootstrap_pool = 0 if args.no_model else 384
    cfg = AgentProposalV2Config(
        instance=args.instance, rounds=int(args.rounds), slots=int(args.slots),
        plans_per_round=int(args.slots), publish_every=int(args.publish_every),
        update_every=int(args.update_every), temperature=float(args.temperature),
        lr=float(args.lr), clip=float(args.clip), kl_coef=float(args.kl),
        kl_mode=args.kl_mode, micro_batch=int(args.micro_batch),
        token_budget=int(args.token_budget), segment_cap=int(args.segment_cap),
        max_segments=int(args.max_segments), max_choices=int(args.max_choices),
        seed=int(args.seed), init_ckpt=str(args.init_ckpt), out_dir=str(out), resume=False,
        bootstrap_pool=int(args.bootstrap_pool),
        bootstrap_keep=int(args.bootstrap_keep),
        bootstrap_epochs=int(args.bootstrap_epochs),
        register_seed_library=str(args.register_seed_library),
        model=args.model, save_adapters="never")
    with open(out / "record_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg.__dict__, f, indent=1, default=str)

    t0 = time.time()
    runner = AgentProposalV2Runner(build_policy(args), net, index, cfg)
    runner.run()
    offline = write_offline_pass(runner)
    runner.write_reports()
    seconds = time.time() - t0

    weights = [str(p) for p in out.rglob("*")
               if p.suffix in (".pt", ".pth", ".bin", ".safetensors")]
    summary = runner.summary()
    print(f"[rss] done: B0={summary.get('B0')} final={summary.get('final_J')} "
          f"offline_best={offline.get('observed_best')} weight_files={len(weights)} "
          f"{seconds:.0f}s", flush=True)
    print(f"[rss] report: {out / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
