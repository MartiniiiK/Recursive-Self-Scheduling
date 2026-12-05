"""One entry point for one task: partial reachability graph + trajectory GRPO.

Run one instance per process.  The three-task script starts this three times in
sequence, so the GPU only ever holds one base model.

    python tools/lab_trajectory.py --instance Chen2011Big_11112 \
        --model /home/kyle/models/Qwen3-4B-Instruct-2507 \
        --init-ckpt runs/lm_v2/sft.pt --seed-lib runs/full/seed_library.json \
        --rounds 6 --episodes-per-round 256 --group-size 32 --rollout-batch 64 \
        --out runs/trajectory_rsi/Chen2011Big_11112

``--seed`` is optional: when omitted a value is drawn from the OS, printed, and
written into ``config.json`` so the launch can be replayed.  ``--resume`` continues
from the last committed round in the same ``--out`` directory.
"""

from __future__ import annotations

import json
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Import ``lab`` before anything that pulls in torch: see lab/__init__.py.  The
# order matters for sqlite3 on this machine, and getting it wrong fails with a
# libstdc++ error that looks like a broken environment.
import lab  # noqa: F401,E402

import argparse  # noqa: E402

# Determinism: fixed before CUDA is initialised, so two runs with the same seed
# produce the same per-decision action sequence.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

from lab.report import trajectory_report  # noqa: E402
from lab.spec import list_instances  # noqa: E402
from lab.trajectory_rounds import TrajectoryRunner, TrajConfig  # noqa: E402


def _run_micro(args, policy) -> None:
    """Whole-schedule micro-round run: judgement, two lanes, block updates."""
    from lab.full_schedule import Net, build_index
    from lab.micro_session import MicroConfig, MicroRunner
    from lab.schedule_sft import (bootstrap_pool, build_schedule_sft_examples,
                                  train_examples)

    net = Net.read(args.instance)
    index = build_index(net)
    print(f"[micro] {args.instance}: H={net.H} transitions={net.n_t} "
          f"markings={index.stats['markings']} live={index.stats['live']}", flush=True)
    runner = MicroRunner.__new__(MicroRunner)          # placeholder for allowed()
    labels = policy.schedule_labels(net.n_t)

    def allowed(prefix):
        import numpy as _np
        from lab.full_schedule import abstract_enabled, abstract_fire, job_marking
        jm = job_marking(net, net.start)
        for t in prefix:
            jm = abstract_fire(net, jm, int(t))
        return [int(x) for x in _np.nonzero(abstract_enabled(net, jm))[0]]

    ckpt = args.sft_ckpt or os.path.join(args.out, "schedule_sft.pt")
    if args.bootstrap_pool > 0:
        evidence = "# no published results yet\nfirst bootstrap pool"
        msgs = [{"role": "system", "content": "You schedule jobs on a timed Petri net."},
                {"role": "user",
                 "content": (f"Instance {args.instance}: {net.n_t} transitions, "
                             f"{net.H} firings to finish.\nEmit the complete firing "
                             f"sequence, one transition label per firing, exactly "
                             f"{net.H} labels.")}]
        prompt = policy.encode_schedule_prompt(msgs)
        t0 = time.time()
        pool = bootstrap_pool(policy, net, index, prompt, args.bootstrap_pool, allowed,
                              temperature=args.temperature, batch_size=32)
        ex = build_schedule_sft_examples(pool, net, index, keep_best=args.bootstrap_keep)
        js = [p["J"] for p in pool if p["J"] is not None]
        print(f"[sft] pool={len(pool)} completed={len(js)} "
              f"J_best={min(js) if js else None} J_med="
              f"{float(np.median(js)) if js else None} kept={len(ex)} "
              f"({time.time()-t0:.1f}s)", flush=True)
        if ex:
            hist = train_examples(policy, ex, allowed, net.n_t,
                                  epochs=args.bootstrap_epochs, lr=args.sft_lr,
                                  batch_size=args.micro_batch, label_ids=labels)
            print(f"[sft] {hist}", flush=True)
            policy.snapshot_reference()             # KL anchor = the SFT adapter
            try:
                policy.save(ckpt)
                print(f"[sft] checkpoint {ckpt}", flush=True)
            except Exception as exc:
                print(f"[sft] checkpoint failed: {exc}", flush=True)

    if args.sft_only:
        print("[sft] stopping after the bootstrap stage", flush=True)
        return

    cfg = MicroConfig(
        instance=args.instance, micro_rounds=args.micro_rounds,
        plans_per_micro=args.plans_per_micro, guided_plans=args.guided_plans,
        update_every=args.update_every, publish_every=args.publish_every,
        temperature=args.temperature, lr=args.lr, sft_lr=args.sft_lr,
        clip=args.clip, kl_coef=args.kl, micro_batch=args.micro_batch,
        seed=args.seed, sft_ckpt=ckpt, out_dir=args.out, resume=args.resume)
    with open(os.path.join(args.out, "micro_config.json"), "w") as f:
        json.dump(cfg.__dict__, f, indent=1, default=str)
    runner = MicroRunner(policy, net, index, cfg)
    out = runner.run()
    print(f"[micro] done: draws={out['draws']} J_best={out['J_best']} "
          f"median={out['J_median']} unique_plans={out['unique_plans']} "
          f"unique_traces={out['unique_traces']} {out['seconds']}s", flush=True)


def _run_record_search(args, policy) -> None:
    """Deliver one replayable record schedule, with the search that found it."""
    from lab.full_schedule import Net, build_index
    from lab.record_search import RecordConfig, RecordSearchRunner

    net = Net.read(args.instance)
    index = build_index(net)
    print(f"[record] {args.instance}: H={net.H} transitions={net.n_t} "
          f"markings={index.stats['markings']} live={index.stats['live']} "
          f"seed={args.seed}", flush=True)
    cfg = RecordConfig(
        instance=args.instance, rounds=args.rounds,
        plans_per_round=args.plans_per_round, guided_plans=args.guided_plans,
        publish_every=args.publish_every, update_every=args.update_every,
        temperature=args.temperature, lr=args.lr, sft_lr=args.sft_lr,
        clip=args.clip, kl_coef=args.kl, micro_batch=args.micro_batch,
        seed=int(args.seed), init_ckpt=args.init_ckpt, out_dir=args.out,
        resume=bool(args.resume), bootstrap_pool=int(args.bootstrap_pool),
        bootstrap_keep=int(args.bootstrap_keep),
        bootstrap_epochs=int(args.bootstrap_epochs),
        register_seed_library=args.register_seed_library,
        register_traces=list(args.register_trace or []), model=args.model,
        token_budget=int(args.token_budget), save_adapters=args.save_adapters,
        tau=(args.tau if args.tau is not None else None))
    with open(os.path.join(args.out, "record_config.json"), "w") as f:
        json.dump(cfg.__dict__, f, indent=1, default=str)
    runner = RecordSearchRunner(policy, net, index, cfg)
    out = runner.run()
    recs = out.get("record_rounds") or []
    print(f"[record] done: B0={out.get('B0')} final={out.get('final_J')} "
          f"records={len(recs)} at rounds {recs} draws={out.get('draws')} "
          f"{out.get('wall_seconds')}s", flush=True)
    print(f"[record] 本次从可用的轮零见证 J={out.get('B0')} 出发；"
          f"{out.get('rounds')} 轮中有 {len(recs)} 个小轮刷新，"
          f"首个/最后一个新纪录在第 {(recs or ['NA'])[0]}/{(recs or ['NA'])[-1]} 轮；"
          f"最低 J={out.get('best_all')}（全体候选）／{out.get('final_J')}（账本交付）；"
          f"是否超过此前正式结果 38："
          f"{'是' if (out.get('final_J') is not None and out.get('final_J') < 38) else '否'}。"
          f"报告见 {os.path.join(args.out, 'report.md')}", flush=True)



def _run_agent_proposal(args, policy) -> None:
    """Deliver one record, letting each slot choose GENERATE or COMPOSE."""
    from lab.agent_proposal import AgentProposalConfig, AgentProposalRunner
    from lab.full_schedule import Net, build_index

    net = Net.read(args.instance)
    index = build_index(net)
    print(f"[agent] {args.instance}: H={net.H} transitions={net.n_t} "
          f"markings={index.stats['markings']} live={index.stats['live']} "
          f"seed={args.seed}", flush=True)
    cfg = AgentProposalConfig(
        instance=args.instance, rounds=args.rounds,
        plans_per_round=int(args.plans_per_round), guided_plans=int(args.guided_plans),
        slots=int(args.slots or args.plans_per_round),
        # The plan fixes the comparison group at eight pre-assigned GENERATE slots;
        # the trajectory profile's own --group-size (32) must not leak into it.
        group_size=8,
        segment_cap=int(args.segment_cap), max_segments=int(args.max_segments),
        publish_every=args.publish_every, update_every=args.update_every,
        temperature=args.temperature, lr=args.lr, sft_lr=args.sft_lr,
        clip=args.clip, kl_coef=args.kl, micro_batch=args.micro_batch,
        seed=int(args.seed), init_ckpt=args.init_ckpt, out_dir=args.out,
        resume=bool(args.resume), bootstrap_pool=int(args.bootstrap_pool),
        bootstrap_keep=int(args.bootstrap_keep),
        bootstrap_epochs=int(args.bootstrap_epochs),
        register_seed_library=args.register_seed_library,
        register_traces=list(args.register_trace or []), model=args.model,
        token_budget=int(args.token_budget), save_adapters=args.save_adapters,
        tau=(args.tau if args.tau is not None else None))
    with open(os.path.join(args.out, "record_config.json"), "w") as f:
        json.dump(cfg.__dict__, f, indent=1, default=str)
    runner = AgentProposalRunner(policy, net, index, cfg)
    out = runner.run()
    recs = out.get("record_rounds") or []
    print(f"[agent] done: B0={out.get('B0')} final={out.get('final_J')} "
          f"records={len(recs)} at rounds {recs} draws={out.get('draws')} "
          f"routes={out.get('routes')} {out.get('wall_seconds')}s", flush=True)
    print(f"[agent] 报告见 {os.path.join(args.out, 'report.md')}", flush=True)



def _run_agent_proposal_v2(args, policy) -> None:
    """v2: junction-first composition, condition-based training groups, no weight files."""
    from lab.agent_proposal import (AgentProposalV2Config, AgentProposalV2Runner,
                                    write_offline_pass)
    from lab.full_schedule import Net, build_index

    net = Net.read(args.instance)
    index = build_index(net)
    print(f"[agent-v2] {args.instance}: H={net.H} transitions={net.n_t} "
          f"markings={index.stats['markings']} live={index.stats['live']} "
          f"protocol=agent_proposal/v2.2 seed={args.seed}", flush=True)
    cfg = AgentProposalV2Config(
        instance=args.instance, rounds=args.rounds,
        plans_per_round=int(args.plans_per_round), guided_plans=int(args.guided_plans),
        slots=int(args.slots or args.plans_per_round),
        segment_cap=int(args.segment_cap), max_segments=int(args.max_segments),
        max_choices=int(args.max_choices), kl_mode=args.kl_mode,
        publish_every=args.publish_every, update_every=args.update_every,
        temperature=args.temperature, lr=args.lr, sft_lr=args.sft_lr,
        clip=args.clip, kl_coef=args.kl, micro_batch=args.micro_batch,
        seed=int(args.seed), init_ckpt=args.init_ckpt, out_dir=args.out,
        resume=False, bootstrap_pool=int(args.bootstrap_pool),
        bootstrap_keep=int(args.bootstrap_keep),
        bootstrap_epochs=int(args.bootstrap_epochs),
        register_seed_library=args.register_seed_library,
        register_traces=list(args.register_trace or []), model=args.model,
        token_budget=int(args.token_budget), save_adapters="never",
        replay=str(getattr(args, "replay", "routes") or "routes"),
        replay_page=int(getattr(args, "replay_page", 8)),
        replay_budget_cap=int(getattr(args, "replay_budget_cap", 8)),
        replay_max_reuse=int(getattr(args, "replay_max_reuse", 4)),
        replay_node_budget=int(getattr(args, "replay_node_budget", 20000)),
        replay_allow_cross_prefix=not bool(getattr(args, "replay_no_cross_prefix",
                                                   False)),
        intention=str(getattr(args, "intention", "off") or "off"),
        guided_slots=int(getattr(args, "guided_slots", 8)),
        relation_budget=int(getattr(args, "relation_budget", 3)),
        candidate_sets=int(getattr(args, "candidate_sets", 6)),
        fb_window=int(getattr(args, "fb_window", 4)),
        fb_prior=float(getattr(args, "fb_prior", 1.0)),
        subgroup_size=int(getattr(args, "subgroup_size", 2)),
        delta_min=float(getattr(args, "delta_min", 0.05)),
        evidence_pairs=int(getattr(args, "evidence_pairs", 8)),
        intention_epsilon=float(getattr(args, "intention_epsilon", 0.1)),
        denom_mode=str(getattr(args, "denom", "behaviour")),
        update_mode=str(getattr(args, "update_mode", "pg")),
        target_kl_per_token=float(getattr(args, "target_kl", 0.01)),
        max_shrinks=int(getattr(args, "max_shrinks", 2)),
        tau=(args.tau if args.tau is not None else None))
    with open(os.path.join(args.out, "record_config.json"), "w") as f:
        json.dump(cfg.__dict__, f, indent=1, default=str)
    print(f"[agent-v2] replay arm: {cfg.replay}", flush=True)
    if cfg.intention != "off":
        print(f"[agent-v2] intention arm: {cfg.intention} (B_h {cfg.relation_budget}, "
              f"|H_r| {cfg.candidate_sets}, H_fb {cfg.fb_window}, nu {cfg.fb_prior}, "
              f"K {cfg.subgroup_size}, guided cap {cfg.guided_slots})", flush=True)
    runner = AgentProposalV2Runner(policy, net, index, cfg)
    out = runner.run()
    offline = write_offline_pass(runner)
    runner.write_reports()
    recs = out.get("record_rounds") or []
    print(f"[agent-v2] done: B0={out.get('B0')} final={out.get('final_J')} "
          f"records={len(recs)} at rounds {recs} draws={out.get('draws')} "
          f"routes={out.get('routes')} offline_best={offline.get('observed_best')} "
          f"{out.get('wall_seconds')}s", flush=True)
    print(f"[agent-v2] 报告见 {os.path.join(args.out, 'report.md')}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--model", default="/home/kyle/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--init-ckpt", default="runs/lm_v2/sft.pt")
    ap.add_argument("--seed-lib", default="runs/full/seed_library.json")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--episodes-per-round", type=int, default=256)
    ap.add_argument("--group-size", type=int, default=32)
    ap.add_argument("--profile",
                    choices=("record_search", "agent_proposal", "agent_proposal_v2", ""),
                    default="",
                    help="record_search = the delivery-oriented loop: witness-pair "
                         "evidence, choosable judgement, delivery ledger")
    ap.add_argument("--plans-per-round", type=int, default=16)
    ap.add_argument("--register-seed-library", default="runs/full/seed_library.json")
    ap.add_argument("--register-trace", action="append", default=[],
                    help="JSON with actions+J to register as a round-zero witness "
                         "(replayed before it counts); repeatable")
    ap.add_argument("--slots", type=int, default=0,
                    help="agent_proposal: proposal slots per round (0 = --plans-per-round)")
    ap.add_argument("--segment-cap", type=int, default=12,
                    help="agent_proposal: candidate segments shown per pointer stage")
    ap.add_argument("--max-choices", type=int, default=32,
                    help="agent_proposal_v2: model choices per composition (navigation "
                         "counts)")
    ap.add_argument("--kl-mode", choices=("v1", "sample_corrected"), default="sample_corrected",
                    help="agent_proposal_v2: plan-level KL estimator")
    ap.add_argument("--max-segments", type=int, default=24,
                    help="agent_proposal: how many slices one composition may use")
    ap.add_argument("--tau", type=float, default=None,
                    help="scale of the bounded utility used for the judgement feedback")
    ap.add_argument("--replay", choices=("routes", "tree", "none"), default="routes",
                    help="agent_proposal_v2: which history a round consults. routes = "
                         "round-range catalogue and junction compose search; tree = "
                         "addressable prefix tree with model-chosen suffix reuse; none = "
                         "no history. Slots, mode choice, settlement and the update are "
                         "identical across arms")
    ap.add_argument("--replay-page", type=int, default=8,
                    help="tree: addresses shown per directory page")
    ap.add_argument("--replay-budget-cap", type=int, default=8,
                    help="tree: most records one query may return")
    ap.add_argument("--replay-max-reuse", type=int, default=4,
                    help="tree: reuse candidates executed per round")
    ap.add_argument("--replay-node-budget", type=int, default=20000,
                    help="tree: capacity; pruning never touches the incumbent path")
    ap.add_argument("--replay-no-cross-prefix", action="store_true",
                    help="tree: only a prefix's own recorded continuation may be reused")
    ap.add_argument("--intention", choices=("off", "on"), default="off",
                    help="agent_proposal_v2: off keeps the shipped single-channel loop; "
                         "on adds relation-level credit and a guided/open split of equal "
                         "size")
    ap.add_argument("--guided-slots", type=int, default=8,
                    help="cap on the guided channel; the other half is open")
    ap.add_argument("--relation-budget", type=int, default=3, help="B_h")
    ap.add_argument("--candidate-sets", type=int, default=6)
    ap.add_argument("--fb-window", type=int, default=4, help="H_fb")
    ap.add_argument("--fb-prior", type=float, default=1.0, help="nu")
    ap.add_argument("--subgroup-size", type=int, default=2, help="K")
    ap.add_argument("--delta-min", type=float, default=0.05)
    ap.add_argument("--evidence-pairs", type=int, default=8)
    ap.add_argument("--intention-epsilon", type=float, default=0.1)
    ap.add_argument("--denom", choices=("behaviour", "live"), default="behaviour",
                    help="PPO ratio denominator: the sampling law, or the same forward "
                         "pass (archived behaviour, ratio identically one)")
    ap.add_argument("--update-mode", choices=("pg", "ppo"), default="pg")
    ap.add_argument("--target-kl", type=float, default=0.01)
    ap.add_argument("--max-shrinks", type=int, default=2)
    ap.add_argument("--token-budget", type=int, default=2600)
    ap.add_argument("--save-adapters", choices=("never", "best", "always"), default="never",
                    help="write the 66 MB per-block LoRA adapters (default: never; nothing "
                         "in the report needs them)")
    ap.add_argument("--mode", choices=("proposal", "micro_full_schedule"),
                    default="proposal",
                    help="proposal = per-decision rollout loop; micro_full_schedule = "
                         "whole-schedule proposals with judgement lanes and block updates")
    ap.add_argument("--micro-rounds", type=int, default=48)
    ap.add_argument("--plans-per-micro", type=int, default=16)
    ap.add_argument("--guided-plans", type=int, default=8)
    ap.add_argument("--update-every", type=int, default=8)
    ap.add_argument("--publish-every", type=int, default=1,
                    help="publish feedback every N micro-rounds; the two arms of the "
                         "feedback-latency experiment differ only in this")
    ap.add_argument("--bootstrap-pool", type=int, default=0,
                    help="draw this many plans first and self-distil on the best "
                         "bootstrap-keep verified ones (0 = skip)")
    ap.add_argument("--bootstrap-keep", type=int, default=48)
    ap.add_argument("--bootstrap-epochs", type=int, default=3)
    ap.add_argument("--sft-lr", type=float, default=1e-4)
    ap.add_argument("--sft-only", action="store_true",
                    help="run the bootstrap SFT stage and stop")
    ap.add_argument("--sft-ckpt", default="", help="where to write/read the schedule SFT")
    ap.add_argument("--intent-mode", choices=("plan", "text"), default="plan")
    ap.add_argument("--intent-steps", type=int, default=8)
    ap.add_argument("--intents-per-group", type=int, default=8,
                    help="proposals sampled per group; each is executed "
                         "group_size // intents_per_group times")
    ap.add_argument("--intent-temperature", type=float, default=0.9)
    ap.add_argument("--intent-max-tokens", type=int, default=48)
    ap.add_argument("--rollout-batch", type=int, default=64)
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--explore-epsilon", type=float, default=0.10)
    ap.add_argument("--novel-weight", type=float, default=2.0)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl", type=float, default=0.02)
    ap.add_argument("--kl-max-rows", type=int, default=256)
    ap.add_argument("--grpo-epochs", type=int, default=1)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ratio-tol", type=float, default=0.05)
    ap.add_argument("--ratio-median-tol", type=float, default=0.02)
    ap.add_argument("--max-total-episodes", type=int, default=None)
    ap.add_argument("--max-sim-steps", type=int, default=None)
    ap.add_argument("--eval-k", type=int, default=0)
    ap.add_argument("--seed", default=None,
                    help="integer, or auto: draw from the OS and persist before the "
                         "first sampling")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-model", action="store_true",
                    help="CPU acceptance run: mechanics only, uniform stub policy")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.instance not in list_instances():
        print(f"[traj] unknown instance {args.instance}", file=sys.stderr)
        raise SystemExit(2)
    if args.profile == "agent_proposal_v2":
        # v2 never exports weights and never resumes onto a partially trained policy, and it
        # must not overwrite an existing result directory.  All three are refused before the
        # directory is created, the seed is written or the model is loaded.
        if bool(args.resume):
            print("[traj] agent_proposal_v2 does not resume: this run keeps no intermediate "
                  "adapter, so a restart cannot continue the same policy. Use a new --out.",
                  file=sys.stderr)
            raise SystemExit(2)
        if str(args.save_adapters).lower() != "never":
            print(f"[traj] agent_proposal_v2 writes no weights; --save-adapters "
                  f"{args.save_adapters!r} is refused.", file=sys.stderr)
            raise SystemExit(2)
        if os.path.isdir(args.out) and os.listdir(args.out):
            print(f"[traj] --out {args.out} is not empty; v2 refuses to overwrite committed "
                  f"results. Pass a new directory.", file=sys.stderr)
            raise SystemExit(2)

    auto_seed = args.seed is None or str(args.seed).lower() in ("auto", "-1")
    if auto_seed:
        args.seed = int.from_bytes(os.urandom(4), "little") % 100000
        print(f"[traj] drawn seed {args.seed} (replay with --seed {args.seed})",
              flush=True)
    else:
        args.seed = int(args.seed)
    os.makedirs(args.out, exist_ok=True)
    # Persist the seed before any sampling, so a crash cannot lose which stream was used.
    seed_file = os.path.join(args.out, "seed.json")
    if auto_seed or not os.path.exists(seed_file):
        with open(seed_file, "w") as f:
            json.dump({"seed": int(args.seed),
                       "source": ("os.urandom" if auto_seed else "cli"),
                       "drawn_at": time.time()}, f, indent=1)
    elif args.resume:
        with open(seed_file) as f:
            saved = json.load(f)
        if int(saved.get("seed", args.seed)) != int(args.seed):
            print(f"[traj] resuming with the persisted seed {saved.get('seed')}",
                  flush=True)
        args.seed = int(saved.get("seed", args.seed))

    lib = None
    if not args.no_model and os.path.exists(args.seed_lib):
        from rsi.library import TrajectoryLibrary
        lib = TrajectoryLibrary.load(args.seed_lib)
        print(f"[traj] seed library loaded: {len(getattr(lib, 'entries', []))} entries",
              flush=True)

    if args.no_model:
        from lab.trajectory_selftest_policy import StubPolicy
        policy = StubPolicy()
    else:
        from rsi.lora_lm import LoRAConfig, StepLoRAPolicy
        policy = StepLoRAPolicy(args.model, LoRAConfig(
            r=16, lr=args.lr, max_prompt_tokens=3072))
        policy.load(args.init_ckpt)
        policy.snapshot_reference()      # KL anchor = the post-SFT adapter
        print(f"[traj] loaded {args.init_ckpt} lora={policy.n_lora} "
              f"version={policy.version}", flush=True)

    if args.profile == "record_search":
        _run_record_search(args, policy)
        return

    if args.profile == "agent_proposal":
        _run_agent_proposal(args, policy)
        return

    if args.profile == "agent_proposal_v2":
        _run_agent_proposal_v2(args, policy)
        return

    if args.mode == "micro_full_schedule":
        _run_micro(args, policy)
        return

    cfg = TrajConfig(
        instance=args.instance, rounds=args.rounds,
        episodes_per_round=args.episodes_per_round, group_size=args.group_size,
        rollout_batch=args.rollout_batch, max_steps=args.max_steps,
        temperature=args.temperature, epsilon=args.explore_epsilon,
        novel_weight=args.novel_weight, clip=args.clip, kl_coef=args.kl,
        intent_mode=args.intent_mode, intent_steps=args.intent_steps,
        intents_per_group=args.intents_per_group,
        intent_temperature=args.intent_temperature,
        intent_max_tokens=args.intent_max_tokens,
        lr=args.lr, grpo_epochs=args.grpo_epochs, micro_batch=args.micro_batch,
        ratio_tol=args.ratio_tol,
        ratio_median_tol=args.ratio_median_tol, seed=args.seed,
        max_total_episodes=args.max_total_episodes,
        max_sim_steps=args.max_sim_steps, eval_k=args.eval_k,
        out_dir=args.out, resume=args.resume)

    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({k: getattr(cfg, k) for k in
                   ("instance", "rounds", "episodes_per_round", "group_size",
                    "rollout_batch", "max_steps", "temperature", "epsilon",
                    "novel_weight", "clip", "kl_coef", "intent_mode", "intent_steps", "intents_per_group",
                    "intent_temperature", "intent_max_tokens", "grpo_epochs",
                    "micro_batch", "ratio_tol", "ratio_median_tol", "seed", "max_total_episodes",
                    "max_sim_steps", "eval_k")}, f, indent=1)

    runner = TrajectoryRunner(policy, lib, cfg)
    if args.resume and runner.started_round:
        print(f"[traj] resuming after committed round {runner.started_round}",
              flush=True)
    result = runner.run()
    result["instance"] = args.instance
    with open(os.path.join(args.out, "rounds.json"), "w") as f:
        json.dump(result, f, indent=1, default=float)
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write(trajectory_report(result))
    print(f"[traj] done: incumbent {result['incumbent']} "
          f"graph {result['graph']}", flush=True)


if __name__ == "__main__":
    main()
