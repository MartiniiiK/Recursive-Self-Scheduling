"""Run one RSS experiment: the recursive self-scheduling loop on one instance.

Everything the loop needs is here and nothing else: the instance is read from ``env/PNfiles``,
the policy is the local instruction model with a LoRA delta, and the run writes one directory
of auditable artefacts.

Three supported ways to start:

* from a trained adapter      ``--init-ckpt weights/sft/adapter.pt``
* from the base model         omit ``--init-ckpt`` (zero LoRA, anchor = base model)
* on CPU, no model at all     ``--no-model`` (scripted policy; mechanics and reporting only)

    python rss/cli/run_rss.py --instance Chen2011Big_11112 \\
        --init-ckpt weights/sft/adapter.pt --out runs/rss_run01

The output directory must not exist or must be empty: a run is never appended to another.
The final adapter is saved only when requested.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import rss # noqa: E402,F401  (must precede torch; preloads the conda libstdc++)


def build_policy(args, *, load_initial: bool = True):
    if args.no_model:
        from rss.policy.scripted import ScriptedPolicy
        print("[rss] no model: scripted policy, mechanics only", flush=True)
        return ScriptedPolicy(seed=int(args.seed or 0))
    from rss.policy.llm import LoRAConfig, StepLoRAPolicy
    policy = StepLoRAPolicy(args.model, LoRAConfig(r=16, lr=args.lr,
                                                   max_prompt_tokens=3072))
    if load_initial and args.init_ckpt:
        policy.load(args.init_ckpt)
        print(f"[rss] adapter {args.init_ckpt} lora={policy.n_lora} "
              f"version={policy.version}", flush=True)
    elif load_initial:
        print("[rss] no adapter checkpoint: starting from the base model with a "
              "zero-initialised LoRA delta",
              flush=True)
    # Startup self-distillation replaces this initial reference after SFT.
    policy.snapshot_reference()
    return policy


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="Chen2011Big_11112")
    ap.add_argument("--search-policy", choices=("evolve", "dispatch", "legacy"), default="legacy",
                    help="evolve: diversify complete schedules using timed PN feedback and "
                         "self-generated experience; dispatch and legacy reproduce older runs")
    ap.add_argument("--index-cap", type=int, default=2_000_000,
                    help="marking-graph enumeration cap; the shielding guarantee "
                         "is void when the enumeration is truncated")
    ap.add_argument("--anchor-mode", default="both",
                    choices=["off", "rules", "incumbent", "both"],
                    help="enable ordinary anchored suffix edits (default: both). "
                         "rules and incumbent are aliases for both in V2. "
                         "--parent-mode selects the parent. --own-fork-slots is independent")
    ap.add_argument("--anchor-slots", type=int, default=10,
                    help="initial slot allocation for ordinary anchored edits at scored "
                         "positions. 0 disables ordinary anchored edits")
    ap.add_argument("--anchor-cuts", default="0.5",
                    help="comma-separated cut fractions of the anchor length; used only "
                         "when --meta off (the position scorer replaces it)")
    ap.add_argument("--edit-window", type=int, default=8,
                    help="anchored edit size: 0 rewrites the whole remaining tail, >0 "
                         "generates this many firings and keeps the incumbent's "
                         "continuation after them")
    ap.add_argument("--compose-slots", type=int, default=3,
                    help="slots that build a schedule from recorded segments")
    ap.add_argument("--recombine", choices=("off", "llm", "random"), default="llm",
                    help="the segment channel. off: recorded-segment compose; llm: join "
                         "two recorded routes at a mid-schedule junction the model picks, "
                         "and train the menu choices; random: the same menus picked "
                         "uniformly, which is the control for what the choices are worth")
    ap.add_argument("--pivot-fraction", type=float, default=0.25,
                    help="a junction must be at least this fraction of the horizon from "
                         "either end, so a recombination spans several resource cycles")
    ap.add_argument("--parent-mode", choices=("incumbent", "stratified", "mixed"),
                    default="mixed",
                    help="which schedule the edits rewrite: the record, a route sampled "
                         "by J rank, or a mix of both (dense advantage and the record "
                         "still gets edited)")
    ap.add_argument("--parent-rank-hi", type=int, default=30,
                    help="with a sampled parent, draw it from J ranks 1..this (rank 0 is "
                         "the record and is excluded)")
    ap.add_argument("--parent-record-frac", type=float, default=0.25,
                    help="with --parent-mode mixed, the fraction of anchored slots that "
                         "edit the record instead of a sampled parent")
    ap.add_argument("--kl-ref", choices=("record", "sft"), default="record",
                    help="KL anchor: the last policy that produced a record, or the "
                         "post-SFT snapshot")
    ap.add_argument("--sat-rounds", type=int, default=10,
                    help="rounds without beating the parent before a channel is declared "
                         "saturated and its slots are reassigned")
    ap.add_argument("--live-plot", choices=("on", "off"), default="on",
                    help="rewrite live.png after every round")
    ap.add_argument("--replay-slots", type=int, default=3,
                    help="candidate reuses executed per round, charged against the budget")
    ap.add_argument("--prefix-rollouts", type=int, default=0,
                    help="additional CPU suffix probes per round from the verified record "
                         "(0 disables; at most one candidate enters settlement)")
    ap.add_argument("--own-fork-slots", type=int, default=0,
                    help="reserve an even number of the existing generation slots to test a "
                         "fork from earlier exact RSS proposals with and without its evidence")
    ap.add_argument("--replay-distill", choices=("on", "off"), default="off",
                    help="learn from independently verified pairs of edits after the online update")
    ap.add_argument("--replay-distill-from", default="",
                    help="import verified edit pairs from an earlier record.sqlite and enable "
                         "replay distillation")
    ap.add_argument("--save-final-adapter", action="store_true",
                    help="write final_adapter.pt in the output directory for separate evaluation")
    ap.add_argument("--meta", choices=("on", "off"), default="on",
                    help="on: position bandit + edit memory + budget adaptation")
    ap.add_argument("--seed-rules", choices=("on", "off"), default="on",
                    help="on: register the reference dispatching rules as verified routes "
                         "and start from the best (LPT on these instances)")
    ap.add_argument("--fail-scale", type=float, default=0.25,
                    help="accepted for old configurations; groups with no improvements "
                         "now get zero advantage")
    ap.add_argument("--mask-mode", choices=("physical", "abstract"), default="physical",
                    help="physical: mask every decoding step against the full marking, so "
                         "a sampled plan is executable as written; abstract: the old "
                         "job-flow projection (kept for archived runs)")
    ap.add_argument("--index-mode", choices=("forward", "live", "none"),
                    default="forward",
                    help="forward: enumerate from the start and keep edges as "
                         "well (needs memory proportional to the whole graph). "
                         "live: enumerate backwards from the goal and keep only "
                         "the live set, one byte per place. "
                         "none: do not compile the state graph at all; decode "
                         "follows the plan on the simulator and every published "
                         "route is still verified by exact replay")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", default="auto",
                    help="integer, or auto: drawn from the OS and persisted before the "
                         "first sampling")
    ap.add_argument("--model", default=(os.environ.get("RSS_MODEL")
                                        or "Qwen/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--init-ckpt",
                    help="starting LoRA checkpoint (defaults to weights/sft/adapter.pt if present)")
    ap.add_argument("--rounds", type=int, help="target round count, default 48 for a new run")
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--publish-every", type=int, default=1)
    ap.add_argument("--update-every", type=int, default=1,
                    help="rounds per online gradient step; 0 freezes online weights")
    ap.add_argument("--report-every", type=int, default=8,
                    help="rounds per report rebuild; the report scans every committed row")
    ap.add_argument("--checkpoint-every", type=int,
                    help="save a resumable snapshot every N rounds, 0 disables (default)")
    ap.add_argument("--resume-from", type=Path,
                    help="continue a trusted round checkpoint in a new --out directory")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl", type=float, default=0.02)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl-mode", choices=("v1", "sample_corrected", "on_policy"),
                    default="on_policy",
                    help="on_policy: sampled token KL with a score-function gradient")
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--sample-batch", type=int, default=4,
                    help="maximum inference batch for schedule generation and scoring; "
                         "retry smaller batches on CUDA OOM")
    ap.add_argument("--token-budget", type=int, default=2600)
    ap.add_argument("--segment-cap", type=int, default=8)
    ap.add_argument("--max-segments", type=int, default=24)
    ap.add_argument("--max-choices", type=int, default=32)
    ap.add_argument("--bootstrap-pool", type=int, default=-1,
                    help="plans sampled at round zero (default 384 for real-model evolve/legacy, 0 otherwise)")
    from rss.evolve.ablations import ARMS
    ap.add_argument("--ablation", choices=ARMS, default=None,
                    help="evolve variant (default rss). Use tools/run_ablations.py for paired runs.")
    ap.add_argument("--bootstrap-keep", type=int, default=48)
    ap.add_argument("--bootstrap-fraction", type=float, default=0.5,
                    help="fraction of distinct admissible orders kept by the "
                         "bootstrap SFT; 1.0 keeps every distinct order")
    ap.add_argument("--bootstrap-epochs", type=int, default=None,
                    help="startup SFT epochs (paired runs 5, no_sd 0)")
    ap.add_argument("--bootstrap-rules", choices=("on", "off"), default="on",
                    help="legacy only: add the reference rules' firing sequences to the bootstrap "
                         "SFT targets, so the policy can write a near-LPT suffix")
    ap.add_argument("--bootstrap-rules-weight", type=int, default=8,
                    help="how many times each rule target is repeated in the SFT set")
    ap.add_argument("--save-bootstrap", default="",
                    help="write the adapter produced by the bootstrap SFT here, "
                         "so several instances can be chained into one starting "
                         "adapter")
    ap.add_argument("--register-seed-library", default="")
    ap.add_argument("--no-model", action="store_true",
                    help="CPU only: scripted policy, no weights, mechanics and reporting")
    # ---- ablation: which history the round consults before proposing
    ap.add_argument("--replay", choices=("routes", "tree", "none"), default="routes",
                    help="routes: round-range catalogue and junction compose search "
                         "(the shipped arm); tree: addressable prefix tree with "
                         "model-chosen suffix reuse; none: consult no history. "
                         "Everything else -- slots, mode choice, settle, update -- is "
                         "identical across arms, so a difference is attributable to "
                         "the retrieval mechanism")
    ap.add_argument("--replay-page", type=int, default=8,
                    help="tree: addresses shown per directory page")
    ap.add_argument("--replay-budget-cap", type=int, default=8,
                    help="tree: most records one query may return")
    ap.add_argument("--replay-max-reuse", type=int, default=4,
                    help="tree: reuse candidates executed per round")
    ap.add_argument("--replay-node-budget", type=int, default=20000,
                    help="tree: capacity; pruning never touches the incumbent path")
    ap.add_argument("--replay-no-cross-prefix", action="store_true",
                    help="tree: refuse reuse between different prefixes, so only a "
                         "prefix's own recorded continuation may be reused")
    # ---- ablation: does the intention mechanism change the loop
    ap.add_argument("--intention", choices=("off", "on"), default="off",
                    help="off: the shipped single-channel loop, byte-for-byte; on: "
                         "relation-level credit with a guided and an open proposal "
                         "channel of equal size")
    ap.add_argument("--guided-slots", type=int, default=8,
                    help="cap on the guided channel; the other half of the generated "
                         "proposals is open, so the two maxima are comparable")
    ap.add_argument("--relation-budget", type=int, default=3, help="B_h")
    ap.add_argument("--candidate-sets", type=int, default=6, help="|H_r| before abstain")
    ap.add_argument("--fb-window", type=int, default=4,
                    help="H_fb, from runs/intention/noise.json")
    ap.add_argument("--fb-prior", type=float, default=1.0, help="nu, same source")
    ap.add_argument("--subgroup-size", type=int, default=2, help="K, same source")
    ap.add_argument("--delta-min", type=float, default=0.05,
                    help="evidence threshold for comparing two executions, in units of "
                         "sum(op_time)")
    ap.add_argument("--evidence-pairs", type=int, default=8,
                    help="execution pairs compared per round when building candidates")
    ap.add_argument("--intention-epsilon", type=float, default=0.1,
                    help="the paper's epsilon mixture in pi_r")
    ap.add_argument("--denom", choices=("behaviour", "live"), default="behaviour",
                    help="what the PPO ratio divides by: the sampling law (behaviour) "
                         "or the same forward pass (live, the archived behaviour, where "
                         "the ratio was identically one)")
    ap.add_argument("--update-mode", choices=("pg", "ppo"), default="pg",
                    help="pg: one on-policy gradient at the behaviour policy with a "
                         "post-step forward-KL acceptance gate (production path); "
                         "ppo: the archived clipped objective, for reproduction")
    ap.add_argument("--target-kl", type=float, default=0.01,
                    help="per-token forward KL budget for accepting a step")
    ap.add_argument("--max-shrinks", type=int, default=2,
                    help="how many times a rejected step may be retried at half the lr")
    args = ap.parse_args()
    from rss.evolve.checkpoint import (checkpoint_manifest, copy_checkpoint_output,
                                        restore_training, write_checkpoint)

    resume = checkpoint_manifest(args.resume_from) if args.resume_from else None
    if resume:
        saved = resume["config"]
        saved_arm = saved.get("ablation", "rss")
        if args.ablation and args.ablation != saved_arm:
            ap.error("cannot switch ablations when resuming")
        args.ablation = saved_arm
        if saved.get("search_policy") == "evolve":
            from rss.evolve.turn_objective import PROTOCOL
            if saved.get("turn_protocol") != PROTOCOL:
                ap.error(f"this checkpoint uses a different Turn objective; start a new {PROTOCOL} run")
            if args.rounds is not None and args.rounds != saved["rounds"]:
                ap.error("a Turn run must resume with its original horizon")
        args.instance, args.model, args.seed = saved["instance"], saved["model"], saved["seed"]
        args.search_policy = saved.get("search_policy", "legacy")
        args.no_model, args.index_mode, args.index_cap = (resume["no_model"], resume["index_mode"],
                                                         resume["index_cap"])
    paired = args.ablation is not None
    args.ablation = args.ablation or "rss"
    if args.bootstrap_epochs is None:
        args.bootstrap_epochs = 0 if args.ablation == "no_sd" else (5 if paired else 3)
    if paired and not resume:
        if args.search_policy != "evolve" or args.update_every != 1 or args.update_mode != "pg":
            ap.error("paired experiments require evolve with default per-round updates")
        if args.bootstrap_epochs != (0 if args.ablation == "no_sd" else 5):
            ap.error("paired startup uses 5 epochs, except no_sd (0)")
        if args.ablation == "grpo" and (args.slots % 2 or args.denom != "behaviour"):
            ap.error("grpo requires an even number of slots and behaviour probabilities")
    if args.rounds is None:
        args.rounds = resume["config"]["rounds"] if resume else 48
    interval = args.checkpoint_every
    if interval is None:
        interval = resume["interval"] if resume else 0
    if args.rounds < 1 or interval < 0:
        ap.error("--rounds must be positive and --checkpoint-every non-negative")
    if resume and args.rounds <= resume["round"]:
        ap.error("--rounds must be later than the saved round")
    if args.search_policy == "evolve":
        if args.init_ckpt:
            ap.error("evolve starts from the base policy; use --resume-from to continue "
                     "this run's learned weights")
        args.init_ckpt = ""
    elif args.init_ckpt is None:
        default_ckpt = Path("weights/sft/adapter.pt")
        args.init_ckpt = str(default_ckpt) if default_ckpt.is_file() else ""
    if not resume and not args.no_model and args.init_ckpt and not Path(args.init_ckpt).is_file():
        ap.error(f"--init-ckpt is not a file: {args.init_ckpt}")
    if args.sample_batch < 1:
        ap.error("--sample-batch must be positive")
    if args.update_every < 0:
        ap.error("--update-every must be non-negative")
    if args.save_final_adapter and args.no_model:
        ap.error("--save-final-adapter requires an LLM policy")
    if args.search_policy != "legacy" and args.register_seed_library:
        ap.error("self-generated search builds experience in this run; omit --register-seed-library")

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"[rss] refusing to write into a non-empty directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    auto = str(args.seed).lower() in ("auto", "-1", "none")
    args.seed = (int.from_bytes(os.urandom(4), "little") % 100000) if auto else int(args.seed)
    import torch
    torch.manual_seed(args.seed)
    if not args.no_model and not torch.cuda.is_available():
        ap.error("the Qwen policy requires CUDA; use --no-model for CPU checks")
    print(f"[rss] seed {args.seed}{' (drawn from the OS)' if auto else ''}", flush=True)

    from rss.evolve.runner import (AgentProposalV2Config, AgentProposalV2Runner,
                                    write_offline_pass)
    from rss.core.full_schedule import Net, build_index, build_live_index

    net = Net.read(args.instance)
    if resume and net.fingerprint != resume["fingerprint"]:
        ap.error("the simulator instance does not match the saved checkpoint")
    if args.index_mode == "live":
        index = build_live_index(net, cap=int(args.index_cap))
    elif args.index_mode == "none":
        index = None
    else:
        index = build_index(net, cap=int(args.index_cap))
    if index is None:
        print(f"[rss] {args.instance}: H={net.H} transitions={net.n_t} "
              f"markings=not compiled (index-mode none)", flush=True)
    else:
        print(f"[rss] {args.instance}: H={net.H} transitions={net.n_t} "
              f"markings={index.stats['markings']} live={index.stats['live']}",
              flush=True)

    if int(args.bootstrap_pool) < 0:
        args.bootstrap_pool = 0 if args.no_model or args.search_policy == "dispatch" else 384
    cfg = AgentProposalV2Config(
        instance=args.instance, rounds=int(args.rounds), slots=int(args.slots),
        search_policy=args.search_policy,
        ablation=args.ablation, trajectory_reuse=args.ablation != "no_replay",
        plans_per_round=int(args.slots), publish_every=int(args.publish_every),
        update_every=int(args.update_every), report_every=int(args.report_every),
        temperature=float(args.temperature),
        lr=float(args.lr), clip=float(args.clip), kl_coef=float(args.kl),
        kl_mode=args.kl_mode, micro_batch=int(args.micro_batch), sample_batch=int(args.sample_batch),
        token_budget=int(args.token_budget), segment_cap=int(args.segment_cap),
        max_segments=int(args.max_segments), max_choices=int(args.max_choices),
        seed=int(args.seed), init_ckpt=str(args.init_ckpt), out_dir=str(out), resume=False,
        bootstrap_pool=int(args.bootstrap_pool),
        bootstrap_keep=int(args.bootstrap_keep),
        bootstrap_epochs=int(args.bootstrap_epochs),
        bootstrap_rules=(str(args.bootstrap_rules) == "on"),
        bootstrap_rules_weight=int(args.bootstrap_rules_weight),
        bootstrap_fraction=float(args.bootstrap_fraction),
        save_bootstrap=str(args.save_bootstrap),
        anchor_mode=str(args.anchor_mode),
        anchor_slots=int(args.anchor_slots),
        anchor_cuts=str(args.anchor_cuts),
        compose_slots=int(args.compose_slots),
        recombine=str(args.recombine),
        pivot_fraction=float(args.pivot_fraction),
        parent_mode=str(args.parent_mode),
        parent_rank_hi=int(args.parent_rank_hi),
        parent_record_frac=float(args.parent_record_frac),
        kl_ref=str(args.kl_ref),
        sat_rounds=int(args.sat_rounds),
        live_plot=(str(args.live_plot) == "on"),
        replay_slots=int(args.replay_slots),
        edit_window=int(args.edit_window),
        prefix_rollouts=int(args.prefix_rollouts),
        own_fork_slots=int(args.own_fork_slots),
        replay_distill=(args.replay_distill == "on"),
        replay_distill_from=args.replay_distill_from,
        seed_rules=(str(args.seed_rules) == "on"),
        meta=str(args.meta),
        fail_scale=float(args.fail_scale),
        mask_mode=str(args.mask_mode),
        register_seed_library=str(args.register_seed_library),
        model=args.model, save_adapters="never",
        replay=str(args.replay), replay_page=int(args.replay_page),
        replay_budget_cap=int(args.replay_budget_cap),
        replay_max_reuse=int(args.replay_max_reuse),
        replay_node_budget=int(args.replay_node_budget),
        replay_allow_cross_prefix=not bool(args.replay_no_cross_prefix),
        intention=str(args.intention), guided_slots=int(args.guided_slots),
        relation_budget=int(args.relation_budget),
        candidate_sets=int(args.candidate_sets), fb_window=int(args.fb_window),
        fb_prior=float(args.fb_prior), subgroup_size=int(args.subgroup_size),
        delta_min=float(args.delta_min), evidence_pairs=int(args.evidence_pairs),
        intention_epsilon=float(args.intention_epsilon),
        denom_mode=str(args.denom), update_mode="grpo" if args.ablation == "grpo" else str(args.update_mode),
        target_kl_per_token=float(args.target_kl),
        max_shrinks=int(args.max_shrinks))
    if resume:
        cfg = AgentProposalV2Config(**dict(resume["config"], rounds=args.rounds,
                                             resume=True, out_dir=str(out)))
        copy_checkpoint_output(args.resume_from, out)
    with open(out / "record_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg.__dict__, f, indent=1, default=str)
    print(f"[rss] search policy: {cfg.search_policy}", flush=True)
    if cfg.search_policy == "evolve" and not cfg.trajectory_reuse:
        print("[rss] trajectory reuse off: independent initial-state proposals", flush=True)
    elif cfg.search_policy == "evolve":
        print("[rss] replay: own verified prefixes, same-state continuations and "
              "resource decision evidence in each round", flush=True)
    else:
        print(f"[rss] replay arm: {cfg.replay}"
              + (f" (page {cfg.replay_page}, budget cap {cfg.replay_budget_cap}, "
                 f"max reuse {cfg.replay_max_reuse}, cross-prefix "
                 f"{cfg.replay_allow_cross_prefix})"
                 if cfg.replay == "tree" else ""), flush=True)
    print(f"[rss] intention arm: {cfg.intention}"
          + (f" (B_h {cfg.relation_budget}, |H_r| {cfg.candidate_sets}, "
             f"H_fb {cfg.fb_window}, nu {cfg.fb_prior}, K {cfg.subgroup_size}, "
             f"guided cap {cfg.guided_slots})"
             if cfg.intention == "on" else ""), flush=True)

    t0 = time.time()
    runner = AgentProposalV2Runner(build_policy(args, load_initial=not resume), net, index, cfg)
    if resume:
        restore_training(runner, args.resume_from)

    def checkpoint(runner, r):
        if r % interval == 0 or r == cfg.rounds:
            path = write_checkpoint(runner, r, index_mode=args.index_mode,
                                    index_cap=args.index_cap, no_model=args.no_model,
                                    interval=interval)
            print(f"[rss] checkpoint: {path}", flush=True)

    runner.run(checkpoint=checkpoint if interval else None, state_loaded=bool(resume))
    if args.save_final_adapter:
        final_adapter = out / "final_adapter.pt"
        runner.policy.save(str(final_adapter), extra={"seed": cfg.seed,
                                                      "instance": cfg.instance})
    offline = write_offline_pass(runner)
    runner.write_reports(posthoc=True)
    seconds = time.time() - t0

    weights = [str(p) for p in out.rglob("*")
               if p.suffix in (".pt", ".pth", ".bin", ".safetensors")]
    summary = runner.summary()
    runner.store.con.execute("pragma wal_checkpoint(TRUNCATE)").fetchone()
    runner.store.con.close()
    print(f"[rss] done: B0={summary.get('B0')} final={summary.get('final_J')} "
          f"offline_best={offline.get('observed_best')} weight_files={len(weights)} "
          f"{seconds:.0f}s", flush=True)
    print(f"[rss] report: {out / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
