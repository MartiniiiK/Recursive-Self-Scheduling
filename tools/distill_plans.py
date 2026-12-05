#!/usr/bin/env python3
"""Stage 1 of RSS: trajectory-level self-distillation, as a managed pipeline.

The paper (Sec. 3.1, ``latex/content/3_background.tex``) defines the stage in four
steps: sample plans from the *current* LLM, execute them through the deterministic
shielded decoder, keep only the verified ones, rank by makespan, and fine-tune on
the best ``K`` per instance.  This tool runs exactly that, from the base model, and
writes every artefact into one managed directory so a distillation is a first-class
object rather than a pile of files under ``runs/``::

    distill/<stamp>/
        config.json          the exact command-line configuration
        prompts/<inst>.txt   the rendered prompt (system + user) for that instance
        pools/<inst>.jsonl   every draw: plan, makespan, outcome, repairs
        dataset.jsonl        the verified examples actually trained on
        base_eval.json       base-model draw statistics, the "before" measurement
        train_log.jsonl      one record per instance-block per epoch
        sft.pt               the distilled adapter (the artefact everything uses)
        eval.json            post-distillation draws, the "after" measurement
        manifest.json        sizes, timings, hashes, and the validity accounting

Stages are separate so a crash or an interruption never costs the earlier work:
``--stage pool`` only samples, ``--stage train`` only fine-tunes from the pools on
disk.  ``--stage all`` runs them in order and skips any stage whose output exists.

Design rules taken from the paper and enforced here:

* the training target is the **realised linearisation** returned by the decoder,
  not the raw sampled order, so the round trip closes with zero reordering;
* a draw is usable only if it completes, needs no inserted transition
  (``repairs == 0``), and reproduces its makespan on a second decode;
* the dataset is a set of (instance, plan) pairs over *all* instances, so the
  result is **one shared distilled model**, not one clone per instance;
* the base-model measurements and the post-distillation measurements use the same
  prompt, temperature and draw budget, so the before/after comparison is paired.

Usage::

    python tools/distill_plans.py --stage all --draws 512 --keep 48 --epochs 3
    python tools/distill_plans.py --stage train --stamp d001     # resume

"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ``lab`` must be imported before torch: see lab/__init__.py.
import lab  # noqa: F401,E402

import numpy as np  # noqa: E402

#: The 20 instances the paper reports on.  Distillation is restricted to exactly
#: this list so the distilled adapter is matched to the evaluation set; the spec
#: knows 49 instances, including generated ones and four whose marking graphs are
#: too large to index in the default budget.
PAPER_INSTANCES = [
    "new4x3_1111", "new4x3_2111", "new4x3_2211", "new4x3_2221", "new4x3_2222",
    "xiong98_1111", "xiong98_1212", "xiong98_2121", "xiong98_2222",
    "ChenFig5_11", "ChenFig5_22", "ChenFig5_33", "ChenFig5_44", "ChenFig5_55",
    "ChenFig6_111", "ChenFig6_222", "ChenFig6_333", "ChenFig6_444",
    "Chen2011Big_11112", "Chen2011Big_22222",
]

SYSTEM_PROMPT = (
    "You schedule jobs on a timed Petri net.\n"
    "Propose a complete firing order that aims to minimize makespan. Use only the "
    "supplied transition labels. Follow the job-flow constraints and do not add "
    "explanatory text to the firing sequence."
)


# --------------------------------------------------------------------- prompts
def describe_instance(net) -> str:
    """One-paragraph description of the instance, as the user prompt expects."""
    w = float(np.sum(net.op_time[net.job_places])) if net.job_places else 0.0
    return (f"timed Petri net {net.name} with {net.n_p} places and {net.n_t} "
            f"transitions; {net.n_lots} lots, {net.n_resources} resources; "
            f"total processing time {w:g}; {net.H} firings required.")


def render_catalog(net) -> str:
    """Transition catalogue: label, what it consumes, what it produces."""
    lines = []
    for t in range(net.n_t):
        consumed = [p for p in range(net.n_p) if net.minus[p, t]]
        produced = [p for p in range(net.n_p) if net.plus[p, t]]
        jp = produced[0] if produced else None
        op = float(net.op_time[jp]) if jp is not None else 0.0
        lines.append(f"c{t}: consumes places {consumed}, produces place "
                     f"{produced}, operation time {op:g}")
    return "\n".join(lines)


def build_prompt(net) -> list:
    user = (f"Scheduling instance:\n{describe_instance(net)}\n\n"
            f"Transition catalog:\n{render_catalog(net)}\n\n"
            f"Required number of firings:\n{net.H}\n\n"
            f"Generate exactly {net.H} transition labels in the proposed firing "
            f"order.")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def allowed_fn(net):
    """Job-flow legality of the next transition given the emitted prefix."""
    from lab.full_schedule import abstract_enabled, abstract_fire, job_marking

    def allowed(prefix):
        jm = job_marking(net, net.start)
        for t in prefix:
            jm = abstract_fire(net, jm, int(t))
        return [int(x) for x in np.nonzero(abstract_enabled(net, jm))[0]]

    return allowed



# ------------------------------------------------------------------- selection
def select_diverse(examples, keep: int, prefix: int = 4, per_prefix: int = 2,
                   slack: float = 0.15):
    """Keep the best verified plans, but not ``keep`` near-copies of one plan.

    Ranking purely by makespan concentrates the dataset on the few best plans,
    which in these instances tend to share a long prefix: the SFT target then
    teaches one linearisation over and over and leaves the rest of the
    ordering space unseen.  This picks greedily in ascending makespan while
    capping how many plans may share the first ``prefix`` firings, and it drops
    exact duplicates of the realised plan.
    """
    if not examples:
        return []
    best = min(e.J for e in examples)
    limit = best * (1.0 + float(slack))
    seen, per, out = set(), {}, []
    for e in sorted(examples, key=lambda x: x.J):
        if e.J > limit:
            break
        key = tuple(e.plan)
        if key in seen:
            continue
        head = key[:int(prefix)]
        if per.get(head, 0) >= int(per_prefix):
            continue
        seen.add(key)
        per[head] = per.get(head, 0) + 1
        out.append(e)
        if len(out) >= int(keep):
            break
    if len(out) < int(keep):                       # fill from the slack-free tail
        for e in sorted(examples, key=lambda x: x.J):
            key = tuple(e.plan)
            if key in seen:
                continue
            seen.add(key)
            out.append(e)
            if len(out) >= int(keep):
                break
    return out


def select_half(examples, cap: int = 0):
    """Deduplicate the verified plans, then keep the faster half of them.

    The purpose of this stage is to give the model a basic scheduling intuition, so
    what it needs is a set of *different* good orders rather than many copies of the
    best one.  Plans are first reduced to distinct realised sequences, keeping the
    best makespan seen for each, and the faster half of that distinct set is used
    for training.  ``cap`` optionally limits how many one instance may contribute.
    """
    best = {}
    for e in examples:
        key = tuple(e.plan)
        cur = best.get(key)
        if cur is None or e.J < cur.J:
            best[key] = e
    uniq = sorted(best.values(), key=lambda x: x.J)
    if not uniq:
        return []
    keep = max(1, (len(uniq) + 1) // 2)
    out = uniq[:keep]
    return out[:int(cap)] if cap else out


# ---------------------------------------------------------------------- stages
def stage_pool(args, stamp_dir: Path, policy) -> dict:
    """Draw plans for every instance and store them verbatim."""
    from lab.full_schedule import Net, build_index
    from lab.schedule_sft import bootstrap_pool

    pools = stamp_dir / "pools"
    prompts = stamp_dir / "prompts"
    pools.mkdir(parents=True, exist_ok=True)
    prompts.mkdir(parents=True, exist_ok=True)
    base, skipped = {}, {}
    for inst in args.instances:
        out = pools / f"{inst}.jsonl"
        try:
            net = Net.read(inst)
            index = build_index(net, cap=args.index_cap)
        except Exception as exc:                 # StructureError, cap, or net bug
            skipped[inst] = f"{type(exc).__name__}: {exc}"
            print(f"[pool] {inst}: skipped -- {type(exc).__name__}: {exc}",
                  flush=True)
            continue
        msgs = build_prompt(net)
        prompt_ids = policy.encode_schedule_prompt(msgs)
        (prompts / f"{inst}.txt").write_text(
            "\n\n".join(m["role"].upper() + ":\n" + m["content"] for m in msgs),
            encoding="utf-8")
        if out.exists() and not args.force:
            pool = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
            print(f"[pool] {inst}: reuse {len(pool)} draws", flush=True)
        else:
            t0 = time.time()
            pool = bootstrap_pool(policy, net, index, prompt_ids, args.draws,
                                  allowed_fn(net), temperature=args.temperature,
                                  batch_size=args.batch)
            out.write_text("\n".join(json.dumps(p) for p in pool) + "\n",
                           encoding="utf-8")
            print(f"[pool] {inst}: {len(pool)} draws in {time.time()-t0:.1f}s",
                  flush=True)
        js = [p["J"] for p in pool
              if p.get("outcome") == "completed" and p.get("J") is not None]
        clean = [p for p in pool
                 if p.get("outcome") == "completed" and not int(p.get("repairs", 0))
                 and p.get("J") is not None]
        base[inst] = {"draws": len(pool), "completed": len(js),
                      "clean": len(clean),
                      "valid_rate": round(len(js) / max(1, len(pool)), 4),
                      "J_best": (min(js) if js else None),
                      "J_median": (float(np.median(js)) if js else None),
                      "J_mean": (float(np.mean(js)) if js else None),
                      "H": int(net.H)}
        print(f"[pool] {inst}: completed {len(js)}/{len(pool)} clean {len(clean)} "
              f"J_best {base[inst]['J_best']} J_med {base[inst]['J_median']}",
              flush=True)
    (stamp_dir / "base_eval.json").write_text(json.dumps(base, indent=1))
    if skipped:
        (stamp_dir / "skipped.json").write_text(json.dumps(skipped, indent=1))
    return base


def stage_dataset(args, stamp_dir: Path) -> dict:
    """Turn every pool into verified examples, keeping the best K per instance."""
    from lab.full_schedule import Net, build_index
    from lab.schedule_sft import build_schedule_sft_examples

    pools = pool_root(args)
    rows, summary = [], {}
    for inst in args.instances:
        p = pools / f"{inst}.jsonl"
        if not p.exists():
            print(f"[data] {inst}: no pool, skipped", flush=True)
            continue
        pool = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        try:
            net = Net.read(inst)
            index = build_index(net, cap=args.index_cap)
        except Exception as exc:
            print(f"[data] {inst}: skipped -- {exc}", flush=True)
            continue
        ex = build_schedule_sft_examples(pool, net, index,
                                         keep_best=10 ** 6, max_repairs=0)
        if args.select == "div":
            ex = select_diverse(ex, args.keep, prefix=args.div_prefix,
                                per_prefix=args.div_per_prefix,
                                slack=args.div_slack)
        elif args.select == "half":
            ex = select_half(ex, cap=args.keep_cap)
        else:
            ex = ex[:args.keep]
        for e in ex:
            rows.append({"instance": inst, "plan": [int(x) for x in e.plan],
                         "J": float(e.J), "prompt_ids": e.prompt_ids,
                         "label_ids": e.label_ids})
        summary[inst] = {"pool": len(pool), "kept": len(ex),
                         "J_best": min((e.J for e in ex), default=None),
                         "J_kept_median": (float(np.median([e.J for e in ex]))
                                           if ex else None)}
        print(f"[data] {inst}: kept {len(ex)} of {len(pool)}", flush=True)
    (stamp_dir / "dataset.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (stamp_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def stage_train(args, stamp_dir: Path, policy) -> dict:
    """Fine-tune the adapter on the dataset, one instance-block at a time."""
    from lab.full_schedule import Net
    from lab.schedule_sft import Example, train_examples

    path = stamp_dir / "dataset.jsonl"
    if not path.exists():
        raise SystemExit("no dataset.jsonl; run --stage dataset first")
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    by_inst = {}
    for r in rows:
        by_inst.setdefault(r["instance"], []).append(
            Example(prompt_ids=r["prompt_ids"], label_ids=r["label_ids"],
                    plan=r["plan"], J=r["J"], source="self"))
    labels, allowed, n_t = {}, {}, {}
    for inst in by_inst:
        net = Net.read(inst)
        labels[inst] = policy.schedule_labels(net.n_t)
        allowed[inst] = allowed_fn(net)
        n_t[inst] = net.n_t

    log = (stamp_dir / "train_log.jsonl").open("a", encoding="utf-8")
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        order = list(by_inst)
        rng.shuffle(order)
        for inst in order:
            hist = train_examples(policy, by_inst[inst], allowed[inst], n_t[inst],
                                  epochs=1, lr=args.lr, batch_size=args.batch_sft,
                                  label_ids=labels[inst])
            rec = {"epoch": epoch, "instance": inst, "examples": len(by_inst[inst]),
                   "nll": (hist.get("history") or [{}])[0].get("nll"),
                   "grad_norm": (hist.get("history") or [{}])[0].get("grad_norm"),
                   "seconds": round(time.time() - t0, 2)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"[train] ep {epoch} {inst}: n={len(by_inst[inst])} "
                  f"nll={rec['nll']} ({rec['seconds']}s)", flush=True)
    log.close()
    policy.snapshot_reference()
    policy.save(str(stamp_dir / "sft.pt"))
    print(f"[train] saved {stamp_dir/'sft.pt'}", flush=True)
    return {"epochs": args.epochs, "examples": len(rows),
            "instances": len(by_inst),
            "seconds": round(time.time() - t0, 1)}


def stage_eval(args, stamp_dir: Path, policy) -> dict:
    """Draw from the distilled model with the same budget as the base measure."""
    from lab.full_schedule import Net, build_index
    from lab.schedule_sft import bootstrap_pool

    base_p = (pool_root(args).parent / "base_eval.json") if args.pools_from \
        else (stamp_dir / "base_eval.json")
    base = json.loads(base_p.read_text()) if base_p.exists() else {}
    out = {}
    for inst in args.instances:
        try:
            net = Net.read(inst)
            index = build_index(net, cap=args.index_cap)
        except Exception as exc:
            print(f"[eval] {inst}: skipped -- {exc}", flush=True)
            continue
        prompt_ids = policy.encode_schedule_prompt(build_prompt(net))
        t0 = time.time()
        pool = bootstrap_pool(policy, net, index, prompt_ids, args.eval_draws,
                              allowed_fn(net), temperature=args.temperature,
                              batch_size=args.batch)
        js = [p["J"] for p in pool
              if p.get("outcome") == "completed" and p.get("J") is not None]
        clean = [p for p in pool
                 if p.get("outcome") == "completed" and not int(p.get("repairs", 0))
                 and p.get("J") is not None]
        out[inst] = {"draws": len(pool), "completed": len(js), "clean": len(clean),
                     "valid_rate": round(len(js) / max(1, len(pool)), 4),
                     "J_best": (min(js) if js else None),
                     "J_median": (float(np.median(js)) if js else None),
                     "J_mean": (float(np.mean(js)) if js else None),
                     "H": int(net.H),
                     "seconds": round(time.time() - t0, 1)}
        b = base.get(inst, {})
        print(f"[eval] {inst}: J_best {out[inst]['J_best']} (base {b.get('J_best')})"
              f" valid {out[inst]['valid_rate']:.2f} "
              f"(base {b.get('valid_rate')})", flush=True)
    (stamp_dir / "eval.json").write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------------ main
def pool_root(args) -> Path:
    """Where the draws come from: this run's own pools, or another run's."""
    if getattr(args, "pools_from", ""):
        src = (_ROOT / args.root / args.pools_from) if not Path(args.root).is_absolute() \
            else (Path(args.root) / args.pools_from)
        return src / "pools"
    sd = (_ROOT / args.root / args.stamp) if not Path(args.root).is_absolute() \
        else (Path(args.root) / args.stamp)
    return sd / "pools"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", default="d001")
    ap.add_argument("--root", default="distill")
    ap.add_argument("--stage", choices=("pool", "dataset", "train", "eval", "all"),
                    default="all")
    ap.add_argument("--instances", nargs="*", default=None)
    ap.add_argument("--model", default="/home/kyle/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--draws", type=int, default=512,
                    help="plans sampled per instance for the dataset")
    ap.add_argument("--keep", type=int, default=48,
                    help="best verified plans per instance used for SFT")
    ap.add_argument("--eval-draws", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--batch", type=int, default=32, help="generation batch")
    ap.add_argument("--batch-sft", type=int, default=8)
    ap.add_argument("--max-prompt-tokens", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="re-sample existing pools")
    ap.add_argument("--pools-from", default="",
                    help="reuse the draws of another stamp, so several selection "
                         "rules are compared on identical samples")
    ap.add_argument("--select", choices=("topk", "div", "half"), default="half",
                    help="half: dedupe then keep the faster half of the distinct "
                         "plans (default); topk: best K by makespan; div: best K "
                         "with a prefix cap")
    ap.add_argument("--keep-cap", type=int, default=0,
                    help="half mode: upper bound on examples per instance (0 = none)")
    ap.add_argument("--div-prefix", type=int, default=4)
    ap.add_argument("--div-per-prefix", type=int, default=2)
    ap.add_argument("--div-slack", type=float, default=0.15,
                    help="plans worse than best*(1+slack) are not eligible")
    ap.add_argument("--index-cap", type=int, default=20_000_000,
                    help="marking-graph cap; Chen2011Big_22222 needs ~12.2M")
    args = ap.parse_args()

    if args.instances is None:
        args.instances = list(PAPER_INSTANCES)

    stamp_dir = (_ROOT / args.root / args.stamp) if not Path(args.root).is_absolute() \
        else (Path(args.root) / args.stamp)
    stamp_dir.mkdir(parents=True, exist_ok=True)
    (stamp_dir / "config.json").write_text(json.dumps(vars(args), indent=1))

    # Seed everything that draws randomly *before* the adapter is constructed:
    # the LoRA initialisation and the plan sampler both use the global torch RNG,
    # so a seed set later would only randomise training order, not the replicates.
    import random as _random
    import torch as _torch
    _torch.manual_seed(args.seed)
    _torch.cuda.manual_seed_all(args.seed)
    _random.seed(args.seed)
    np.random.seed(args.seed)

    from rsi.lora_lm import LoRAConfig, StepLoRAPolicy
    t_load = time.time()
    policy = StepLoRAPolicy(args.model, LoRAConfig(r=args.lora_r, lr=args.lr,
                                                   max_prompt_tokens=args.max_prompt_tokens))
    print(f"[distill] base model {args.model} loaded in {time.time()-t_load:.1f}s "
          f"(no checkpoint: distillation starts from the foundation model)",
          flush=True)

    t0 = time.time()
    manifest = {"stamp": args.stamp, "config": vars(args), "stages": {}}
    if args.stage in ("pool", "all"):
        manifest["stages"]["pool"] = stage_pool(args, stamp_dir, policy)
    if args.stage in ("dataset", "all"):
        manifest["stages"]["dataset"] = stage_dataset(args, stamp_dir)
    if args.stage in ("train", "all"):
        manifest["stages"]["train"] = stage_train(args, stamp_dir, policy)
    if args.stage in ("eval", "all"):
        if (stamp_dir / "sft.pt").exists() and args.stage == "eval":
            policy.load(str(stamp_dir / "sft.pt"))
            print("[distill] loaded sft.pt for evaluation", flush=True)
        manifest["stages"]["eval"] = stage_eval(args, stamp_dir, policy)
    manifest["wall_seconds"] = round(time.time() - t0, 1)
    ck = stamp_dir / "sft.pt"
    if ck.exists():
        manifest["checkpoint"] = {"path": str(ck.relative_to(_ROOT)),
                                  "sha256": sha(ck),
                                  "bytes": ck.stat().st_size}
    (stamp_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))

    index_p = _ROOT / args.root / "index.json"
    idx = json.loads(index_p.read_text()) if index_p.exists() else {}
    idx[args.stamp] = {"model": args.model, "draws": args.draws, "keep": args.keep,
                       "epochs": args.epochs, "lr": args.lr,
                       "wall_seconds": manifest["wall_seconds"],
                       "checkpoint": manifest.get("checkpoint", {})}
    index_p.write_text(json.dumps(idx, indent=1))
    print(f"[distill] done in {manifest['wall_seconds']}s -> {stamp_dir}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
