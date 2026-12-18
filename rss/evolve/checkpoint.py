"""Round-boundary snapshots for continuing a completed portion of a run."""

from __future__ import annotations

import json
import os
import random
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np


_FORMAT = 1
_FILES = ("best_trace.json", "init_witness.json", "bootstrap.json", "seed.json")
_RUNNER_STATE = (
    "ledger", "witness", "view", "route_rows", "rows", "block_log", "prompt_log",
    "offline_rows", "cost", "selector", "last_feedback", "last_recap", "claim",
    "claim_history", "iqr_value", "published_graph", "graph_menu", "posterior",
    "anchored_posteriors", "intention", "intention_round", "bandit", "budget",
    "saturation", "_slot_budget", "_meta_round", "_last_channel_best", "_rule_seed",
    "_tree", "_replay", "_replay_seen", "_replay_templates", "replay_rows",
)
_RUNNER_RNGS = ("rng", "_positions_rng", "_parent_rng", "_intention_rng")
_POLICY_STATE = ("_ref_state", "_ref_improve", "reference_source", "_kl_scale",
                 "_reference_bias", "_scripted_draws")


def _parameters(policy):
    return {name: value for name, value in policy.model.named_parameters()
            if value.requires_grad}


def write_checkpoint(runner, round_id: int, *, index_mode: str, index_cap: int,
                     no_model: bool, interval: int) -> Path:
    """Publish a complete SQLite and training snapshot only after the round commits."""
    import torch

    root = Path(runner.cfg.out_dir)
    parent = root / "checkpoints"
    parent.mkdir(exist_ok=True)
    dest = parent / f"round-{round_id:04d}"
    if runner.store.last_round() != round_id or runner.store.con.in_transaction:
        raise RuntimeError("checkpoints require a completely committed round")
    policy = runner.policy
    payload = {
        "parameters": {k: p.detach().to("cpu", copy=True) for k, p in _parameters(policy).items()},
        "optimizer": policy.opt.state_dict(),
        "policy": {k: getattr(policy, k) for k in _POLICY_STATE if hasattr(policy, k)},
        "runner": {k: getattr(runner, k) for k in _RUNNER_STATE if hasattr(runner, k)},
        "graph": {k: v for k, v in vars(runner.graph).items() if k != "pn"},
        "prefix_search": (runner._prefix_rollouts.snapshot()
                          if runner._prefix_rollouts is not None else None),
        "local_rng": {k: getattr(runner, k).bit_generator.state for k in _RUNNER_RNGS},
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }
    manifest = {"format": _FORMAT, "round": round_id, "config": vars(runner.cfg),
                "fingerprint": runner.net.fingerprint, "index_mode": index_mode,
                "index_cap": index_cap, "no_model": no_model, "interval": interval}
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=parent) as tmp:
        staging = Path(tmp)
        with closing(sqlite3.connect(staging / "record.sqlite")) as snapshot:
            runner.store.con.backup(snapshot)
        for name in _FILES:
            if (root / name).is_file():
                shutil.copyfile(root / name, staging / name)
        torch.save(payload, staging / "training.pt")
        (staging / "checkpoint.json").write_text(json.dumps(manifest, indent=2),
                                                 encoding="utf-8")
        os.replace(staging, dest)
    return dest


def checkpoint_manifest(path: Path) -> dict:
    required = ("checkpoint.json", "record.sqlite", "training.pt")
    if not all((path / name).is_file() for name in required):
        raise ValueError(f"incomplete RSS checkpoint: {path}")
    manifest = json.loads((path / "checkpoint.json").read_text(encoding="utf-8"))
    if manifest.get("format") != _FORMAT:
        raise ValueError(f"unsupported RSS checkpoint format in {path}")
    with closing(sqlite3.connect((path / "record.sqlite").resolve().as_uri() + "?mode=ro",
                                 uri=True)) as db:
        last, = db.execute("select max(round_id) from round").fetchone()
        if last != manifest["round"] or db.execute(
            "select 1 from block where status = 'pending' limit 1"
        ).fetchone():
            raise ValueError(f"checkpoint round does not match its committed database: {path}")
    return manifest


def copy_checkpoint_output(path: Path, out: Path) -> None:
    """Start the continuation in a new directory, preserving the original run."""
    shutil.copyfile(path / "record.sqlite", out / "record.sqlite")
    for name in _FILES:
        if (path / name).is_file():
            shutil.copyfile(path / name, out / name)


def restore_training(runner, path: Path) -> None:
    """Restore a trusted RSS checkpoint into a fully constructed runner."""
    import torch

    payload = torch.load(path / "training.pt", map_location="cpu", weights_only=False)
    params = _parameters(runner.policy)
    if params.keys() != payload["parameters"].keys():
        raise ValueError("checkpoint trainable parameters do not match the model")
    device = next(iter(params.values())).device
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(payload["parameters"][name])
    runner.policy.opt.load_state_dict(payload["optimizer"])
    for name, value in payload["policy"].items():
        if name in ("_ref_state", "_ref_improve") and value is not None:
            value = {k: p.to(device) for k, p in value.items()}
        setattr(runner.policy, name, value)
    for name, value in payload["runner"].items():
        setattr(runner, name, value)
    runner.graph.__dict__.update(payload["graph"])
    if runner._prefix_rollouts is not None:
        runner._prefix_rollouts.restore(payload["prefix_search"] or {})
    for name, state in payload["local_rng"].items():
        getattr(runner, name).bit_generator.state = state
    random.setstate(payload["python_rng"])
    np.random.set_state(payload["numpy_rng"])
    torch.set_rng_state(payload["torch_rng"])
    if payload["cuda_rng"]:
        if len(payload["cuda_rng"]) != torch.cuda.device_count():
            raise ValueError("resume requires the same number of visible CUDA devices")
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
