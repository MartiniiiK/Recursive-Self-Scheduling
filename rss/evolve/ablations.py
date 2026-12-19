"""Identifiers shared by the CLI, the evolution loop and the experiment queue."""

ARMS = ("rss", "no_sd", "no_replay", "no_online", "trajectory", "grpo")


def validate_arm(cfg):
    if cfg.ablation not in ARMS:
        raise ValueError(f"unknown RSS variant {cfg.ablation!r}")
    if cfg.ablation != "rss" and cfg.search_policy != "evolve":
        raise ValueError("RSS ablations require --search-policy evolve")
    if cfg.trajectory_reuse != (cfg.ablation != "no_replay"):
        raise ValueError("experience replay must match the ablation arm")
    if cfg.ablation == "no_sd" and cfg.bootstrap_epochs != 0:
        raise ValueError("no_sd must skip startup SFT")
    if cfg.ablation != "rss" and cfg.update_every != 1:
        raise ValueError("paired variants require per-round training or shadow accounting")
    if cfg.ablation == "grpo":
        if cfg.slots % 2 or cfg.denom_mode != "behaviour" or cfg.update_mode != "grpo":
            raise ValueError("GRPO requires complete pairs and the recorded behaviour policy")
    elif cfg.update_mode == "grpo" or (cfg.ablation != "rss" and cfg.update_mode != "pg"):
        raise ValueError("incompatible optimizer and ablation")
