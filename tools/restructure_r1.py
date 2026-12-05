"""R1: move the live modules into one folder per concern, rewriting imports only.

The move is purely structural: no file's logic is edited, only the module paths in
its import statements.  Every intra-project import becomes absolute ``rss.*`` so a
moved file never has to reason about how deep it now sits.

    python tools/restructure_r1.py --dry-run
    python tools/restructure_r1.py

Mapping is explicit on purpose: a wrong guess here is a silent behaviour change.
"""

from __future__ import annotations

import argparse
import ast
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# old dotted module -> new dotted module
MAP = {
    # core: simulator, net, execution
    "core": "rss.core.sim",
    "rsi.rollout": "rss.core.rollout",
    "rsi.features": "rss.core.features",
    "rsi.program": "rss.core.program",
    "rsi.traj": "rss.core.traj",
    "rsi.ppo": "rss.core.ppo",
    "rsi.agent": "rss.core.agent",
    "lab.reachability": "rss.replay.reachability",
    # policy
    "rsi.lora_lm": "rss.policy.llm",
    "lab.scripted_policy": "rss.policy.scripted",
    # distillation
    "lab.schedule_sft": "rss.distill.schedule_sft",
    "lab.schedule_grpo": "rss.distill.schedule_grpo",
    # replay / experience
    "lab.exec": "rss.replay.exec",
    "lab.tree": "rss.replay.tree",
    "lab.observed_graph": "rss.replay.observed_graph",
    "lab.dynamic_replay": "rss.replay.dynamic_replay",
    "lab.evidence": "rss.replay.evidence",
    "lab.witness": "rss.replay.witness",
    "lab.ledger": "rss.replay.ledger",
    "lab.hypothesis": "rss.replay.hypothesis",
    "lab.composition": "rss.replay.composition",
    "lab.round_thought": "rss.replay.round_thought",
    "lab.intent": "rss.replay.intent",
    "lab.spec": "rss.replay.spec",
    "lab.dist": "rss.replay.dist",
    "lab.critical": "rss.replay.critical",
    "lab.full_schedule": "rss.core.full_schedule",
    # intention
    "lab.intention": "rss.intention.intention",
    # self-evolution
    "lab.agent_proposal": "rss.evolve.runner",
    "lab.record_search": "rss.evolve.sampling",
    # baselines
    "lab.pdr_exact": "rss.baselines.rules",
    "rsi.mcts": "rss.baselines.mcts",
    "rsi.state_rl": "rss.baselines.state_rl",
    # legacy: still imported by the live path, removed in R2
    "rsi.library": "rss.legacy.library",
    "rsi.propose": "rss.legacy.propose",
    "rsi.evaluator": "rss.legacy.evaluator",
    "rsi.families": "rss.legacy.families",
    "lab.pdr": "rss.baselines.pdr",
    # report
    "lab.report": "rss.report.report",
    # cli
    "tools.run_rss": "rss.cli.run_rss",
}

# modules that stay where they are (root level)
SKIP_FILES = {"tools/audit_imports.py", "tools/restructure_r1.py"}


def old_path(mod: str) -> Path:
    return ROOT / (mod.replace(".", "/") + ".py")


def new_path(mod: str) -> Path:
    return ROOT / (MAP[mod].replace(".", "/") + ".py")


def rewrite_imports(text: str, here_old: str) -> str:
    """Rewrite intra-project imports of one file to absolute rss.* form."""
    pkg = here_old.split(".")[0] if "." in here_old else None

    def abs_of(mod: str | None, level: int) -> str:
        if level == 0:
            return mod or ""
        base = here_old.rsplit(".", 1)[0] if "." in here_old else ""
        for _ in range(level - 1):
            base = base.rsplit(".", 1)[0] if "." in base else ""
        return f"{base}.{mod}" if mod else base

    def repl(match: re.Match) -> str:
        head, level_s, mod, tail = match.group(1), match.group(2), match.group(3), match.group(4)
        level = len(level_s or "")
        old_abs = abs_of(mod, level)
        top = old_abs.split(".")[0]
        if top not in ("lab", "rsi", "core", "tools"):
            return match.group(0)
        if old_abs in MAP:
            return f"{head}from {MAP[old_abs]} import {tail}"
        # ``from lab import x`` or a submodule not in the map
        if top in ("lab", "rsi"):
            base = MAP.get(f"{top}.{mod}") if mod else None
            if base:
                return f"{head}from {base} import {tail}"
        return match.group(0)

    out = re.sub(r"(?m)^(\s*)from (\.*)(\w[\w\.]*)? import (.+)$", repl, text)

    def repl_import(match: re.Match) -> str:
        head, mod = match.group(1), match.group(2)
        if mod in MAP:
            # keep the old binding name alive: `import core` is followed by
            # `core.Sim(...)`, so the alias has to survive the move.
            return f"{head}import {MAP[mod]} as {mod}"
        if mod in ("lab", "rsi"):
            return f"{head}import rss"
        return match.group(0)

    out = re.sub(r"(?m)^([ \t]*)import (lab|rsi|core)(?=[ \t]|$)", repl_import, out)
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv[1:])

    moves = []
    for mod in MAP:
        src = old_path(mod)
        if not src.exists():
            print(f"  ! missing {src.relative_to(ROOT)}")
            continue
        moves.append((mod, src, new_path(mod)))

    print(f"{len(moves)} moves")
    for mod, src, dst in moves:
        print(f"  {str(src.relative_to(ROOT)):34s} -> {dst.relative_to(ROOT)}")
    if args.dry_run:
        return 0

    # 1. create the package skeleton and move files
    for pkg in ("rss", "rss/core", "rss/policy", "rss/distill", "rss/replay",
                "rss/intention", "rss/evolve", "rss/baselines", "rss/report",
                "rss/cli", "rss/legacy"):
        (ROOT / pkg).mkdir(parents=True, exist_ok=True)
    for mod, src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))

    # 2. package __init__ files; rss/__init__.py keeps the libstdc++ preload
    old_init = (_ROOT_INIT := ROOT / "lab" / "__init__.py")
    body = old_init.read_text(encoding="utf-8") if old_init.exists() else ""
    (ROOT / "rss" / "__init__.py").write_text(body, encoding="utf-8")
    for pkg in ("core", "policy", "distill", "replay", "intention", "evolve",
                "baselines", "report", "cli", "legacy"):
        p = ROOT / "rss" / pkg / "__init__.py"
        if not p.exists():
            p.write_text("", encoding="utf-8")

    # 3. rewrite imports in every python file that is part of the project
    changed = 0
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if rel.parts[0] in ("runs", "distill", "latex") or "site-packages" in str(rel):
            continue
        if str(rel) in SKIP_FILES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        here = None
        for mod in MAP:
            if new_path(mod) == path:
                # resolve this file's relative imports against the package it came
                # from, not the one it landed in
                here = mod
                break
        if here is None:
            stem = rel.as_posix()[:-3].replace("/", ".")
            here = stem
        new = rewrite_imports(text, here)
        if new != text:
            path.write_text(new, encoding="utf-8")
            changed += 1
    print(f"rewrote imports in {changed} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv))
