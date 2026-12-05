"""Assemble the public RSS release tree from the working repository.

Only the modules the RSS loop actually reaches are copied, every absolute path is replaced by
a path inside the release, and the archived runs are shipped with a gzipped database so a
reader can still audit every number without a 40 MB binary in the repository.
"""

from __future__ import annotations

import gzip
import os
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path("/home/kyle/RSS")
ENV = Path("/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")
# The portable tree is a separate directory on purpose: this script deletes its
# destination before writing, so a destination equal to SRC would erase the
# working tree.  The guard in main() enforces that.
DST = Path("/home/kyle/RSS_release")
INSTANCE = "Chen2011Big_11112"
# One instance shipped as a worked example; it comes from the current fleet, so a
# regenerated release always archives a run of the loop that is actually reported.
ARCHIVE = "fleet_2026_12_01"
RUNS = [INSTANCE]

LAB = ["__init__.py", "agent_proposal.py", "composition.py", "round_thought.py",
       "observed_graph.py", "record_search.py", "report.py", "schedule_grpo.py",
       "schedule_sft.py", "exec.py", "full_schedule.py", "witness.py", "spec.py",
       "ledger.py", "dist.py", "critical.py", "evidence.py", "hypothesis.py",
       "intent.py", "pdr.py", "reachability.py", "tree.py",
       "scripted_policy.py"]
RSI = ["__init__.py", "lora_lm.py", "rollout.py", "agent.py", "evaluator.py",
       "families.py", "features.py", "library.py", "ppo.py", "program.py",
       "propose.py", "traj.py"]
ENVF = ["PN.py", "Config.py", "Agent.py", "Environment.py", "Network.py"]
TOOLS = ["run_rss.py", "check_agent_proposal_v2.py", "segments_needed.py",
         "graph_gain.py", "replay_observed_graph.py",
         # the replay layer and its two acceptance suites: the ablation is only
         # meaningful if the arm it toggles is shipped with its own checks
         "check_dynamic_replay.py", "check_replay_backend.py",
         # added to the published tree by hand; listed here so that a rerun
         # reproduces it instead of silently dropping them
         "build_package.py", "fleet_status.py", "index_size.py",
         "fleet_2026_12_01.sh", "fleet_2026_12_01_part2.sh"]

REQUIREMENTS = """# Tested with Python 3.14 and CUDA 13.0.
torch>=2.4
transformers>=4.44
numpy>=1.26
matplotlib>=3.8
"""

GITIGNORE = """__pycache__/
*.pyc
.ipynb_checkpoints/
.DS_Store

# model weights are distributed separately (see weights/README.md)
weights/base/*
weights/sft/*
!weights/base/.gitkeep
!weights/sft/.gitkeep

# local experiment output
runs/
wandb/
*.log
"""


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def patch(path: Path, pairs) -> int:
    text = path.read_text(encoding="utf-8")
    n = 0
    for old, new in pairs:
        if old not in text:
            raise SystemExit(f"patch target missing in {path.name}: {old[:70]!r}")
        text = text.replace(old, new, 1)
        n += 1
    path.write_text(text, encoding="utf-8")
    return n


def main() -> int:
    # This function deletes its destination outright.  Refuse to run when the
    # destination is the source, a parent of it, or inside it; that mistake would
    # wipe the working tree instead of building a copy of it.
    src_r, dst_r = SRC.resolve(), DST.resolve()
    if dst_r == src_r or dst_r in src_r.parents or src_r in dst_r.parents:
        raise SystemExit(f"refusing to build: destination {DST} overlaps source {SRC}")
    if DST.exists():
        shutil.rmtree(DST)
    for rel in ("lab", "rsi", "tools", "env", "results", "docs", "weights/base",
                "weights/sft"):
        (DST / rel).mkdir(parents=True, exist_ok=True)

    for name in LAB:
        copy(SRC / "lab" / name, DST / "lab" / name)
    for name in RSI:
        copy(SRC / "rsi" / name, DST / "rsi" / name)
    for name in ENVF:
        copy(ENV / name, DST / "env" / name)
    shutil.copytree(ENV / "PNfiles", DST / "env" / "PNfiles")
    for name in TOOLS:
        copy(SRC / "tools" / name, DST / "tools" / name)
    copy(SRC / "core.py", DST / "core.py")

    patches = {
        "core.py": [
            ('SRC = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora"\n'
             'PNF = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles"',
             '_HERE = os.path.dirname(os.path.abspath(__file__))\n'
             'SRC = os.environ.get("RSS_ENV", os.path.join(_HERE, "env"))\n'
             'PNF = os.environ.get("RSS_PNFILES", os.path.join(SRC, "PNfiles"))'),
        ],
        "lab/spec.py": [
            ('ROOT = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles"',
             '_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))\n'
             'ROOT = os.environ.get("RSS_PNFILES", os.path.join(_HERE, "env", "PNfiles"))'),
            ('MODEL = "/home/kyle/models/Qwen3-4B-Instruct-2507"',
             'MODEL = os.environ.get("RSS_MODEL",\n'
             '                      os.environ.get("PNSPIRAL_MODEL",\n'
             '                                     "Qwen/Qwen3-4B-Instruct-2507"))'),
        ],
        "rsi/lora_lm.py": [
            ('DEFAULT_MODEL = "/home/kyle/models/Qwen3-4B-Instruct-2507"',
             'DEFAULT_MODEL = (os.environ.get("RSS_MODEL")\n'
             '                 or os.environ.get("PNSPIRAL_MODEL")\n'
             '                 or "Qwen/Qwen3-4B-Instruct-2507")'),
        ],
        "lab/record_search.py": [
            ('    model: str = "/home/kyle/models/Qwen3-4B-Instruct-2507"',
             '    model: str = _DEFAULT_MODEL'),
            ('@dataclass\nclass RecordConfig:',
             '_DEFAULT_MODEL = (os.environ.get("RSS_MODEL")\n'
             '                  or os.environ.get("PNSPIRAL_MODEL")\n'
             '                  or "Qwen/Qwen3-4B-Instruct-2507")\n\n\n'
             '@dataclass\nclass RecordConfig:'),
        ],
        "rsi/evaluator.py": [
            ('import sys\nfrom dataclasses import dataclass, field',
             'import os\nimport sys\nfrom dataclasses import dataclass, field'),
            ('sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")',
             'sys.path.insert(0, os.environ.get(\n'
             '    "RSS_ENV",\n'
             '    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),\n'
             '                 "env")))'),
            ('sys.path.insert(0, "/home/kyle/RSS")',
             'sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))'),
        ],
        "rsi/features.py": [
            ('import sys\nfrom typing import Dict, List, Optional, Tuple',
             'import os\nimport sys\nfrom typing import Dict, List, Optional, Tuple'),
            ('sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")',
             'sys.path.insert(0, os.environ.get(\n'
             '    "RSS_ENV",\n'
             '    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),\n'
             '                 "env")))'),
        ],
    }
    for rel, pairs in patches.items():
        print(f"[build] patched {rel} ({patch(DST / rel, pairs)} sites)")

    # archived runs: every text artefact, plus the database as one compressed file.
    # The database is gzipped through the WAL-safe helper from build_package.py,
    # because the fleet leaves a non-empty -wal next to it and compressing the main
    # file alone would under-report the number of recorded rounds.
    from tools.build_package import gzip_sqlite
    for run in RUNS:
        src = SRC / "runs" / ARCHIVE / run
        dst = DST / "results" / run
        if not src.exists():
            print(f"[build] archived run missing, skipped: {src}")
            continue
        dst.mkdir(parents=True, exist_ok=True)
        for item in sorted(src.iterdir()):
            if item.name == "record.sqlite":
                gzip_sqlite(item, dst / "record.sqlite.gz")
                print(f"[build] archived {run}/record.sqlite.gz")
                continue
            if item.name.endswith(("-wal", "-shm")):
                continue
            if item.is_file():
                shutil.copy2(item, dst / item.name)

    (DST / ".gitignore").write_text(GITIGNORE, encoding="utf-8")
    (DST / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    for sub in ("base", "sft"):
        (DST / "weights" / sub / ".gitkeep").write_text("", encoding="utf-8")

    # The two prose documents of the release are written by hand and live in this
    # tree; copying them here is what makes the release tree reproducible from a
    # single source instead of being a repository that also carries unique text.
    docs = SRC / "docs"
    for src_name, dst_rel in (("RELEASE_README.md", "README.md"),
                              ("PROMPTS.md", "docs/PROMPTS.md"),
                              ("REPLAY_ABLATION.md", "docs/REPLAY_ABLATION.md")):
        p = docs / src_name
        if p.exists():
            target = DST / dst_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
            print(f"[build] copied docs/{src_name} -> {dst_rel}")

    files = [p for p in DST.rglob("*") if p.is_file()]
    print(f"[build] {len(files)} files, "
          f"{sum(p.stat().st_size for p in files) / 1e6:.1f} MB in {DST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
