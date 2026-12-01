"""Instance identity, the fixed split, and cost accounting.

The instance is the unit of everything in the design: it is exactly one
``(system, lot_size)`` pair, because the lot size is baked into the
``*_init.txt`` files.  ``Chen2011Big_11112`` and ``Chen2011Big_33333`` share a
matrix but not an initial marking, so no makespan may be pooled across them.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("RSS_PNFILES", os.path.join(_HERE, "env", "PNfiles"))
SEED_LIB = "runs/full/seed_library.json"
SFT_CKPT = "runs/lm_v2/sft.pt"
MODEL = os.environ.get("RSS_MODEL",
                      os.environ.get("PNSPIRAL_MODEL",
                                     "Qwen/Qwen3-4B-Instruct-2507"))


def list_instances(root: str = ROOT) -> List[str]:
    names = [os.path.basename(f)[:-len("_init.txt")]
             for f in glob.glob(os.path.join(root, "*_init.txt"))]
    return sorted(names)


def split_instances(names: List[str], seed: int = 0,
                    n_held: int = 6) -> Tuple[List[str], List[str]]:
    """The split used by the existing SFT / PPO checkpoints.

    Re-deriving it from the same seed keeps the new runs comparable with
    ``runs/lm_v2``; a different split would make every paired comparison
    against those checkpoints meaningless.
    """
    idx = np.random.default_rng(seed).permutation(len(names))
    held = sorted(names[i] for i in idx[:n_held])
    train = sorted(names[i] for i in idx[n_held:])
    return train, held


def system_of(instance: str) -> str:
    """Everything before the last underscore is the system, after it the lot size."""
    head, _, tail = instance.rpartition("_")
    return head if head else instance


def lotsize_of(instance: str) -> str:
    _, _, tail = instance.rpartition("_")
    return tail


@dataclass
class Cost:
    """Cost in the three units the design compares arms on.

    ``sim_steps`` counts transition firings, ``decisions`` counts model prompts
    (one per prompted decision, batched or not), ``calls`` counts batched
    generation requests, and ``candidates`` counts complete proposals executed.
    """

    sim_steps: int = 0
    decisions: int = 0
    calls: int = 0
    candidates: int = 0
    seconds: float = 0.0

    def add(self, **kw) -> "Cost":
        for k, v in kw.items():
            setattr(self, k, getattr(self, k) + v)
        return self

    def merged(self, other: "Cost") -> "Cost":
        return Cost(self.sim_steps + other.sim_steps,
                    self.decisions + other.decisions,
                    self.calls + other.calls,
                    self.candidates + other.candidates,
                    self.seconds + other.seconds)

    def to_dict(self) -> dict:
        return {"sim_steps": self.sim_steps, "decisions": self.decisions,
                "calls": self.calls, "candidates": self.candidates,
                "seconds": round(self.seconds, 1)}


@dataclass
class Budget:
    """Per-round or per-iteration caps, applied as a stop rule, not a queue."""

    rounds: int = 6
    candidates_per_round: int = 4
    full_generate_share: int = 2          # the rest are anchor edits
    iters: int = 4
    instances_per_iter: int = 6
    group: int = 4
    eval_k: int = 4
    max_steps: int = 4000
    branch_states: int = 8

    def to_dict(self) -> dict:
        return dict(self.__dict__)
