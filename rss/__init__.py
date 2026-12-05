"""Recursive Self-Scheduling: one package, one folder per concern.

The repository used to carry three generations of code side by side (``rsi/``,
``lab/`` and a top-level ``core.py``), which made it impossible to tell which
module the published results actually run through.  The generation that survived
is the recursive self-scheduling loop, and it now lives here, in folders named
after what the code does rather than after when it was written.

``rss/core``
    The problem and the environment: the timed Petri-net simulator (``sim``), the
    schedule net and its decoder (``full_schedule``), the deterministic roller
    (``rollout``), the recording task (``traj``), the rule-program agent
    (``agent``) and the feature and dispatch-program helpers.

``rss/policy``
    What proposes schedules: the local instruction model with its LoRA head and
    grammar mask (``llm``), and the model-free scripted policy used on CPU
    (``scripted``).

``rss/distill``
    The two distillation paths: pool building and supervised warm start
    (``schedule_sft``) and plan-token GRPO (``schedule_grpo``).

``rss/replay``
    Everything that turns an executed schedule into reusable experience: the
    executor and replay verifier (``exec``), the protected prefix tree
    (``tree``), the observed-state graph (``observed_graph``), the dynamic replay
    kernel (``dynamic_replay``), the evidence renderer (``evidence``), the
    witness ledger and the round-thinking records.

``rss/intention``
    The relation posterior that decides which prefix to keep before generating a
    continuation.

``rss/evolve``
    The self-evolution loop: the agentic runner (``runner``) and the record
    search runner (``sampling``).

``rss/baselines``
    The comparison rows of the paper table: PDR-style rules (``rules``,
    ``pdr``), MCTS (``mcts``) and the state-level RL baseline (``state_rl``).

``rss/report``
    The per-run report writer.

``rss/cli``
    The argument surface.  ``python -m rss`` is the only entry point.

The block below is not decoration.  It solves a load-order problem: torch bundles
its own ``libstdc++``, and once it is loaded the dynamic linker binds the soname
``libstdc++.so.6`` to that copy.  On this machine the system copy is too old for
the conda ``libicu`` that ``_sqlite3`` links against, so a later ``import
sqlite3`` dies with ``CXXABI_1.3.15 not found``, which reads like a broken
environment and is really "torch was imported first".  Loading the interpreter's
own ``libstdc++`` globally here means both orders work, so ``import rss`` must
precede ``import torch`` in every entry point.
"""

import ctypes
import os
import sys

# torch ships its own libstdc++, and once it is loaded the dynamic linker binds the
# soname ``libstdc++.so.6`` to that copy.  On this machine the system copy is too old
# for the conda ``libicu`` that ``_sqlite3`` links against, so a later
# ``import sqlite3`` dies with ``CXXABI_1.3.15 not found`` -- which looks like a
# broken environment and is really a load-order problem.  Load the interpreter's own
# libstdc++ globally first: whichever module asks for the soname afterwards gets this
# one, and both torch and sqlite3 are happy.
for _cand in (os.path.join(sys.prefix, "lib", "libstdc++.so.6"),
              "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"):
    if os.path.exists(_cand):
        try:
            ctypes.CDLL(_cand, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
        else:
            break

import sqlite3  # noqa: F401,E402  (must come before torch; see above)

_LAB_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _LAB_ROOT not in sys.path:
    sys.path.insert(0, _LAB_ROOT)
