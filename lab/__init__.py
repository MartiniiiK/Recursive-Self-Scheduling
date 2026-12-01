"""The redesigned RSI lab.

`lab/` is the new mainline for the 2026-11-28 experiment design.  It does not
reimplement the simulator or the policy: it reuses

  * ``rsi.rollout.Roller``        -- the deterministic timed-PN simulator,
  * ``rsi.traj.EpisodeTask``      -- the single recording path for decisions,
  * ``rsi.lora_lm.StepLoRAPolicy`` -- the local Qwen3-4B + LoRA categorical head,
  * ``rsi.library``               -- the frozen seed library used as a control,

and adds the parts the handoff requires: per-instance ledgers with a protected
best, a capacity-bounded prefix tree, a replay verifier that trusts only the
environment, and the three mechanism ablations.  ``lab/astar.py`` is an optional
offline diagnostic: it never enters the round loop, the prompt, or the stop rule.

Run ``python tools/lab_selftest.py`` before any GPU work.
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
