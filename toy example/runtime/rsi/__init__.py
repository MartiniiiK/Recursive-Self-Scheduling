"""Policy-side modules: simulator wrapper, recorder, LoRA head, libraries.

The block below exists because of a load-order problem, not a modelling one.  torch
bundles its own ``libstdc++``; once it is loaded the dynamic linker binds the soname
``libstdc++.so.6`` to that copy, and on this machine the system copy is too old for
the conda ``libicu`` that ``_sqlite3`` links against.  A later ``import sqlite3``
then fails with ``CXXABI_1.3.15 not found``, which reads like a broken environment
but is really "torch was imported first".  Loading the interpreter's own
``libstdc++`` globally here means both orders work, so no caller has to remember the
rule.
"""

import ctypes
import os
import sys

for _cand in (os.path.join(sys.prefix, "lib", "libstdc++.so.6"),
              "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"):
    if os.path.exists(_cand):
        try:
            ctypes.CDLL(_cand, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
        else:
            break
