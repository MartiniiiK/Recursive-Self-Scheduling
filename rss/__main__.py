"""``python -m rss`` -- the single entry point of the project.

Everything the experiment needs is launched from here, so there is exactly one
command to remember and exactly one place where the argument surface is defined::

    python -m rss --instance Huang2012Fig1Revised_4444 --index-mode none \\
        --init-ckpt runs/huang_sft/huang_base_4444.pt --out runs/r01

The same call is reachable as ``python rss/cli/run_rss.py``; ``-m`` is preferred
because it does not care where the repository is checked out.
"""

from __future__ import annotations

import sys

from rss.cli.run_rss import main

if __name__ == "__main__":
    sys.exit(main())
