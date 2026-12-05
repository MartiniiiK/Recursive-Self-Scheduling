"""Create new4x3 lot-size variants by rewriting the initial/goal markings only.

In this benchmark family the matrix is fixed and the lot size lives entirely in the start
and goal markings: comparing ``_1111`` with ``_2222`` differs at exactly eight positions,
four per line.  This tool finds those positions by diffing the two shipped files instead of
hard-coding indices, asserts the values really are 1 and 2, and then writes the requested
lot size there.  The matrix is copied byte-for-byte.

    python tools/make_lotsize_variants.py --family new4x3 --lots 3 4

Refuses to overwrite an existing file unless ``--force`` is given, and verifies every file
it writes by loading it through the same parser the runner uses.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss # noqa: E402,F401
import numpy as np  # noqa: E402

from rss.core.sim import PNF  # noqa: E402


def read_lines(path: str):
    with open(path) as f:
        return [ln.rstrip("\n") for ln in f if ln.strip()]


def positions_of_change(base: str, other: str):
    """Indices (line, column) whose value differs between two markings."""
    a, b = read_lines(base), read_lines(other)
    if len(a) != len(b):
        raise SystemExit(f"{base} has {len(a)} lines, {other} has {len(b)}")
    out = []
    for li, (la, lb) in enumerate(zip(a, b)):
        va = [int(x) for x in la.split()]
        vb = [int(x) for x in lb.split()]
        if len(va) != len(vb):
            raise SystemExit(f"line {li}: column count differs")
        for ci, (x, y) in enumerate(zip(va, vb)):
            if x != y:
                out.append((li, ci, x, y))
    return out, a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="new4x3")
    ap.add_argument("--lots", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    base = os.path.join(PNF, f"{args.family}_1111_init.txt")
    unit = os.path.join(PNF, f"{args.family}_2222_init.txt")
    matrix = os.path.join(PNF, f"{args.family}_1111_matrix.txt")
    for p in (base, unit, matrix):
        if not os.path.exists(p):
            raise SystemExit(f"missing reference file: {p}")
    changes, lines = positions_of_change(base, unit)
    vals = sorted({(x, y) for _li, _ci, x, y in changes})
    if vals != [(1, 2)]:
        raise SystemExit(f"unexpected reference values {vals}; expected every change to be 1->2")
    print(f"[lots] reference diff: {len(changes)} positions, all 1 -> 2")
    for li, ci, _x, _y in changes:
        print(f"        line {li} column {ci}")

    for n in args.lots:
        name = f"{args.family}_{n}{n}{n}{n}"
        init_path = os.path.join(PNF, f"{name}_init.txt")
        matrix_path = os.path.join(PNF, f"{name}_matrix.txt")
        if os.path.exists(init_path) and not args.force:
            print(f"[lots] {name}: init already exists, skipped")
        else:
            rows = [ln.split() for ln in lines]
            for li, ci, _x, _y in changes:
                rows[li][ci] = str(int(n))
            with open(init_path, "w") as f:
                f.write("\n".join(" ".join(r) for r in rows))
            print(f"[lots] wrote {init_path}")
        if not os.path.exists(matrix_path) or args.force:
            shutil.copyfile(matrix, matrix_path)
            print(f"[lots] wrote {matrix_path} (copied from {os.path.basename(matrix)})")

    from rss.core.full_schedule import Net

    for n in args.lots:
        name = f"{args.family}_{n}{n}{n}{n}"
        net = Net.read(name)
        print(f"[lots] {name}: lots={net.n_lots} resources={net.n_resources} "
              f"transitions={net.n_t} places={net.n_p} H={net.H} "
              f"start_tokens={int(np.asarray(net.start).sum())} "
              f"goal_tokens={int(np.asarray(net.goal).sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
