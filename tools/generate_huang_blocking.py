"""Generate the blocking-after-service variant of Huang2012Fig1Revised."""
import argparse
from pathlib import Path

import numpy as np


def convert(matrix, init):
    start, duration, goal = init
    resource = (start > 0) & (start == goal)
    resources = np.flatnonzero(resource)
    empty = tuple(0 for _ in resources)
    # The original uses a start firing and a completion firing per operation.
    # Completion now retains the machine until transfer (or final unloading).
    edges = []
    holdings = {int(p): [empty] for p in np.flatnonzero((start > 0) & ~resource)}
    for row in matrix:
        src, = np.flatnonzero((row < 0) & ~resource)
        dst, = np.flatnonzero((row > 0) & ~resource)
        if row[src] != -1 or row[dst] != 1:
            raise ValueError("expected one job token per firing")
        change = row[resources]
        if duration[dst] > 0:
            if duration[src] or np.any(change > 0) or not np.any(change < 0):
                raise ValueError("expected acquisition at operation start")
            holding = tuple(-change)
        else:
            if not duration[src] or np.any(change < 0) or not np.any(change > 0):
                raise ValueError("expected release at operation completion")
            holding = empty if goal[dst] else tuple(change)
        states = holdings.setdefault(int(dst), [])
        if holding not in states:
            states.append(holding)
        edges.append((int(src), int(dst), holding))

    # At a route merge two jobs can occupy the same original place while
    # holding different machines. Keep these distinct in the new marking.
    width = len(start)
    places = {}
    for p, states in holdings.items():
        for i, holding in enumerate(states):
            places[p, holding] = p if i == 0 else width
            if i:
                width += 1
    main, extra = [], []
    for t, (src, dst, after) in enumerate(edges):
        for i, before in enumerate(holdings[src]):
            if duration[src] and before != tuple(matrix[t, resources]):
                raise ValueError("operation acquisition and release disagree")
            row = np.zeros(width, dtype=int)
            row[places[src, before]] = -1
            row[places[dst, after]] = 1
            # Common capacity stays with the same job. Acquire any additional
            # units and return surplus units in one atomic firing.
            row[resources] = np.subtract(before, after)
            (main if i == 0 else extra).append(row)
    converted = np.pad(init, ((0, 0), (0, width - len(start))))
    for (p, _), index in places.items():
        converted[1, index] = duration[p]
    return np.array(main + extra), converted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pn_files", type=Path, help="directory containing the original 1111 pair")
    args = parser.parse_args()
    root = args.pn_files
    source = "Huang2012Fig1Revised_1111"
    init = np.loadtxt(root / f"{source}_init.txt", dtype=int)
    matrix = np.loadtxt(root / f"{source}_matrix.txt", dtype=int)
    matrix, init = convert(matrix, init)
    resource = (init[0] > 0) & (init[0] == init[2])
    outputs = {}
    for lot in range(1, 5):
        name = "Huang2012Fig1RevisedBlocking_" + str(lot) * 4
        scaled = init.copy()
        scaled[0, ~resource] *= lot
        scaled[2, ~resource] *= lot
        for suffix, data in [("matrix", matrix), ("init", scaled)]:
            target = root / f"{name}_{suffix}.txt"
            if target.exists():
                if not np.array_equal(np.loadtxt(target, dtype=int), data):
                    raise ValueError(f"existing file has different data: {target}")
            else:
                outputs[target] = data
    for target, data in outputs.items():
        with target.open("x", encoding="ascii") as f:
            np.savetxt(f, data, fmt="%d")
    print(f"Verified four blocking instances in {root.resolve()} ({len(outputs)} new files)")


if __name__ == "__main__":
    main()
