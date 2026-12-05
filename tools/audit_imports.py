"""Compute the live import closure of the experiment entry points.

The repository accumulated several generations of code.  Deleting by eye is how a
working path silently loses a dependency, so this walks the real imports instead:
start from the declared entry points, follow every `lab.*`, `rsi.*` and top-level
module import, and print two lists -- modules the entries can reach, and modules
nothing reaches.

    python tools/audit_imports.py                 # report only
    python tools/audit_imports.py --json out.json # machine-readable mapping
    python tools/audit_imports.py --delete        # remove unreachable modules

`--delete` only removes files, never rewrites an import.  Run the checks after it.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("rss",)
TOP_MODULES = ()

DEFAULT_ENTRIES = [
    # the one entry point
    "rss/cli/run_rss.py",
    # baselines that produce the comparison table
    "tools/pdr_table.py",
    "tools/mcts_table.py",
    "tools/train_rl_state.py",
    "tools/optimum.py",
    # regressions
    "tools/check_plan_step.py",
    "tools/check_replay_backend.py",
    "tools/check_intention.py",
    "tools/check_no_index_decode.py",
    "tools/check_flexible.py",
    "tools/check_live_index.py",
    "tools/check_dynamic_replay.py",
    # instance and index utilities
    "tools/make_lotsize_variants.py",
    "tools/count_markings.py",
    "tools/index_size.py",
    "tools/reachable.py",
]


def module_of(path: Path) -> str | None:
    rel = path.relative_to(ROOT)
    if rel.suffix != ".py":
        return None
    parts = list(rel.parts)
    if parts[0] in PACKAGES and len(parts) >= 2:
        return ".".join(parts[:-1] + [parts[-1][:-3]]).replace("/", ".").replace(".py", "")
    if len(parts) == 1 and not TOP_MODULES:
        return None
    if len(parts) == 1 and parts[0][:-3] in TOP_MODULES:
        return parts[0][:-3]
    return None


def imports_of(path: Path) -> set[str]:
    """Module names this file imports, resolved to the same notation as module_of."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        print(f"  ! cannot parse {path}: {exc}", file=sys.stderr)
        return set()
    here = module_of(path)
    pkg = here.split(".")[0] if here and "." in here else None
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level and pkg:
                base = pkg if here.count(".") == 0 else here.rsplit(".", 1)[0]
                for _ in range(node.level - 1):
                    base = base.rsplit(".", 1)[0] if "." in base else base
                mod = f"{base}.{node.module}" if node.module else base
            else:
                mod = node.module or ""
            if mod.split(".")[0] in PACKAGES or mod.split(".")[0] in TOP_MODULES:
                out.add(mod)
                for alias in node.names:   # `from package import module`
                    cand = f"{mod}.{alias.name}"
                    if (ROOT / (cand.replace('.', '/') + '.py')).exists():
                        out.add(cand)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in PACKAGES or alias.name.split(".")[0] in TOP_MODULES:
                    out.add(alias.name)
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry", action="append", default=None)
    ap.add_argument("--json", default="")
    ap.add_argument("--delete", action="store_true")
    args = ap.parse_args(argv[1:])
    entries = args.entry or DEFAULT_ENTRIES

    universe: dict[str, Path] = {}
    for pkg in PACKAGES:
        for p in sorted((ROOT / pkg).rglob("*.py")):
            if p.name == "__init__.py":
                continue
            mod = module_of(p)
            if mod:
                universe[mod] = p
    for name in TOP_MODULES:
        p = ROOT / f"{name}.py"
        if p.exists():
            universe[name] = p

    reached: dict[str, Path] = {}
    queue: list[Path] = []
    for e in entries:
        p = ROOT / e
        if not p.exists():
            print(f"  ! missing entry {e}", file=sys.stderr)
            continue
        queue.append(p)
    seen_files: set[Path] = set()
    while queue:
        path = queue.pop()
        if path in seen_files:
            continue
        seen_files.add(path)
        for mod in imports_of(path):
            target = universe.get(mod)
            if target is not None and mod not in reached:
                reached[mod] = target
                queue.append(target)
            elif target is None:
                # a package submodule such as ``lab.intention`` imported by name
                sub = ROOT / (mod.replace(".", "/") + ".py")
                if sub.exists() and mod not in reached:
                    reached[mod] = sub
                    queue.append(sub)

    orphans = {m: p for m, p in universe.items() if m not in reached}
    print(f"entries: {len(entries)}  reachable modules: {len(reached)}  "
          f"unreachable: {len(orphans)}")
    print("\nreachable:")
    for m in sorted(reached):
        print(f"  {m:34s} {reached[m].relative_to(ROOT)}")
    print("\nunreachable:")
    for m in sorted(orphans):
        print(f"  {m:34s} {orphans[m].relative_to(ROOT)}")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"reachable": sorted(reached), "unreachable": sorted(orphans)}, indent=1),
            encoding="utf-8")
        print(f"\nwrote {args.json}")

    if args.delete:
        for m, p in sorted(orphans.items()):
            p.unlink()
            print(f"  deleted {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
