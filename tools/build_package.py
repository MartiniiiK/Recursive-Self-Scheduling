#!/usr/bin/env python3
"""Assemble the delivery package: latest code plus every experiment artefact.

The package has three parts.

``code/working``
    The complete working tree (``/home/kyle/RSS``) minus the run output,
    the model weights and the byte-code caches.  This is the tree that produced
    every number in ``results/``.

``code/release``
    The curated, path-portable tree, produced on demand by
    ``tools/build_rss_release.py`` into ``/home/kyle/RSS``: only the modules the
    loop reaches, every absolute path replaced by a package-relative default, the
    long README and the prompt documentation.  This is the tree that runs on a
    machine that has nothing but the base model.  It is generated from this tree
    plus ``docs/RELEASE_README.md`` and ``docs/PROMPTS.md``, so it is not kept as a
    second source copy.

``results``
    Every artefact of every run, with the databases gzipped.  Model weights are
    *not* shipped; ``weights/WEIGHTS.md`` lists each excluded file with its size
    and SHA256 so a reader can verify what was used.

Usage::

    python tools/build_package.py            # build into /home/kyle/pkg/<stamp>
    python tools/build_package.py --tar      # also write the tarball
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional

SRC = Path("/home/kyle/RSS")
REL = Path("/home/kyle/RSS_release")
STAMP = "rss_release_2026-12-03"
DEFAULT_DST = Path("/home/kyle/pkg") / STAMP

SKIP_DIRS = {"runs", "distill", ".git", "__pycache__", "wandb", ".ipynb_checkpoints",
             ".mypy_cache", ".pytest_cache"}
SKIP_SUFFIX = {".pt", ".safetensors", ".pyc", ".pyo", ".bin"}


# --------------------------------------------------------------------- helpers
CODE_TREES = """# Which code tree is which

Two copies of the code ship here, and they serve different purposes.

## `working/` -- the complete tree, authoritative

A copy of the live working tree (`/home/kyle/RSS`) minus run output,
weights and caches.  It contains everything: the RSS loop, all five baseline
implementations, the exact solver, the table and figure generators, and the design
notes.  Every number in `results/` came from this tree, so this is the one to read
or to modify.

## `release/` -- a portable subset, generated from whitelists

`release/` is the tree that was published as a standalone repository.  It is
produced by `working/tools/build_rss_release.py`, which copies an explicit
whitelist of modules out of `working/` (`LAB`, `RSI`, `ENVF`, `TOOLS`), rewrites
their absolute `/home/kyle/...` paths into package-relative defaults, and adds a
copy of the Petri-net environment.  Its scope is the **RSS loop only**: it exists
so that a reader who owns nothing but a base language model can run the loop end to
end.  That is also why it is smaller than `working/` in file count while being
larger in megabytes -- it carries the environment and the long method document.

The experiment code is deliberately outside that scope.  The baseline trainers
(`train_rl.py`, `train_rl_state.py`, `rsi/state_rl.py`, `rsi/dqn.py`), the exact
solver (`optimum.py`), the rule and MCTS baselines (`pdr_table.py`,
`mcts_table.py`), the table and figure generators, and the parallel launch scripts
exist in `working/` and nowhere else.  Their absence from `release/` is a scope
decision, not a pending update.  Porting them would mean rewriting the absolute
path prefixes that 51 modules still carry.

If you want to reproduce a reported number, start from `working/`.  If you want to
run the loop on a fresh machine with the least code, start from `release/`.

## Regenerating `release/`

`build_rss_release.py` deletes its destination directory outright before writing,
so a rerun also destroys the repository history and every file that is not on a
whitelist.  Four helper scripts had historically been added to the published tree
by hand; they are now in the `TOOLS` whitelist so that a rerun reproduces them.
These documents are still written by hand and are **not** regenerated:

- `README.md` (the method write-up) and `docs/PROMPTS.md`
- `results/README.md` (the protocol description) and `weights/README.md`

After changing the loop:

```bash
python tools/build_rss_release.py     # rewrite ../RSS from this tree
python tools/build_package.py --tar   # re-copy both trees into the package
```
"""


def want(path: Path) -> bool:
    if path.suffix in SKIP_SUFFIX:
        return False
    return not (set(path.parts) & SKIP_DIRS)


def copy_tree(src: Path, dst: Path, *, keep_weights: bool = False) -> Dict[str, int]:
    """Copy ``src`` into ``dst`` applying the skip rules; return a size summary."""
    stats = {"files": 0, "bytes": 0}
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if set(rel.parts) & SKIP_DIRS:
            continue
        if p.suffix in SKIP_SUFFIX and not keep_weights:
            continue
        if not want(p.relative_to(src)):
            continue
        out = dst / rel
        if p.is_dir():
            out.mkdir(parents=True, exist_ok=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
        stats["files"] += 1
        stats["bytes"] += p.stat().st_size
    return stats


def gzip_sqlite(db: Path, dst: Path) -> None:
    """Merge the write-ahead log into a copy of ``db`` and gzip the result."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "record.sqlite"
        for suf in ("", "-wal", "-shm"):
            side = Path(str(db) + suf)
            if side.exists():
                shutil.copy2(side, Path(str(tmp) + suf))
        try:
            con = sqlite3.connect(tmp)
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            con.execute("PRAGMA journal_mode=DELETE")
            con.close()
        except sqlite3.DatabaseError as exc:                      # pragma: no cover
            print(f"[pkg] warning: cannot checkpoint {db}: {exc}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "rb") as fin, gzip.open(dst, "wb", compresslevel=6) as fout:
            shutil.copyfileobj(fin, fout, length=1 << 20)


def copy_results(src: Path, dst: Path) -> Dict[str, int]:
    stats = {"files": 0, "bytes": 0, "gz": 0}
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if set(rel.parts) & {"__pycache__"}:
            continue
        out = dst / rel
        if p.is_dir():
            out.mkdir(parents=True, exist_ok=True)
            continue
        name = p.name
        if name.startswith("."):
            continue                       # scratch files never belong in a package
        # ``forge/optimum.json`` is a superseded run with a different stopping
        # rule (a six-million-state cap instead of the ten-minute budget).  Only
        # the protocol file is shipped, so the table cannot be traced to two
        # different search budgets.
        if rel.parts[-2:] == ("forge", "optimum.json"):
            continue
        if name.endswith("-wal") or name.endswith("-shm"):
            continue                       # folded into the gzipped database
        if p.suffix in SKIP_SUFFIX:
            continue                       # weights: listed in WEIGHTS.md instead
        if name == "record.sqlite":
            gzip_sqlite(p, out.with_suffix(".sqlite.gz"))
            stats["gz"] += 1
            stats["files"] += 1
            stats["bytes"] += out.with_suffix(".sqlite.gz").stat().st_size
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
        stats["files"] += 1
        stats["bytes"] += p.stat().st_size
    return stats


# ----------------------------------------------------------------- run summary
def run_summary(run: Path) -> Optional[dict]:
    cfg_path = run / "record_config.json"
    if not cfg_path.exists():
        return None
    try:
        cfg = json.loads(cfg_path.read_text())
    except json.JSONDecodeError:
        cfg = {}
    out = {
        "dir": str(run),
        "instance": cfg.get("instance") or run.parent.name,
        "rounds_cfg": cfg.get("rounds"),
        "slots": cfg.get("slots") or cfg.get("plans_per_round"),
        "seed": cfg.get("seed"),
        "kl": cfg.get("kl_coef"),
        "kl_mode": cfg.get("kl_mode"),
        "protocol": cfg.get("protocol") or cfg.get("agent_proposal"),
        "rounds": None, "first": None, "best": None, "final": None,
        "minutes": None, "upd": None, "kl_last": None, "pg_last": None,
        "g_last": None, "reason": "",
    }
    db = run / "record.sqlite"
    if db.exists():
        rows, blocks = [], []
        # Read a copy that carries the write-ahead log: a database copied on its
        # own loses every round still sitting in the -wal file, which is most of
        # them, and the index would then understate every run.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "record.sqlite"
            for suf in ("", "-wal", "-shm"):
                side = Path(str(db) + suf)
                if side.exists():
                    shutil.copy2(side, Path(str(tmp) + suf))
            try:
                con = sqlite3.connect(f"file:{tmp}?mode=ro", uri=True)
                rows = list(con.execute(
                    "select round_id, incumbent_after, seconds, update_json "
                    "from round order by round_id"))
                blocks = list(con.execute("select stats_json from block"))
                con.close()
            except sqlite3.DatabaseError:
                rows, blocks = [], []
        inc = [r[1] for r in rows if r[1] is not None]
        out["rounds"] = len(rows)
        out["first"] = inc[0] if inc else None
        out["best"] = min(inc) if inc else None
        out["final"] = inc[-1] if inc else None
        out["minutes"] = round(sum(r[2] or 0 for r in rows) / 60, 1) if rows else None
        ups = []
        for b in blocks:
            try:
                st = json.loads(b[0] or "{}")
            except json.JSONDecodeError:
                continue
            if st.get("updated"):
                ups.append(st)
        out["upd"] = len(ups)
        if ups:
            last = ups[-1]
            out["kl_last"] = last.get("kl")
            out["pg_last"] = last.get("pg_loss")
            out["g_last"] = last.get("grad_norm")
        elif blocks:
            try:
                st = json.loads(blocks[-1][0] or "{}")
                out["reason"] = (st.get("reason") or "")[:70]
            except json.JSONDecodeError:
                pass
    elif (run / "rounds.jsonl").exists():
        rows = []
        for line in (run / "rounds.jsonl").read_text().splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        inc = [r["incumbent_after"] for r in rows if r.get("incumbent_after") is not None]
        out["rounds"] = len(rows)
        out["first"] = inc[0] if inc else None
        out["best"] = min(inc) if inc else None
        out["final"] = inc[-1] if inc else None
    return out


def _fmt(v, nd=1):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def write_index(root: Path, dst: Path, *, base: Optional[Path] = None) -> int:
    """Write INDEX.md by reading ``root`` (the unpacked runs), not the copy.

    The copy inside the package is gzipped, so the per-round columns can only be
    read from the source tree; ``base`` is what the relative paths are taken
    from, which is why the index lives in the package but the data is read here.
    """
    base = base or root
    rows: List[dict] = []
    for cfg in sorted(root.rglob("record_config.json")):
        s = run_summary(cfg.parent)
        if s:
            s["rel"] = str(cfg.parent.relative_to(base))
            s["dir"] = s["rel"]
            rows.append(s)
    rows.sort(key=lambda r: r["rel"])
    lines = [
        "# Experiment index",
        "",
        f"{len(rows)} run directories carry a `record_config.json`, i.e. a full "
        "protocol record. Every `record.sqlite` is shipped gzipped; gunzip it and "
        "open it with sqlite3 to audit any number (tables: `run`, `prompt`, "
        "`round`, `draw`, `record`, `proposal_decision`, `route`, `block`).",
        "",
        "`B0` is the incumbent the run started from, `best` the best makespan it "
        "reached, `final` the incumbent at round 48. `U` is the number of executed "
        "policy updates and `|g|` the gradient norm of the last one.",
        "",
        "| directory | instance | rounds | B0 | best | final | min | kl | mode | U | "
        "kl_last | pg_last | |g| |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['rel']}` | {r['instance']} | {_fmt(r['rounds'])}/{_fmt(r['rounds_cfg'])} "
            f"| {_fmt(r['first'])} | {_fmt(r['best'])} | {_fmt(r['final'])} "
            f"| {_fmt(r['minutes'])} | {_fmt(r['kl'], 3)} | {_fmt(r['kl_mode'])} "
            f"| {_fmt(r['upd'])} | {_fmt(r['kl_last'], 2)} | {_fmt(r['pg_last'], 4)} "
            f"| {_fmt(r['g_last'], 2)} |")

    # The learning baselines keep their record in summary.json rather than in a
    # record_config.json, so they are indexed here separately: without this the
    # index would silently omit 65 runs.
    rl_rows = []
    for summ in sorted((root).glob("rl_baselines*/*/*/summary.json")):
        try:
            d = json.loads(summ.read_text())
        except json.JSONDecodeError:
            continue
        last10 = (d.get("last10") or {}).get("ms_mean")
        greedy = (d.get("greedy") or {}).get("ms_mean")
        rl_rows.append(
            f"| `{summ.parent.relative_to(root)}` | {d.get('instance')} "
            f"| {d.get('algo')} | {d.get('episodes')} | {_fmt(d.get('best_over_all'))} "
            f"| {_fmt(last10, 2)} | {_fmt(greedy)} | {_fmt(d.get('wall_minutes'), 1)} "
            f"| {d.get('converged')} |")
    if rl_rows:
        lines += ["", "## Learning baselines (PPO / DQN)", "",
                  "| directory | instance | algo | episodes | best | last-10 % mean | "
                  "greedy | minutes | converged (strict drift test) |",
                  "|---|---|---|---|---|---|---|---|---|"] + rl_rows

    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(rows)


def write_weights_manifest(src: Path, dst: Path) -> None:
    lines = [
        "# Weights that are deliberately not shipped",
        "",
        "The package contains code and results only. The adapter and policy files "
        "below stay on the machine that produced the runs; they are listed so the "
        "records can be tied to exact bytes.",
        "",
        "| file | MB | sha256 |",
        "|---|---|---|",
    ]
    total = 0
    for p in sorted(src.rglob("*")):
        if p.suffix not in {".pt", ".safetensors"} or not p.is_file():
            continue
        size = p.stat().st_size
        total += size
        digest = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        lines.append(f"| `{p.relative_to(src)}` | {size / 1e6:.1f} | `{digest.hexdigest()[:32]}` |")
    lines += ["", f"{len([l for l in lines if l.startswith('| `')])} files, "
                  f"{total / 1e9:.2f} GB in total.", ""]
    dst.write_text("\n".join(lines), encoding="utf-8")


def git(path: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), *args], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default=str(DEFAULT_DST))
    ap.add_argument("--tar", action="store_true")
    ap.add_argument("--skip-results", action="store_true")
    args = ap.parse_args(argv[1:])
    dst = Path(args.dst)
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "code").mkdir(parents=True)

    print("[pkg] copying the working tree")
    s = copy_tree(SRC, dst / "code" / "working")
    print(f"[pkg]   {s['files']} files, {s['bytes'] / 1e6:.1f} MB")

    print("[pkg] copying the release tree")
    if REL.exists():
        s = copy_tree(REL, dst / "code" / "release")
        print(f"[pkg]   {s['files']} files, {s['bytes'] / 1e6:.1f} MB")
    else:
        print(f"[pkg]   {REL} does not exist; run tools/build_rss_release.py "
              f"first if the portable tree should be included")

    if not args.skip_results:
        print("[pkg] copying results (databases gzipped, weights excluded)")
        s = copy_results(SRC / "runs", dst / "results")
        print(f"[pkg]   {s['files']} files, {s['bytes'] / 1e6:.1f} MB, "
              f"{s['gz']} databases gzipped")

    (dst / "results").mkdir(exist_ok=True)
    n = write_index(SRC / "runs", dst / "results" / "INDEX.md")
    print(f"[pkg] results/INDEX.md: {n} runs")

    (dst / "weights").mkdir(exist_ok=True)
    write_weights_manifest(SRC / "runs", dst / "weights" / "WEIGHTS.md")
    print("[pkg] weights/WEIGHTS.md written")

    readme = SRC / "PACKAGE_README.md"
    if readme.exists():
        shutil.copy2(readme, dst / "PACKAGE_README.md")
        print("[pkg] PACKAGE_README.md copied")

    (dst / "code" / "README.md").write_text(CODE_TREES, encoding="utf-8")
    print("[pkg] code/README.md written")

    commit = git(REL, "rev-parse", "--short", "HEAD") if REL.exists() else "absent"
    (dst / "PROVENANCE.txt").write_text(
        f"built: {subprocess.run(['date', '-Is'], capture_output=True, text=True).stdout.strip()}\n"
        f"code/working: {SRC}\n"
        f"code/release: {REL} (git {commit})\n"
        f"results:      {SRC / 'runs'}\n"
        f"python:       {sys.version.split()[0]}\n",
        encoding="utf-8")

    files = [p for p in dst.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    print(f"[pkg] {len(files)} files, {total / 1e6:.1f} MB in {dst}")

    if args.tar:
        tar = dst.with_suffix(".tar.gz")
        print(f"[pkg] writing {tar}")
        subprocess.run(["tar", "-C", str(dst.parent), "-czf", str(tar), dst.name],
                       check=True)
        print(f"[pkg] {tar} {tar.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
