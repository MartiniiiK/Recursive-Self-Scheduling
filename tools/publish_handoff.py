"""Publish one small verified snapshot at a time without blocking the experiment queue."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from handoff_tables import STAGES

ROOT = Path(__file__).resolve().parents[1]
DEST = Path("docs/results/target_handoff")
BRANCH = "refs/heads/RSS-V2"
REMOTE = "https://github.com/MartiniiiK/Recursive-Self-Scheduling.git"


def git(repo, *args, network=False):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_NO_LAZY_FETCH="1", LC_ALL="C")
    if not network:
        env["GIT_ALLOW_PROTOCOL"] = "file"
    return subprocess.run(["git","-C",str(repo),*map(str,args)], env=env, check=True,
                          capture_output=True, text=True, timeout=180 if network else None).stdout.strip()


def publish(work, stage, url):
    source = work/"outbox"/stage
    repo = work/"publication"
    if not (repo/".git").is_dir():
        git(work, "clone","--shared","--no-checkout",ROOT,repo)
    if git(repo, "branch","--show-current") != "handoff-publication":
        git(repo, "sparse-checkout","set","--cone",DEST.as_posix())
        git(repo, "switch","-c","handoff-publication",git(ROOT,"rev-parse","HEAD"))
    relative = DEST/stage
    dest = repo/relative
    tracked = git(repo,"ls-tree","HEAD","--",relative.as_posix())
    if tracked and {p.name:p.read_bytes() for p in dest.iterdir()} != {p.name:p.read_bytes() for p in source.iterdir()}:
        raise ValueError(f"Already tracked with different results: {relative}")
    if not tracked:
        shutil.copytree(source,dest,dirs_exist_ok=True)
        git(repo,"add","--",relative.as_posix())
        git(repo,"commit","-m",f"Report verified experiment stage {stage}")
    try:
        git(repo,"push",url,"HEAD:"+BRANCH,network=True)
    except subprocess.CalledProcessError as err:
        if not any(s in err.stderr.lower() for s in ("non-fast-forward", "fetch first", "behind")):
            raise
        git(repo,"fetch","--no-tags",url,BRANCH,network=True)
        try:
            git(repo,"rebase","FETCH_HEAD")
        except subprocess.CalledProcessError:
            git(repo,"rebase","--abort")
            raise
        git(repo,"push",url,"HEAD:"+BRANCH,network=True)
    sha = git(repo,"log","-1","--format=%H","--",relative.as_posix())
    if not sha:
        raise RuntimeError(f"Missing result commit for {relative}")
    record = work/"published"/(stage+".json")
    record.parent.mkdir(exist_ok=True)
    tmp = record.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(stage=stage,commit=sha,path=relative.as_posix()),indent=2)+"\n")
    tmp.replace(record)
    print(f"PUBLISHED {stage} {sha} {relative.as_posix()}", flush=True)


def main():
    import fcntl
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--watch", action="store_true", help="wait for all four verified stages and retry failed pushes")
    args = ap.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    with (work/"publication.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        delay = 5
        while True:
            try:
                for stage in STAGES:
                    if (work/"published"/(stage+".json")).is_file():
                        continue
                    if not (work/"outbox"/stage).is_dir():
                        break
                    publish(work,stage,os.environ.get("HANDOFF_PUSH_REMOTE",REMOTE))
                else:
                    return
                if not args.watch:
                    return
                delay = 15
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as err:
                print(f"PUBLICATION PENDING {stage}: {getattr(err,'stderr',None) or err}", file=sys.stderr, flush=True)
                if not args.watch:
                    raise
                delay = min(300, delay*2)
            time.sleep(delay)


if __name__ == "__main__":
    main()
