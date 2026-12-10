"""Locate installed research code and final checkpoints without network access."""
import io
from functools import lru_cache
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPRO_REV = "9d5676ce397a6415d4cd59f8b0334a128b565fa6"


def local_dir(key, candidates, required):
    explicit = os.environ.get(key)
    paths = [Path(explicit)] if explicit else candidates
    for path in paths:
        if all((path / f).is_file() for f in required):
            os.environ[key] = str(path.resolve())
            return path.resolve()
    raise FileNotFoundError(f"Set {key} to a local directory containing {required}. Checked {paths}")


def configure(method, work):
    cache = Path(os.environ.get("RSS_GITHUB", Path.home() / "RSS_github")).resolve()
    bases = list(dict.fromkeys([cache, cache/"runs", cache/"benchmarks", cache.parent, ROOT,
                                ROOT/"runs", ROOT/"benchmarks", ROOT.parent, work, work.parent, Path.home()]))
    deps = work/"deps"
    repro_paths = [p/"race_sched_reproduction" for p in bases] + [
        deps/"reproduction/race_sched_reproduction", deps/"offline/race_sched_reproduction"]
    if method == "p3o":
        path = local_dir("P3O_ROOT", [p/"PNC-GAPPO" for p in bases] + [deps/"p3o"],
                         ["Agent.py", "Environment.py", "Config.py"])
        checkpoint = Path(os.environ.get("P3O_CHECKPOINT", path/"Training_result/Models/model_ep5000.pth"))
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Set P3O_CHECKPOINT to the archived GAT/gen_pool file: {checkpoint}")
        os.environ["P3O_CHECKPOINT"] = str(checkpoint.resolve())
        return []
    required = ["upstream.py", "run_pn.py", "learning.py", "pn_env.py"]
    if not os.environ.get("RACE_REPRO") and not any(all((p/f).is_file() for f in required) for p in repro_paths):
        # An existing checkout may already contain the reproduction branch as Git objects.
        data = subprocess.run(["git", "-C", str(cache), "archive", "--format=zip", REPRO_REV, "race_sched_reproduction"],
                              capture_output=True, env=dict(os.environ, GIT_ALLOW_PROTOCOL="file", GIT_NO_LAZY_FETCH="1"))
        if data.returncode == 0:
            (deps/"offline").mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=deps) as tmp, zipfile.ZipFile(io.BytesIO(data.stdout)) as archive:
                archive.extractall(tmp)
                src = Path(tmp)/"race_sched_reproduction"
                if all((src/f).is_file() for f in required):
                    shutil.copytree(src, deps/"offline/race_sched_reproduction", dirs_exist_ok=True)
    repro = local_dir("RACE_REPRO", repro_paths, required)
    needed = {"dan": [("dan", "model/PPO.py")],
              "race": [("bench", "src/dsbx/__init__.py"), ("race", "__init__.py")]}
    names = {"dan": "FJSP-DRL", "bench": "DynaSchedBench", "race": "RACE-Sched"}
    for key, file in needed.get(method, []):
        local_dir("RSS_UPSTREAM_"+key.upper(), [repro/".sources"/key, deps/key] +
                  [p/n for p in bases for n in (names[key], key, "race_sched_reproduction/.sources/"+key)], [file])
    dirs = []
    for name in ("race_weights", "race_weights_live"):
        explicit = os.environ.get(name.upper()+"_DIR")
        candidates = [Path(explicit)] if explicit else [p/name for p in [*bases, repro]]
        if explicit and not candidates[0].is_dir():
            raise FileNotFoundError(f"Missing {name} directory: {explicit}")
        dirs.extend(p.resolve() for p in candidates if p.is_dir())
    return list(dict.fromkeys(dirs))


@lru_cache(maxsize=4096)
def checkpoint_metadata(path, size, mtime_ns):
    # Cache metadata only. The stat fields invalidate it if an archive is replaced.
    import torch
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as err:
        print(f"Skipping unreadable weight archive {path}: {type(err).__name__}", flush=True)
        return {}
    if isinstance(data, dict) and "weights" in data and isinstance(data.get("meta"), dict):
        return data["meta"]
    return {}


def archived_checkpoint(dirs, expected):
    from tools.target_baseline import digest
    matches = []
    for directory in dirs:
        for pattern in ("*.pt", "*.pth"):
            for file in sorted(directory.rglob(pattern)):
                stat = file.stat()
                meta = checkpoint_metadata(file, stat.st_size, stat.st_mtime_ns)
                if all(meta.get(k) == v for k, v in expected.items()):
                    matches.append(file)
    if len(matches) > 1 and len({digest(path) for path in matches}) != 1:
        raise ValueError(f"Ambiguous eligible final checkpoints: {matches}")
    return matches[0] if matches else None
