"""Pinned research dependencies; keep third-party source and weights out of RSS commits."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "bench": ("dsbx7/DynaSchedBench", "08975bf4a0473c5dff9177393bc6743db9ddc946"),
    "race": ("cls1277/RACE-Sched", "e44c3aa92f29d93208c3942d6d704216c1d06e62"),
    "dan": ("wrqccc/FJSP-DRL", "2cf81b13f5044451e78cf780f8fb3e7eeac054c1"),
    "hmpsac": ("Linshan-Ding/HMPSAC_Fluid_Model_MOMDFJSP", "43f625d6e12e0123ed58999c059f4f12feab479e"),
}


def location(key):
    return Path(os.environ.get("RSS_UPSTREAM_" + key.upper(), ROOT / ".sources" / key)).resolve()


def check_revision(key):
    path = location(key)
    cmd = ["git", "-c", f"safe.directory={path.as_posix()}", "-C", str(path), "rev-parse", "HEAD"]
    if subprocess.check_output(cmd, text=True).strip() != SOURCES[key][1]:
        raise RuntimeError(f"Unexpected {key} revision in {path}")


def prepare():
    for key, (repo, sha) in SOURCES.items():
        path = location(key)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "init", str(path)], check=True)
            subprocess.run(["git", "-C", str(path), "remote", "add", "origin",
                            f"https://github.com/{repo}.git"], check=True)
        if not (path / ".git").is_dir():
            raise RuntimeError(f"Expected a dedicated git checkout: {path}")
        head = subprocess.run(["git", "-c", f"safe.directory={path.as_posix()}", "-C", str(path),
                               "rev-parse", "--verify", "HEAD"], capture_output=True)
        if head.returncode:
            subprocess.run(["git", "-C", str(path), "fetch", "--depth=1", "origin", sha], check=True)
            subprocess.run(["git", "-C", str(path), "checkout", "--detach", sha], check=True)
        check_revision(key)


def activate():
    check_revision("bench")
    sys.path.insert(0, str(location("bench") / "src"))


def load_race(package="RacePaper"):
    # The standalone release targets the old package name and lives one level below Agents.
    import dsbx.Agents
    check_revision("race")
    scratch = tempfile.TemporaryDirectory()
    directory = Path(scratch.name)
    for source in location("race").glob("*.py"):
        code = source.read_text(encoding="utf-8").replace("DynaSchedBench.", "dsbx.")
        (directory / source.name).write_text(code, encoding="utf-8")
    name = "dsbx.Agents." + package
    spec = importlib.util.spec_from_file_location(name, directory / "__init__.py",
                                                  submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    module._source_directory = scratch
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    prepare()
