"""Regression checks on recorded Huang1111 witnesses. No policy calls or rollouts."""
import gzip
import json
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path as FilePath
from types import SimpleNamespace

sys.path.insert(0, str(FilePath(__file__).resolve().parents[1]))
from rss.core.full_schedule import Net
from rss.core.rollout import Roller
from rss.evolve.coordination import Path, intervals, measure
from rss.evolve.sampling import Store
from rss.intention.system_experience import SystemExperience


def main():
    root = FilePath(__file__).resolve().parents[1]
    archive = root / "docs/results/huang_1111_resource_f404e65/record.sqlite.gz"
    fixture = [
        ("r20-system-3", "r23-system-1", 8, 100),
        ("r20-system-3", "r23-system-9", 14, 75),
        ("r03-system-8", "r29-system-10", 5, 15),
        ("r16-system-7", "r34-system-1", 8, 31),
        ("r11-system-13", "r35-system-11", 17, 35),
        ("r36-system-3", "r38-system-1", 8, 155),
    ]
    name = "Huang2012Fig1Revised_1111"
    store = Store(":memory:", cfg_temperature=0.9)
    with closing(store.con), tempfile.TemporaryDirectory() as folder:
        exp = SystemExperience(store, Net.read(name), Roller(name))
        dbpath = FilePath(folder) / "record.sqlite"
        with gzip.open(archive, "rb") as src, dbpath.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        with closing(sqlite3.connect(dbpath)) as db:

            def path(draw):
                (raw,) = db.execute(
                    "select witness_json from draw where draw_id=? and exact and replay_ok", (draw,)
                ).fetchone()
                return Path(exp, draw, SimpleNamespace(**json.loads(raw)), 0)

            for old, new, cut, saving in fixture:
                a, b = path(new), path(old)
                assert a.keys[cut] == b.keys[cut] and a.actions[cut] == b.actions[cut]
                facts = [f for f in measure(exp, a, b, cut, cut) if f["arm"]["draw"] == new]
                assert facts and sum(f["lead"] for f in facts) == saving
                assert all(f["lead"] != 0 for f in facts)
                assert facts[0]["arm"]["cut"] > cut
                if new == "r35-system-11":
                    assert facts[0]["arm"]["cut"] >= 21
                if new == "r23-system-9":
                    assert a.work[-1] - a.work[cut] == b.work[-1] - b.work[cut]
                print(
                    new,
                    "first effective cut",
                    facts[0]["arm"]["cut"],
                    "interval leads",
                    [(f["lead"], f["terminal"], f["route"]) for f in facts],
                )
    print("check_coordination OK")


if __name__ == "__main__":
    main()
