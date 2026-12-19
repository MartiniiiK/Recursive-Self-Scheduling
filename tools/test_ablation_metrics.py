"""Audit against the published RSS ledger plus small controlled paired ledgers."""
import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from tools import ablation_metrics as m


def _fixture(root, arm, cost=80, boot=120):
    """Two rounds of two slots. First slot deadlocks, second only finishes in round 2."""
    path = root / arm
    path.mkdir()
    epochs = 0 if arm == "no_sd" else 5
    case = dict(instance="test", seed=7, arm=arm, run_dir=str(path))
    cfg = dict(instance="test", seed=7, ablation=arm, rounds=2, slots=2, plans_per_round=2,
               bootstrap_pool=384, bootstrap_keep=48, bootstrap_fraction=.5,
               bootstrap_epochs=epochs, bootstrap_rules=False, search_policy="evolve",
               update_every=1, turn_protocol="absolute_makespan_turn_v2",
               trajectory_reuse=arm != "no_replay", update_mode="grpo" if arm == "grpo" else "pg")
    (path / "record_config.json").write_text(json.dumps(cfg))
    targets = [dict(draw="boot", label_ids=[31], J=boot)] if boot else []
    pool = dict(source="reconstructed_pool", pool=384, prompt_sha="test", pool_sha256="f"*64,
                kept=len(targets), sft_targets=targets, targets=len(targets), completed=len(targets),
                registered_orders=len(targets), sft=dict(epochs=epochs if boot else 0))
    (path / "bootstrap.json").write_text(json.dumps(dict(B0=boot, registered=[pool])))
    db = sqlite3.connect(path / "record.sqlite")
    db.executescript("""
        create table draw(round_id, slot, draw_id, actual_json, terminal, exact, replay_ok, J,
            rss_proposed, policy_id, lane, parent_j, position, duplicate_of, anchor_json);
        create table round(round_id, metrics_json, incumbent_before, incumbent_after, seconds);
        create table block(block_id, status, policy_version, stats_json);
    """)
    if boot:
        db.execute("insert into draw values(0,-1,'boot','[0]','completed',1,1,?,0,"
                   "null,null,null,null,null,null)", (boot,))
    for r in range(1, 3):
        credit = []
        for slot in range(2):
            name = f"r{r}d{slot}"
            j = cost if slot and r == 2 else None
            ok = j is not None
            root_draw = not slot or arm == "no_replay"
            outcome = "completed" if ok else "physical_deadlock" if not slot else "unscored"
            system = dict(root=root_draw, physical_deadlock=not slot)
            db.execute("insert into draw values(?,?,?,'[1]',?,?,?,?,?,'p','system',null,null,null,?)",
                       (r, slot, name, "completed" if ok else "rejected", ok, ok, j, ok,
                        json.dumps(dict(system=system))))
            credit.append(dict(draw_id=name, root=root_draw, outcome=outcome, J=j, turns=[]))
        stats = dict(updated=False, shadow_only=arm == "no_online", rounds=[r], policy_version="p",
                     policy_version_after="p", advantage_mode=arm, turn_credit=credit, turn_rounds=[{}])
        if arm == "grpo":
            stats["turn_rounds"] = [dict(grpo=dict(groups=1, nonzero_proposals=0))]
            for item in credit:
                item.update(delivery_gain=None, utility=None,
                            grpo=dict(reason="incomplete", advantage=0.))
        db.execute("insert into block values(?,'skipped','p',?)", (r, json.dumps(stats)))
        incumbent = min((v for v in (boot, j) if v is not None), default=None)
        db.execute("insert into round values(?,'{}',?,?,0.2)", (r, boot, incumbent))
    db.commit()
    db.close()
    return case


class AblationMetrics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def table(self, name):
        with (self.root / f"{name}_statistics.csv").open(encoding="utf-8", newline="") as src:
            return list(csv.DictReader(src))

    def collect(self, cases):
        return m.analyze_runs(dict(runs=cases), self.root, rounds=2, draws=2)

    def test_archived_xz(self):
        run = (Path(__file__).resolve().parents[1] /
               "docs/results/RSS_21b2291_ChenFig6_444_48r_s1/ChenFig6_444")
        if not (run / "record.sqlite.xz").exists():
            self.skipTest("historical XZ not installed")
        case = dict(instance="ChenFig6_444", arm="rss", seed=1, run_dir=str(run))
        before = sorted(p.name for p in run.iterdir())
        self.assertTrue(m.check_run(run, "ChenFig6_444", 1, "rss"))
        audit = m.analyze_runs(dict(runs=[case]), self.root, rounds=48, epochs=3)
        self.assertTrue(audit["valid"], audit["errors"])
        self.assertFalse(audit["complete"])
        row, = self.table("run")
        self.assertEqual((row["B0"], row["final_best"], row["first_best_round"],
                          row["best_source"]), ("123.0", "83.0", "42", "replay"))
        self.assertEqual((row["completed"], row["deadlocks"], row["fresh_proposals"],
                          row["replay_completed"]), ("364", "404", "410", "233"))
        self.assertEqual((row["anytime_gap_pct"], row["generated_tokens"]), ("", ""))
        self.assertEqual(len(self.table("proposal")), 768)
        self.assertEqual(sorted(p.name for p in run.iterdir()), before)

    def test_paired(self):
        cases = [_fixture(self.root, arm, j) for arm, j in
                 zip(m.ARMS, [80, 100, 75, 80, 140, 80])]
        audit = self.collect(cases[::-1])
        self.assertTrue(audit["complete"], audit["errors"])
        rows = {r["arm"]: r for r in self.table("run")}
        self.assertEqual(rows["no_sd"]["vs_rss"], "loss")
        self.assertEqual(float(rows["no_sd"]["delta_pct"]), 25)
        self.assertEqual(rows["no_replay"]["vs_rss"], "win")
        self.assertEqual(rows["no_online"]["vs_rss"], "tie")
        self.assertEqual(rows["trajectory"]["first_best_round"], "0")
        self.assertEqual(rows["trajectory"]["online_best"], "140")
        self.assertAlmostEqual(float(rows["rss"]["anytime_gap_pct"]), 100*(100-75)/75)
        self.assertEqual(rows["rss"]["feasible_rate"], "0.25")
        self.assertEqual(rows["rss"]["incomplete"], "1")
        self.assertEqual(rows["rss"]["deadlocks"], "2")
        self.assertEqual(len(self.table("paired")), 5)
        self.assertEqual(rows["no_replay"]["replay_feasible_rate"], "")
        self.assertTrue(self.collect(cases[:2])["valid"])
        self.assertEqual(self.table("run")[0]["anytime_gap_pct"], "")

    def test_no_replay_checks_actual_prompt(self):
        case = _fixture(self.root, "no_replay")
        db = sqlite3.connect(self.root / "no_replay" / "record.sqlite")
        self.addCleanup(db.close)
        db.execute("create table prompt(kind,sha,text)")
        db.execute("insert into prompt values('system_segment','p','First wave this round: ...')")
        db.commit()
        self.assertFalse(self.collect([case])["valid"])

    def test_unsolved_and_mismatched_start(self):
        cases = [_fixture(self.root, arm, None, None) for arm in m.ARMS]
        audit = self.collect(cases)
        self.assertEqual(len(audit["unsolved"]), 6)
        for row in self.table("run"):
            for key in ("final_best", "first_best_round", "median", "anytime_gap_pct", "delta_pct"):
                self.assertEqual(row[key], "")
        path = self.root / "no_sd" / "bootstrap.json"
        data = json.loads(path.read_text())
        data["registered"][0]["pool_sha256"] = "1"*64
        path.write_text(json.dumps(data))
        self.assertFalse(self.collect(cases)["valid"])
        self.assertFalse(self.table("paired"))

    def test_detect_leakage_and_training(self):
        for arm, statement in (
            ("no_replay", """update draw set anchor_json='{"system":{"root":true,
                "archive_cases":["x"]}}' where round_id=2 and slot=1"""),
            ("no_online", """update block set stats_json=replace(stats_json,
                '"updated": false','"updated": true')"""),
            ("trajectory", "delete from draw where round_id=1")):
            row = _fixture(self.root, arm)
            db = sqlite3.connect(Path(row["run_dir"]) / "record.sqlite")
            db.execute(statement)
            db.commit()
            db.close()
            self.assertFalse(self.collect([row])["valid"])

    def test_macro_equal_instances(self):
        cases = [_fixture(self.root, "rss")]
        self.collect(cases)
        sample = self.table("run")[0]
        rows = [dict.fromkeys(sample, None) | dict(instance=name, arm="rss", feasible_rate=rate,
                                                  solved=True)
                for name, rate in [("A", .2), ("A", .4), ("B", .9)]]
        self.assertAlmostEqual(next(m._macro(rows))["feasible_rate"], .6)
