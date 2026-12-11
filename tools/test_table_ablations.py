import sqlite3
from contextlib import closing
import hashlib
import io
import os
from contextlib import redirect_stdout
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import run_table_ablations as t


class TableAblations(unittest.TestCase):
    def setUp(self):
        self.templates = {r["arm"]:r for r in t.read(t.PILOT_STAGE/"configs.json")}

    def test_archived_full_and_pilot(self):
        for name in t.INSTANCES:
            if name in t.BLOCKING_HUANG:
                continue
            family, lot = name.split("_")
            run = t.ROOT/"docs/results/run_records/RSS"/family/lot
            cell = t.inspect_run(run,name,"full",self.templates["full"],"archive",True,True)
            t.validate_cell(cell,name,"full",self.templates["full"])
            if name == t.PILOT:
                t.check_pilot(cell,{r["arm"]:r for r in t.csv_rows(t.PILOT_STAGE/"table.csv")})
            with self.assertRaises(ValueError):
                t.inspect_run(run,name,"no_distillation",self.templates["no_distillation"],"archive",True,True)

    def test_sql_round_filters_and_duplicate_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp)/"record.sqlite"
            rows = [(r,s,"system","completed",s!=0,s!=1,s!=2,25) for r in range(1,49) for s in range(16)]
            rows.append((0,0,"system","completed",1,1,1,2))
            with closing(sqlite3.connect(db)) as con, con:
                con.execute("create table draw(round_id,slot,lane,terminal,exact,replay_ok,rss_proposed,J)")
                con.executemany("insert into draw values (?,?,?,?,?,?,?,?)",rows)
            rounds = t.load_rounds(db)
            self.assertEqual(len(rounds),48)
            self.assertTrue(all((r["round_best"],r["completed"])==(25,13) for r in rounds))
            with closing(sqlite3.connect(db)) as con, con:
                con.execute("update draw set slot=0 where round_id=2 and slot=1")
            with self.assertRaises(ValueError):
                t.load_rounds(db)

    def test_complete_export_including_unsolved_arms(self):
        inputs = t.expected_inputs()
        cells = {}
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/"ablation"
            with self.assertRaises(ValueError):
                t.publish(cells,dest,{"inputs":inputs})
            self.assertFalse(dest.exists())
            for name in t.INSTANCES:
                for arm in t.ARMS:
                    score = 11 if arm=="full" else None
                    cfg = dict(self.templates[arm],instance=name)
                    cfg.pop("arm")
                    rounds = t.checked_rounds((r,s,score) for r in range(1,49) for s in range(16))
                    row = dict(instance=name,arm=arm,seed=1,B0=15,online_best=score,
                               first_round_at_final_best=1 if score else None,
                               online_proposals=768,completed=768 if score else 0,feasible_rate=1 if score else 0)
                    cell = dict(summary=row,rounds=rounds,source="fixture",config=cfg)
                    t.validate_cell(cell,name,arm,self.templates[arm])
                    cells[name,arm] = cell
            t.publish(cells,dest,{"inputs":inputs})
            self.assertEqual(len(t.csv_rows(dest/"summary.csv")),64)
            self.assertEqual(len(t.csv_rows(dest/"rounds.csv")),3072)
            self.assertEqual(len(t.read(dest/"configs.json")["cells"]),64)
            self.assertIn(r"\textemdash", (dest/"Ablation.tex").read_text())

    def test_campaign_reuses_19_cells_then_resumes_without_training(self):
        def fixture(run,name,arm,best,initial,completed):
            run.mkdir(parents=True,exist_ok=True)
            cfg = dict(self.templates[arm],instance=name)
            cfg.pop("arm")
            t.dump(run/"record_config.json",cfg)
            t.dump(run/"bootstrap.json",dict(B0=initial))
            t.dump(run/"live.json",dict(rounds=48,rss_best=best))
            with closing(sqlite3.connect(run/"record.sqlite")) as db, db:
                db.execute("create table draw(round_id,slot,lane,terminal,exact,replay_ok,rss_proposed,J)")
                db.executemany("insert into draw values(?,?,'system',?,1,1,1,?)",
                               ((i//16+1,i%16,"completed" if i<completed else "rejected",best)
                                for i in range(768)))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work, scratch = root/"old",root/"scratch"
            scratch.mkdir()
            t.dump(work/"protocol.json",dict(huang_run=str(root/"huang")))
            pilot_rows = t.csv_rows(t.PILOT_STAGE/"table.csv")
            for row in pilot_rows:
                run = work/"pilot"/row["arm"]
                fixture(run,t.PILOT,row["arm"],float(row["online_best"]),float(row["B0"]),int(row["completed"]))
                row["run_dir"] = str(run)
            t.emit_csv(work/"pilot/comparison.csv",pilot_rows)
            for row in t.csv_rows(t.HANDOFF/"01-huang-rss/table.csv"):
                fixture(root/"huang"/row["instance"],row["instance"],"full",float(row["rss_best"]),None,30)
            (root/"PNfiles").mkdir()
            hashes = {}
            for name in t.INSTANCES:
                hashes[name] = {}
                for k in ("matrix","init"):
                    (root/"PNfiles"/f"{name}_{k}.txt").touch()
                    hashes[name][k] = hashlib.sha256(b"").hexdigest()
            real_source, real_root = t.prior_source,t.ROOT
            def source(name,arm,pilot,huang):
                item = real_source(name,arm,pilot,huang)
                if item and item[2]:
                    return (real_root/item[0].relative_to(root),*item[1:])
                return item
            def launch(cmd,**kwargs):
                name, run = cmd[cmd.index("--instance")+1],Path(cmd[-1])
                # The rss entry point refuses a non-empty --out directory.
                self.assertFalse(any(run.iterdir()),"run directory must be empty at launch")
                fixture(run,name,run.parent.name,30,40,200)
            args = SimpleNamespace(handoff_work=work,work=scratch,lock_fd=0)
            with patch.object(t,"ROOT",root),patch.object(t,"prior_source",source), \
                 patch.object(t,"expected_inputs",return_value=hashes), \
                 patch.dict(os.environ,{"RSS_PN_ROOT":tmp,"RSS_MODEL":self.templates["full"]["model"]}), \
                 patch.object(t.subprocess,"check_output",return_value="c637a33cba9476eecad3c67d0f140b895eb66b5e"), \
                 patch.object(t.subprocess,"run",side_effect=launch) as train,redirect_stdout(io.StringIO()):
                t.campaign(args)
                self.assertEqual(train.call_count,45)
                t.campaign(args)
                self.assertEqual(train.call_count,45)
            self.assertEqual(len(t.csv_rows(root/"result/ablation/rounds.csv")),3072)


if __name__ == "__main__":
    unittest.main()
