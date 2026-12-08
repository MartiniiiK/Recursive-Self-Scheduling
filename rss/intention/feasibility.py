"""Completion contrasts from executed RSS firings. Clock values never enter this outcome."""
import json


def marking_key(marking):
    return json.dumps(list(map(int, marking)), separators=(",", ":"))


class FeasibilityMemory:
    def __init__(self, con, initial):
        self.con = con
        existing = con.execute("select 1 from sqlite_master where name='system_feas_visit'").fetchone()
        con.execute(
            """create table if not exists system_feas_visit (
            draw text, cut integer, rr integer, marking text, action integer,
            completed integer, terminal_deadlock integer, primary key(draw,cut))"""
        )
        con.execute(
            "create index if not exists feas_mark on system_feas_visit(marking,completed,action)"
        )
        con.execute(
            """create table if not exists system_feas_pair (
            failure text primary key, cut integer, marking text, rejected integer,
            completed_action integer, witness text, witness_cut integer, direct integer)"""
        )
        con.execute("create index if not exists feas_pair_mark on system_feas_pair(marking,rejected)")

        if not existing:
            # Old checkpoints have complete success witnesses, but fresh failures may
            # be truncated. Never infer an unrecorded failure transition on resume.
            for draw, rr, cut, raw in con.execute(
                """select o.draw_id,o.round_id,o.cut,d.witness_json
                    from system_outcome o join draw d using(draw_id) where o.exact and d.rss_proposed
                    and d.witness_json is not null"""
            ):
                w = json.loads(raw)
                con.executemany(
                    "insert or ignore into system_feas_visit values (?,?,?,?,?,1,0)",
                    (
                        (
                            draw,
                            k,
                            rr,
                            marking_key(w["states"][k - 1] if k else initial),
                            w["actions"][k],
                        )
                        for k in range(cut, len(w["actions"]))
                    ),
                )

    def observe(self, rr, rows, initial):
        visits = []
        for row in rows:
            info = row.get("system") or {}
            start = len(row["anchor"].get("prefix") or [])
            actions = row.get("actual") or []
            w = row.get("witness")
            if (
                row.get("mode") != "generate"
                or row.get("lane") != "system"
                or row.get("moved")
                or row.get("inserted")
                or actions != row.get("plan")
            ):
                continue
            completed = bool(
                row.get("rss_proposed")
                and row.get("exact")
                and row.get("replay_ok")
                and w
                and row.get("J") is not None
            )
            if completed:
                marks = [w.states[k - 1] if k else initial for k in range(start, len(actions))]
            elif info.get("physical_deadlock"):
                marks = [step["marking"] for step in info["failed_steps"]]
            else:
                continue
            if len(marks) != len(actions) - start:
                raise ValueError("executed suffix and marking ledger disagree")
            visits.extend(
                (
                    row["draw_id"],
                    k,
                    rr,
                    marking_key(m),
                    int(actions[k]),
                    int(completed),
                    int(not completed and k + 1 == len(actions)),
                )
                for k, m in enumerate(marks, start)
            )
        if not visits:
            return
        self.con.executemany("insert or replace into system_feas_visit values (?,?,?,?,?,?,?)", visits)
        if not self.con.execute("select 1 from system_feas_visit where completed=0 limit 1").fetchone():
            return
        # Recompute when a new success arrives: it can corroborate an old alternative,
        # or disprove an earlier association. Do not blame an earlier choice when the
        # failed suffix subsequently reached a marking already known to admit completion.
        self.con.execute("delete from system_feas_pair")
        self.con.execute(
            """insert into system_feas_pair
            with successes as (
                select marking,action,draw,cut,row_number() over (
                    partition by marking order by rr,draw,cut) as rank
                from system_feas_visit where completed=1
            ), frontier as (
                select f.draw,max(f.cut) as cut from system_feas_visit f
                join successes s on s.marking=f.marking and s.rank=1
                where f.completed=0 group by f.draw
            )
            select f.draw,f.cut,f.marking,f.action,s.action,s.draw,s.cut,f.terminal_deadlock
            from frontier k join system_feas_visit f on f.draw=k.draw and f.cut=k.cut
            join successes s on s.marking=f.marking and s.rank=1
            where not exists (select 1 from system_feas_visit v where v.marking=f.marking
                              and v.completed=1 and v.action=f.action)"""
        )

    def contrasts(self):
        # A single downstream deadlock is ambiguous. Require independent rounds unless
        # the chosen firing itself ended the execution with no enabled transition.
        return self.con.execute(
            """select p.marking,p.rejected,p.completed_action,p.witness,
                p.witness_cut,count(*) as n,count(distinct f.rr) as rounds,max(p.direct) as direct
            from system_feas_pair p join system_feas_visit f on f.draw=p.failure and f.cut=p.cut
            group by p.marking,p.rejected order by direct desc,rounds desc,n desc,p.marking,p.rejected
            """
        ).fetchall()

    @staticmethod
    def describe(bad, good, n, direct):
        scope = (
            "including an immediate deadlock" if direct else "with deadlock later in the continuation"
        )
        return (
            f"At this physical marking T{bad} preceded {n} failed continuations, {scope}. "
            f"T{good} has an executed completion. Timing and final cost may differ here."
        )

    def prompt(self, marking, offered):
        row = self.con.execute(
            """select rejected,completed_action,count(*),max(direct)
            from system_feas_pair where marking=? group by rejected,completed_action
            order by max(direct) desc,count(*) desc,rejected""",
            (marking_key(marking),),
        )
        return next(
            (self.describe(b, g, n, d) for b, g, n, d in row if b in offered and g in offered), ""
        )

    def training_choices(self, lo, hi):
        """At most one supported contrast per generated proposal. Both arms are on-policy below."""
        result = {}
        for mark, bad, good, w, cut, n, rounds, direct in self.contrasts():
            if not direct and rounds < 2:
                continue
            weight = 0.5 if direct else 0.5 * rounds / (rounds + 2)
            example = self.con.execute(
                """select failure from system_feas_pair
                where marking=? and rejected=? order by direct desc,failure limit 1""",
                (mark, bad),
            ).fetchone()[0]
            pairs = self.con.execute(
                """select p.failure,p.cut from system_feas_pair p
                join system_feas_visit v on v.draw=p.failure and v.cut=p.cut
                where p.marking=? and p.rejected=? and v.rr between ? and ?""",
                (mark, bad, lo, hi),
            )
            for draw, k in pairs:
                result.setdefault(draw, []).append((k, bad, good, -weight, w, mark))
            # A completion is a positive example only for an actually sampled alternative.
            for draw, k, alternative in self.con.execute(
                """select draw,cut,action from system_feas_visit
                    where completed=1 and marking=? and action<>? and rr between ? and ? order by draw,cut""",
                (mark, bad, lo, hi),
            ):
                result.setdefault(draw, []).append((k, alternative, bad, weight, example, mark))
        return result
