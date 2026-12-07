"""Assemble the portable Figure 1 dataset from the two committed phase logs."""
import json
import sqlite3
from cell import HERE, PHASES, EVENT

def extract(run):
    protocol=json.loads((run/"protocol.json").read_text())
    total,slots=protocol["rounds"],protocol["slots"]
    rows=[]
    opt=[]
    for i,phase in enumerate(PHASES):
        cert=json.loads((HERE/(phase+"_certificate.json")).read_text())
        phase_info=json.loads((run/phase/"phase.json").read_text())
        if cert["fingerprint"]!=phase_info["fingerprint"]:
            raise ValueError("OPT certificate belongs to a different TPN")
        if cert["phase"]!=phase or cert["status"]!="OPT" or cert["LB"]!=cert["UB"]:
            raise ValueError("Uncertified OPT: "+phase)
        opt.append(cert["UB"])
        con=sqlite3.connect((run/phase/"record.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        con.row_factory=sqlite3.Row
        for row in con.execute("select round_id,slot,draw_id,lane,context_sha,policy_id,terminal,"
                "replay_ok,J from draw where round_id>0 order by round_id,slot"):
            d=dict(row)
            if d["lane"] not in ("guided","open"):
                raise ValueError("Unexpected extra evaluations")
            if not 1 <= d["round_id"] <= total // 2:
                raise ValueError(f"Unexpected local round {d['round_id']} in {phase}")
            d.update(phase=phase,r=d["round_id"]+i*(total//2))
            if (d["terminal"]=="completed" and bool(d["replay_ok"])) != (d["J"] is not None):
                raise ValueError("Inconsistent completion status")
            if d["J"] is not None and d["J"]<opt[-1]:
                raise ValueError("Observed cost below certificate")
            rows.append(d)
        if i:
            first=next(r for r in rows if r["phase"]==phase)
            sha=first["context_sha"]
            messages=json.loads(con.execute("select text from prompt where sha=?",(sha,)).fetchone()[0])
            user=messages[-1]["content"]
            if EVENT not in user:
                raise ValueError("Changed-instance notice absent from first proposal context")
            rnd=con.execute("select evidence_json,claim_json from round where round_id=1").fetchone()
            context=dict(draw_id=first["draw_id"],sha=sha,messages=messages,
                         excerpt=EVENT.split(". ")[-1],claim=json.loads(rnd[1])["intention"],
                         evidence=json.loads(rnd[0]))
        con.close()
    for r in range(1,total+1):
        if sorted(d["slot"] for d in rows if d["r"]==r)!=list(range(slots)):
            raise ValueError(f"Incomplete proposal inventory at round {r}")
    # Keep local model/checkpoint paths in the full run log, not in the portable plot file.
    fields = ("rounds", "slots", "seed", "no_model", "bootstrap_pool")
    return dict(schema_version=1, protocol={k:protocol[k] for k in fields},
                opt=opt, rows=rows, event=context)

