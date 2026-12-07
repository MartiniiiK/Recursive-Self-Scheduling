"""Exact CP-SAT blocking schedule; accept OPT only after independent RSS replay.

Use sub-ticks to order all simultaneous transfers. Projection onto the integer production
clock charges processing duration only, while the sub-tick encodes TPN firing order.
"""
import os
import sys
import json
import math
from ortools.sat.python import cp_model
from cell import HERE, CAP, PHASES, instance

sys.path.insert(0,str(HERE / "runtime"))
os.environ["RSS_PNFILES"] = str(HERE)
from core import Sim
from lab.full_schedule import Net

def certify(phase):
    lots,places,hold,layers,edges,_ = instance(phase)
    model = cp_model.CpModel()
    horizon = sum(lots[f]*sum(max(places[p][1] for p in layer) for layer in ll)
                  for f,ll in layers.items())
    count = sum(lots[f]*(len(ll)-1) for f,ll in layers.items())
    scale = count+1
    endtime = model.new_int_var(0,horizon,"makespan")
    usage = {r:[] for r in CAP}
    all_keys,records = [],[]
    for family,ll in layers.items():
        prev_first = None
        for lot in range(lots[family]):
            keys,clocks = [],[]
            for i in range(len(ll)-1):
                key = model.new_int_var(0,horizon*scale+count,"event")
                tm = model.new_int_var(0,horizon,"time")
                model.add_division_equality(tm,key,scale)
                keys.append(key)
                clocks.append(tm)
            all_keys.extend(keys)
            if prev_first is not None:
                model.add(prev_first < keys[0])
            prev_first = keys[0]
            model.add(endtime>=clocks[-1])
            selected = []
            for i,layer in enumerate(ll[1:-1]):
                model.add(keys[i+1]>keys[i])
                width = model.new_int_var(1,horizon*scale+count,"held")
                model.add(width==keys[i+1]-keys[i])
                options = []
                for p in layer:
                    pick = model.new_bool_var(p)
                    model.add(clocks[i+1]>=clocks[i]+places[p][1]).only_enforce_if(pick)
                    interval=model.new_optional_interval_var(keys[i],width,keys[i+1],pick,p)
                    for r in hold[p]:
                        usage[r].append(interval)
                    options.append(pick)
                model.add_exactly_one(options)
                selected.append(options)
            records.append((ll,selected,keys))
    model.add_all_different(all_keys)
    for r,intervals in usage.items():
        model.add_cumulative(intervals,[1]*len(intervals),CAP[r])
    # All lots pass inspection once. Inspection cannot begin before one route reaches it.
    ready = min(sum(min(places[p][1] for p in stage) for stage in ll[1:-2])
                for ll in layers.values())
    load = sum(lots[f]*places[ll[-2][0]][1] for f,ll in layers.items())
    model.add(endtime>=load+ready)
    model.minimize(endtime)
    solver=cp_model.CpSolver()
    solver.parameters.max_time_in_seconds=180
    solver.parameters.num_search_workers=8
    status=solver.solve(model)
    if status not in (cp_model.FEASIBLE,cp_model.OPTIMAL):
        raise RuntimeError(solver.status_name(status))
    seq=[]
    for ll,selected,keys in records:
        route=[ll[0][0]]+[next(p for p,b in zip(layer,opts) if solver.value(b))
                           for layer,opts in zip(ll[1:-1],selected)]+[ll[-1][0]]
        seq.extend((solver.value(k),edges.index((p,q))) for k,p,q in zip(keys,route,route[1:]))
    actions=[t for _,t in sorted(seq)]
    pn=Sim(phase).pn
    m,r=pn.get_initial_state()
    clock=0
    for t in actions:
        assert pn.get_enabled_transitions(m)[t]
        m,r,dt=pn.step(m,r,t)
        clock+=int(dt)
    assert pn.is_goal(m,r)
    lb=math.ceil(solver.best_objective_bound-1e-7)
    assert lb<=clock<=solver.value(endtime)
    return dict(phase=phase,fingerprint=Net.read(phase).fingerprint,
                status="OPT" if lb==clock else "bounds",LB=lb,UB=clock,
                cp_status=solver.status_name(status),actions=actions)
if __name__=="__main__":
    for phase in PHASES:
        obj=certify(phase)
        (HERE/(phase+"_certificate.json")).write_text(json.dumps(obj,indent=1))
        print(phase,obj['status'],obj['LB'],obj['UB'],flush=True)
