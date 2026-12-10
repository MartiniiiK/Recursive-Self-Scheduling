"""Compile the shared-fixture cell into levelled timed Petri nets understood by RSS."""
from pathlib import Path
from itertools import product
import json
import numpy as np

HERE = Path(__file__).resolve().parent
CAP = dict(M=1, F=1, G=1, W=1, I=1, B=1, K=2)
PHASES = ("FixtureBase", "FixtureShift")
EVENT = ("Two valve bodies added (3 to 5). Valve fine boring now requires the five-axis mill "
         "instead of the flexible center (11 instead of 7 time units). "
         "Reconsider which fixture commitment and inspection order to test.")

def instance(phase, scenario="fixture"):
    assert phase in PHASES
    after = phase == PHASES[1]
    lots = dict(H=3, V=5 if after else 3, P=2)
    # Each tuple names the occupied resources and minimum dwell time.
    # On transfer, release old-only resources and acquire new-only resources atomically.
    stages = {
        "H": [[("MK",5)], [("FK",8),("MK",12)], [("GK",9)], [("B",0)], [("I",12)]],
        "V": [[("FK",6)], [("WK",4)], [("MK",11) if after else ("FK",7)], [("I",9)]],
        "P": [[("M",4)], [("W",6)], [("G",5)], [("B",0)], [("I",10)]]}
    if scenario in ("reentrant", "reentrant-buffered"):
        lots = dict(H=4, V=8 if after else 4, P=3)
        # Both streams occupy the shared one-place buffer until their return
        # machine is available. Releasing a fixture and clearing a buffer
        # therefore depend on different downstream decisions.
        stages["H"] = [[("MK",5)], [("FK",11),("MK",15)], [("GK",6)],
                       [("B",0)], [("M",4)], [("I",4)]]
        stages["V"][-1] = [("I",6)]
        stages["P"] = [[("M",4)], [("W",5)], [("G",8),("F",11)],
                       [("B",0)], [("G",4)], [("I",4)]]
    elif scenario != "fixture":
        raise ValueError(f"Unknown scenario {scenario}")
    places = {r:(c,0,c) for r,c in CAP.items()}
    stages_by_family, edges = {}, []
    occupancy = {}
    for family, chain in stages.items():
        src, dst = family+"_in", family+"_out"
        places[src],places[dst] = (lots[family],0,0),(0,0,lots[family])
        occupancy[src] = occupancy[dst] = ""
        layers = [[src]]
        for i, choices in enumerate(chain):
            layer = []
            for j,(hold,time) in enumerate(choices):
                name = f"{family}{i+1}_{j}"
                places[name] = (0,time,0)
                occupancy[name] = hold
                layer.append(name)
            layers.append(layer)
        layers.append([dst])
        if scenario == "reentrant-buffered":
            # Unload completed intermediate operations to a family-specific
            # staging rack before taking the next machine. Keep K on the job.
            # Keep the original named work places for timed event migration.
            expanded = [layers[0]]
            for layer in layers[1:-1]:
                expanded.append(layer)
                held = occupancy[layer[0]]
                if held in ("B", "I") or layer == ["V3_0"]:
                    continue
                rack = layer[0] + "_rack"
                places[rack] = (0, 0, 0)
                occupancy[rack] = "K" if "K" in held else ""
                expanded.append([rack])
            layers = expanded + [layers[-1]]
        stages_by_family[family] = layers
        for left,right in zip(layers,layers[1:]):
            edges.extend(product(left,right))
    names = list(places)
    a = np.zeros((len(edges),len(names)),dtype=int)
    for t,(p,q) in enumerate(edges):
        a[t,names.index(p)],a[t,names.index(q)] = -1,1
        for r in CAP:
            a[t,names.index(r)] = int(r in occupancy[p])-int(r in occupancy[q])
    return lots,places,occupancy,stages_by_family,edges,a

def compile_nets():
    for phase in PHASES:
        lots,places,hold,layers,edges,mat = instance(phase)
        np.savetxt(HERE/(phase+"_init.txt"),np.array(list(places.values())).T,fmt="%d")
        np.savetxt(HERE/(phase+"_matrix.txt"),mat,fmt="%d")
        (HERE/(phase+"_map.json")).write_text(json.dumps(dict(lots=lots,places=list(places),
            occupied=hold,transitions=edges),indent=1),encoding="utf-8")
if __name__ == "__main__":
    compile_nets()
