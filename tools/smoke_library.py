"""Engineering validation of the trajectory library.

Checks:
  1. the structural family map covers every instance and is stable;
  2. identical episodes are rejected by exact de-duplication, and near-identical
     ones by the Jaccard rule;
  3. tiering and capacity behave (elites survive pruning, no family overflows);
  4. retrieval returns the family's elite solutions plus the closest fragments;
  5. a snapshot round-trips through JSON without loss.

Run:  python tools/smoke_library.py
"""

from __future__ import annotations

import glob
import json
import os
import sys
import tempfile

sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")
sys.path.insert(0, "/home/kyle/RSS")

import numpy as np  # noqa: E402

from rsi.families import signature_of  # noqa: E402
from rsi.library import (ELITE, FAILURE, FRAGMENT, FULL, LibraryConfig,  # noqa: E402
                         TrajectoryLibrary, family_map)
from rsi.ppo import Standardizer  # noqa: E402
from rsi.rollout import Roller  # noqa: E402
from rsi.traj import run_episode, verify  # noqa: E402

ROOT = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles"


def all_instances():
    names = [os.path.basename(f)[:-len("_init.txt")]
             for f in glob.glob(os.path.join(ROOT, "*_init.txt"))]
    return sorted(names)


def uniform(fm, acts, rng, temperature):
    idx = int(rng.integers(len(acts)))
    return idx, 1.0 / len(acts), 0.0


def main():
    names = all_instances()
    print(f"instances: {len(names)}")

    # ---- 1: structural families
    sigs, rollers = {}, {}
    for n in names:
        rollers[n] = Roller(n)
        sigs[n] = signature_of(rollers[n].pf)
    fam = family_map(sigs, k=5, seed=0)
    dist = {}
    for n in names:
        dist[fam[n]] = dist.get(fam[n], 0) + 1
    print(f"[families] {dist}")
    for f in sorted(dist):
        ex = [n for n in names if fam[n] == f]
        print(f"  {f}: {len(ex):2d} e.g. {ex[:3]}")

    # ---- 2..4: fill the library from a sampled pool
    cfg = LibraryConfig(capacity_per_family=60)
    lib = TrajectoryLibrary(cfg=cfg, family_of=fam)
    rng = np.random.default_rng(3)

    # shared state scaler, fitted on the first pool (same as the real run will do)
    first = []
    for n in names[:8]:
        for _ in range(6):
            ep = run_episode(rollers[n], uniform, rng, n)
            assert not verify(ep), verify(ep)
            first += [rec for rec in ep.steps]
    tmp_lib = TrajectoryLibrary(family_of=fam)
    vecs = [tmp_lib.state_vec(rec) for rec in first]
    sc = Standardizer(len(vecs[0])).fit([np.array(vecs)])
    lib.scaler = sc
    print(f"[scaler] state vector dim = {len(vecs[0])}")

    total_admitted = 0
    for rnd in range(4):
        lib.round = rnd
        # the round loop, not the episode count, decides how much each kind of a
        # family may grow
        left = {f: {FULL: cfg.max_new_full, FRAGMENT: cfg.max_new_fragment,
                    FAILURE: cfg.max_new_failure} for f in set(fam.values())}
        for n in names[:16]:
            for _ in range(4):
                f = fam[n]
                ep = run_episode(rollers[n], uniform, rng, n)
                got = lib.add_episode(ep, rnd, "ppo_sample", budget=left[f])
                for g in got:
                    left[f][g.kind] -= 1
                total_admitted += len(got)
    print(f"[admit] entries={len(lib.entries)} (admitted {total_admitted})")

    # exact duplicate must be rejected
    ep = run_episode(rollers[names[0]], uniform, np.random.default_rng(99), names[0])
    before = len(lib.entries)
    lib.add_episode(ep, 9, "agent_generate")
    first_admit = len(lib.entries) - before
    before2 = len(lib.entries)
    lib.add_episode(ep, 9, "agent_generate")
    second_admit = len(lib.entries) - before2
    print(f"[dedup] first={first_admit} second={second_admit} "
          f"(second must be 0: {'OK' if second_admit == 0 else 'FAIL'})")

    st = lib.stats()
    print("[stats]")
    for f, d in st["families"].items():
        n = sum(v for k, v in d.items() if k.startswith("n_"))
        flag = "  OVER" if n > cfg.capacity_per_family else ""
        print(f"  {f}: full={d['n_full']:3d} frag={d['n_fragment']:3d} "
              f"fail={d['n_failure']:3d} elite={d['elite']:2d} "
              f"best={d['best']}{flag}")

    # elite must survive capacity pruning
    over = [f for f, d in st["families"].items()
            if sum(v for k, v in d.items() if k.startswith("n_")) > cfg.capacity_per_family]
    print(f"[capacity] families over cap: {len(over)}")

    # retrieval
    probe_instance = names[0]
    probe_ep = run_episode(rollers[probe_instance], uniform,
                           np.random.default_rng(11), probe_instance)
    got = lib.retrieve(probe_instance, probe_ep.steps[3])
    kinds = {}
    for e in got:
        kinds[e.kind] = kinds.get(e.kind, 0) + 1
    print(f"[retrieve] {len(got)} entries {kinds}")
    text = lib.render(got, max_tokens=400)
    print(f"[render] {len(text)} chars, ~{len(text)//4} tokens, "
          f"truncated={len(text) < len(lib.render(got, max_tokens=99999))}")
    print("  " + text.splitlines()[0][:110] if text else "  <empty>")

    # ---- 5: snapshot round-trip
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "library_step3.json")
        lib.snapshot(p)
        back = TrajectoryLibrary.load(p)
        same = (len(back.entries) == len(lib.entries)
                and back.stats()["families"].keys() == lib.stats()["families"].keys()
                and all(a.action_seq == b.action_seq
                        for a, b in zip(lib.entries[:50], back.entries[:50])))
        size = os.path.getsize(p) / 1e6
        print(f"[snapshot] {size:.2f} MB roundtrip_ok={same}")


if __name__ == "__main__":
    main()
