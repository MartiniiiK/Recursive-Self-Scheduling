#!/usr/bin/env python3
"""Verification that runs on a bare CPU machine with no model weights.

The point is to make "it runs on another platform" a check rather than a claim.  Every step
below uses only the packaged code, the packaged simulator and the packaged results:

1. the simulator loads the packaged ``env/PNfiles`` and every instance passes the structural
   assertions (one-in-one-out job flow, integer levels, resource classification);
2. the live-set index is built for all five sweep tasks and is not truncated;
3. a plan is proposed, decoded, replayed by the production verifier from the initial
   marking, and folded into the strict-decrease ledger;
4. a witness pair is found, rendered into an ``EvidencePacket``, and the judgement selector
   picks an option (no model: prior is uniform, the table drives the choice);
5. the plan-only GRPO block builder groups the samples and yields the two-term advantage;
6. **the delivered schedule stored in the results folder replays and reproduces its J** --
   this is the check that matters for a delivery claim, and it needs no model;
7. the five-task summary regenerates from the packaged ``rounds.jsonl``/``records.jsonl``.

Exit code 0 means the package is self-contained.  A full run additionally needs
``PNSPIRAL_MODEL`` to point at the Qwen3-4B base and a GPU; see README.md.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import lab  # noqa: E402,F401  (must precede anything that pulls torch)

import numpy as np                                                       # noqa: E402

TASKS = ["Chen2011Big_11112", "ChenFig5_77", "ChenFig6_444", "new4x3_2222", "xiong98_2121"]
FAILS = []
CHECKS = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def main() -> int:
    print(f"[selftest] package root: {HERE}")
    from lab.full_schedule import (Net, abstract_enabled, abstract_fire, as_trace,
                                   build_index, decode, job_marking)
    from lab.exec import verify_trace
    from lab.ledger import InstanceLedger
    from lab.witness import WitnessIndex, lookup_witness_pair
    from lab.evidence import build_round_evidence
    from lab.hypothesis import (Hypothesis, HypothesisSelector, drafts_from_evidence,
                               evaluate_relation, round_weak_feedback)
    from lab.schedule_grpo import build_plan_block
    from rsi.rollout import Roller

    # 1+2 ------------------------------------------------------------ structure
    print("\n[1] simulator + structure")
    nets, indexes = {}, {}
    for t in TASKS:
        net = Net.read(t)
        idx = build_index(net, cap=500_000)
        nets[t], indexes[t] = net, idx
        check(f"{t}: H={net.H} T={net.n_t} resources={net.n_resources}",
              net.H > 0 and not idx.truncated,
              f"markings={idx.stats['markings']} live={idx.stats['live']} "
              f"truncated={idx.truncated}")

    # 3 -------------------------------------------------------- decode + replay
    print("\n[2] decode -> replay -> ledger")
    net, idx = nets["Chen2011Big_11112"], indexes["Chen2011Big_11112"]

    def allowed(prefix, net=net):
        jm = job_marking(net, net.start)
        for x in prefix:
            jm = abstract_fire(net, jm, int(x))
        return [int(v) for v in np.nonzero(abstract_enabled(net, jm))[0]]

    rng = np.random.default_rng(0)
    plans = []
    for _k in range(8):
        plan, pref = [], []
        while len(plan) < net.H:
            opts = allowed(pref)
            if not opts:
                break
            t = int(rng.choice(opts))
            plan.append(t)
            pref.append(t)
        plans.append(plan)
    dec = decode(net, plans[0], idx)
    trace = as_trace(dec, net.name, work_total=float(np.sum(net.op_time)))
    problems = verify_trace(trace, Roller(net.name))
    check("decoded schedule replays from the initial marking", not problems, str(problems[:1]))
    check("the shielded decoder inserts nothing on a legal plan", dec.repairs == 0,
          f"repairs={dec.repairs} reordered={dec.reordered}")

    led = InstanceLedger(net.name)
    roller = Roller(net.name)
    for k, p in enumerate(plans):
        d = decode(net, p, idx)
        led.submit(as_trace(d, net.name), f"selftest-{k}", roller=roller, round_idx=k)
    check("ledger keeps only strict improvements", led.check_best_replay(roller),
          f"best_J={led.best_J}")
    check("ledger best equals the minimum replayed makespan",
          led.best_J is not None and
          abs(led.best_J - min(float(decode(net, p, idx).J) for p in plans)) < 1e-9,
          f"best={led.best_J}")

    # 4 ---------------------------------------------------- witness + evidence
    print("\n[3] witness pair -> evidence packet -> judgement")
    view = WitnessIndex(net)
    for k, p in enumerate(plans):
        view.add_decoded(f"s{k}", 1, "open" if k % 2 else "guided", p, decode(net, p, idx))
    claim = Hypothesis(hypothesis_id="h1", resource_id=40, event_left=(14, 0),
                       event_right=(32, 0), validity="valid")
    pairs = lookup_witness_pair(view, {"claim": claim}, limit=1)
    check("a witness pair is found", bool(pairs), pairs[0].kind if pairs else "")
    packet = build_round_evidence(view, led.best_source, {"summary": "selftest"},
                                  claim=claim, net=net, roller=roller, want_critical=True,
                                  snapshot_id="s0", evidence_id="ev0")
    check("evidence packet carries the compared routes",
          packet.kind != "unknown" and "route" in packet.text and len(packet.trace_ids) == 2,
          f"kind={packet.kind} chars={len(packet.text)}")
    drafts = drafts_from_evidence(packet, net, claim=claim)
    check("evidence yields concrete drafts plus novel/abstain",
          len(drafts) >= 2 and any(d.kind == "novel" for d in drafts)
          and any(d.kind == "abstain" for d in drafts), f"n={len(drafts)}")
    sel = HypothesisSelector()
    pick = sel.choose(None, [0, 1, 2], drafts, np.random.default_rng(0), 1,
                      list(range(len(drafts))))
    check("selector returns a draft and normalised probabilities",
          pick["draft"] is not None and abs(float(np.sum(pick["probs"])) - 1.0) < 1e-6,
          f"picked={pick['draft'].draft_id if pick['draft'] else None}")
    rows = [{"J": decode(net, p, idx).J, "plan": p,
             "actual": decode(net, p, idx).actions, "outcome": "completed"} for p in plans]
    fb = round_weak_feedback(rows[:4], rows[4:], claim, 102.0, 0.05)
    check("weak feedback is computed and bounded", -1.01 <= fb["weak"] <= 1.01, str(fb["weak"]))
    rel = evaluate_relation(claim, plans[0], dec.actions, replay=dec.actions)
    check("evaluate_relation reports applicability", "applicable" in rel, str(rel["applicable"]))

    # 5 ------------------------------------------------------------ GRPO block
    print("\n[4] plan-only GRPO block")
    samples = []
    for k, p in enumerate(plans):
        d = decode(net, p, idx)
        samples.append({"draw_id": f"d{k}", "prompt_ids": [1, 2, 3],
                        "label_ids": [0] * len(p), "plan": p, "temperature": 0.9,
                        "logq_old": -30.0 - k, "J": d.J, "outcome": d.outcome,
                        "repairs": d.repairs, "micro": 1, "lane": "open" if k % 2 else "guided"})
    block = build_plan_block(samples, 102.0, group_key=lambda s: (s["micro"], s["lane"]))
    check("block groups samples by (round, lane)",
          len(block.groups) == 2 and sum(len(g) for g in block.groups) == len(samples),
          f"groups={len(block.groups)} sizes={block.info.get('group_sizes')}")
    check("advantages are finite and not all zero",
          all(np.isfinite(r.advantage) for r in block.rows)
          and any(abs(r.advantage) > 0 for r in block.rows),
          f"J_best={block.info.get('J_best')}")

    # 6 ------------------------------------------------- replay the delivery
    print("\n[5] the delivered schedule replays (no model needed)")
    results = os.path.join(HERE, "results")
    if not os.path.isdir(results):
        print("  skip no packaged results in this checkout "
              "(this check is for the release package, not the working tree)")
        return _finish()
    best_path = os.path.join(results, "record_search",
                             "Chen2011Big_11112_run01", "best_trace.json")
    if not os.path.exists(best_path):
        check("packaged best_trace.json present", False, best_path)
    else:
        with open(best_path) as f:
            best = json.load(f)
        bnet = nets["Chen2011Big_11112"]
        bdec = decode(bnet, best["actions"], indexes["Chen2011Big_11112"])
        btr = as_trace(bdec, bnet.name)
        bprobs = verify_trace(btr, Roller(bnet.name))
        check(f"record search J={best['J']} replays", not bprobs and
              abs(float(bdec.J) - float(best["J"])) < 1e-9, str(bprobs[:1]))
        check("delivered action string is unchanged", bdec.actions == [int(x) for x in best["actions"]])
    gpath = os.path.join(results, "graph_feedback", "Chen2011Big_11112", "run01",
                         "best_graph_trace.json")
    if os.path.exists(gpath):
        with open(gpath) as f:
            gb = json.load(f)
        gnet = nets["Chen2011Big_11112"]
        gdec = decode(gnet, gb["actions"], indexes["Chen2011Big_11112"])
        gprobs = verify_trace(as_trace(gdec, gnet.name), Roller(gnet.name))
        check(f"graph combination J={gb['J']} replays", not gprobs and
              abs(float(gdec.J) - float(gb["J"])) < 1e-9,
              f"edges from {len({e[0] for e in gb['edge_sources']})} proposals")
    for t in TASKS:
        p = os.path.join(HERE, "results", "multi5", t, "run", "best_trace.json")
        if not os.path.exists(p):
            check(f"{t}: packaged best_trace.json", False)
            continue
        with open(p) as f:
            b = json.load(f)
        d = decode(nets[t], b["actions"], indexes[t])
        probs = verify_trace(as_trace(d, nets[t].name), Roller(t))
        check(f"{t}: J={b['J']} replays", not probs and
              abs(float(d.J) - float(b["J"])) < 1e-9, str(probs[:1]))

    # 7 ------------------------------------------------------- regenerate table
    print("\n[6] regenerate the five-task summary from packaged records")
    script = os.path.join(HERE, "tools", "multi5_report.py")
    out = subprocess.run([sys.executable, script], cwd=HERE, capture_output=True, text=True)
    summ = os.path.join(HERE, "results", "multi5", "SUMMARY.md")
    check("multi5_report.py runs and writes SUMMARY.md",
          out.returncode == 0 and os.path.exists(summ),
          (out.stderr or "")[-120:] if out.returncode else f"{os.path.getsize(summ)} bytes")

    return _finish()


def _finish() -> int:
    # 7 ------------------------------------------------------ manifest integrity
    print("\n[7] MANIFEST.json matches the shipped tree")
    man_path = os.path.join(HERE, "MANIFEST.json")
    if not os.path.exists(man_path):
        print("  skip MANIFEST.json is written by the release build, not kept in the "
              "working tree")
    else:
        with open(man_path) as f:
            man = json.load(f)
        listed = {e["path"]: e for e in man.get("files", [])}
        actual = set()
        for base, dirs_, fs in os.walk(HERE):
            dirs_[:] = [d for d in dirs_ if d != "__pycache__"]
            for f in fs:
                rel = os.path.relpath(os.path.join(base, f), HERE)
                if rel in ("MANIFEST.json",) or rel.endswith(".pyc"):
                    continue
                actual.add(rel)
        missing = sorted(actual - set(listed))
        stale = sorted(set(listed) - actual)
        check("every shipped file is listed in the manifest", not missing,
              f"{len(missing)} unlisted: {missing[:3]}")
        check("no manifest entry points at a missing file", not stale,
              f"{len(stale)} stale: {stale[:3]}")
        import hashlib

        def _sha(p):
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()

        bad = [rel for rel in ("lab/record_search.py", "lab/witness.py", "core.py",
                               "ckpt/sft.pt")
               if rel in listed and os.path.exists(os.path.join(HERE, rel))
               and _sha(os.path.join(HERE, rel)) != listed[rel]["sha256"]]
        check("key file hashes match the manifest", not bad, f"{bad}")

    print(f"\n[selftest] {CHECKS - len(FAILS)}/{CHECKS} checks passed")
    if FAILS:
        print("[selftest] FAILED: " + "; ".join(FAILS))
        return 1
    print("[selftest] package is self-contained for everything except the 4B weights")
    return 0


if __name__ == "__main__":
    sys.exit(main())
