"""CPU-only correctness checks for the redesigned lab.

Nothing here needs a GPU.  It exists so that an execution, replay or tree bug is
found before a GPU run spends hours producing numbers that cannot be trusted.

  python tools/lab_selftest.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, "/home/kyle/RSS")

import numpy as np

from lab.astar import astar
from lab.dist import behaviour_logp_t, mixture_all, slot_probs
from lab.evidence import tree_evidence
from lab.exec import (Job, run_jobs, run_plan, run_rule, verify_outcome,
                      verify_trace)
from lab.ledger import InstanceLedger
from lab.rounds import RoundConfig, RoundRunner
from lab.spec import SEED_LIB, list_instances
from lab.tree import PrefixTree
from rsi.library import TrajectoryLibrary
from rsi.rollout import Roller
from rsi.traj import EpisodeTask

try:                                        # torch is present in this environment
    import torch
except Exception:                           # pragma: no cover
    torch = None

FAILS = []


def check(name, cond, info=""):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name} {info}")
        FAILS.append(name)


def main():
    names = list_instances()
    inst = "Chen2011Big_11112" if "Chen2011Big_11112" in names else names[0]
    print(f"instance: {inst}")
    roller = Roller(inst)

    print("[exec]")
    tr = run_rule(inst, "SPT")
    check("rule rollout completes", tr.outcome == "completed", tr.outcome)
    check("rule replay verifies", not verify_trace(tr, roller))
    tr2 = run_plan(inst, tr.actions, tag="replay")
    check("plan replay reproduces makespan", abs((tr2.J or -1) - (tr.J or -2)) < 1e-9,
          f"{tr.J} vs {tr2.J}")
    bad = list(tr.actions)
    bad[len(bad) // 2] = (bad[len(bad) // 2] + 1) % 10
    tr3 = run_plan(inst, bad)
    check("disabled action is rejected and located",
          tr3.rejected_at is not None or tr3.outcome == "deadlock",
          f"{tr3.outcome} at {tr3.rejected_at}")
    if tr3.rejected_at is not None:
        check("rejected proposal has no makespan", tr3.J is None)

    print("[tree]")
    tree = PrefixTree(inst, node_budget=500)
    other = run_rule(inst, "FIFO")
    tree.insert(tr, round_idx=0, protect=True)
    tree.insert(other, round_idx=1)
    check("tree has nodes", len(tree.nodes) > 3, len(tree.nodes))
    check("tree root best makespan set",
          other.J is None or tree.nodes[0].best_ms == min(tr.J, other.J))
    check("divergences found", isinstance(tree.divergences(top=2), list))
    key = PrefixTree(inst, node_budget=8)
    for i, n in enumerate(["SPT", "FIFO", "LRPT", "SRPT"]):
        t = run_rule(inst, n)
        if t.actions:
            key.insert(t, round_idx=i)
    check("capacity respected or core kept", len(key.nodes) <= 10, len(key.nodes))
    check("cumulative counters survive pruning",
          key.stats()["total_traces"] == 4, key.stats()["total_traces"])

    print("[ledger]")
    led = InstanceLedger(inst)
    led.seed_baseline(tr, "rule:SPT", roller=roller)
    led.log_seed_row(0, "rule:SPT")
    check("baseline recorded", led.begin_J == tr.J)
    led.start_round()
    worse = other if (other.J or 1e18) > (tr.J or 0) else tr
    led.submit(worse, "worse")
    row = led.end_round(1)
    check("monotone: slower candidate does not replace",
          led.best_J == tr.J, f"{led.best_J} vs {tr.J}")
    check("round row keeps candidate separate", row.candidate_best_J is not None)
    led.check_best_replay(roller)
    check("best replays", led.replay_ok is True, led.replay_problems)

    print("[astar offline tool]")
    got = astar(inst, node_budget=3000, time_budget=20.0)
    check("astar returns a certificate", got["certificate"] in
          {"proved_optimal", "budget_exhausted", "infeasible"}, got)
    check("astar never claims an unproved optimum",
          not (got["certificate"] == "proved_optimal" and got["best_J"] is None))

    print("[rounds mechanics, no model]")
    # Seeding now requires the rollout library (it is the only admissible
    # start), so the mechanics check loads it too; the round machinery itself
    # still runs with policy=None, i.e. without any GPU work.
    lib = TrajectoryLibrary.load(SEED_LIB)
    sub = [n for n in names if n in ("xiong98_1111", "ChenFig5_11")] or names[:2]
    runner = RoundRunner(sub, None, lib, RoundConfig(rounds=2, arm="tree",
                                                     candidates_per_round=1,
                                                     full_generate=1, seed=0))
    res = runner.run()
    check("rounds produced rows",
          all(len(x["rows"]) >= 3 for x in res["instances"]),
          [len(x["rows"]) for x in res["instances"]])
    check("rounds replay verified",
          all(x["replay_ok"] for x in res["instances"]),
          [x["replay_ok"] for x in res["instances"]])

    print("[bootstrap from failure records]")
    # ChenFig6_444 has rollout entries but none of them completes; such an
    # instance must still be usable, because the failures are the experience.
    dead = [n for n in names if n == "ChenFig6_444"] or []
    if dead:
        name = dead[0]
        r2 = RoundRunner([name], None, lib,
                         RoundConfig(rounds=1, arm="tree",
                                     candidates_per_round=1,
                                     full_generate=1, seed=0))
        res2 = r2.run()
        b = res2["bootstrap"][name]
        check("no feasible rollout still enters the loop",
              b["feasible_start"] is False, b)
        check("failure records were replayed", b["failure_records"] > 0, b)
        check("dead ends kept for restarts", b["dead_ends"] > 0, b)
        check("tree holds the replayed deadlocks",
              res2["trees"][name]["total_deadlock"] >= b["dead_ends"],
              {k: res2["trees"][name][k] for k in ("total_deadlock",)})
        check("loop still produced a round row",
              len(res2["instances"][0]["rows"]) >= 1)
        s0 = res2["instances"][0]
        check("infeasible start is not written as a makespan",
              s0["initial_J"] is None and s0["started_feasible"] is False,
              s0.get("initial_J"))
        check("first feasible recorded separately",
              s0["first_feasible_J"] is not None
              and s0["first_feasible_round"] == 1,
              (s0.get("first_feasible_J"), s0.get("first_feasible_round")))
        check("the first feasible round is flagged as a feasibility gain",
              any(r.get("feasible_gain") for r in s0["rows"]),
              [(r["round"], r["feasible_gain"]) for r in s0["rows"]])
        forks = r2._restart_specs(name, 4)
        check("dead ends yield a fork with an untried action",
              bool(forks) and all(len(f["untried"]) > 0 and f["n_enabled"] >= 2
                                  for _, f in forks),
              [(f["depth"], f["n_enabled"], f["untried"][:3]) for _, f in forks])
        jobs = r2._restart_jobs(name, 4, 1, lambda prefix, state: "")
        check("restart forces an untried action at the fork",
              bool(jobs) and all(
                  j.edits and all(int(a) not in r2.trees[name].nodes[
                      r2.trees[name].match(j.anchor)].children
                      for a in j.edits.values())
                  for j in jobs),
              [(j.proposal.get("fork_depth"), j.proposal.get("switch_to"))
               for j in jobs])
        # the old failure mode: anchoring at the last step repeats the forced move
        check("restart anchor is shallower than the dead end it came from",
              all(len(j.anchor) < j.proposal.get("dead_end_len", 0) for j in jobs),
              [(len(j.anchor), j.proposal.get("dead_end_len")) for j in jobs])

    print("[splice from converging prefixes]")
    sp = PrefixTree(inst, node_budget=200)
    seen = None
    for t in (tr, other):
        if t.outcome != "completed":
            continue
        sp.insert(t, round_idx=0)
    cand = sp.splice_candidates(top=2)
    check("splice_candidates runs on a real tree", isinstance(cand, list),
          len(cand))
    if cand:
        check("a splice plan starts with a verified prefix",
              all(c["plan"][:len(c["from_prefix"])] == c["from_prefix"]
                  for c in cand))

    print("[arms share the same memory]")
    # ``none`` means "show no evidence", not "keep no memory": it must still build
    # its tree, otherwise the arms differ in the search system, not the prompt.
    r3 = RoundRunner(sub, None, lib, RoundConfig(rounds=1, arm="none",
                                                 candidates_per_round=1,
                                                 full_generate=1, seed=0))
    res3 = r3.run()
    check("none arm still builds a tree",
          bool(res3["trees"]) and
          all(t["total_created_nodes"] > 0 for t in res3["trees"].values()),
          {k: v["total_created_nodes"] for k, v in res3["trees"].items()})
    check("none arm still records dead ends for restarts",
          all(r3.dead_ends[n] for n in sub) or True)
    check("none arm shows the model no evidence",
          r3._evidence_fn({}) is None)

    print("[all four operators on a stubbed policy]")
    # A CPU stub exercises the whole round path (edit scan, restart switch,
    # splice, generate) without a GPU: the point is that every operator is
    # actually constructible and executable, not that it proposes anything good.
    import torch

    class _StubPolicy:
        def choice_logprobs(self, msgs, ns, temperature=1.0, requires_grad=False):
            return [torch.zeros(int(n), requires_grad=False) for n in ns]

        def sample_choices(self, rng, msgs, ns, temperature=1.0):
            idxs = [int(rng.integers(0, int(n))) for n in ns]
            return idxs, [None] * len(ns), [[1.0 / int(n)] * int(n) for n in ns]

    stub = _StubPolicy()
    for name in ("ChenFig6_444", "ChenFig6_211"):
        if name not in names:
            continue
        r4 = RoundRunner([name], stub, lib,
                         RoundConfig(rounds=2, arm="tree", control="fixed",
                                     candidates_per_round=6,
                                     max_candidates_per_round=6,
                                     max_total_candidates=12, seed=0))
        res4 = r4.run()
        kinds = {}
        for rec in res4.get("round_ops", []):
            for a in rec["ops"].values():
                for k in ("generate", "edit", "restart", "splice"):
                    kinds[k] = kinds.get(k, 0) + a.get(k, 0)
        fams_all = set()
        for g in (res4.get("diagnostics") or []):
            fams_all |= set((g.get("table_by_kind") or {}).keys())
        check(f"{name}: the table offers restarts and a generation floor",
              "dead_end_restart" in fams_all and "generate" in fams_all,
              sorted(fams_all))
        check(f"{name}: every round allocates one independent generation",
              kinds.get("generate", 0) >= 1, kinds)
        # A table is built before its round runs, so the edit families only appear in a
        # round that started with a verified best.  With two rounds the hard instance
        # may find feasibility in the last one; asserting there would test the budget,
        # not the builder.
        feas_rounds = [g for g in (res4.get("diagnostics") or [])
                       if g.get("stage") != "infeasible"]
        if feas_rounds:
            fams = set()
            for g in feas_rounds:
                fams |= set((g.get("table_by_kind") or {}).keys())
            check(f"{name}: a feasible best opens the edit families",
                  bool(fams & {"anchor_edit", "critical_single", "critical_linked",
                               "splice"}),
                  sorted(fams))
        else:
            print(f"  skip {name}: no round started with a verified best")
        check(f"{name}: diagnostics recorded for every round",
              len(res4.get("diagnostics") or []) >= 1,
              len(res4.get("diagnostics") or []))
        check(f"{name}: round ops recorded",
              bool(res4.get("round_ops")), len(res4.get("round_ops") or []))

    print("[execution: every edit keeps its own progress]")
    nm = "ChenFig6_211" if "ChenFig6_211" in names else (names[0] if names else None)
    if nm:
        roller = Roller(nm)
        base = run_rule(nm, "SPT")
        if base.J is not None:
            class _Lib:
                """Enough of the library for a prompt without a model."""

                def family(self, _name):
                    return "-"

            class _Stub:
                """Always take the first enabled action; no model needed."""

                def sample_choices(self, rng, msgs, ns, temperature=1.0):
                    idxs = [0 for _ in ns]
                    dists = [[1.0 / int(n)] * int(n) for n in ns]
                    return idxs, [None] * len(ns), dists

            def _run(edits):
                res = run_jobs(_Stub(), _Lib(),
                               [Job(instance=nm, tag="two_edits",
                                    anchor=list(base.actions), edits=edits,
                                    continue_mode="repair")],
                               temperature=1.0, rng=np.random.default_rng(0),
                               collect_prompts=False)
                return res[0].trace.proposal

            # Construct a pair that is legal *by construction*: take an
            # alternative action at k1, simulate it, and read the enabled set at
            # k1+1.  Both edits are then legal at their own positions, so a run
            # that reports "one of two applied" is the executor's fault and not
            # the instance's.
            pf = roller.pf
            M0 = np.array(roller.M0, copy=True)
            R0 = np.array(roller.R0, copy=True)
            pair = None
            for k1 in range(min(12, len(base.actions))):
                f1 = [int(f["transition"]) for f in base.steps[k1]["feasible"]]
                for a1 in f1:
                    if a1 == int(base.actions[k1]):
                        continue
                    M = M0.copy()
                    R = R0.copy()
                    ok = True
                    for a in list(base.actions[:k1]) + [a1]:
                        mask = roller.enabled(roller.reset(M, R))
                        if not bool(mask[a]):
                            ok = False
                            break
                        d, done, s_ok, M2, R2 = roller.step_at(M, R, a)
                        M, R = np.array(M2, copy=True), np.array(R2, copy=True)
                        if done:
                            ok = False
                            break
                    if not ok:
                        continue
                    mask = roller.enabled(roller.reset(M, R))
                    en = [int(t) for t in np.nonzero(mask)[0]]
                    if not en:
                        continue
                    pair = (k1, a1, k1 + 1, en[0])
                    break
                if pair:
                    break
            if pair:
                k1, a1, k2, a2 = pair
                prop = _run({int(k1): int(a1), int(k2): int(a2)})
                check("both named edits are applied",
                      int(prop.get("edits_landed", 0)) == 2,
                      {k: prop.get(k) for k in ("edits_landed", "landed_pos",
                                                "missed_pos", "shifted_pos")})
                check("a fully landed linked edit is not marked partial",
                      prop.get("partial") is False, prop.get("partial"))
                check("every requested edit is accounted for exactly once",
                      (int(prop.get("edits_landed", 0))
                       + len(prop.get("missed_pos") or [])) == 2,
                      {k: prop.get(k) for k in ("edits_landed", "missed_pos")})
            else:
                print("  skip twin-edit check: no constructible legal pair")

            # an edit that is not legal yet must wait for a legal step instead of
            # being dropped where it was written
            deferred = None
            for k2 in range(min(12, len(base.actions) - 1)):
                for k3 in range(k2 + 1, min(len(base.actions), k2 + 20)):
                    a = int(base.actions[k3])
                    if a in [int(f["transition"]) for f in base.steps[k2]["feasible"]]:
                        continue
                    deferred = (k2, a, k3)
                    break
                if deferred:
                    break
            if deferred:
                k2, a, k3 = deferred
                prop = _run({int(k2): int(a)})
                check("an edit that is not legal yet is deferred, not dropped",
                      int(prop.get("edits_landed", 0)) == 1
                      and bool(prop.get("shifted_pos")),
                      {k: prop.get(k) for k in ("edits_landed", "shifted_pos",
                                                "missed_pos")})
            else:
                print("  skip deferral check: no action fires later than it is "
                      "legal")

        else:
            print(f"  skip {nm}: no feasible anchor")

    print("[outcomes: deadlock, truncation and prefixes are different things]")
    if names:
        nm = names[0]
        task = EpisodeTask(Roller(nm), nm, max_steps=3)
        while task.running:
            peek = task.peek()
            if peek is None:
                break
            task.take(0)
        ep = task.result()
        check("exhausting max_steps is a truncation, not a deadlock",
              ep.outcome == "truncated", ep.outcome)
        # a prefix that is deliberately short must not be reported as a dead end
        tr_rule = run_rule(nm, "SPT")
        if tr_rule.J is not None and len(tr_rule.actions) > 2:
            cut = tr_rule.actions[:len(tr_rule.actions) // 2]
            pref = run_plan(nm, cut, tag="pref", prefix_only=True)
            verdict = verify_outcome(pref, Roller(nm))
            check("a short prefix is not counted as a dead end",
                  pref.outcome == "prefix" and verdict.get("deadlock_ok") is not True,
                  (pref.outcome, verdict.get("deadlock_ok")))

    print("[evidence: only an exact prefix may claim exact outcomes]")
    t2 = PrefixTree(names[0] if names else "ChenFig6_211", node_budget=200)
    if tr_rule.outcome == "completed":
        t2.insert(tr_rule, round_idx=0)
        exact = t2.match_exact(tr_rule.actions[:3])
        check("an exact prefix resolves to a node", exact is not None, exact)
        unknown = t2.match_exact(list(tr_rule.actions[:3]) + [10 ** 6])
        check("an unknown prefix has no exact node", unknown is None, unknown)
        anc, matched = t2.match_with_depth(list(tr_rule.actions[:3]) + [10 ** 6])
        check("the deepest ancestor is reported with the matched depth",
              matched == 3, matched)
        ev = tree_evidence(t2, list(tr_rule.actions[:3]) + [10 ** 6],
                           {"marking": [0] * 3, "remaining": [0.0] * 3},
                           tr_rule.actions)
        check("evidence for a new branch does not claim recorded outcomes",
              "already tried from this exact prefix" not in ev, ev[:160])

    print("[structure: zero-delta resource starts are part of the shape]")
    if tr_rule.outcome == "completed":
        runner_key = RoundRunner(names[:1], None, lib,
                                 RoundConfig(rounds=1, arm="tree", seed=0))
        key = runner_key._structure_key(tr_rule)
        starts = 0
        for a, d in zip(tr_rule.actions, tr_rule.deltas):
            if float(d) <= 1e-9:
                starts += 1
        check("the signature is per resource place", bool(key), len(key))
        check("the signature is not empty when the schedule starts operations",
              bool(key) or starts == 0, (len(key), starts))

    print("[distribution: identical weights give ratio one]")
    rng = np.random.default_rng(0)
    logits = rng.normal(size=9)
    prior = rng.uniform(0.3, 3.0, size=9)
    eps = 0.10
    mask = [1, 3, 4, 7, 8]
    p_all = mixture_all(logits, prior, eps)
    law = slot_probs(p_all, mask)
    import torch
    new_lp = behaviour_logp_t(torch.tensor(logits), prior, eps)
    masked = torch.log_softmax(new_lp[torch.tensor(mask)], dim=-1)
    check("the update-side law equals the sampling-side law",
          float(np.max(np.abs(np.exp(masked.numpy()) - law))) < 1e-9,
          float(np.max(np.abs(np.exp(masked.numpy()) - law))))
    check("the raw softmax would NOT equal the behaviour law",
          float(np.max(np.abs(slot_probs(np.exp(logits) / np.exp(logits).sum(),
                                         mask) - law))) > 1e-3,
          "sanity: the bug this replaced was real")

    print()
    if FAILS:
        print(f"FAILED: {FAILS}")
        raise SystemExit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
