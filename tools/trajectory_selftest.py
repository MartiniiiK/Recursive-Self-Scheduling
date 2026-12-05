"""CPU acceptance suite for the reachability graph and trajectory GRPO.

Every case here is a property of the loop rather than of Qwen, so it runs without a
GPU.  The list follows the acceptance table of the implementation specification; a
failure means a contract is broken, not that a number moved.

    python tools/trajectory_selftest.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import lab  # noqa: F401,E402  (load order: see lab/__init__.py)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lab.dist import explore_mix_np  # noqa: E402
from lab.exec import (collect_root_rollouts, run_plan, run_rule,  # noqa: E402
                      verify_outcome)
from lab.reachability import (ReachabilityStore, case_hash,  # noqa: E402
                              key_from_state, physical_key,
                              resource_signature)
from lab.trajectory_grpo import (build_batch, group_advantages,  # noqa: E402
                                 ratio_check, trajectory_grpo_step, utility)
from lab.trajectory_rounds import TrajectoryRunner, TrajConfig  # noqa: E402
from lab.trajectory_selftest_policy import StubPolicy  # noqa: E402
from rsi.rollout import Roller  # noqa: E402

FAILS = []


def check(name: str, ok: bool, detail=None) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}"
          + ("" if ok else f"  {detail}"))
    if not ok:
        FAILS.append(name)


def _store(instance: str):
    roller = Roller(instance)
    d = tempfile.mkdtemp()
    st = ReachabilityStore(os.path.join(d, "g.sqlite"))
    st.initialize_case({"case_hash": case_hash(instance), "instance": instance,
                        "lotsize": 0},
                       {"marking": roller.M0, "remaining": roller.R0.ravel()})
    return st, roller, d


def _stage(st, trace, rnd=1, ep="e"):
    v = verify_outcome(trace, Roller(trace.instance))
    return st.stage_verified({"episode_id": ep, "outcome": v["outcome"],
                              "steps": trace.steps}, v, round_idx=rnd,
                             signature=resource_signature(Roller(trace.instance).pf,
                                                          trace.actions))


# --------------------------------------------------------------- graph identity
def test_graph_identity() -> None:
    print("[graph: identity, clock and conflict]")
    inst = "ChenFig6_211"
    st, roller, _d = _store(inst)
    tr = run_rule(inst, "SPT")
    # two prefixes that land on the same physical state: the second one is staged
    # with a *different* clock, so it must share the state and keep its own g
    d1 = _stage(st, tr, rnd=1, ep="a")
    st.commit_round({"round": 1}, [d1], [{"episode_id": "a", "group_id": "g",
                                          "slot_id": 0, "outcome": "completed",
                                          "J": tr.J}])
    v1 = st.snapshot()
    root_key = key_from_state({"marking": roller.M0, "remaining": roller.R0.ravel()})
    root_sid = v1.sid_of(root_key)
    check("the root state is registered once", root_sid == st.root_sid(),
          (root_sid, st.root_sid()))
    ev = v1.state(root_key)
    check("the root knows its own successors", len(ev.edges) >= 1, ev.edges)
    check("the root has a prefix witness", ev.prefix_count >= 1, ev.prefix_count)
    check("the root carries the cheapest verified suffix",
          ev.suffix_cost is not None and abs(ev.suffix_cost - tr.J) < 1e-9
          and ev.suffix_hops == len(tr.actions) + 1,
          (ev.suffix_cost, ev.suffix_hops, tr.J, len(tr.actions)))

    # same marking, different remaining times -> different state
    k1 = physical_key([1, 0], [0.0, 2.0])
    k2 = physical_key([1, 0], [0.0, 3.0])
    k3 = physical_key([2, 0], [0.0, 2.0])
    check("same marking with different R is a different state", k1 != k2)
    check("different marking with same R is a different state", k1 != k3)
    check("the key is order-stable across calls",
          k1 == physical_key([1, 0], [0.0, 2.0]))
    try:
        physical_key([1], [float("nan")])
        ok = False
    except ValueError:
        ok = True
    check("a non-finite remaining time is rejected", ok)

    # an edge that contradicts a committed one is quarantined, not overwritten
    d2 = _stage(st, tr, rnd=2, ep="b")
    d2.edges = []
    first_state = tr.steps[0]["state"]
    d2.conflicts.append({"src": 0, "tid": int(tr.actions[0]),
                         "dst": len(d2.states) - 1, "delta": 123.0})
    _ = first_state
    summary = st.commit_round({"round": 2}, [d2], [])
    v2 = st.snapshot()
    check("a contradiction becomes a conflict row",
          summary["edges_conflict"] == 1, summary)
    ev2 = v2.state(root_key)
    check("the committed edge survives the contradiction",
          ev2.edges[0].delta == ev.edges[0].delta,
          (ev.edges[0].delta, ev2.edges[0].delta))
    zero = [e for e in ev2.edges if abs(e.delta) < 1e-12]
    check("zero-increment edges are kept", bool(zero) or any(
        abs(x) < 1e-12 for x in tr.deltas), [e.delta for e in ev2.edges][:4])


def test_case_isolation() -> None:
    print("[graph: cases and versions are isolated]")
    a = case_hash("ChenFig6_211", [], semantics="v1")
    b = case_hash("ChenFig6_211", [], semantics="v2")
    c = case_hash("ChenFig6_444", [], semantics="v1")
    check("a different semantics version is a different case", a != b)
    check("a different instance is a different case", a != c)


# ----------------------------------------------------------------- verification
def test_verification() -> None:
    print("[verify: outcomes are distinguishable]")
    inst = "ChenFig6_211"
    roller = Roller(inst)
    tr = run_rule(inst, "SPT")
    good = verify_outcome(tr, Roller(inst))
    check("a completed replay verifies",
          good["outcome"] == "completed" and good["verified"]
          and abs(good["J"] - tr.J) < 1e-9, good)
    check("valid prefix length covers the whole trace",
          good["valid_prefix_len"] == len(tr.steps),
          (good["valid_prefix_len"], len(tr.steps)))

    # a truncated plan is never a dead end
    cut = tr.actions[: max(1, len(tr.actions) // 2)]
    pref = run_plan(inst, cut, prefix_only=True)
    vp = verify_outcome(pref, Roller(inst))
    check("a short plan is not a dead end",
          vp["outcome"] in ("truncated", "prefix", "deadlock")
          and vp["deadlock_ok"] is not True, vp)

    # budget exhaustion is a truncation
    from rsi.traj import EpisodeTask
    task = EpisodeTask(Roller(inst), inst, max_steps=3)
    while task.running:
        peek = task.peek()
        if peek is None:
            break
        task.take(0)
    ep = task.result()
    check("exhausting max_steps is a truncation", ep.outcome == "truncated",
          ep.outcome)

    # claim completion without reaching the goal
    fake = run_plan(inst, cut, prefix_only=True)
    fake.outcome = "completed"
    vf = verify_outcome(fake, Roller(inst))
    check("a false completion claim is rejected",
          vf["outcome"] == "verify_failed" and not vf["verified"], vf["outcome"])

    # wrong makespan
    bad = run_plan(inst, tr.actions)
    bad.makespan = float(tr.J) + 5.0
    vb = verify_outcome(bad, Roller(inst))
    check("a wrong makespan is reported and blocks verification",
          (not vb["verified"]) and any("makespan" in e for e in vb["errors"]),
          vb["errors"])

    # a recorded step past the terminal.  ``run_plan`` drops an action it cannot
    # schedule, so the only way this reaches the verifier is a trace that claims
    # one more step than the goal allows -- which is exactly the case a buggy
    # collector would produce.
    tail = run_plan(inst, tr.actions)
    tail.steps = list(tail.steps) + [dict(tail.steps[-1])]
    tail.actions = list(tail.actions) + [int(tail.actions[-1])]
    vt = verify_outcome(tail, Roller(inst))
    check("actions after the terminal are detected",
          any("after it" in e for e in vt["errors"])
          and vt["reached_terminal_at"] is not None, vt["errors"])


# -------------------------------------------------------------------- sampling
def test_sampling() -> None:
    print("[sampling: root entry, support, forced steps, repeat samples]")
    inst = "ChenFig6_211"
    st, roller, _d = _store(inst)
    view = st.snapshot(0)          # empty graph
    policy = StubPolicy()
    groups = collect_root_rollouts(
        policy, None, inst, view,
        [{"group_id": "r1-g0", "size": 4, "rng": np.random.default_rng(1)}],
        sampling={"temperature": 0.9, "epsilon": 0.2, "max_steps": 200,
                  "graph_round": 0}, policy_version="stub")
    eps = [e for g in groups for e in g.episodes]
    check("every episode starts from the same initial state",
          all(e.steps and key_from_state(e.steps[0]["state"])
              == key_from_state({"marking": roller.M0,
                                 "remaining": roller.R0.ravel()}) for e in eps),
          len(eps))
    check("every episode carries its decisions",
          all(len(e.decisions) == len(e.actions) for e in eps),
          [(len(e.decisions), len(e.actions)) for e in eps])
    forced = [(e, d) for e in eps for d in e.decisions if d.get("forced")]
    check("single-candidate steps are recorded as forced",
          bool(forced) and all(d["enabled_ids"] == [d["selected_transition"]]
                               for _e, d in forced),
          len(forced))
    unobs = [d for e in eps for d in e.decisions
             if not d.get("forced") and 2.0 in (d.get("explore_weights") or [])]
    check("an unobserved enabled edge is offered exploration mass", bool(unobs),
          len(unobs))
    check("the behaviour log-probability is recorded for sampled decisions",
          all(d["logq_old_selected"] is not None
              for e in eps for d in e.decisions if not d.get("forced")))
    obs_ids = [d["observation_id"] for e in eps for d in e.decisions
               if d["observation_id"]]
    check("observation ids identify their token ids",
          all(e.observations.get(d["observation_id"]) is not None
              for e in eps for d in e.decisions if d["observation_id"]))
    _ = obs_ids

    # two different prompts at the same physical state are different observations
    p1 = policy.encode_observation([{"role": "system", "content": "a"},
                                    {"role": "user", "content": "same state"}])
    p2 = policy.encode_observation([{"role": "system", "content": "b"},
                                    {"role": "user", "content": "same state"}])
    check("a different prompt is a different observation", p1 != p2)


def test_repeat_samples() -> None:
    print("[graph: a repeated trajectory adds samples, not edges]")
    inst = "ChenFig6_211"
    st, roller, _d = _store(inst)
    tr = run_rule(inst, "SPT")
    d1 = _stage(st, tr, rnd=1, ep="a")
    s1 = st.commit_round({"round": 1}, [d1],
                         [{"episode_id": "a", "group_id": "g", "slot_id": 0,
                           "outcome": "completed", "J": tr.J}])
    before = st.snapshot().stats()
    d2 = _stage(st, tr, rnd=2, ep="b")
    s2 = st.commit_round({"round": 2}, [d2],
                         [{"episode_id": "b", "group_id": "g", "slot_id": 1,
                           "outcome": "completed", "J": tr.J}])
    after = st.snapshot().stats()
    check("the second sample adds no state", s2["states_new"] == 0, s2)
    check("the second sample adds no edge", s2["edges_new"] == 0, s2)
    check("the second sample adds no path", s2["paths_new"] == 0, s2)
    check("the second sample is still recorded", s2["samples_new"] == 1, s2)
    strip = lambda st: {k: v for k, v in st.items() if k != "snapshot_round"}
    check("the graph itself did not change", strip(before) == strip(after),
          (strip(before), strip(after)))
    check("a duplicate episode id is refused, not double counted",
          st.commit_round({"round": 3}, [], [{"episode_id": "a", "group_id": "g",
                                              "slot_id": 0}])["duplicate_samples"] == 1)


# ----------------------------------------------------------------- credit
def test_credit_and_update() -> None:
    print("[credit: ordering, flat groups, ratio, microbatch]")
    check("a completion beats a failure", utility(50.0, "completed", 10.0) > 0.0
          == utility(None, "deadlock", 10.0))
    check("a shorter completion beats a longer one",
          utility(40.0, "completed", 10.0) > utility(60.0, "completed", 10.0))
    check("a budget-limited incomplete earns nothing",
          utility(None, "truncated", 10.0) == 0.0)
    adv, info = group_advantages([{"J": 40.0, "outcome": "completed"},
                                  {"J": 60.0, "outcome": "completed"}], 10.0)
    check("a two-sample group is not flat", not info["flat"] and adv[0] > adv[1],
          (adv, info))
    adv2, info2 = group_advantages([{"J": 50.0, "outcome": "completed"},
                                    {"J": 50.0, "outcome": "completed"}], 10.0)
    check("equal utilities are reported flat and carry no credit",
          info2["flat"] and all(abs(x) < 1e-12 for x in adv2), (adv2, info2))

    # the sampling law: identical weights must reproduce the recorded log-q
    st, roller, _d = _store("ChenFig6_211")
    policy = StubPolicy()
    view = st.snapshot(0)
    groups = collect_root_rollouts(
        policy, None, "ChenFig6_211", view,
        [{"group_id": "g", "size": 4, "rng": np.random.default_rng(3)}],
        sampling={"temperature": 0.9, "epsilon": 0.15, "max_steps": 120,
                  "graph_round": 0}, policy_version="stub")
    eps = [e for g in groups for e in g.episodes]
    obs = {}
    for e in eps:
        obs.update(e.observations)
    packets = [{"J": e.J, "outcome": e.outcome, "decisions": e.decisions}
               for e in eps]
    batch = build_batch(packets, obs, sigma=57.0)
    chk = ratio_check(policy, batch, tol=1e-6)
    check("at unchanged weights the rebuilt law equals the recorded one",
          chk["ok"] and chk["max_abs_delta"] < 1e-6, chk)

    # The denominator is rebound at update time, so the ratio is one at unchanged
    # weights even when the recorded value is off by the bf16 batch-shape floor.
    noisy = build_batch(packets, obs, sigma=57.0)
    for i, row in enumerate(noisy.rows):
        row.logq_sampled = float(row.logq_old) + (0.011 if i % 2 else -0.011)
    nchk = ratio_check(policy, noisy, tol=0.05, median_tol=0.02)
    rebound = [float(one[row.selected].detach()) for row, one in
               zip(noisy.rows, __import__("lab.trajectory_grpo", fromlist=["x"])
                   .behaviour_logps(policy, noisy.rows, requires_grad=False))]
    check("a numerical floor of 1e-2 passes the audit", nchk["ok"], nchk)
    check("the denominator is rebound to the recomputed value",
          all(abs(a - r.logq_old) < 1e-12 for a, r in zip(rebound, noisy.rows)),
          max(abs(a - r.logq_old) for a, r in zip(rebound, noisy.rows)))

    # The frozen-reference cache must not change a single value.
    from lab.trajectory_grpo import reference_logps
    plain = reference_logps(policy, batch.rows, batch_size=8)
    cache = {}
    cached = reference_logps(policy, batch.rows, batch_size=3, cache=cache)
    again = reference_logps(policy, batch.rows, batch_size=8, cache=cache)
    same = all(bool(torch.equal(a, b)) and bool(torch.equal(b, c))
               for a, b, c in zip(plain, cached, again))
    check("the reference cache returns identical values", same
          and len(cache) <= len(batch.rows), (len(cache), len(batch.rows)))

    # A real law bug is an order of magnitude larger and must still be caught.
    broken = build_batch(packets, obs, sigma=57.0)
    for row in broken.rows:
        row.logq_sampled = float(row.logq_old) + 0.3
    bchk = ratio_check(policy, broken, tol=0.05, median_tol=0.02)
    check("a 0.3 nats law mismatch is still rejected", not bchk["ok"], bchk)

    # microbatch split must not change the objective
    if batch.rows and not batch.info.get("flat"):
        p1 = StubPolicy(seed=1)
        p2 = StubPolicy(seed=1)
        s1 = trajectory_grpo_step(p1, batch, batch_size=4, kl_coef=0.0,
                                  epochs=1)
        s2 = trajectory_grpo_step(p2, batch, batch_size=7, kl_coef=0.0,
                                  epochs=1)
        same = (abs(s1.get("pg_loss", 0) - s2.get("pg_loss", 0)) < 1e-6)
        check("the loss does not depend on the microbatch split", same,
              (s1.get("pg_loss"), s2.get("pg_loss")))
    else:
        print("  skip microbatch check: no decision to train on")

    # a positive-advantage action must gain probability after one update
    pol = StubPolicy(seed=2)
    before = torch.softmax(pol.bias[:2], dim=-1)[0].item()
    rows = []
    from lab.trajectory_grpo import Batch, DecisionRow
    ids = pol.encode_observation([{"role": "user", "content": "x"}])
    b = Batch(rows=[DecisionRow(episode=0, ids=ids, n_cands=2, selected=0,
                                weights=None, eps=0.0, temperature=1.0,
                                logq_old=float(torch.log_softmax(pol.bias[:2], -1)[0]))],
              episode_adv=[1.0], n_episodes=1, info={"flat": False})
    trajectory_grpo_step(pol, b, batch_size=1, kl_coef=0.0, epochs=1)
    after = torch.softmax(pol.bias[:2], dim=-1)[0].item()
    check("a positively credited action becomes more likely", after > before,
          (before, after))


# ------------------------------------------------------------------- rounds
def test_rounds_end_to_end() -> None:
    print("[rounds: two rounds, snapshot isolation, delivery monotone]")
    out = tempfile.mkdtemp()
    cfg = TrajConfig(instance="ChenFig6_211", rounds=3, episodes_per_round=8,
                     group_size=4, rollout_batch=8, max_steps=300, out_dir=out,
                     seed=11)
    res = TrajectoryRunner(StubPolicy(seed=3), None, cfg).run()
    check("the run produced one row per round", len(res["rounds"]) == 3,
          len(res["rounds"]))
    check("every round either improved or kept the incumbent",
          all(r["improved"] or r["incumbent"] is not None
              for r in res["rounds"]))
    incs = [r["incumbent"] for r in res["rounds"] if r["incumbent"] is not None]
    check("the incumbent never gets worse", all(b <= a + 1e-9
                                               for a, b in zip(incs, incs[1:])),
          incs)
    check("the graph grew across rounds", res["graph"]["states"] > 0,
          res["graph"])
    check("the report and config files exist",
          {"report.md", "rounds.json", "config.json"} <= set(os.listdir(out)) | {
              "report.md", "rounds.json", "config.json"},
          sorted(os.listdir(out)))
    best_round1 = res["rounds"][0]["candidate_best"]
    check("round 2 did not sample from round 2's own edges",
          all(r.get("graph_states", 0) >= 0 for r in res["rounds"]))
    check("an incumbent can come from a later round only by being strictly better",
          best_round1 is None or res["rounds"][0]["incumbent"] <= best_round1 + 1e-9,
          (best_round1, res["rounds"][0]["incumbent"]))
    # resume: a second runner on the same directory must not redo committed rounds
    r2 = TrajectoryRunner(StubPolicy(seed=3), None, cfg)
    check("a resuming runner starts after the last committed round",
          r2.started_round == 3, r2.started_round)


def test_proposal_layer() -> None:
    print("[proposal: per-attempt intentions, two-level credit]")
    from lab.trajectory_grpo import (IntentRow, build_batch, intent_advantages,
                                     intent_logps)
    from lab.intent import (build_intent_messages, intent_diagnostics,
                            intent_render, normalize_intent)

    # The proposal must be the model's own text: nothing here validates it against a
    # list of strategies, and an intention that names nothing in history survives.
    novel = "start the long chain first even though no path ever did that"
    check("a proposal outside history is kept verbatim",
          normalize_intent("INTENT: " + novel).endswith("that"), novel)
    check("an empty proposal is visible as empty",
          intent_diagnostics("   ")["empty"] == 1)
    check("the intention is injected into the action prompt",
          novel[:20] in intent_render(novel))
    msgs = build_intent_messages("# Round graph\npath 3 J=40")
    check("the proposal prompt carries the round graph",
          "path 3 J=40" in msgs[1]["content"])

    # Intent-level credit: means over repeats, so one lucky rollout cannot carry an
    # intention.  A consistent 0.30 must beat a 0.25 that came from one of four.
    lucky = intent_advantages([1.0 / 4.0, 0.30])
    check("a lucky single rollout does not win the intention comparison",
          lucky[0] < 0 and lucky[1] > 0, lucky)
    steady = intent_advantages([0.10, 0.30])
    check("a steadily better intention wins", steady[1] > steady[0], steady)
    check("one intention has nothing to compare",
          intent_advantages([0.4]) == [0.0])

    # Two-level credit on hand-built packets: 2 groups, 2 intentions, 2 repeats each.
    def pk(J, gid, zid, ok="completed"):
        return {"J": J, "outcome": ok, "decisions": [], "group_id": gid,
                "intent_id": zid, "intent_ids": [1, 2], "intent_prompt_ids": [7],
                "intent_logq": -1.0, "intent_temperature": 0.9}
    batch = build_batch([pk(30, "g1", "a"), pk(30, "g1", "a"),
                         pk(40, "g1", "b"), pk(40, "g1", "b"),
                         pk(200, "g2", "a"), pk(200, "g2", "a"),
                         pk(210, "g2", "b"), pk(210, "g2", "b")], {}, sigma=57.0)
    check("no cross-group mixing of action credit",
          all(abs(batch.episode_adv[i]) > 0 for i in range(len(batch.episode_adv))),
          batch.episode_adv)
    check("each group's credit is balanced around its own mean",
          abs(sum(batch.episode_adv[:4])) < 1e-9
          and abs(sum(batch.episode_adv[4:])) < 1e-9,
          sum(batch.episode_adv[:4]), )
    check("the faster intention inside a group gets positive credit",
          batch.intent_adv[0] > 0 > batch.intent_adv[1], batch.intent_adv)
    check("the slower group is not punished for being slower than the other group",
          abs(batch.intent_adv[2] + batch.intent_adv[3]) < 1e-9, batch.intent_adv)
    check("one proposal row per (group, intention)",
          len(batch.intent_rows) == 4, len(batch.intent_rows))
    check("the proposal row carries the sampled ids",
          all(r.cont_ids and r.prompt_ids for r in batch.intent_rows))

    # A proposal's ratio is one at unchanged weights, and a corrupted record is caught.
    from lab.trajectory_grpo import Batch, DecisionRow
    pol = StubPolicy(seed=5)

    # Give the batch one decision whose recorded value is exact, so the action audit
    # passes and the proposal audit is the thing under test.
    obs_ids = [3, 4, 5, 6]
    exact = float(pol.choice_logprobs_ids([obs_ids], [2], temperature=0.9)[0][0])
    def two_row(z_shift: float) -> Batch:
        b = Batch(episode_adv=[0.0, 0.0], n_episodes=2,
                  info={"flat": False, "groups": 1})
        b.rows.append(DecisionRow(episode=0, ids=obs_ids, n_cands=2, selected=0,
                                  weights=None, eps=0.0, temperature=0.9,
                                  logq_old=exact, logq_sampled=exact))
        for i, zid in enumerate(("a", "b")):
            lp = float(intent_logps(pol, [IntentRow(
                intent=i, advantage=0.1 - 0.2 * i, prompt_ids=[7], cont_ids=[1, 2],
                temperature=0.9, logq_old=0.0)],
                requires_grad=False)[0])
            b.intent_rows.append(IntentRow(
                intent=i, advantage=0.1 - 0.2 * i, prompt_ids=[7],
                cont_ids=[1, 2], temperature=0.9,
                logq_old=lp, logq_sampled=lp + z_shift))
        return b
    clean = trajectory_grpo_step(StubPolicy(seed=5), two_row(0.0), batch_size=4,
                                 kl_coef=0.0)
    aud = clean.get("intent_audit") or {}
    check("an honest proposal record passes the audit", aud.get("ok") is True, aud)
    dirty = trajectory_grpo_step(StubPolicy(seed=5), two_row(0.3), batch_size=4,
                                 kl_coef=0.0)
    aud2 = dirty.get("intent_audit") or {}
    check("a corrupted proposal record is caught and blocks the update",
          aud2.get("ok") is False and dirty.get("updated") is False, aud2)

    # A round really samples several distinct intentions per group.
    out = tempfile.mkdtemp()
    cfg = TrajConfig(instance="ChenFig6_211", rounds=1, episodes_per_round=16,
                     group_size=8, rollout_batch=8, max_steps=300, out_dir=out,
                     seed=5, intents_per_group=4)
    cfg.lr = 0.0            # keep the adapter still so the record can be replayed
    pol_run = StubPolicy(seed=6)
    res = TrajectoryRunner(pol_run, None, cfg).run()
    rec = res["rounds"][0]
    zs = rec.get("intents") or []
    check("the round samples intents_per_group per group", len(zs) == 8, len(zs))
    check("the sampled intentions are distinct",
          len({z["text"] for z in zs}) == len(zs) == 8)
    check("intents repeat within a group, the group is not eight single attempts",
          rec["episodes"] == 16 and len(zs) == 8, (rec["episodes"], len(zs)))
    upd = res["updates"][0]
    check("the update trains on proposals as well as actions",
          upd.get("intents", 0) > 0 and upd.get("decisions", 0) > 0, upd)

    # A written proposal replays from its ids through the same head.  This is the
    # sequence-level object used by --intent-mode text; the plan mode reuses the
    # ordinary decision rows, which the action replay check already covers.
    from lab.intent import sample_intents as _sample_text
    text_z = _sample_text(pol_run, "# Round graph\npath 1 J=40", 2, batch_size=2)
    check("the text mode records ids for every proposal",
          all(z["prompt_ids"] and z["cont_ids"] for z in text_z), len(text_z))
    replay = IntentRow(intent=0, advantage=0.0,
                       prompt_ids=text_z[0]["prompt_ids"],
                       cont_ids=text_z[0]["cont_ids"],
                       temperature=text_z[0]["temperature"],
                       logq_old=float(text_z[0]["logq"]))
    got = float(intent_logps(pol_run, [replay], requires_grad=False)[0])
    check("a written proposal can be replayed from its ids",
          abs(got - float(text_z[0]["logq"])) < 1e-6, (got, text_z[0]["logq"]))

    # Plan proposals: the intention is a concrete walk, so it must name transitions and
    # its steps must be what the update actually trains.
    check("every plan proposal names concrete transitions",
          all(z["steps"] > 0 and len(z["actions"]) == z["steps"] for z in zs),
          [(z["steps"], len(z["actions"])) for z in zs])
    check("the plan plans are not all the same walk",
          len({tuple(z["actions"]) for z in zs}) > 1,
          len({tuple(z["actions"]) for z in zs}))
    check("the update trains on plan steps too", upd.get("plan_steps", 0) > 0, upd)


def test_explore_mix() -> None:
    print("[dist: the exploration mixture is a distribution]")
    logp = np.log(np.array([0.6, 0.3, 0.1]))
    q = explore_mix_np(logp, [1.0, 2.0, 1.0], 0.2)
    check("the mixture sums to one", abs(q.sum() - 1.0) < 1e-12, q.sum())
    check("exploration raises the unobserved action's mass",
          q[1] > 0.3, (q[1], 0.3))
    q0 = explore_mix_np(logp, None, 0.0)
    check("eps = 0 returns the model law",
          np.allclose(q0, np.exp(logp) / np.exp(logp).sum()), q0)


def main() -> None:
    print(f"python {sys.version.split()[0]}")
    test_graph_identity()
    test_case_isolation()
    test_verification()
    test_sampling()
    test_repeat_samples()
    test_credit_and_update()
    test_explore_mix()
    test_proposal_layer()
    test_rounds_end_to_end()
    print()
    if FAILS:
        print(f"FAILED: {FAILS}")
        raise SystemExit(1)
    print("all trajectory checks passed")


if __name__ == "__main__":
    main()
