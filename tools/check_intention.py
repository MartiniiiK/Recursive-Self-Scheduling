"""CPU acceptance checks for the intention-to-execution mechanism of ``agent_proposal/v2``.

The mechanism is the one this paper section claims, so the checks here are the ones that
make the claim checkable without a GPU:

* the four validity conditions really reject the relations they are supposed to reject;
* a relation set's identity does not depend on the order the relations were written in;
* the selection distribution is exactly ``π ∝ P exp(w)`` with the paper's epsilon mixture;
* a relation that never had both events present receives neither credit nor blame;
* ``f`` under the applicable denominator differs from the paper's old denominator, and is
  strictly larger on the fixture -- this is the regression test for the second correction;
* with no evidence the arm abstains instead of inventing an intention;
* the evidence extractor only emits relations the two executions actually disagree on.

    python tools/check_intention.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rss # noqa: E402  (must precede torch: it loads the conda libstdc++ globally)
import numpy as np  # noqa: E402

from rss.intention.intention import (Candidate, Posterior, Relation, RelationSet, candidates,  # noqa: E402
                           realization, relation_evidence, relation_pool, render_menu,
                           resource_of_transition, select, validate)

FAILURES: list = []
SKIPS: list = []


# ----------------------------------------------------------------------- harness
def check(name: str, claim: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {claim}"
          + (f"  -- {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


class FakeNet:
    """Two resource places, two job-only transitions, four resource transitions.

    ``T0, T1`` take a token from ``P0``; ``T2, T3`` from ``P1``; ``T4, T5`` take none.  That
    is enough to exercise every rejection path without loading a Petri net.
    """

    name = "fake"
    n_t = 6
    resource_places = [0, 1]
    n_resources = 2

    def __init__(self) -> None:
        self.minus = np.zeros((2, 6), dtype=np.int64)
        self.minus[0, 0] = 1
        self.minus[0, 1] = 1
        self.minus[1, 2] = 1
        self.minus[1, 3] = 1


class Route:
    """Just enough of ``lab.composition.RouteRef`` for the extractor."""

    def __init__(self, actions, J, name="r"):
        self.actions = [int(t) for t in actions]
        self.J = float(J)
        self.route_id = name


NET = FakeNet()
P0, P1 = 0, 1
R01 = Relation(P0, (0, 0), (1, 0))
R23 = Relation(P1, (2, 0), (3, 0))


# ------------------------------------------------------------------- 1 validation
def check_validation() -> None:
    print("\n1. validity conditions")
    domain = [0, 1, 2, 3]

    ok, why = validate(RelationSet.of(R01), NET, domain, budget=3)
    check("valid", "a well-formed single relation is accepted", ok, why)

    bad = Relation(5, (4, 0), (5, 0))          # neither transition consumes a resource
    ok, why = validate(RelationSet.of(bad), NET, domain, budget=3)
    check("no-resource", "a pair that acquires no resource is rejected", not ok, why)

    wrong_place = Relation(P1, (0, 0), (1, 0))  # T0/T1 consume P0, not P1
    ok, why = validate(RelationSet.of(wrong_place), NET, domain, budget=3)
    check("wrong-place", "a relation whose events do not use the stated place is rejected",
          not ok, why)

    same = Relation(P0, (0, 0), (0, 0))
    ok, why = validate(RelationSet.of(same), NET, domain, budget=3)
    check("same-event", "an event ordered before itself is rejected", not ok, why)

    outside = Relation(P0, (0, 0), (1, 0))
    ok, why = validate(RelationSet.of(outside), NET, [0, 2], budget=3)
    check("domain", "an event outside the supplied domain is rejected", not ok, why)

    # four distinct relations, so the set really is larger than B_h = 3
    many = RelationSet.of(R01, R01.swap(), R23, Relation(P1, (2, 1), (3, 0)))
    ok, why = validate(many, NET, domain, budget=3)
    check("budget", "a set larger than B_h is rejected",
          not ok and "exceeds" in why, why)

    # a two-cycle needs the *same* events in both directions; reversing a different
    # occurrence of the same transition is a legal order, not a contradiction
    cycle = RelationSet.of(R01, R01.swap())
    ok, why = validate(cycle, NET, domain, budget=3)
    check("cycle", "a cyclic pair of relations is rejected",
          not ok and "cyclic" in why, why)

    chain = RelationSet.of(Relation(P0, (0, 0), (1, 0)),
                           Relation(P0, (1, 0), (1, 1)),
                           Relation(P0, (1, 1), (0, 0)))
    ok, why = validate(chain, NET, domain, budget=3)
    check("cycle-three", "a three-step cycle is rejected as well",
          not ok and "cyclic" in why, why)


# ------------------------------------------------------------------------ 2 keys
def check_keys() -> None:
    print("\n2. canonical identity")
    a = RelationSet.of(R01, R23)
    b = RelationSet.of(R23, R01)
    check("order", "{r1,r2} and {r2,r1} are the same set", a.key() == b.key(), a.key())
    check("dup", "a repeated relation does not change the set", len(a) == 2 and len(
        RelationSet.of(R01, R01, R23)) == 2)
    check("flip", "swap() changes the key", R01.swap().key() != R01.key(),
          f"{R01.key()} vs {R01.swap().key()}")
    check("roundtrip", "to_dict/from_dict preserves the key",
          RelationSet.from_dict(a.to_dict()).key() == a.key())


# ---------------------------------------------------------------------- 3 select
def check_select() -> None:
    print("\n3. selection distribution")
    post = Posterior(fb_window=8, fb_prior=2.0)
    post.hist["p0:0.0>1.0"] = [[0, 1.0, 0.0]]       # α = 2, β = 1
    post.hist["p1:2.0>3.0"] = [[0, 0.0, 3.0]]       # α = 1, β = 4
    cands = [Candidate(RelationSet.of(R01), "single", prior=0.5),
             Candidate(None, "abstain", prior=0.4),
             Candidate(RelationSet.of(R23), "single", prior=0.1)]

    class Rng:
        def __init__(self, pick):
            self.pick = int(pick)

        def choice(self, n, p):
            return self.pick

    got = select(cands, post, Rng(0), epsilon=0.1)
    raw = [0.5 * math.exp(math.log(2.0)), 0.4 * 1.0, 0.1 * math.exp(math.log(0.25))]
    tot = sum(raw)
    eps = 0.1
    want = [(1 - eps) * r / tot + eps / 3 for r in raw]
    err = max(abs(a - b) for a, b in zip(want, got["probs"]))
    check("pi", "π equals P·exp(w) with the ε mixture", err < 1e-12,
          f"max |Δ| = {err:.2e}")
    check("bonus", "the bonus is log(α/β) for a single-relation set",
          abs(got["bonus"][0] - math.log(2.0)) < 1e-12, f"{got['bonus']}")
    check("abstain-neutral", "abstain carries w = 0", got["bonus"][1] == 0.0)
    check("sum", "the distribution sums to one", abs(sum(got["probs"]) - 1.0) < 1e-12)
    check("index", "the returned index is the sampled one", got["index"] == 0)

    uniform = select(cands, post, Rng(1), epsilon=1.0)
    check("epsilon", "ε = 1 gives the uniform mixture",
          all(abs(p - 1 / 3) < 1e-12 for p in uniform["probs"]), str(uniform["probs"]))


# --------------------------------------------------------------------- 4 update
def check_update() -> None:
    print("\n4. posterior credit")
    post = Posterior(fb_window=8, fb_prior=2.0)
    h = RelationSet.of(R01)
    # the relation never had both events present in the guided executions
    out = post.update(h, {R01.key(): (0, 0)}, delta_bar=0.6, round_idx=1)
    a, b = post.ab(R01.key())
    check("unobserved", "a relation with no applicable execution leaves α,β unchanged",
          a == 1.0 and b == 1.0 and out["updated"] == 0, f"α={a} β={b}")

    post.update(h, {R01.key(): (2, 2)}, delta_bar=0.6, round_idx=2)
    a, b = post.ab(R01.key())
    check("rewarded", "full realisation on a better round raises only α",
          abs(a - 1.6) < 1e-12 and b == 1.0, f"α={a} β={b}")

    post.update(h, {R01.key(): (2, 0)}, delta_bar=-0.4, round_idx=3)
    a, b = post.ab(R01.key())
    check("blamed", "zero realisation on a worse round raises only β",
          abs(a - 1.6) < 1e-12 and abs(b - 1.4) < 1e-12, f"α={a} β={b}")

    post.update(h, {R01.key(): (2, 1)}, delta_bar=0.0, round_idx=4)
    a2, b2 = post.ab(R01.key())
    check("flat", "a round with no signed change adds nothing", (a2, b2) == (a, b))

    window = Posterior(fb_window=2, fb_prior=2.0)
    for i in range(4):
        window.update(h, {R01.key(): (1, 1)}, delta_bar=0.5, round_idx=i)
    wa, wb = window.ab(R01.key())
    check("window", "the window keeps only the most recent H_fb credits",
          abs(wa - 2.0) < 1e-12, f"α={wa} over 4 rounds with window 2")

    a, b = post.ab(R01.key())
    score = post.score(h)
    want = math.log(a / b)
    check("score", "w(h) = |h|^{-1/2} Σ log(α/β)", abs(score - want) < 1e-12,
          f"{score:.6f} vs {want:.6f}")

    import json as _json
    clone = Posterior.load_state(_json.loads(_json.dumps(post.state())))
    check("resume", "a saved posterior reloads to the same score and rows",
          abs(clone.score(h) - score) < 1e-12 and clone.rows() == post.rows())


# ------------------------------------------------------------------ 5 denominator
def check_realization() -> None:
    print("\n5. realisation denominator")
    h = RelationSet.of(R01, R23)
    rows = [{"actual": [2, 3]}, {"actual": [3, 2]},
            {"actual": [0, 1]}, {"actual": [0, 1]}]
    r = realization(rows, h)
    check("applicable", "the applicable denominator counts only present pairs",
          r["applicable"] == 4 and r["fulfilled"] == 3,
          f"app={r['applicable']} ful={r['fulfilled']}")
    check("new-f", "f uses the applicable denominator", abs(r["f"] - 0.75) < 1e-12,
          f"f={r['f']}")
    check("old-f", "the paper's old denominator reproduces the lower value",
          abs(r["f_old"] - 3 / 8) < 1e-12, f"f_old={r['f_old']}")
    check("differ", "the two denominators do not agree on this fixture",
          abs(r["f"] - r["f_old"]) > 0.3, f"{r['f']:.3f} vs {r['f_old']:.3f}")

    per = relation_evidence(rows, h)
    check("per-relation", "each relation is counted only where both events occur",
          per[R01.key()] == (2, 2) and per[R23.key()] == (2, 1), str(per))

    empty = realization([{"actual": [4, 5]}], h)
    check("unevaluable", "a round where nothing applies is marked unevaluable",
          empty["unevaluable"] and empty["f"] is None, str(empty))


# --------------------------------------------------------------------- 6 evidence
def check_pool() -> None:
    print("\n6. evidence extraction")
    cheap = Route([0, 1, 2, 3], J=10.0, name="cheap")
    other = Route([1, 0, 2, 3], J=30.0, name="costly")
    pool = relation_pool({"cheap": cheap, "costly": other}, NET, max_pairs=4,
                         delta_min=0.05, sigma=100.0, max_relations=8)
    keys = {d["relation"].key() for d in pool}
    check("found", "the pair that the two executions order differently is found",
          "p0:0.0>1.0" in keys, str(sorted(keys)))
    check("direction", "the direction follows the cheaper execution",
          all(d["relation"].left != (1, 0) for d in pool if d["relation"].place == 0))
    check("no-cross", "no relation is invented across two different resources",
          "p0:0.0>1.0" in keys and len([k for k in keys if k.startswith("p1")]) == 0,
          str(sorted(keys)))
    if pool:
        check("evidence", "each relation names the two executions that witnessed it",
              pool[0]["cheap"] == "cheap" and pool[0]["expensive"] == "costly"
              and pool[0]["delta_ms"] == 20.0, str(pool[0]["evidence"]))

    same = relation_pool({"a": Route([0, 1], J=10.0, name="a"),
                          "b": Route([0, 1], J=30.0, name="b")}, NET,
                         delta_min=0.05, sigma=100.0)
    check("agree", "two executions that agree produce no relation", same == [], str(same))

    tiny = relation_pool({"a": Route([0, 1], J=10.0, name="a"),
                          "b": Route([1, 0], J=10.5, name="b")}, NET,
                         delta_min=0.05, sigma=100.0)
    check("gap", "a makespan gap below delta_min·σ is not evidence", tiny == [], str(tiny))


# --------------------------------------------------------------------- 7 abstain
def check_abstain() -> None:
    print("\n7. abstain")
    empty = candidates([], current=None, budget=3, max_sets=6, net=NET, domain=[0, 1, 2, 3])
    check("only-abstain", "with no evidence the menu contains abstain alone",
          len(empty) == 1 and empty[0].kind == "abstain", str([c.kind for c in empty]))
    check("no-bonus", "abstain has no posterior bonus", empty[0].bonus == 0.0)

    pool = [{"relation": R01, "support": 2, "delta_ms": 20.0},
            {"relation": R23, "support": 1, "delta_ms": 12.0}]
    menu = candidates(pool, current=None, budget=3, max_sets=6, net=NET,
                      domain=[0, 1, 2, 3])
    kinds = [c.kind for c in menu]
    check("menu", "an evidence pool yields a small menu ending in abstain",
          kinds[-1] == "abstain" and len(menu) <= 7, str(kinds))
    check("bounded", "every offered set obeys B_h",
          all(c.relation_set is None or len(c.relation_set) <= 3 for c in menu))
    text = render_menu(menu)
    check("rendered", "the menu has one lettered row per candidate",
          text.count("\n") == len(menu) - 1 and text.startswith("A)"), text.split("\n")[0])

    current = RelationSet.of(R01)
    grown = candidates(pool, current=current, budget=3, max_sets=6, net=NET,
                       domain=[0, 1, 2, 3])
    kinds2 = [c.kind for c in grown]
    changed = [c for c in grown
               if c.relation_set is not None and c.relation_set.key() != current.key()]
    check("revision", "the menu contains a revision of the current intention",
          "flip" in kinds2 and len(changed) >= 1, str(kinds2))


# ----------------------------------------------------------------------- 8 lanes
def check_lanes() -> None:
    print("\n8. lane isolation")
    try:
        from rss.evolve.runner import lane_of
    except ImportError:
        print("  [skip] lane isolation: agent_proposal.lane_of is not wired yet")
        SKIPS.append("lanes")
        return
    slots = list(range(16))
    lanes = [lane_of(s, 8, on=True) for s in slots]
    check("split", "the sixteen slots split into two named channels",
          lanes.count("guided") == 8 and lanes.count("open") == 8, str(sorted(set(lanes))))
    first_open = min(i for i, x in enumerate(lanes) if x == "open")
    check("monotone", "no open rank precedes a guided rank, so the split is stable",
          all(x == "guided" for x in lanes[:first_open])
          and all(x == "open" for x in lanes[first_open:]))
    check("equal", "the two channels are the same size for an even count",
          lanes.count("guided") == lanes.count("open"), f"{lanes.count('guided')}/"
          f"{lanes.count('open')}")
    check("off", "the control arm keeps a single unnamed channel",
          len({lane_of(s, 8, on=False) for s in slots}) == 1,
          str({lane_of(s, 8, on=False) for s in slots}))


def check_end_to_end() -> None:
    """Run both arms on CPU and inspect what they committed.

    This is the check the unit tests cannot make: that the arm switch changes the loop in
    exactly the intended place.  ``off`` must leave one prompt per round, no channel split
    and no intention tables -- the control arm has to be the old program, not a near copy of
    the new one.
    """
    print("\n9. end-to-end (scripted policy, three rounds)")
    import os
    import shutil
    import sqlite3
    import subprocess
    import tempfile

    root = Path(__file__).resolve().parents[1]
    base = tempfile.mkdtemp(prefix="rss_intention_")
    try:
        for arm in ("on", "off"):
            out = os.path.join(base, arm)
            cmd = [sys.executable, str(root / "rss" / "cli" / "run_rss.py"),
                   "--instance", "xiong98_2121", "--no-model", "--rounds", "3",
                   "--out", out, "--seed", "3", "--intention", arm,
                   "--seed-rules", "off"]
            got = subprocess.run(cmd, capture_output=True, text=True, cwd=str(root))
            tail = (got.stderr or "").strip().splitlines()
            check(f"run-{arm}", f"the {arm} arm finishes",
                  got.returncode == 0, (tail[-1][:140] if tail else ""))
            if got.returncode != 0:
                continue
            con = sqlite3.connect(os.path.join(out, "record.sqlite"))
            tables = {row[0] for row in con.execute(
                "select name from sqlite_master where type='table'")}
            groups = sorted(str(row[0]) for row in con.execute(
                "select distinct group_id from draw where training_protocol='plan_tokens'"))
            per_round = list(con.execute(
                "select round_id, count(distinct context_sha) from draw "
                "where training_protocol='plan_tokens' group by round_id"))
            chans = list(con.execute(
                "select round_id, group_id, count(*) from draw "
                "where training_protocol='plan_tokens' group by round_id, group_id "
                "order by round_id"))
            with open(os.path.join(out, "report.md")) as f:
                text = f.read()
            con.close()
            if arm == "on":
                con2 = sqlite3.connect(os.path.join(out, "record.sqlite"))
                applied_rounds = {int(x[0]) for x in con2.execute(
                    "select round_id from intention_round where applied=1")}
                con2.close()
                check("tables-on", "the three intention tables exist",
                      {"intention_round", "relation_stat", "intention_choice"} <= tables)
                # A round with no relation set runs one prompt, not two: the guided and
                # open prompts would be byte-identical and the second copy would only
                # halve the number of distinct proposals.  So the group set may contain
                # the unnamed channel, and balance is required only where a contrast ran.
                check("lanes", "groups are named channels (or one unnamed channel)",
                      set(groups) <= {"guided", "open", "None"}, str(groups))

                def _balanced(rr: int) -> bool:
                    gs = {g for r, g, _n in chans if r == rr}
                    if rr in applied_rounds:
                        return gs == {"guided", "open"}
                    return len(gs) <= 1

                check("balanced", "a treated round has both channels; an abstained one "
                      "does not duplicate a prompt",
                      all(_balanced(rr) for rr in sorted({r for r, _g, _n in chans})),
                      f"applied={sorted(applied_rounds)} channels={chans}")
                check("table-on", "the report has the per-round intention table",
                      "意图与执行" in text and "关系后验" in text)
                con = sqlite3.connect(os.path.join(out, "record.sqlite"))
                rows = list(con.execute(
                    "select kind, applied, evaluable from intention_round order by round_id"))
                con.close()
                check("one-row-per-round", "every round committed a measurement row",
                      len(rows) == 3, str(rows))
                check("abstain-first", "round one abstains because no execution exists yet",
                      rows and rows[0][0] == "abstain", str(rows[:1]))
                check("no-fake-treatment",
                      "an abstained round is recorded as not applied, not as a treatment",
                      all(int(a) == 1 for k, a, e in rows if k == "relation_set")
                      and all(int(a) == 0 for k, a, e in rows if k == "abstain"),
                      str(rows))
            else:
                check("tables-off", "the control arm creates no intention tables",
                      not ({"intention_round", "relation_stat",
                            "intention_choice"} & tables))
                check("one-prompt", "the control arm uses one generate prompt per round",
                      all(int(n) == 1 for _r, n in per_round), str(per_round))
                check("no-channel", "the control arm has a single unnamed group",
                      groups == ["None"], str(groups))
                check("table-off", "the control report has no intention section",
                      "意图与执行" not in text)
    finally:
        shutil.rmtree(base, ignore_errors=True)


def main() -> int:
    print("intention-to-execution: CPU acceptance checks")
    check_validation()
    check_keys()
    check_select()
    check_update()
    check_realization()
    check_pool()
    check_abstain()
    check_lanes()
    check_end_to_end()
    print("\n" + ("all checks passed" if not FAILURES else
                  f"{len(FAILURES)} failed: {', '.join(FAILURES)}"))
    if SKIPS:
        print(f"{len(SKIPS)} skipped: {', '.join(SKIPS)}")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    raise SystemExit(main())
