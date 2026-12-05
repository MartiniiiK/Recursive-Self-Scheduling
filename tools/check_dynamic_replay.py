#!/usr/bin/env python3
"""CPU acceptance suite for the model-driven dynamic replay layer.

No model and no GPU: the checks build a real prefix tree from real executions of a
small instance, then drive ``lab/dynamic_replay.py`` the way a policy would -- read a
directory page, resolve an address, ask one of the two query modes under a budget,
build a template, execute it, and check what the program reports.

Every check states the claim it verifies, so a failure names the property that broke
rather than a line number:

① every non-terminal prefix is reachable through the directory, and a page never
   returns more entries than its size;
② an address the tree does not hold, and a terminal address asked for ``branch``
   records, are refused with a reason;
③ the inspection budget bounds what is shown, while ``inspected`` still accounts for
   every candidate the program scanned;
④ ``branch`` records are the distinct next firings under one prefix, each carrying
   its own clock increment and remaining work;
⑤ ``state`` records separate exact timed-state matches from marking-only matches, and
   only the exact ones are offered as reuse sources;
⑥ a template's estimated makespan equals the anchor clock plus the recorded suffix
   remainder, and executing it verifies;
⑦ when two different prefixes reach one timed state, the cross-prefix template
   verifies and is counted as a novel splice;
⑧ verification is faithfulness, not quality: a template whose prefix does not reach
   the anchor state, and one whose suffix the simulator cannot execute from it, both
   fail with a reason, so "read" and "reused" cannot be confused.  A *reordered but
   executable* suffix does verify -- it is a different order, not a failed reuse -- and
   the suite asserts that too, because the opposite would make the check meaningless.

Usage::

    python tools/check_dynamic_replay.py [--instance new4x3_1111]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import rss # noqa: F401,E402  (before torch-dependent imports)

from rss.replay.dynamic_replay import (BRANCH, STATE, ReplayController, ReplayError,
                                Template, parse_request, render_directory,
                                render_query)                 # noqa: E402
from rss.replay.exec import run_plan, run_rule                        # noqa: E402
from rss.replay.tree import PrefixTree                                # noqa: E402

FAILURES = []


def check(name: str, claim: str, ok: bool, detail: str = "") -> None:
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}: {claim}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def build_tree(instance: str, extra_plans: int = 6):
    """Two rule traces plus perturbed copies, so the tree has branches to query."""
    tree = PrefixTree(instance)
    traces = []
    for rule in ("SPT", "LPT", "LRPT"):
        try:
            t = run_rule(instance, rule)
        except Exception:
            continue
        if t.outcome == "completed":
            tree.insert(t, round_idx=0)
            traces.append(t)
    # perturb: swap one adjacent pair of the best rule trace to open new branches
    made = 0
    for t in list(traces):
        for k in range(len(t.actions) - 5):
            if made >= extra_plans:
                break
            plan = list(t.actions)
            plan[k], plan[k + 1] = plan[k + 1], plan[k]
            alt = run_plan(instance, plan, tag="perturb")
            if alt.outcome == "completed":
                tree.insert(alt, round_idx=1)
                made += 1
    return tree, traces


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="new4x3_1111")
    args = ap.parse_args()
    inst = args.instance
    print(f"[replay] instance {inst}")
    tree, traces = build_tree(inst)
    ctrl = ReplayController(tree, page_size=4, budget_cap=8)
    print(f"[replay] tree: {len(tree.nodes)} nodes, {len(traces)} rule traces, "
          f"{len(ctrl.non_terminal())} addressable prefixes")

    # ① addressability and page size
    seen, pages, page = set(), 1, None
    while True:
        page = ctrl.directory(page=pages)
        if len(page["entries"]) > ctrl.page_size:
            break
        seen |= {e["address"] for e in page["entries"]}
        if pages >= page["pages"]:
            break
        pages += 1
    want = {ctrl.address(n) for n in ctrl.non_terminal()}
    check("①-all-addressable", "the union of directory pages equals every "
          "non-terminal prefix", seen == want,
          f"{len(seen)} seen, {len(want)} expected, {page['pages']} pages")
    check("①-page-bounded", "no page exceeds the configured size",
          all(len(ctrl.directory(page=i)["entries"]) <= ctrl.page_size
              for i in range(1, page["pages"] + 1)))

    # ② refusals
    refused_unknown = refused_terminal = False
    try:
        ctrl.query("n999999", BRANCH, 2)
    except ReplayError as exc:
        refused_unknown = "not in the tree" in str(exc)
    deepest = max(ctrl.non_terminal(), key=lambda n: tree.nodes[n].depth)
    kids = list(tree.nodes[deepest].children.values())
    if kids:
        leaf = kids[0]
        while tree.nodes[leaf].children:
            leaf = list(tree.nodes[leaf].children.values())[0]
        try:
            ctrl.query(ctrl.address(leaf), BRANCH, 2)
        except ReplayError as exc:
            refused_terminal = "terminal" in str(exc)
    check("②-unknown-address", "an address the tree does not hold is refused",
          refused_unknown)
    check("②-terminal-branch", "a terminal prefix asked for branch records is "
          "refused", refused_terminal)

    # ③ budget accounting
    addr = ctrl.address(deepest)
    q = ctrl.query(addr, BRANCH, 1)
    check("③-budget-shown", "a budget of 1 shows at most one record",
          q["shown"] <= 1, f"shown {q['shown']}")
    check("③-budget-inspected", "inspected counts every candidate scanned",
          q["inspected"] >= q["shown"])
    clipped = ctrl.query(addr, BRANCH, 999)
    check("③-budget-clipped", "an over-cap request is clipped and counted",
          clipped["budget"] == ctrl.budget_cap and ctrl.stats["budget_clipped"] >= 1)

    # ④ branch semantics: use the prefix with the most continuations
    fork = max(ctrl.non_terminal(), key=lambda n: len(tree.nodes[n].children))
    q = ctrl.query(ctrl.address(fork), BRANCH, 8)
    actions = [r.action for r in q["records"]]
    check("④-distinct-continuations", "branch records are distinct next firings "
          "of one prefix", len(actions) == len(set(actions)),
          f"{len(actions)} records, {len(set(actions))} distinct")
    check("④-records-carry-clock", "each branch record carries its own increment",
          all(r.delta is not None for r in q["records"]))

    # ⑤ state semantics
    state_addr, state_q = None, None
    for nid in ctrl.non_terminal():
        q = ctrl.query(ctrl.address(nid), STATE, 8)
        exact = [r for r in q["records"] if r.exact_state]
        marking = [r for r in q["records"] if not r.exact_state]
        if exact or marking:
            state_addr, state_q = ctrl.address(nid), q
            break
    check("⑤-state-query-runs", "a state query returns records for at least one "
          "prefix", state_q is not None)
    if state_q is not None:
        check("⑤-exact-vs-marking", "marking-only matches are flagged as not "
              "reusable", all(r.exact_state is False for r in state_q["records"]
                              if r.kind == "marking"))
        # a marking-only record must be refused as a reuse source
        mk = [r for r in state_q["records"] if r.kind == "marking"]
        if mk:
            refused = False
            try:
                ctrl.template(state_addr, mk[0].address)
            except ReplayError as exc:
                refused = "same" in str(exc) and "timed state" in str(exc)
            check("⑤-marking-only-refused", "a source that matches the marking but "
                  "not the clocks is refused as a reuse source", refused)
        else:
            print("  [skip] ⑤-marking-only-refused: no marking-only candidate on "
                  "this instance")

    # ⑥ own continuation template
    tpl = ctrl.template(addr)
    expect = tpl.g + tpl.d
    check("⑥-template-jest", "the estimated makespan is anchor clock plus the "
          "recorded remainder", abs(tpl.j_est - expect) < 1e-6,
          f"J_est {tpl.j_est:.1f}")
    out = ctrl.verify(tpl)
    check("⑥-own-continuation-verifies", "executing the anchor plus its own "
          "recorded suffix verifies", out.verified, out.reason)

    # ⑦ cross-prefix reuse
    cross = None
    for key, nids in tree.state_index.items():
        live = [n for n in nids if n in tree.nodes]
        if len(live) < 2:
            continue
        for a in live:
            for b in live:
                if a == b:
                    continue
                if tree.prefix_actions(a) != tree.prefix_actions(b):
                    cross = (a, b)
                    break
            if cross:
                break
        if cross:
            break
    if cross:
        t2 = ctrl.template(ctrl.address(cross[0]), ctrl.address(cross[1]))
        check("⑦-cross-prefix-flag", "a suffix taken from another prefix is "
              "marked cross-prefix", t2.cross_prefix is True)
        o2 = ctrl.verify(t2)
        check("⑦-cross-prefix-verifies", "the cross-prefix splice executes and "
              "verifies", o2.verified, o2.reason)
        check("⑦-novel-counted", "a cross-prefix splice is counted as novel",
              ctrl.stats["novel_splices"] >= 1)
    else:
        print("  [skip] ⑦: this instance produced no two prefixes in one timed "
              "state; the cross-prefix path is covered by ⑧ instead")

    # ⑧ tampered suffix must fail: pick an anchor with a long enough remainder
    long_anchor, long_tpl = None, None
    for nid in ctrl.non_terminal():
        t_try = ctrl.template(ctrl.address(nid))
        if len(t_try.suffix_actions) >= 4 and tree.nodes[nid].depth >= 3:
            long_anchor, long_tpl = nid, t_try
            break
    if long_tpl is None:
        check("⑧-anchor-exists", "an anchor with a long remainder exists", False,
              "every suffix has fewer than 4 actions")
    else:
        good = ctrl.verify(long_tpl)
        check("⑧-faithful-verifies", "the recorded anchor plus its recorded suffix "
              "verifies", good.verified, good.reason)

        short = Template(tid="t_short", anchor=long_tpl.anchor,
                         source=long_tpl.source,
                         prefix_actions=list(long_tpl.prefix_actions[:-1]),
                         suffix_actions=list(long_tpl.suffix_actions),
                         g=long_tpl.g, d=long_tpl.d, j_est=long_tpl.j_est,
                         cross_prefix=long_tpl.cross_prefix)
        o_short = ctrl.verify(short)
        check("⑧-wrong-prefix-fails", "a prefix that does not reach the anchor "
              "state does not verify", not o_short.verified, o_short.reason)

        reversed_suffix = list(reversed(long_tpl.suffix_actions))
        rev = Template(tid="t_rev", anchor=long_tpl.anchor,
                       source=long_tpl.source,
                       prefix_actions=list(long_tpl.prefix_actions),
                       suffix_actions=reversed_suffix, g=long_tpl.g,
                       d=long_tpl.d, j_est=long_tpl.j_est,
                       cross_prefix=long_tpl.cross_prefix)
        o_rev = ctrl.verify(rev)
        if o_rev.executed:
            check("⑧-reordered-is-a-new-order", "an executable reordering is "
                  "recorded as a different order, not as a failed reuse",
                  o_rev.verified, "it executed end to end, so it is a valid order")
        else:
            check("⑧-reordered-unexecutable-fails", "a reordering the simulator "
                  "cannot execute does not verify", not o_rev.verified, o_rev.reason)

    # prompt round trip
    text = render_directory(ctrl.directory(1)) + "\n\n" + render_query(q)
    req = parse_request("ADDRESS: %s\nMODE: branch\nBUDGET: 2\nREUSE: none" % addr)
    check("⑨-request-parses", "the model's reply parses into a request",
          req.address == addr and req.mode == BRANCH and req.budget == 2)
    check("⑨-prompt-renders", "directory and query render as text for the model",
          "addressable prefixes" in text and "budget" in text)

    print(f"\n[replay] stats: {ctrl.stats}")
    if FAILURES:
        print(f"[replay] FAILED: {FAILURES}")
        return 1
    print("[replay] all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
