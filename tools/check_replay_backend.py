"""CPU acceptance checks for the three replay arms of ``agent_proposal/v2``.

The ablation asks one question -- does adding dynamic replay change the loop -- so the
checks here are about *the wiring*, not about the score:

* the three arms run the same loop and differ in exactly one configuration field;
* with ``--replay tree`` the round really addresses a prefix, really issues a query
  inside its budget, and really executes the suffix it chose;
* the three levels stay separate: shown, selected, executed-and-verified -- a template
  that was read but never executed is not counted as reuse;
* a reuse candidate is a normal candidate for the ledger but never enters the
  plan-token update, because it has no model probability;
* ``--replay routes`` and ``--replay none`` produce no reuse rows at all.

Everything runs on CPU with a scripted policy that reads the menu it is shown.

    python tools/check_replay_backend.py
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rss # noqa: E402  (must precede torch: it loads the conda libstdc++ globally)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rss.evolve.runner import (AgentProposalV2Config, AgentProposalV2Runner,
                                REUSE_REFS, REPLAY)
from rss.core.full_schedule import Net, build_index

# the join fixture already exists and is exercised by the v2 acceptance checks
from check_agent_proposal_v2 import find_join, witness_of  # noqa: E402

INSTANCE = "xiong98_2121"
FAILURES: list = []
SKIPS: list = []


# ----------------------------------------------------------------------- harness
def check(name: str, claim: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {claim}"
          + (f"  -- {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def skip(name: str, why: str) -> None:
    print(f"  [skip] {name}: {why}")
    SKIPS.append(name)


# ------------------------------------------------------------------------ policy
class ScriptedPolicy:
    """Reads the menu it is shown and answers; no weights, no GPU.

    ``prefer`` selects which mode line of the replay screen the model picks ("branch" or
    "state"), which is how the two retrieval modes are both exercised on CPU.
    """

    version = "cpu-replay"

    def __init__(self, prefer: str = "branch", generate_only: bool = True,
                 vary: bool = False, address: str = "") -> None:
        self.prefer = str(prefer)
        self.generate_only = bool(generate_only)
        self.vary = bool(vary)
        self.address = str(address)
        self.prompts: list = []

    def encode_schedule_prompt(self, messages):
        # the fixture answers from the rendered text, so the whole screen must survive
        return list(json.dumps(messages, sort_keys=True).encode())[:20000]

    @staticmethod
    def _text(ids) -> str:
        return bytes([int(x) & 0xFF for x in ids]).decode("utf-8", "ignore")

    def schedule_labels(self, n):
        return list(range(int(n)))

    def render(self, messages):
        return json.dumps(messages, ensure_ascii=False)

    def _answer(self, text: str, opts):
        """Answer from the rendered screen.

        The stub sees the JSON of the messages, so newlines are escaped and the menu is
        one long line; options are therefore found by their lettered label inside the
        text, which is exactly what the model reads.
        """
        self.prompts.append(text)
        opts = [int(x) for x in opts]
        if self.address and "addressable prefixes" in text:
            # look for the address I was told to reach; if it is on another page, ask
            # for the next page, which is what a model reading the directory would do
            found = re.search(r"([A-Z])\)\s*" + re.escape(self.address) + r"\b", text)
            if found:
                idx = ord(found.group(1)) - 65
                if 0 <= idx < len(opts):
                    return int(opts[idx])
            turn = re.search(r"([A-Z])\) turn to the next page", text)
            if turn:
                idx = ord(turn.group(1)) - 65
                if 0 <= idx < len(opts):
                    return int(opts[idx])
        if ("interrogate this prefix" in text and "A) GENERATE" not in text
                and self.prefer != "branch"):
            found = re.search(r"([A-Z])\)\s*" + re.escape(self.prefer), text)
            if found:
                idx = ord(found.group(1)) - 65
                if 0 <= idx < len(opts):
                    return int(opts[idx])
        if "A) GENERATE" in text and self.generate_only:
            return int(opts[0])
        return int(opts[0])

    def sample_schedule_batch(self, prompts, allowed, n_steps, n_trans,
                              temperature=0.9, label_ids=None, batch_size=16):
        rows = []
        for i, ids in enumerate(prompts):
            fn = allowed[i] if isinstance(allowed, (list, tuple)) else allowed
            plan = []
            for _ in range(int(n_steps)):
                opts = [int(x) for x in fn(plan)]
                if self.vary and int(n_steps) > 1 and not plan and len(opts) > 1:
                    # different slots open with different actions, so the recorded tree
                    # really branches and a branch query has branches to compare.
                    # Menu picks (one answer) still go through the screen reader.
                    pick = opts[i % len(opts)]
                else:
                    pick = self._answer(self._text(ids), opts)
                plan.append(int(pick))
            rows.append({"prompt_ids": list(ids), "label_ids": list(plan),
                         "plan": list(plan)})
        return rows

    def score_schedule_tokens(self, prompts, labels, *args, **kwargs):
        grad = bool(kwargs.get("requires_grad", True))
        return [torch.zeros((), requires_grad=grad) for _ in labels]

    def reference_schedule_tokens(self, prompts, labels, *args, **kwargs):
        return [0.0 for _ in labels]

    def save(self, path, extra=None):
        raise AssertionError("v2 must never write weights")

    def generate(self, prompts, temperature=0.9, max_new_tokens=None, micro_batch=8):
        return ["EVIDENCE: none\nOBSERVE: none\n"
                "PLAN: keep writing complete orders and compare against the incumbent\n"
                "FALSIFY: any order slower than the best measured so far"
                for _ in prompts]


# ------------------------------------------------------------------------- arms
def build_cfg(out_dir: Path, replay: str, **over) -> AgentProposalV2Config:
    base = dict(instance=INSTANCE, rounds=3, slots=4, plans_per_round=4,
                update_every=8, seed=11, register_seed_library="",
                bootstrap_pool=0, out_dir=str(out_dir), save_adapters="never",
                token_budget=20000, replay=replay, replay_page=4,
                replay_budget_cap=4, replay_max_reuse=2, replay_node_budget=4000,
                seed_rules=False)
    base.update(over)
    return AgentProposalV2Config(**base)


def run_arm(net, index, out_dir: Path, replay: str, prefer: str = "branch",
            vary: bool = True, **over):
    cfg = build_cfg(out_dir, replay, **over)
    policy = ScriptedPolicy(prefer=prefer, vary=vary)
    runner = AgentProposalV2Runner(policy, net, index, cfg)
    try:
        runner.run()
    finally:
        runner.store.con.commit()
    return cfg, runner


def replay_draws(runner) -> list:
    return [d for d in runner.store.draws() if d.get("lane") == REPLAY]


def replay_table(runner):
    try:
        return list(runner.store.con.execute(
            "select round_id, tid, verified, executed, prefix_matched, state_matched, "
            "suffix_matched, makespan, reason, cross_prefix from replay_decision "
            "order by round_id, slot"))
    except Exception:
        return []


# ----------------------------------------------------------------------- checks
def check_arms_differ_by_one_field(net, index, tmp: Path):
    """① one flag, nothing else: the ablation is not a different experiment."""
    print("\n① the three arms are the same loop with one field changed")
    a = build_cfg(tmp / "cfg_a", "tree")
    b = build_cfg(tmp / "cfg_b", "routes")
    c = build_cfg(tmp / "cfg_c", "none")
    da, db, dc = a.__dict__, b.__dict__, c.__dict__
    diff_ab = {k for k in da if da[k] != db.get(k)}
    diff_ac = {k for k in da if da[k] != dc.get(k)}
    check("①-tree-vs-routes", "only the replay field differs",
          diff_ab <= {"replay", "out_dir"}, str(sorted(diff_ab)))
    check("①-tree-vs-none", "only the replay field differs",
          diff_ac <= {"replay", "out_dir"}, str(sorted(diff_ac)))


def check_tree_arm(net, index, tmp: Path):
    """② the tree arm addresses, queries within budget, reuses and verifies."""
    print("\n② --replay tree: directory, query, reuse, verification")
    cfg, runner = run_arm(net, index, tmp / "tree", "tree", prefer="branch")
    rounds = runner.store.rounds()
    met = [r["metrics"] for r in rounds]
    check("②-rounds-run", "every round completed", len(rounds) == int(cfg.rounds),
          f"{len(rounds)} rounds")

    first = met[0].get("replay") or {}
    first_reuse = [d for d in replay_draws(runner) if int(d["round"]) == 1]
    check("②-empty-library-honest", "with nothing recorded yet the tree says so and no "
          "reuse is attempted",
          int(first.get("addressable") or 0) == 0
          and first.get("forced_reason") == "no_verified_route"
          and not first_reuse,
          f"forced_reason={first.get('forced_reason')} reuse_rows={len(first_reuse)}")

    later = [m.get("replay") or {} for m in met[1:]]
    addressed = [x for x in later if int(x.get("addressable") or 0) > 0]
    check("②-addressable", "after one verified route the library is addressable",
          bool(addressed), f"addressable={[x.get('addressable') for x in later]}")

    budgets_ok = all(int(x.get("budget") or 0) <= int(cfg.replay_budget_cap)
                     and int(x.get("shown") or 0) <= int(x.get("budget") or 0)
                     for x in addressed)
    check("②-budget-honoured", "every query stayed inside its own budget and the cap",
          budgets_ok,
          f"budget={[x.get('budget') for x in addressed]} "
          f"shown={[x.get('shown') for x in addressed]}")
    check("②-branch-compares", "a branch query returned more than one recorded "
          "continuation, so the model had alternatives to compare",
          any(int(x.get("shown") or 0) >= 2 for x in addressed),
          f"shown={[x.get('shown') for x in addressed]}")

    stats = (runner._replay.stats if runner._replay else {})
    check("②-queries-happened", "the model issued queries and the program answered them",
          int(stats.get("queries") or 0) > 0 and int(stats.get("records_shown") or 0) > 0,
          f"queries={stats.get('queries')} shown={stats.get('records_shown')} "
          f"inspected={stats.get('records_inspected')}")

    offered = [t for x in addressed for t in (x.get("templates") or [])]
    check("②-templates-offered", "the model's selection produced reuse templates",
          bool(offered), f"{len(offered)} template(s)")

    draws = replay_draws(runner)
    check("②-reuse-executed", "every offered template was executed as a candidate",
          len(draws) == len(offered), f"draws={len(draws)} templates={len(offered)}")
    check("②-reuse-outside-update", "a reused candidate carries no model probability, so "
          "it cannot enter the plan-token update",
          all(d.get("training_protocol") == REUSE_REFS and d.get("logq") is None
              for d in draws),
          f"protocols={sorted({d.get('training_protocol') for d in draws})}")

    rows = replay_table(runner)
    three_levels = all(
        bool(verified) == bool(executed and pre and state and suff)
        for (_r, _t, verified, executed, pre, state, suff, _j, _why, _x) in rows)
    check("②-verification-is-a-check", "verified is exactly executed AND prefix AND state "
          "AND suffix, for every stored row", three_levels and bool(rows),
          f"{len(rows)} row(s)")

    good = [r for r in rows if r[2]]
    check("②-reuse-really-happened", "at least one reused suffix was executed and took the "
          "recorded continuation", bool(good),
          f"{len(good)}/{len(rows)} verified; reasons="
          + str(sorted({(r[8] or '')[:48] for r in rows if not r[2]})))
    check("②-selected-counts-match", "the controller's selected count equals the stored "
          "rows", int(stats.get("templates_selected") or 0) == len(rows),
          f"selected={stats.get('templates_selected')} rows={len(rows)}")

    improved = sum(1 for m in met if m.get("improved"))
    check("②-rounds-produce-records", "the loop still finds records with the tree arm",
          improved >= 1, f"{improved} improving round(s)")
    print(f"     tree stats: {stats}")
    return runner


def check_routes_arm(net, index, tmp: Path):
    """③ the shipped arm is untouched: no tree, no reuse rows, same loop."""
    print("\n③ --replay routes: the shipped retrieval, unchanged")
    cfg, runner = run_arm(net, index, tmp / "routes", "routes")
    met = [r["metrics"] for r in runner.store.rounds()]
    check("③-no-reuse-rows", "the routes arm executes no reuse candidate",
          not replay_draws(runner))
    check("③-no-replay-table", "the routes arm writes no replay table",
          not replay_table(runner))
    check("③-backend-recorded", "each round records which arm it ran",
          all((m.get("replay") or {}).get("backend") == "routes" for m in met),
          f"{[(m.get('replay') or {}).get('backend') for m in met]}")
    check("③-loop-unchanged", "the catalogue retrieval still reports what it read",
          any((m.get("retrieval") or {}).get("reads") for m in met),
          "retrieval reads present")
    check("③-records-found", "the routes arm still improves",
          sum(1 for m in met if m.get("improved")) >= 1)
    runner.store.con.close()


def check_none_arm(net, index, tmp: Path):
    """④ the control arm consults nothing and says so."""
    print("\n④ --replay none: the control arm")
    cfg, runner = run_arm(net, index, tmp / "none", "none")
    met = [r["metrics"] for r in runner.store.rounds()]
    check("④-no-history", "every round reports that the library was not consulted",
          all((m.get("replay") or {}).get("forced_reason") == "replay_off" for m in met),
          f"{[(m.get('replay') or {}).get('forced_reason') for m in met]}")
    check("④-no-reuse", "no reuse candidate is executed",
          not replay_draws(runner) and not replay_table(runner))
    evid = (runner.store.rounds()[0].get("evidence") or {}).get("text") or ""
    check("④-text-says-so", "the prompt states the library was not consulted",
          "not consulted" in evid)
    runner.store.con.close()


def check_state_mode(net, index, tmp: Path):
    """⑤ the state query is reachable, and a refusal is recorded when one happens."""
    print("\n⑤ state queries: the other retrieval mode")
    cfg, runner = run_arm(net, index, tmp / "state", "tree", prefer="state")
    met = [r["metrics"] for r in runner.store.rounds()]
    modes = [((m.get("replay") or {}).get("mode")) for m in met]
    check("⑤-state-query-issued", "the model can ask for the other prefixes at one timed "
          "state", "state" in modes, f"modes={modes}")
    check("⑤-state-query-bounded", "the state query is subject to the same budget",
          all(int((m.get("replay") or {}).get("shown") or 0)
              <= int((m.get("replay") or {}).get("budget") or 0) for m in met
              if (m.get("replay") or {}).get("mode")),
          f"shown={[(m.get('replay') or {}).get('shown') for m in met]}")
    runner.store.con.close()


def check_cross_prefix(net, index, tmp: Path):
    """⑥ a suffix taken from another prefix, driven through the runner.

    Two routes that reach one identical timed state are seeded as round-zero routes.  The
    model addresses the junction, asks which other prefixes reached that state, picks the
    other one, and the program executes prefix-of-A + suffix-of-B.  This is the claim that
    the branch comparison is real, so it is checked at the level where the loop runs it.
    """
    print("\n⑥ cross-prefix reuse through the runner's own evaluation path")
    from rss.core.rollout import Roller
    from rss.replay.composition import RouteRef, content_id

    pn = Roller(net.name).pn
    a_acts, b_acts, k = find_join(pn, net.H, np.random.default_rng(5))
    print(f"     fixture: two routes of {len(a_acts)} firings sharing one timed state "
          f"at step {k}; prefixes differ={a_acts[:k] != b_acts[:k]} "
          f"suffixes differ={a_acts[k:] != b_acts[k:]}")
    cfg = build_cfg(tmp / "cross", "tree", rounds=2, slots=2, plans_per_round=2)
    policy = ScriptedPolicy(prefer="state", vary=True)
    runner = AgentProposalV2Runner(policy, net, index, cfg)
    for acts, tag in ((a_acts, "join_a"), (b_acts, "join_b")):
        wt = witness_of(pn, acts, tag)
        runner.view.add(RouteRef(route_id=content_id(net.name, wt.actions), draw_id=tag,
                                 round=0, origin="bootstrap", J=wt.J, trace=wt))
    ctrl = runner._replay_sync()
    nid = 0
    for act in a_acts[:k]:
        nid = runner._tree.nodes[nid].children[int(act)]
    shared = [n for n in ctrl.tree.same_state(runner._tree.nodes[nid].state) if n != nid]
    check("⑥-junction-indexed", "both prefixes that reach the shared state are in the "
          "exact-state index", bool(shared), f"addresses={[f'n{n}' for n in shared]}")
    policy.address = f"n{nid}"
    try:
        runner.run()
    finally:
        runner.store.con.commit()

    met = [r["metrics"] for r in runner.store.rounds()]
    modes = [((m.get("replay") or {}).get("mode")) for m in met]
    check("⑥-state-query-at-the-junction", "the model addressed the junction and asked for "
          "the other prefixes there", modes and modes[0] == "state", f"modes={modes}")
    offered = [t for m in met for t in ((m.get("replay") or {}).get("templates") or [])]
    cross = [t for t in offered if t.get("cross_prefix")]
    check("⑥-cross-prefix-template", "a template was built from a different prefix",
          bool(cross), f"{len(cross)} of {len(offered)} template(s)")

    rows = replay_table(runner)
    good = [r for r in rows if r[2] and r[9]]
    check("⑥-cross-prefix-verified", "the splice executed, passed the exact-state check "
          "and took the recorded suffix", bool(good),
          f"{len(good)}/{len(rows)} verified cross-prefix; reasons="
          + str(sorted({(r[8] or '')[:48] for r in rows if not r[2]})))
    runner.store.con.close()

    # ---- the same fixture with cross-prefix reuse switched off: the arm must refuse
    cfg_off = build_cfg(tmp / "cross_off", "tree", rounds=1, slots=2, plans_per_round=2,
                        replay_allow_cross_prefix=False)
    policy_off = ScriptedPolicy(prefer="state", vary=True)
    runner_off = AgentProposalV2Runner(policy_off, net, index, cfg_off)
    for acts, tag in ((a_acts, "join_a"), (b_acts, "join_b")):
        wt = witness_of(pn, acts, tag)
        runner_off.view.add(RouteRef(route_id=content_id(net.name, wt.actions),
                                     draw_id=tag, round=0, origin="bootstrap",
                                     J=wt.J, trace=wt))
    runner_off._replay_sync()
    nid_off = 0
    for act in a_acts[:k]:
        nid_off = runner_off._tree.nodes[nid_off].children[int(act)]
    policy_off.address = f"n{nid_off}"
    try:
        runner_off.run()
    finally:
        runner_off.store.con.commit()
    met_off = [r["metrics"] for r in runner_off.store.rounds()]
    offered_off = [t for m in met_off
                   for t in ((m.get("replay") or {}).get("templates") or [])]
    outcomes = [o for m in met_off for o in ((m.get("replay") or {}).get("outcomes") or [])]
    refused = [o for o in outcomes if o.get("status") == "refused"]
    check("⑥-cross-prefix-switch", "with cross-prefix reuse off the same query builds no "
          "template and the refusal is recorded",
          not offered_off and bool(refused)
          and any("cross-prefix" in str(o.get("reason")) for o in refused),
          f"templates={len(offered_off)} refusals="
          + str(sorted({(o.get('reason') or '')[:40] for o in refused})))
    runner_off._slot_budget["replay"] = 0
    _, no_reuse = runner_off._retrieve_tree(2)
    check("⑥-zero-reuse-budget", "a zero reuse budget skips the reuse menu",
          not no_reuse["replay"]["templates"] and not no_reuse["replay"]["outcomes"])
    runner_off.store.con.close()


def main() -> int:
    net = Net.read(INSTANCE)
    index = build_index(net)
    print(f"[replay-arms] {INSTANCE}: H={net.H} transitions={net.n_t} "
          f"markings={index.stats['markings']}")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        check_arms_differ_by_one_field(net, index, tmp)
        check_tree_arm(net, index, tmp).store.con.close()
        check_routes_arm(net, index, tmp)
        check_none_arm(net, index, tmp)
        check_state_mode(net, index, tmp)
        check_cross_prefix(net, index, tmp)
    print()
    if SKIPS:
        print(f"[replay-arms] skipped: {SKIPS}")
    if FAILURES:
        print(f"[replay-arms] FAILED: {FAILURES}")
        return 1
    print("[replay-arms] all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
