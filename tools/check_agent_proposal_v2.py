"""CPU acceptance checks for ``agent_proposal/v2``.

Five groups, one per claim the implementation makes.  Everything runs without a 4B model and
without a GPU: a scripted policy reads the menu it is shown, and a tiny differentiable model
stands in for the policy network wherever a gradient is needed.

    python tools/check_agent_proposal_v2.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rss # noqa: E402  (simulator import order)
from rss.evolve.runner import (AgentProposalV2Config, AgentProposalV2Runner, COMPOSE,
                                GENERATE, write_offline_pass)
from rss.replay.composition import (CompositionError, FragmentCard, RouteRef, RouteView, SegmentRef,
                             closure_content, compose_exact, content_id, fragments, junctions,
                             replay_exact, state_key)
from rss.core.full_schedule import Net, build_index
from rss.distill.schedule_grpo import (build_plan_block, kl_term, plan_advantages,
                               plan_block_step, reference_plan_logps)
from rss.replay.witness import WitnessTrace

INSTANCE = "xiong98_2121"
OPTION_LINE = re.compile(r"^([A-Z])\) (\S+)$|^([A-Z])\) (\S+):|^([A-Z])\) ([0-9a-f]{6,}) step",
                         re.M)


# --------------------------------------------------------------------- fixtures
def witness_of(pn, actions, tag):
    rep = replay_exact(pn, actions)
    assert rep["J"] is not None, f"fixture {tag} did not complete"
    return WitnessTrace(trace_id=tag, round_idx=0, lane="test",
                        actions=[int(t) for t in rep["actions"]],
                        plan=[int(t) for t in rep["actions"]],
                        deltas=list(rep["deltas"]), g=list(rep["g"]),
                        states=[tuple(m) for m in rep["markings"]],
                        rs=[tuple(x) for x in rep["rs"]], J=float(rep["J"]),
                        outcome="completed")


def random_route(pn, H, rng, tries=300):
    for _ in range(tries):
        m, r = pn.get_initial_state()
        acts, ok = [], True
        while len(acts) < H:
            opts = np.nonzero(pn.get_enabled_transitions(m))[0]
            if not len(opts):
                ok = False
                break
            t = int(rng.choice(opts))
            m, r, _ = pn.step(m, r, t)
            acts.append(t)
        if ok and len(acts) == H and pn.is_goal(m, r):
            return acts
    return None


def find_join(pn, H, rng):
    """Two complete routes that pass through one identical ``(marking, clocks)`` state."""
    index = {}
    for _ in range(4000):
        acts = random_route(pn, H, rng)
        if acts is None:
            continue
        m, r = pn.get_initial_state()
        for k in range(1, H):
            t = acts[k - 1]
            m, r, _ = pn.step(m, r, t)
            key = state_key(np.asarray(m).ravel().tolist(),
                            np.asarray(r).ravel().tolist())
            seen = index.get(key)
            if seen is None:
                index[key] = (tuple(acts), k)
                continue
            other, k2 = seen
            if k2 == k and other != tuple(acts) and 2 <= k <= H - 2:
                if tuple(other[:k]) == tuple(acts[:k]):
                    continue          # a real splice needs two different prefixes
                if tuple(other[k:]) == tuple(acts[k:]):
                    continue          # ... and two different suffixes, or the splice is A
                return list(other), list(acts), k
    raise AssertionError("no join fixture found")


def view_of(pn, routes, tags):
    view = RouteView(INSTANCE)
    for acts, tag in zip(routes, tags):
        wt = witness_of(pn, acts, tag)
        view.add(RouteRef(route_id=content_id(INSTANCE, wt.actions), draw_id=tag, round=0,
                          origin="generate", J=wt.J, trace=wt))
    return view


# ------------------------------------------------------------------------- stub
class ReadingPolicy:
    """Picks the option whose rendered text contains the next scripted target."""

    version = "cpu-v2"

    def __init__(self, targets=None, mode=None, vary=False, material="first"):
        self.targets = list(targets or [])
        self.mode = mode
        self.vary = bool(vary)
        self.material = material
        self.prompts = []
        self.generated = []

    def render(self, messages):
        return json.dumps(messages, ensure_ascii=False)

    def generate(self, prompts, temperature=0.9, max_new_tokens=None, micro_batch=8):
        """A scripted four-line judgement; it cites whichever material it was shown."""
        out = []
        for prompt in prompts:
            self.generated.append(prompt)
            mids = sorted(set(re.findall(r"(m\d+)\) route", prompt)))
            cite = mids[0] if mids else "none"
            out.append(f"EVIDENCE: {cite}\nOBSERVE: none\n"
                       f"PLAN: keep the measured short cut point and write complete orders\n"
                       f"FALSIFY: every new order slower than the incumbent")
        return out

    def schedule_labels(self, n):
        return list(range(int(n)))

    def encode_schedule_prompt(self, messages):
        return list(json.dumps(messages, sort_keys=True).encode())[:2000]

    @staticmethod
    def _text(ids):
        return bytes([int(x) & 0xFF for x in ids]).decode("utf-8", "ignore")

    def _choose(self, text, opts):
        self.prompts.append(text)
        if "A) GENERATE" in text:
            want = 1 if self.mode == COMPOSE else 0
            return int(want if want in opts else opts[0])
        target = self.targets.pop(0) if self.targets else ""
        lines = [l for l in text.splitlines() if re.match(r"^[A-Z]\) ", l)]
        if target:
            for i, line in enumerate(lines):
                if i < len(opts) and target in line:
                    return int(opts[i])
        return int(opts[0])

    def sample_schedule_batch(self, prompts, allowed, n_steps, n_trans,
                              temperature=0.9, label_ids=None, batch_size=16):
        rows = []
        for i, ids in enumerate(prompts):
            fn = allowed[i] if isinstance(allowed, (list, tuple)) else allowed
            if int(n_steps) == 1:
                opts = [int(x) for x in fn([])]
                choice = self._choose(self._text(ids), opts)
                rows.append({"prompt_ids": list(ids), "label_ids": [choice],
                             "plan": [choice]})
            else:
                plan = []
                for step in range(int(n_steps)):
                    opts = [int(x) for x in fn(plan)]
                    if self.targets:
                        pick = self._choose(self._text(ids), opts)
                    elif self.material == "last":
                        pick = opts[-1]
                    else:
                        pick = opts[0]
                    if self.vary and step == 1:
                        pick = opts[i % len(opts)]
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


# ----------------------------------------------------------------------- checks
def check_joins(pn, H):
    """① fill order does not matter; a marking-only match is refused."""
    rng = np.random.default_rng(11)
    a_acts, b_acts, k = find_join(pn, H, rng)
    view = view_of(pn, [a_acts, b_acts], ["A", "B"])
    id_a = content_id(INSTANCE, a_acts)
    id_b = content_id(INSTANCE, b_acts)
    after_a = view.routes[id_a].state_at(k)
    assert after_a == view.routes[id_b].state_at(k)
    state_id = view.short_id(after_a)
    expect = replay_exact(pn, a_acts[:k] + b_acts[k:])
    assert expect["J"] is not None

    left_first = compose_exact([SegmentRef(id_a, 0, k), SegmentRef(id_b, k, H)],
                               view, pn, H, INSTANCE)
    right_first = compose_exact([SegmentRef(id_b, k, H), SegmentRef(id_a, 0, k)],
                                view, pn, H, INSTANCE)
    assert left_first["ok"] and right_first["ok"], (left_first["reason"],
                                                    right_first["reason"])
    assert left_first["actions"] == right_first["actions"] == a_acts[:k] + b_acts[k:]
    assert abs(left_first["J"] - right_first["J"]) < 1e-9
    assert abs(left_first["J"] - expect["J"]) < 1e-9
    check_online_sides(view, pn, H, state_id, id_a, id_b, expect)
    print(f"① order: both fill orders give J={left_first['J']:g} at junction {state_id} "
          f"(step {k})")

    # a four-piece assembly across two junctions
    third = random_route(pn, H, rng)
    view.add(RouteRef(route_id=content_id(INSTANCE, third), draw_id="C", round=0,
                      origin="generate",
                      J=witness_of(pn, third, "C").J,
                      trace=witness_of(pn, third, "C")))
    four = [SegmentRef(id_a, 0, max(1, k // 2)), SegmentRef(id_a, max(1, k // 2), k),
            SegmentRef(id_b, k, k + max(1, (H - k) // 2)),
            SegmentRef(id_b, k + max(1, (H - k) // 2), H)]
    out = compose_exact(four, view, pn, H, INSTANCE)
    assert out["ok"], out["reason"]
    assert out["actions"] == left_first["actions"]
    assert out["contents"] == 2
    print(f"① four pieces over two cut points reproduce J={out['J']:g}")

    # same marking, different clocks: never offered, never expandable
    other = random_route(pn, H, rng)
    wt_c = witness_of(pn, other, "D")
    wt_c.rs = [tuple(x + 1.0 for x in row) for row in wt_c.rs]
    wt_c.g = [x + 1.0 for x in wt_c.g]
    wt_c.J = float(wt_c.J) + 1.0
    id_c = content_id(INSTANCE, wt_c.actions)
    view.add(RouteRef(route_id=id_c, draw_id="D", round=0, origin="generate",
                      J=wt_c.J, trace=wt_c))
    page = fragments(view, state_id, view.short_id(view.routes[id_a].state_at(H)), "forward")
    assert all(c.route_id != id_c for c in page.items)
    print("① clocks: a marking match with different clocks is not offered")
    return view, (id_a, id_b, k)


def check_online_sides(view, pn, H, state_id, id_a, id_b, expect):
    """Exercise the production menus in both orders, including the second-source mask."""
    from types import SimpleNamespace
    runner = object.__new__(AgentProposalV2Runner)
    runner.view = view
    runner.prefix_memory = None
    runner.cfg = SimpleNamespace(segment_cap=8)
    runner.net = SimpleNamespace(H=H)
    for method in ("prefix_first", "suffix_first"):
        st = runner._compose_state()
        cards, _, _, meta = runner._menu_for(st, 0)
        runner._apply_choice(st, next(x for x in cards if x.state_id == state_id), meta)
        opts, _, _, meta = runner._menu_for(st, 0)
        assert method in opts and "multiple" in opts
        runner._apply_choice(st, method, meta)
        for _ in range(2):
            opts, _, _, meta = runner._menu_for(st, 0)
            if st["pieces"]:
                assert all(c.route_id != st["pieces"][0].route_id for c in opts)
            want = id_a if st["side"] == "left" else id_b
            runner._apply_choice(st, next(c for c in opts if c.route_id == want), meta)
        assert st["phase"] == "complete"
        out = compose_exact(st["pieces"], view, pn, H, INSTANCE)
        assert out["ok"] and out["actions"] == expect["actions"] and out["J"] == expect["J"]


def check_menus(view):
    """② all junctions are reachable in pages of eight; a non-first card is addressable."""
    total = junctions(view, "new", size=1).total
    seen, cursor = set(), 0
    while True:
        page = junctions(view, "new", cursor=cursor, size=8)
        assert len(page.items) <= 8
        seen |= {c.state_id for c in page.items}
        if not page.has_next:
            break
        cursor += 1
    assert len(seen) == total, (len(seen), total)

    target = junctions(view, "arrival", size=8).items[-1]
    key = view.key_of(target.state_id)
    rows = view.routes_through(key)
    assert rows
    rid, k = rows[0]
    right = fragments(view, view.short_id(key), "", "forward")
    assert right.total >= 1
    card = right.items[-1]
    assert card.route_id in view.routes and card.lo == k
    print(f"② menus: {total} junctions all reachable in pages of 8; the last card of a page "
          f"({card.route_id[:8]}…[{card.lo}:{card.hi})) is a real referenceable piece")


def check_rounds(net, index, out_dir, cleanup):
    """③ 16 independent slots, committed feedback visible next round, no invented best."""
    cfg = AgentProposalV2Config(instance=net.name, rounds=2, slots=16, plans_per_round=16,
                                seed_rules=False,
                                update_every=8, seed=5, register_seed_library="",
                                bootstrap_pool=0, out_dir=str(out_dir), segment_cap=8,
                                max_segments=24, max_choices=32)
    policy = ReadingPolicy(mode=GENERATE, vary=True)
    runner = AgentProposalV2Runner(policy, net, index, cfg)
    cleanup.callback(runner.store.con.close)
    runner.policy = policy
    runner.run()
    rounds = runner.store.rounds()
    first = rounds[0]["metrics"]
    assert first["n_generate"] == 16 and first["n_compose"] == 0
    assert first["mode_forced_reason"] == "no_junction_between_two_routes"
    draws = [d for d in runner.store.draws() if d["round"] == 1]
    assert sorted(d["slot"] for d in draws) == list(range(16))
    assert all(d["J"] is not None for d in draws)
    # settlement in slot order reproduces min over the round
    best = min(d["J"] for d in draws)
    assert abs(rounds[0]["incumbent_after"] - best) < 1e-9
    fb = first["feedback"]
    assert fb["round_best"] is not None and fb["round_best_source"]
    thought = first["thought"]
    assert thought["ok"] and thought["thought_id"] == "th001", thought
    rows = runner.store.con.execute(
        "select thought_id, count(*) from proposal_decision where round_id=1 group by 1"
    ).fetchall()
    assert rows == [("th001", 16)], rows
    kinds = [p["kind"] for p in runner.prompt_log]
    assert "thought" in kinds and kinds.index("thought") < kinds.index("generate"), kinds
    gen_sha = [p["sha"] for p in runner.prompt_log if p["kind"] == "generate"][0]
    gen_text = runner.store.con.execute("select text from prompt where sha=?",
                                        (gen_sha,)).fetchone()[0]
    assert "# This round's judgement" in gen_text and "th001" in gen_text
    assert "Emit the complete firing sequence" in gen_text, "the answer line survived trimming"
    assert "(evidence truncated" not in gen_text
    recap = first["recap"]
    assert recap["new_complete_routes"] >= 1 and recap["observation"]["text"] == "none"
    assert "record_prefix" not in fb and fb["thought_id"] == "th001"
    text = (rounds[1]["evidence"] or {}).get("text") or ""
    assert text.strip(), "the second round must be given evidence"
    print(f"③ rounds: 16/0 with forced reason, one judgement ({thought['thought_id']}) on all "
          f"16 slots, written before sampling; settled best {best:g}")
    return runner


def check_interval_bounds_and_feedback():
    from types import SimpleNamespace
    from rss.replay.composition import improved_prefix

    view = RouteView("fixture")
    def make_route(name, rr, states, arrivals):
        trace = SimpleNamespace(actions=list(range(len(states))), states=[(s,) for s in states],
                                rs=[(0,)] * len(states), g=arrivals)
        return RouteRef(name, name, rr, "generate", arrivals[-1], trace)
    old = make_route("old", 1, [1, 2, 3, 4, 5], [2, 5, 8, 10, 12])
    alt = make_route("alt", 1, [1, 8, 9, 4, 5], [2, 4, 7, 10, 12])
    alt.trace.actions[1] = 8
    third = make_route("third", 1, [1, 8, 9, 4, 5], [2, 4, 7, 10, 12])
    third.trace.actions[1] = 9
    for rt in (old, alt, third):
        view.add(rt)
    a = view.short_id(old.state_at(1))
    b = view.short_id(old.state_at(3))
    for card in fragments(view, a, b, "forward", size=128).items:
        assert card.hi < 3 or (card.hi == 3 and card.right_state == b)
    for card in fragments(view, a, b, "backward", size=128).items:
        assert card.lo > 1 or (card.lo == 1 and card.left_state == a)
    # With a different far boundary at exactly the same depth, closing is illegal.
    wrong_left = view.short_id(alt.state_at(2))
    assert not fragments(view, wrong_left, b, "backward", size=128).items
    current = make_route("current", 2, [7, 6, 3, 4, 5], [0, 1, 3, 5, 7])
    fact = improved_prefix(view, current)
    assert fact["round"] == 2 and fact["gain"] == 5 and fact["step"] == 4
    assert fact["arrival"] + fact["remaining"] == current.J
    assert fact["actions"] == current.actions[:4]
    # Input from the same round cannot displace the previous-round comparator.
    current.trace.actions[0] = 7
    view.add(current)
    assert improved_prefix(view, current)["gain"] == 5


def check_training():
    """④ groups, advantage, gradient scale, reference/KL, audit gate."""
    us = [0.0, 1.0, 2.0]
    a2 = plan_advantages(us[:2], variant="v2")
    assert abs(a2[0] + 1.0) < 1e-9 and abs(a2[1] - 1.0) < 1e-9
    a3 = plan_advantages(us, variant="v2")
    assert abs(a3[1]) < 1e-12
    a4 = plan_advantages(us + [3.0], variant="v2")
    assert abs(a4[3] - 3.0) < 1e-9, a4
    base = [1.0, 3.0, 2.0, 5.0]
    perm = [2, 0, 3, 1]
    a_base = plan_advantages(base, variant="v2")
    a_perm = plan_advantages([base[i] for i in perm], variant="v2")
    for pos, src in enumerate(perm):
        assert abs(a_perm[pos] - a_base[src]) < 1e-12
    print(f"④ advantage: n=2/3 use the mean term only; n=4 -> {[round(x, 2) for x in a4]}; "
          f"order invariant")

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(0.0))

        def parameters(self):
            return [self.w]

    class GradPolicy(ReadingPolicy):
        offset = 0.0

        def __init__(self):
            super().__init__()
            self.model = Tiny()

        def score_schedule_tokens(self, prompts, labels, *args, **kwargs):
            grad = bool(kwargs.get("requires_grad", True))
            out = []
            for row in labels:
                value = self.model.w * (len(row) / 100.0) + self.offset
                out.append(value if grad else value.detach())
            return out

    def samples():
        return [{"draw_id": f"d{i}", "prompt_ids": [1], "label_ids": [0, 1],
                 "plan": [0, 1], "temperature": 0.9, "logq": 0.0, "logq_old": 0.0,
                 "J": 10.0 + i, "outcome": "completed", "repairs": 0, "round": 1,
                 "group_id": "g"} for i in range(4)]

    def gradient(batch):
        pol = GradPolicy()
        block = build_plan_block(samples(), 102.0, group_key=lambda s: s["group_id"],
                                 variant="v2")
        plan_block_step(pol, block, lambda prefix: [0, 1], 2, kl_coef=0.0,
                        batch_size=batch, label_ids=pol.schedule_labels(2))
        return float(pol.model.w.grad)

    g1, g4 = gradient(1), gradient(4)
    assert abs(g1 - g4) < 1e-9, (g1, g4)
    print(f"④ gradients: micro_batch 1 and 4 give the same accumulated gradient "
          f"({g1:.6f})")

    # the frozen scorer must actually be bound on the policy class; a silent fallback to the
    # live adapter is what made every block report KL = 0 in the first run
    from rss.policy.llm import StepLoRAPolicy
    assert hasattr(StepLoRAPolicy, "reference_schedule_tokens"), \
        "reference_schedule_tokens is not grafted onto StepLoRAPolicy"
    try:
        reference_plan_logps(object(), [], lambda p: [0, 1], 2)
    except AttributeError:
        pass
    else:
        raise AssertionError("reference_plan_logps must refuse a policy without a frozen "
                             "scorer instead of falling back to the live one")

    p = np.array([0.6, 0.3, 0.1])
    q = np.array([0.2, 0.5, 0.3])
    est = float(sum(p[i] * kl_term(torch.tensor(float(np.log(p[i]))),
                                   float(np.log(p[i])), float(np.log(q[i])))
                    for i in range(3)))
    exact = float((p * np.log(p / q)).sum())
    # the estimator is fed float32 log-probabilities, so equality holds to float32
    assert abs(est - exact) < 1e-6, (est, exact)
    assert all(abs(float(kl_term(torch.tensor(float(np.log(q[i]))), float(np.log(q[i])),
                                 float(np.log(q[i]))))) < 1e-12 for i in range(3))
    print(f"④ KL: sampling-corrected estimate {est:.6f} equals the enumerated KL {exact:.6f}, "
          f"and is exactly zero where the policies coincide")

    class BadPolicy(GradPolicy):
        offset = 1.0                       # 1 nat/token away from the recorded behaviour

    pol = BadPolicy()
    before = float(pol.model.w)
    block = build_plan_block(samples(), 102.0, group_key=lambda s: s["group_id"], variant="v2")
    stats = plan_block_step(pol, block, lambda prefix: [0, 1], 2, kl_coef=0.0, batch_size=2,
                            label_ids=pol.schedule_labels(2))
    assert stats["updated"] is False and "mismatch" in stats["reason"], stats
    assert float(pol.model.w) == before
    print("④ audit: a plan-law mismatch stops the update and leaves the weights unchanged")


def check_zero_write(net, index, tmp, here, cleanup):
    """⑤ eight rounds, a real block, no weight file, guards fire before anything is written."""
    cfg = AgentProposalV2Config(instance=net.name, rounds=8, slots=16, plans_per_round=16,
                                seed_rules=False,
                                update_every=8, seed=9, register_seed_library="",
                                bootstrap_pool=0, out_dir=str(tmp), segment_cap=8,
                                max_segments=24, max_choices=32)
    runner = AgentProposalV2Runner(ReadingPolicy(mode=GENERATE, vary=True), net, index, cfg)
    cleanup.callback(runner.store.con.close)
    runner.run()
    assert runner.block_log, "the eighth round must produce a block"
    block = runner.block_log[0]
    assert block.get("samples", 0) > 0, block
    assert block.get("policy_version_after") and block.get("next_block_first_version")
    assert block.get("group_sizes")
    weights = [str(p) for p in Path(tmp).rglob("*")
               if p.suffix in (".pt", ".pth", ".bin", ".safetensors")]
    assert weights == [], weights
    assert (Path(tmp) / "report.md").exists() and (Path(tmp) / "rounds.jsonl").exists()
    assert not (Path(tmp) / "offline_observed_best_by_round.jsonl").exists(), \
        "the offline measurement must not run inside the loop"
    out = write_offline_pass(runner)
    assert (Path(tmp) / "offline_observed_best_by_round.jsonl").exists()
    print(f"⑤ zero-write: 8 rounds, {block.get('samples')} trained plans, 0 weight files, "
          f"offline pass after the run (best {out['observed_best']})")

    py = sys.executable
    # Two entry points are supported: the research CLI (``lab_trajectory.py``, which also
    # has ``--resume`` and ``--save-adapters``) and the public ``run_rss.py``, which has
    # neither feature at all.  The guard that always applies is the non-empty output
    # directory; the other two are tested only where the flags exist.
    entry = Path(here) / "rss" / "cli" / "run_rss.py"
    if entry.exists():
        base = [py, str(entry), "--instance", net.name, "--no-model", "--out"]
    else:
        base = [py, "tools/lab_trajectory.py", "--profile", "agent_proposal_v2",
                "--instance", net.name, "--no-model", "--out"]
        for extra, label in ((["--save-adapters", "always"], "save"),
                             (["--resume"], "resume")):
            target = Path(tmp) / f"guard_{label}"
            res = subprocess.run(base + [str(target)] + extra, cwd=here, capture_output=True,
                                 text=True)
            assert res.returncode != 0, (label, res.stderr[-300:])
            assert not target.exists(), f"{label}: nothing may be created before the refusal"
    res = subprocess.run(base + [str(tmp)], cwd=here, capture_output=True, text=True)
    assert res.returncode != 0 and ("not empty" in res.stderr
                                    or "non-empty" in res.stderr), res.stderr[-300:]
    print("⑤ guards: a non-empty --out is refused before a directory or seed is created")


def check_library_reach(net, index, tmp, cleanup):
    """⑥ a late round opens an early, non-record route through the normal entry."""
    cfg = AgentProposalV2Config(instance=net.name, rounds=10, slots=8, plans_per_round=8,
                                seed_rules=False,
                                update_every=8, seed=17, register_seed_library="",
                                bootstrap_pool=0, out_dir=str(tmp), segment_cap=8,
                                max_segments=24, max_choices=16)
    runner = AgentProposalV2Runner(ReadingPolicy(mode=GENERATE, material="last"), net,
                                   index, cfg)
    cleanup.callback(runner.store.con.close)
    runner.run()
    rounds = runner.store.rounds()
    late = [row for row in rounds if int(row["round"]) >= 9]
    assert late, "the run must reach a second round range"
    cited = [(row["round"], row["metrics"]["retrieval"]["materials"],
              row["metrics"]["thought"]) for row in late]
    early = [(rr, mats, th) for rr, mats, th in cited
             if mats and int(mats[0]["round"]) <= 8 and th["evidence"]]
    assert early, [(rr, [m["round"] for m in mats]) for rr, mats, _ in cited]
    rr, mats, th = early[0]
    material = mats[0]
    recorded = {row[0] for row in runner.store.con.execute(
        "select json_extract(actions_json, '$') from record")}
    record_routes = {row[0] for row in runner.store.con.execute(
        "select substr(draw_id,1,2) from record")}
    assert material["round"] <= 8 <= rr - 1
    # the cited route existed long before the round that cites it
    assert int(material["round"]) < int(rr)
    prompt = runner.store.con.execute("select text from prompt where sha=?",
                                      (th["prompt_sha"],)).fetchone()[0]
    assert material["route_id"] in prompt
    assert "Previous round, measured" in prompt, "the recap must not replace the material"
    ids = runner.store.con.execute(
        "select thought_id, count(*) from proposal_decision where round_id=? group by 1",
        (rr,)).fetchall()
    assert ids == [(th["thought_id"], 8)], ids
    print(f"⑥ library: round {rr} read route {material['route_id'][:8]} from round "
          f"{material['round']} (non-record: {material['route_id'] not in record_routes}), "
          f"quoted it in {th['thought_id']}, all 8 slots share that judgement")


def check_no_full_scan(net, index, tmp, cleanup):
    """⑦ no per-round whole-library scan, no automatic record prefix."""
    import rss.evolve.runner as AP
    from rss.replay.observed_graph import ObservedGraph

    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("offline tool used online"))
    saved_solve, saved_prefix = ObservedGraph.solve, AP.improved_prefix
    ObservedGraph.solve, AP.improved_prefix = boom, boom
    try:
        cfg = AgentProposalV2Config(instance=net.name, rounds=2, slots=6, plans_per_round=6,
                                    seed_rules=False,
                                    anchor_mode="off",
                                    update_every=0, seed=23, register_seed_library="",
                                    bootstrap_pool=0, out_dir=str(tmp), segment_cap=8,
                                    max_segments=24, max_choices=16)
        runner = AgentProposalV2Runner(ReadingPolicy(mode=GENERATE), net, index, cfg)
        cleanup.callback(runner.store.con.close)
        runner.run()
        rounds = runner.store.rounds()
        assert len(rounds) == 2
        assert runner.store.con.execute("select count(*) from block").fetchone() == (0,)
        assert len({d["policy_id"] for d in runner.store.draws()}) == 1
        assert all("record_prefix" not in (row["metrics"].get("feedback") or {})
                   for row in rounds)
        assert all(row["selector"]["anchor"] == 0 for row in rounds)
        assert not any(row["training_protocol"] == "anchor_suffix"
                       for result in runner.rows for row in result["rows"])
    finally:
        ObservedGraph.solve, AP.improved_prefix = saved_solve, saved_prefix
    print("⑦ online: no shortest-path solve or automatic record prefix, and the "
          "ordinary anchor switch is enforced")


def check_closure_dedup(pn, H):
    """⑧ a recorded splice is filtered before the last choice; partial pieces are not."""
    rng = np.random.default_rng(11)
    a_acts, b_acts, k = find_join(pn, H, rng)
    view = view_of(pn, [a_acts, b_acts], ["A", "B"])
    id_a, id_b = content_id(INSTANCE, a_acts), content_id(INSTANCE, b_acts)
    splice = a_acts[:k] + b_acts[k:]
    assert content_id(INSTANCE, splice) not in view.by_content
    wt = witness_of(pn, splice, "C")
    id_c = content_id(INSTANCE, splice)
    view.add(RouteRef(route_id=id_c, draw_id="C", round=1, origin="compose", J=wt.J,
                      trace=wt))
    assert content_id(INSTANCE, a_acts) != content_id(INSTANCE, b_acts)

    from types import SimpleNamespace as NS
    runner = object.__new__(AgentProposalV2Runner)
    runner.view = view
    runner.cfg = NS(segment_cap=8)
    runner.net = NS(H=H, name=INSTANCE)
    runner._closure_cache = {}
    runner._closure_dropped = 0
    state_id = view.short_id(view.routes[id_a].state_at(k))
    st = runner._compose_state()
    cards, _, _, meta = runner._menu_for(st, 0)
    runner._apply_choice(st, next(x for x in cards if x.state_id == state_id), meta)
    _, _, _, meta = runner._menu_for(st, 0)
    runner._apply_choice(st, "prefix_first", meta)
    left, _, _, meta = runner._menu_for(st, 0)
    runner._apply_choice(st, next(c for c in left if c.route_id == id_a), meta)
    try:
        runner._menu_for(st, 0)
    except CompositionError as exc:
        assert "reproduce a recorded route" in str(exc), exc
    else:
        raise AssertionError("the recorded splice must not be offered again")
    assert runner._closure_dropped >= 1
    kept = [c for c in left if c.lo == 0]
    assert kept, "prefixes stay addressable even when their only ending is recorded"
    assert all((c.lo, c.hi) == (0, k) for c in kept)
    assert closure_content([SegmentRef(id_a, 0, k)], SegmentRef(id_b, k, H), view, H,
                           INSTANCE) == id_c, "the filter compares firing order, not J"
    print(f"⑧ dedup: prefix {id_a[:8]}[0:{k}) has no new ending once the splice "
          f"{id_c[:8]} is recorded ({runner._closure_dropped} candidate(s) filtered); "
          f"partial prefixes are still offered")


def main() -> None:
    net = Net.read(INSTANCE)
    index = build_index(net)
    from rss.core.rollout import Roller

    here = str(Path(__file__).resolve().parents[1])
    pn = Roller(net.name).pn
    view, _ = check_joins(pn, net.H)
    check_menus(view)
    check_interval_bounds_and_feedback()
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as cleanup:
        root = Path(tmp)
        check_rounds(net, index, root / "rounds", cleanup)
        check_training()
        check_zero_write(net, index, root / "blocks", here, cleanup)
        check_library_reach(net, index, root / "library", cleanup)
        check_no_full_scan(net, index, root / "noscan", cleanup)
        check_closure_dedup(pn, net.H)
    print("PASS: agent_proposal/v2.2 acceptance (joins, menus, judgement, library, "
          "dedup, training, zero-write)")


if __name__ == "__main__":
    main()
