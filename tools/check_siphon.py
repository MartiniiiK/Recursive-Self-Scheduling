"""Check empty-siphon proofs and replay of a guarded Turn, without a model run."""
from __future__ import annotations

from copy import deepcopy
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rss  # noqa: E402,F401
import numpy as np
import torch

from rss.core.full_schedule import Net, State
from rss.core.siphon import MASK_MODE, siphon_guard
from rss.evolve.sampling import RecordSearchRunner, Store
from rss.evolve.system_rollout import OpeningGrammar, _Episode, _apply_segment
from rss.evolve.system_training import turn_samples
from rss.policy.llm import _GrammarMask
from rss.policy.scripted import ScriptedPolicy


def network(minus, plus, goal):
    n, k = minus.shape
    return Net("fixture", n, k, np.eye(n, dtype=int)[0], np.asarray(goal), minus, plus,
               np.zeros(n, dtype=int), job_places=list(range(n)))


def check_certificates():
    # Independent oracle by the definition of a siphon. Include source
    # transitions, weighted arcs, self-loops and irrelevant empty siphons.
    rng = np.random.default_rng(247)
    for _ in range(30):
        n = 5
        mats = [rng.choice([0, 0, 0, 1, 2], (n, 6)) for _ in range(2)]
        net = network(*mats, rng.integers(0, 2, n))
        guard = siphon_guard(net)
        siphons = []
        for bits in product((False, True), repeat=n):
            s = np.asarray(bits)
            if ((net.goal > 0) & s).any() and np.all(
                    ~net.plus[s].any(axis=0) | net.minus[s].any(axis=0)):
                siphons.append(set(np.flatnonzero(s)))
        for m in product((0, 1), repeat=n):
            empty = {p for p, v in enumerate(m) if v == 0}
            expected = set().union(*(s for s in siphons if s <= empty))
            assert set(guard.certificate(m)) == expected


def check_masks():
    # Two paths to P3. Only the P1 -> P4 branch makes the goal impossible.
    eye = np.eye(5, dtype=int)
    net = network(eye[:, [0, 0, 1, 1, 2, 4]], eye[:, [1, 2, 3, 4, 3, 4]], eye[3])
    guard = siphon_guard(net)
    assert guard.menu(eye[4], [5]) == ((5,), {5: (0, 1, 2, 3)})
    assert guard.menu(eye[1], [2, 3]) == ((2,), {3: (0, 1, 2, 3)})
    assert not guard.certificate(eye[3])
    runner = RecordSearchRunner.__new__(RecordSearchRunner)
    runner.net, runner.stop_label = net, net.n_t
    runner.labels = list(range(net.n_t + 1))
    runner.cost = {"sim_firings": 0}
    runner.store = Store(":memory:", cfg_temperature=0.9)
    runner.policy = ScriptedPolicy(n_out=len(runner.labels))
    timers = np.zeros((net.n_p, 1))

    def step(m, r, t):
        after = np.asarray(net.fire(m, t))
        done = np.array_equal(after, net.goal)
        return 0., done, done, after, r

    runner.roller = SimpleNamespace(R0=timers, step_at=step,
        pn=SimpleNamespace(is_goal=lambda m, r: np.array_equal(m, net.goal)))
    try:
        base = runner._grammar(net.start, physical=True)
        grammar = OpeningGrammar(base, guard=guard, marking=net.start)
        assert grammar([]) == [0, 1] and grammar([0]) == [2]
        assert grammar([0, 2]) == [net.n_t]
        assert grammar([1]) == [4] and grammar.physical_menu([0]) == [2, 3]
        assert not grammar.permits([0], 3)
        # Exercise the actual logits processor, including non-unit temperature.
        # Both rows have identical logits and the exact same executed prefix.
        ids = torch.tensor([[21, 0], [21, 0]])
        logits = torch.zeros(2, len(runner.labels))
        logits[:, 3] = 0.7 * np.log(9.)
        processor = _GrammarMask(runner.labels, {i: i for i in runner.labels},
                                 [1, 1], [base, grammar], 2, temperature=0.7)
        masked = processor(ids, logits)
        assert torch.isfinite(masked[0]).nonzero().flatten().tolist() == [2, 3]
        assert torch.isfinite(masked[1]).nonzero().flatten().tolist() == [2]
        assert not processor.excluded_mass[0]
        assert abs(float(processor.excluded_mass[1][0]) - 0.9) < 1e-6
        prompt, plan = [14, 12], [0, 2]
        sha = runner.store.put_prompt("system_segment", "test", len(prompt), prompt)
        scores, = runner.policy.score_schedule_tokens([prompt], [plan], grammar, net.n_t,
            label_ids=runner.labels, temperature=0.9, requires_grad=False, return_tokens=True)
        assert scores[0] < 0 and scores[1] == 0
        state = State(tuple(net.start), tuple(timers.ravel()), 0.)
        anchor = dict(prefix=[], marking=state.marking, residual=state.residual, clock=0.,
                      depth=0, stop_label=runner.stop_label)
        episode = _Episode(8, (), state, anchor, target=None, wave=2)
        segment = dict(prompt_sha=sha, raw_suffix=plan, label_ids=plan, logq=sum(scores.tolist()),
                       step_logps=scores.tolist(), excluded_mass=[0., 0.4])
        _apply_segment(runner, episode, segment, grammar, ())
        assert episode.completed and not episode.failure and runner.cost["sim_firings"] == 2
        seg, = episode.segments
        assert seg["mask_mode"] == MASK_MODE and seg["offered_menus"] == [[0, 1], [2]]
        assert seg["siphon_checks"][1]["certificates"] == [dict(action=3, places=[0, 1, 2, 3])]
        anchor["system"] = dict(wave=2, segments=[seg], temperature=0.9)
        witness = dict(states=[eye[1].tolist(), eye[3].tolist()], rs=[state.residual]*2,
                       g=[0., 0.], deltas=[0., 0.], actions=plan, plan=plan, outcome="completed", J=0.)
        draw = dict(lane="system", training_protocol="system_tokens", round=1, draw_id="r01-system-8",
                    terminal="completed", replay_ok=True, exact=True, rss_proposed=True,
                    policy_id="p", context_sha=sha, logq=seg["logq"], label_ids=plan, plan=plan,
                    actual=plan, J=0., anchor=anchor, witness=witness)
        masks = {}
        part, = turn_samples(runner, draw, "p", masks)
        assert part["allowed"]([0]) == [2] and part["token_mask"] == [1., 0.]
        assert part["pre_features"][3] == 2
        # Old wave-two rows are replayed with their original physical support.
        archived = deepcopy(draw)
        old = archived["anchor"]["system"]["segments"][0]
        for key in ("mask_mode", "siphon_checks", "excluded_mass"):
            old.pop(key)
        old["offered_menus"][1] = [2, 3]
        old_score, = runner.policy.score_schedule_tokens([prompt], [plan], base, net.n_t,
            label_ids=runner.labels, temperature=0.9, requires_grad=False, return_tokens=True)
        old["step_logps"] = old_score.tolist()
        archived["logq"] = old["logq"] = sum(old["step_logps"])
        past, = turn_samples(runner, archived, "p", masks)
        assert past["allowed"]([0]) == [2, 3] and past["token_mask"] is None
        for key, corrupt in (("offered_menus", old["offered_menus"]), ("siphon_checks", []),
                             ("mask_mode", "unknown"), ("excluded_mass", [1., 0.4])):
            bad = deepcopy(draw)
            bad["anchor"]["system"]["segments"][0][key] = corrupt
            assert not turn_samples(runner, bad, "p", masks)
        anchor["system"]["wave"] = 1
        assert not turn_samples(runner, draw, "p", masks)
    finally:
        runner.store.con.close()


if __name__ == "__main__":
    check_certificates()
    check_masks()
    print("960 exact support checks, guarded execution and Turn ledger replay passed.")
