"""Check one-step physics without sampling. Add --ledger [record.sqlite[.xz]]
to inspect every verified online completion using only its recorded successors.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rss.core.full_schedule import Net, State
from rss.evolve.plan_experience import hypothesis_observations
from rss.evolve.resource_facts import historical_event, missing_requirements, move_text, observe_moves


def check_examples():
    # T0 returns one p5. T1 can use it, T2 also needs p6, T3 needs
    # newly processing p1. T4 requires no resource. T5 has a p5 self-loop.
    moves = {0: (0, 1), 1: (2, 3), 2: (2, 3), 3: (1, 4), 4: (2, 4), 5: (2, 3)}
    topo = SimpleNamespace(moves=moves, resources=(5, 6))
    pre = np.zeros((7, 6), dtype=int)
    post = np.zeros_like(pre)
    for t, (src, dest) in moves.items():
        pre[src, t] = post[dest, t] = 1
    post[5, [0, 5]] = pre[5, [1, 2, 3, 5]] = pre[6, 2] = 1
    net = Net("test", 7, 6, np.array([1, 0, 2, 0, 0, 2, 1]), np.zeros(7, dtype=int),
              pre, post, np.array([4, 6, 4, 5, 0, 0, 0]), [5, 6], list(range(5)))
    m = (1, 0, 2, 0, 0, 0, 0)
    after = (0, 1, 2, 0, 0, 1, 0)

    def release(wait, old_timers):
        r = np.zeros((7, 2))
        r[0, 0] = wait
        r[2] = old_timers
        r1 = np.maximum(0., r-wait)
        r1[1, 0] = 6.
        state = State(m, tuple(r.ravel()), 9.)
        live = observe_moves(net, topo, state, {0: (wait, after, r1)})[0]
        case = SimpleNamespace(draw="D", actions=[0], steps={0: (m, state.residual, 9., wait)},
                               end_state=(after, r1.ravel()))
        archived = historical_event(net, topo, case, 0)
        assert archived == replace(live, draw_id="D", cut=0)
        assert archived.firing_clock == 9 + wait
        assert archived.post_marking == after and archived.post_residual == tuple(r1.ravel())
        return live

    fact = release(1, [4, 0])
    assert fact.overlap == ((2, 1, 3.),)
    assert fact.give == ((5, 1),) and not fact.take
    assert fact.enabled_before == (0, 4) and fact.ready_before == (4,)
    assert fact.newly_enabled == (1, 3, 5) and fact.newly_ready == (1, 5)
    assert fact.release_ready == (1, 5) and fact.ready_after == (1, 4, 5)
    assert fact.remaining_shortages == ((2, ((6, 1),)),)  # cannot start T2
    assert fact.disabled == (0,) and 3 not in fact.ready_after
    assert "release-ready T1,T5" in move_text(fact)
    hypothesis = dict(guard="READY_WAITER", condition="", abort="WAITER_UNAVAILABLE")
    matches = hypothesis_observations(hypothesis, {0: fact}, [0], m, np.zeros((7,2)), net)
    assert {(v["first"], v["waiter"]) for v in matches} == {(0,1), (0,5)}
    assert missing_requirements(net, [0]*7, 2) == (((2, 1),), ((5, 1), (6, 1)))
    assert missing_requirements(net, m, 5) == ((), ((5, 1),))

    # A timer expired during the wait. A newly ready option is not necessarily
    # an already ready job that was waiting for the resource.
    later = release(3, [4, 2])
    assert later.overlap == ((2, 1, 1.), (2, 1, 0.))
    assert later.newly_ready == (1, 4, 5) and not later.release_ready
    assert "p2=1,p2=0" in move_text(later, compact=True)
    assert release(3, [3, 2]).overlap == ((2, 1, 0.), (2, 1, 0.))
    assert release(0, [4, 2]).overlap == ((2, 1, 4.), (2, 1, 2.))

    # Two actual T5 occurrences at different clocks. The consumed tail
    # and newly inserted tokens must not be counted as overlapping themselves.
    r = np.zeros((7, 2))
    r[2] = [4, 1]
    r1 = np.zeros_like(r)
    r1[2, 0], r1[3, 0] = 3, 5
    r2 = np.zeros_like(r)
    r2[3] = [5, 2]
    m0, m1, m2 = (0, 0, 2, 0, 0, 1, 0), (0, 0, 1, 1, 0, 1, 0), (0, 0, 0, 2, 0, 1, 0)
    case = SimpleNamespace(draw="D", actions=[5, 5], steps={
        0: (m0, r, 0., 1.), 1: (m1, r1, 1., 3.)}, end_state=(m2, r2))
    first, second = [historical_event(net, topo, case, k) for k in (0, 1)]
    assert first.take == first.give == ((5, 1),) and not first.release_ready
    assert (first.cut, first.firing_clock, first.overlap) == (0, 1., ((2, 3, 3.),))
    assert (second.cut, second.firing_clock, second.overlap) == (1, 4., ((3, 3, 2.),))
    case.end_state = None
    assert historical_event(net, topo, case, 1).ready_after is None
    ambiguous = SimpleNamespace(moves={}, resources=topo.resources)
    assert historical_event(net, ambiguous, case, 0).overlap is None
    print("check_resource_facts OK")


def check_ledger(con, instance):
    from rss.core.rollout import Roller
    from rss.evolve.agent_archive import _read_case
    from rss.evolve.briefing import system_status_topology

    names = {r[0] for r in con.execute("select instance from run union select instance from route")
             if r[0]}
    if names:
        if len(names) != 1 or (instance and instance not in names):
            raise ValueError(f"ambiguous or inconsistent instance for ledger {names!r}")
        instance = names.pop()
    if not instance:
        raise ValueError("provide --instance for an archive without a run or route name")
    net = Net.read(instance)
    roller = Roller(instance)
    top = system_status_topology(net)
    timed = [p for p in net.job_places if net.op_time[p] > 0]
    runner = SimpleNamespace(net=net, _roll=lambda: roller, store=SimpleNamespace(con=con))
    count = Counter()
    rows = con.execute("""select draw_id from draw where round_id>0 and J is not null
                          and exact and replay_ok and terminal='completed'""")
    for (draw,) in rows:
        case = _read_case(runner, draw)
        assert len(case.steps) == len(case.actions) and case.end_state is not None, draw
        count["complete"] += 1
        for k, t in enumerate(case.actions):
            loc = (draw, k)
            m, r, clock, wait = case.steps[k]
            last = k+1 == len(case.actions)
            post, raw = case.end_state if last else case.steps[k+1][:2]
            timers = np.asarray(raw).reshape(roller.R0.shape)
            fact = historical_event(net, top, case, k)
            # Use the stored successor in place of step_at. Neither helper may
            # silently launch the simulator, or use a different timing convention.
            if k == 0 or last or fact.release_ready:
                live = observe_moves(net, top, State(m, r, clock), {t: (wait, post, timers)})[t]
                assert live == replace(fact, draw_id=None, cut=None), loc
                count["live_and_history"] += 1
            assert t in fact.enabled_before and (t in fact.ready_before) == (wait == 0), loc
            assert fact.firing_clock == (case.cost if last else case.steps[k+1][2]), loc
            if not last:
                nxt = case.actions[k+1]
                assert nxt in fact.enabled_after, loc
                assert (nxt in fact.ready_after) == (case.steps[k+1][3] == 0), loc
            _, dst = top.moves[t]
            if net.op_time[dst]:
                # Independent check from AFTER the actual firing. Remove the
                # newly inserted token from slot zero. Surviving positive timers
                # give exactly the overlap for each previously running operation.
                observed = [(p, dst, min(net.op_time[dst], d)) for p in timed
                            for d in timers[p, int(p == dst):post[p]] if d > 0]
                assert [item for item in fact.overlap if item[2] > 0] == observed, loc
                count["processing_starts"] += 1
                count["expired_windows"] += sum(n == 0 for _, _, n in fact.overlap)
            assert set(fact.release_ready) <= set(fact.newly_ready) & set(fact.newly_enabled), loc
            for waiter in fact.release_ready:
                src = top.moves[waiter][0]
                assert m[src] - net.minus[src, t] > 0, loc
                assert any(net.minus[p, waiter] > m[p] for p in net.resource_places), loc
                assert all(net.minus[p, waiter] <= post[p] for p in net.resource_places), loc
            for waiter, shortages in fact.remaining_shortages:
                assert waiter not in fact.enabled_after and waiter not in fact.release_ready, loc
                expected = tuple((p, net.minus[p,waiter] - post[p]) for p in net.resource_places
                                 if net.minus[p,waiter] > post[p])
                assert expected and shortages == expected, loc
            count["release_ready"] += len(fact.release_ready)
            count["remaining_shortages"] += len(fact.remaining_shortages)
            count["firings"] += 1
    assert count["firings"] and roller.steps_simulated == roller.rollouts == 0
    print("verified", instance, dict(count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / "docs/results/sys2_96_s1/ChenFig6_444/record.sqlite.xz"
    parser.add_argument("--ledger", type=Path, nargs="?", const=default)
    parser.add_argument("--instance", help="Petri net name if missing from the ledger")
    args = parser.parse_args()
    path = args.ledger
    check_examples()
    if path:
        from tools.check_reference_ledger import open_archive
        with ExitStack() as stack:
            instance = args.instance or (default.parent.name if path.resolve() == default else None)
            check_ledger(open_archive(stack, path), instance)
