"""Regression cases for the main-table dispatch rules and Opt certificate."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rss.baselines.classical import dispatch, shortest_schedule, verify
from rss.core.sim import PN


def two_jobs(shared_prep=True):
    # Job A prepares for 4 then processes for 5. Job B processes for 1.
    # Place 8 is the single shared machine. Both jobs are released at time 0.
    arcs = [([0, 8], [2]), ([2], [3, 8]), ([3, 8], [4]),
            ([1, 8], [5]), ([4], [6, 8]), ([5], [7, 8])]
    if not shared_prep:
        arcs[:2] = [([0], [2]), ([2], [3])]
    pn = PN()
    pn.N_P, pn.N_T, pn.MAX_TOK_PA = 9, len(arcs), 1
    pn.StartM = np.array([1, 1, 0, 0, 0, 0, 0, 0, 1], dtype=np.int32)
    pn.GoalM = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int32)
    pn.operationTimes = np.array([0, 0, 4, 0, 5, 1, 0, 0, 0])
    pn.LMINUS = np.zeros((pn.N_P, pn.N_T), dtype=np.int32)
    pn.LPLUS = np.zeros_like(pn.LMINUS)
    for t, (src, dst) in enumerate(arcs):
        pn.LMINUS[src, t] = 1
        pn.LPLUS[dst, t] = 1
    return pn


class ClockGraph:
    """The two paths to marking 1 differ only in fractional residual time."""
    def get_initial_state(self):
        return np.array([0]), np.array([[0.0]])

    def get_enabled_transitions(self, m):
        return [1, 1, 1, 0] if m[0] == 0 else [0, 0, 0, 1]

    def step(self, m, r, t):
        if t == 0:
            dest, timer, delta = 2, 0.0, 10
        elif t == 1:
            dest, timer, delta = 1, 0.2, 0
        elif t == 2:
            dest, timer, delta = 1, 0.4, 1
        else:
            dest, timer, delta = 2, 0.0, 1 if r[0, 0] == 0.4 else 8
        return np.array([dest]), np.array([[timer]]), delta

    def is_goal(self, m, r):
        return m[0] == 2


class ClassicalChecks(unittest.TestCase):
    def test_dispatch(self):
        pn = two_jobs()
        expected = {"FIFO": [0, 1, 3, 5, 2, 4], "SPT": [3, 5, 0, 1, 2, 4],
                    "LPT": [0, 1, 2, 4, 3, 5]}
        for rule, path in expected.items():
            with self.subTest(rule=rule):
                row = dispatch(pn, rule)
                self.assertEqual(row["actions"], path)
                verify(pn, path, "completed", 10)

    def test_lpt_does_not_wait_for_unready_job(self):
        pn = two_jobs(shared_prep=False)
        row = dispatch(pn, "LPT")
        self.assertEqual(row["actions"][:2], [0, 3])
        verify(pn, row["actions"], "completed", 9)

    def test_later_generated_goal_and_distinct_clocks(self):
        pn = ClockGraph()
        row = shortest_schedule(pn, max_seconds=10)
        self.assertEqual((row["status"], row["optimum"], row["optimal_actions"]),
                         ("optimal", 2, [2, 3]))
        verify(pn, row["optimal_actions"], "optimal", row["optimum"])

    def test_limits_have_no_numeric_optimum(self):
        pn = ClockGraph()
        with patch("rss.baselines.classical.time.monotonic", side_effect=[0, 1, 1]):
            row = shortest_schedule(pn, max_seconds=0.5)
        self.assertEqual((row["status"], row["optimum"], row["exact"]), ("timeout", None, False))
        row = shortest_schedule(pn, max_seconds=10, cap=1)
        self.assertEqual((row["status"], row["optimum"]), ("state_limit", None))

    def test_exhaustion_is_infeasible(self):
        pn = two_jobs()
        pn.StartM[:] = 0
        row = shortest_schedule(pn, max_seconds=10)
        self.assertEqual((row["status"], row["optimum"]), ("infeasible", None))


if __name__ == "__main__":
    unittest.main()
