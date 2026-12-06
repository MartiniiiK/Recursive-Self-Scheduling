"""Per-instance ledger with a protected best.

The ledger is the deliverable.  It answers, for one instance, what the initial
makespan was, which round improved it, which attempts failed, and whether the
final action sequence replays from the initial marking.  Weights, buffers and
trees are disposable; this file is not.

The update rule is literally ``if candidate < best``.  A tie keeps the
incumbent, a slower candidate is logged as a degraded attempt, and a deadlock is
logged with no makespan at all -- the partial clock is never written into the
makespan column, because a partial run is not a schedule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from rss.replay.exec import Trace, verify_trace
from rss.replay.spec import Cost


@dataclass
class RoundRow:
    instance: str
    round: int
    begin_J: Optional[float]
    candidate_best_J: Optional[float]
    end_J: Optional[float]
    n_completed: int
    n_candidates: int
    sources: List[str]
    improved: bool
    degraded: bool
    cost: Dict[str, int]
    feasible_gain: bool = False             # this round went from infeasible to feasible
    decided_n: Optional[int] = None          # candidates the controller asked for
    decision_source: str = ""                # agent | agent_clamped | fallback | fixed
    reason: str = ""                         # the controller's stated reason
    stopped_after: bool = False              # controller said stop after this round

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class InstanceLedger:
    def __init__(self, instance: str, cost: Optional[Cost] = None):
        self.instance = instance
        self.begin_J: Optional[float] = None
        self.best_J: Optional[float] = None
        self.best_trace: Optional[Trace] = None
        self.best_round: Optional[int] = None
        self.best_source: str = ""
        #: The reference dispatching rules that seeded the search.  They are a search
        #: start, not a result: a run whose ``rss_best_*`` is still None has produced no
        #: model record yet, and a report that prints ``best_J`` alone mixes the two up.
        self.seed_best_J: Optional[float] = None
        self.seed_best_trace: Optional[Trace] = None
        self.seed_best_source: str = ""
        #: Best candidate submitted by the model itself, ignoring everything seeded.
        self.rss_best_J: Optional[float] = None
        self.rss_best_trace: Optional[Trace] = None
        self.rss_best_source: str = ""
        self.rss_best_round: Optional[int] = None
        self.begin_source: str = ""
        self.begin_round: Optional[int] = None
        self.rows: List[RoundRow] = []
        self.cost = cost or Cost()
        self._round_cost0 = Cost()
        self._cand: List[Tuple[Optional[float], str]] = []
        self._completed = 0
        self.n_candidates = 0
        self.first_feasible_J: Optional[float] = None
        self.first_feasible_round: Optional[int] = None
        self.replay_ok: Optional[bool] = None
        self.replay_problems: List[str] = []

    # ---------------------------------------------------------------- submission
    def submit(self, trace: Trace, source: str, roller=None,
               round_idx: Optional[int] = None, kind: str = "model") -> dict:
        """Fold one executed candidate into the round; never trusts its record.

        ``kind`` separates a seeded rule from a model proposal.  Both can become the
        schedule later edits are applied to, but only ``model`` candidates may set
        ``rss_best_*`` -- the number a paper reports as this method's result.

        ``begin_J`` is only ever set by ``seed_baseline``: it is the rollout's own
        starting makespan.  When the rollout had no feasible trajectory, the start
        is *infeasible* and stays ``None``; the first feasible schedule the loop
        reaches is recorded separately in ``first_feasible_J`` so that "infeasible
        → feasible" is never confused with "slower → faster".
        """
        self.n_candidates += 1
        problems: List[str] = []
        if trace.outcome == "completed":
            # ``rejected_at`` exists on the execution ``Trace`` but not on the compact
            # witness record the runner also submits (seeded rules, recombinations), so it
            # is read defensively rather than assumed.
            if getattr(trace, "rejected_at", None) is not None:
                problems.append(f"completed but rejected at {trace.rejected_at}")
            if roller is not None:
                problems = verify_trace(trace, roller)
            if not problems:
                self._completed += 1
        else:
            self._completed += 0
        cand = trace.J if not problems and trace.outcome == "completed" else None
        self._cand.append((cand, source))
        improved = (cand is not None and
                    (self.best_J is None or cand < self.best_J))
        degraded = (cand is not None and self.best_J is not None
                    and cand > self.best_J)
        if improved:
            self.best_J = cand
            self.best_trace = trace
            self.best_source = source
            self.best_round = (round_idx if round_idx is not None
                               else len(self.rows))
            if str(kind) == "seed":
                self.seed_best_J = cand
                self.seed_best_trace = trace
                self.seed_best_source = source
            else:
                # A seeded rule can beat an older model record, but a model candidate
                # never has to beat the seed to count as the run's own best.
                if self.rss_best_J is None or cand < self.rss_best_J:
                    self.rss_best_J = cand
                    self.rss_best_trace = trace
                    self.rss_best_source = source
                    self.rss_best_round = self.best_round
            if self.first_feasible_J is None:
                self.first_feasible_J = cand
                self.first_feasible_round = self.best_round
        return {"candidate_J": cand, "improved": improved, "degraded": degraded,
                "problems": problems}

    def assign_seed(self, trace: Trace, source: str, round_idx: int = 0,
                    roller=None) -> dict:
        """Install a reference rule as the search start, attributed as a seed.

        ``_seed_rules`` used to write ``best_J``/``best_source`` directly, which made a
        one-line dispatching rule indistinguishable from a model result in every report
        and, worse, made resume lose the seed entirely (``_rebuild_state`` only reads
        model proposals).  Seeding goes through the same submission path now.
        """
        return self.submit(trace, source, roller=roller, round_idx=round_idx,
                           kind="seed")

    def seed_baseline(self, trace: Trace, source: str, round_idx: int = 0,
                      roller=None) -> bool:
        """The rollout's own solution: it sets both the start and the best."""
        r = self.submit(trace, source, roller=roller, round_idx=round_idx,
                        kind="seed")
        if self.best_trace is trace:
            self.begin_J = self.best_J
            self.begin_source = source
            self.begin_round = round_idx
            return True
        return False

    # ------------------------------------------------------------------ rounds
    def log_seed_row(self, round_idx: int, source: str) -> RoundRow:
        """Round 0 is the verified initial solution, not a candidate."""
        row = RoundRow(instance=self.instance, round=round_idx,
                       begin_J=self.begin_J, candidate_best_J=self.begin_J,
                       end_J=self.begin_J, n_completed=1 if self.begin_J else 0,
                       n_candidates=1, sources=[source], improved=False,
                       degraded=False,
                       cost={"cum_sim_steps": self.cost.sim_steps,
                             "cum_decisions": self.cost.decisions,
                             "cum_calls": self.cost.calls,
                             "round_sim_steps": self.cost.sim_steps,
                             "round_decisions": self.cost.decisions,
                             "round_calls": self.cost.calls})
        self.rows.append(row)
        return row

    def start_round(self) -> None:
        c = self.cost
        self._round_cost0 = Cost(c.sim_steps, c.decisions, c.calls,
                                 c.candidates, c.seconds)
        self._cand = []
        self._completed = 0
        self.n_candidates = 0

    def end_round(self, round_idx: int, decided_n: Optional[int] = None,
                  decision_source: str = "", reason: str = "",
                  stopped_after: bool = False) -> RoundRow:
        cands = [c for c, _ in self._cand if c is not None]
        cand_best = min(cands) if cands else None
        sources = sorted({s for _, s in self._cand})
        begin = self.rows[-1].end_J if self.rows else self.begin_J
        improved = bool(cand_best is not None and
                        (begin is None or cand_best < begin))
        feasible_gain = bool(begin is None and cand_best is not None)
        degraded = bool(cand_best is not None and begin is not None
                        and cand_best > begin)
        row = RoundRow(
            instance=self.instance, round=round_idx,
            begin_J=begin,
            candidate_best_J=cand_best, end_J=self.best_J,
            n_completed=self._completed, n_candidates=self.n_candidates,
            sources=sources, improved=improved, degraded=degraded,
            feasible_gain=feasible_gain,
            decided_n=decided_n, decision_source=decision_source,
            reason=reason, stopped_after=stopped_after,
            cost={"cum_sim_steps": self.cost.sim_steps,
                  "cum_decisions": self.cost.decisions,
                  "cum_calls": self.cost.calls,
                  "round_sim_steps": self.cost.sim_steps - self._round_cost0.sim_steps,
                  "round_decisions": self.cost.decisions - self._round_cost0.decisions,
                  "round_calls": self.cost.calls - self._round_cost0.calls},
        )
        self.rows.append(row)
        return row

    # ------------------------------------------------------------------ output
    def summary(self) -> dict:
        improved_rounds = [r.round for r in self.rows if r.improved]
        return {
            "instance": self.instance,
            "initial_J": self.begin_J,
            "start_source": self.begin_source,
            "start_round": self.begin_round,
            "started_feasible": self.begin_J is not None,
            "first_feasible_J": self.first_feasible_J,
            "first_feasible_round": self.first_feasible_round,
            "final_J": self.best_J,
            "delta_from_start": (None if self.begin_J is None or self.best_J is None
                                 else self.best_J - self.begin_J),
            "delta_from_first_feasible": (
                None if self.first_feasible_J is None or self.best_J is None
                else self.best_J - self.first_feasible_J),
            "rounds": len(self.rows),
            "improved_rounds": improved_rounds,
            "final_trace": (self.best_trace.fingerprint() if self.best_trace else ""),
            "final_source": self.best_source,
            "replay_ok": self.replay_ok,
            "cost": self.cost.to_dict(),
            "rows": [r.to_dict() for r in self.rows],
        }

    def check_best_replay(self, roller) -> bool:
        if self.best_trace is None:
            self.replay_ok = None
            self.replay_problems = ["no feasible solution"]
            return False
        self.replay_problems = verify_trace(self.best_trace, roller)
        self.replay_ok = not self.replay_problems
        return self.replay_ok
