# Changelog

Versions follow `MAJOR.MINOR.PATCH` per release; the date is the release date.
Only behaviour a reader of the paper needs to reproduce is listed.

## v0.5.0 — 2026-12-05 — one package, one folder per concern, one entry point

This release changes no algorithm.  It removed everything the published results do
not run through, and put what remains in folders named after what the code does.

### Changed

- **The code is one package, `rss/`.**  The three generations that used to sit side
  by side (`rsi/`, `lab/` and a top-level `core.py`) are gone; the surviving
  generation was moved without a single logic edit, and every intra-project import
  is now absolute (`rss.core.full_schedule`, not `from .full_schedule import ...`).
  New layout: `rss/core`, `rss/policy`, `rss/distill`, `rss/replay`,
  `rss/intention`, `rss/evolve`, `rss/baselines`, `rss/report`, `rss/cli`.
  See `docs/ARCHITECTURE.md`.
- **One entry point: `python -m rss`.**  `tools/run_rss.py` moved to
  `rss/cli/run_rss.py` and is reachable either as `python -m rss` or as
  `python rss/cli/run_rss.py`.  All fleet scripts and docs were repointed.
- `lab/exec.py` lost the model-driven multi-job drive loop (`run_jobs`,
  `collect_root_rollouts`, `suffix_value`, `Job`, `JobResult`, `EpisodePacket`,
  `_start_task`), which only the generation-one pipeline used.  The replay
  verifier, the trace record and `run_plan` are unchanged.
- `lab/evidence.py` lost the `frozen` seed-library arm (`frozen_summary`,
  `FrozenEvidence`, `frozen_evidence`).  It was a control that needed the
  generation-one library; the tree arm and the observed-graph arm remain.

### Fixed

- **`ScriptedPolicy` sampling is reproducible.**  `torch.multinomial` was called
  without a generator, so it drew from the global torch RNG, which nothing seeds
  in the `--no-model` path: two runs with the same `--seed` produced different
  plans from an identical prompt (measured: round-1 best 22 vs 25 on
  `ChenFig5_11`).  The draw now uses a generator seeded from the prompt hash.
  Two same-seed runs now agree on every plan; only timings differ.
- `check_live_index.py` asserted set equality between the forward live set and the
  backward live set.  Those sets are not equal by definition: the backward
  enumeration computes co-reachability, which does not require reachability from
  the start.  `ChenFig5_11` has exactly one such marking (measured), and the
  shielding answer does not change because the decoder can never visit it.  The
  check now asserts containment plus agreement on the forward universe.
- `check_graph_feedback.py` used a numpy stub where the real policy returns
  tensors, so it failed with `'numpy.float64' object has no attribute 'detach'`
  in both the old and the new tree.  The stub now returns tensors.
- `check_agent_proposal.py` asserted that round 1 composes in all 16 slots, but
  the runner forces the generate lane when the observed graph has no cross-route
  junction (`mode_forced=no_cross_route_junction`, reproduced on the published
  v0.4.0 tree).  The compose section is now skipped, with a printed reason, when
  no junction exists.

### Removed

- 66 one-off scripts from `tools/` (probes, old trainers, forge/RSI-generation
  utilities, paper stubs) and the four generation-one packages
  (`rsi/{forge,evolve,harness,diagnose,backends,evaluator,families,library,propose,...}`,
  `lab/{rounds,ablate,astar,window,micro_session,control,trajectory_*}`).
  `tools/` now holds only the entry-adjacent checks, the four baseline/report
  generators, the instance utilities and the fleet shell scripts.

### Verified

- All nine regression checks pass on the restructured tree:
  `check_plan_step`, `check_replay_backend`, `check_intention`,
  `check_no_index_decode`, `check_flexible`, `check_dynamic_replay`,
  `check_graph_feedback`, `check_agent_proposal`, `check_agent_proposal_v2`.
- `python -m rss --no-model --rounds 2 --seed 999` on `ChenFig5_11` reproduces
  every plan, proposal row and report byte for byte; only `seconds`,
  `metrics.timing` and `out_dir` differ.

## v0.4.0 — 2026-12-05 — flexible routes, index-free decoding, per-system adapters

### Added

- **Flexible-route support.** A job may now reach its completion place through
  more than one route. `lab/full_schedule.py::_levels` records every depth a job
  place can sit at instead of rejecting such a net, sets `Net.flexible`, and
  keeps the minimum depth as `level`. `Net.levels` holds the full depth sets.
- `Net.H_max` and `Net.H_bound`: firings on the longest route, and the value used
  for token budgets and decode step caps. On fixed-route nets both equal `H`.
- Prompt wording for flexible nets: the model is asked for between `H` and
  `H_bound` labels according to the route it chooses (`lab/record_search.py`,
  `lab/micro_session.py`). Fixed-route prompts are unchanged.
- `--index-mode {forward,live,none}` (`tools/run_rss.py`). `none` compiles no
  state graph; `live` enumerates backwards from the goal and stores the live set
  one byte per place (`LiveSet`, `build_live_index`).
- `--bootstrap-fraction` and `--save-bootstrap`: the fraction of distinct
  admissible orders retained by the bootstrap SFT, and a path to which the
  resulting adapter is written so several instances can be chained into one
  starting adapter.
- New checks: `tools/check_flexible.py` (short- and long-route plans decode
  without insertions), `tools/check_live_index.py` (backward live set equals the
  forward compile), `tools/check_no_index_decode.py` (identical decoding with and
  without the index), `tools/count_markings.py` (memory-light reachable count).
- Docs: `docs/WORK_LOGIC.md`, `docs/REQUIREMENTS_AND_GOALS.md`.

### Changed

- `decode` accepts `index=None`; the liveness filter is applied only when an
  index is supplied. The step cap follows `H_bound`.
- `lab/observed_graph.py`: node identity includes the firing depth, because a
  flexible route can reach the same physical state at a different depth; and a
  trace's source entries are committed only after its cost check passes, so a
  rejected trace can no longer leave a half-registered state behind.
- `_firings` returns `(H_min, H_max)` and walks the successor graph, replacing a
  functional successor table that silently dropped a branch on split routes.

### Removed

- The goal-reachable marking index is no longer part of the method's main path.
  Measurements behind the decision: every enumerable instance has zero dead
  markings, 3,161 recorded plans decode identically with and without the index,
  and 16,459 proposals completed with no deadlock. The index remains available as
  an optional diagnostic for small instances.

### Known issues

- On flexible instances RSS is behind the simplest dispatching rule (LPT) at
  every lot size, and behind PPO/DQN. The gap is in ordering quality, not in the
  flexible-route machinery: with the same firing count RSS is still 7–54 % worse.
- The reference optimum on `Huang2012Fig1Revised_1111` reports 417 while MCTS and
  PPO reach 372 and 350, so that cell is not an optimum and must not be published
  until resolved.

## Earlier history

Changes before v0.4.0 are recorded in the commit log; the previous release
snapshot corresponds to commit `096bbb2` (2026-12-01).
