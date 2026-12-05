# Changelog

Versions follow `MAJOR.MINOR.PATCH` per release; the date is the release date.
Only behaviour a reader of the paper needs to reproduce is listed.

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
