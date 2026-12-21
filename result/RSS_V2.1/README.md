# RSS_V2.1 — 16 main-table tasks, 96 rounds, 5-epoch bootstrap distillation

Protocol (identical for all 16 tasks, each starting from scratch):

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7` (RSS_21b2291)
- model: `/home/kyle/models/Qwen3-4B-Instruct-2507` (fresh base weights, fresh zero-init adapter per task)
- simulator: `RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL`
- rounds: 96, proposals per round: 16, seed: 1, sample-batch 4, micro-batch 4
- round-zero bootstrap self-distillation: pool 384, keep 48, fraction 0.5, **SFT epochs 5**
- online: `search-policy evolve`, `index-mode none`, `trajectory-reuse on`, `update-every 1`,
  `checkpoint-every 0` (no weight files kept)

Task list (current main table, 16 tasks):

`ChenFig5_{11,22,33,44,55}`, `ChenFig6_{111,222,333,444}`,
`Huang2012Fig1RevisedBlocking_{1111,2222,3333,4444}`, `Chen2011Big_{11112,22222,33333}`.

## Layout

```
RSS_V2.1/
  summary.csv          one row per finished task (B0, final best, improvement, distillation counts)
  distillation.csv     detailed distillation record per task (pool/selection/SFT per-epoch NLL)
  failures.csv         written only when a task fails
  <family>/<index>/    e.g. ChenFig6/444/
    result.json        protocol + B0 + final best + full distillation summary
    distillation.md    human-readable distillation record
    bootstrap.json     raw round-zero record: pool, selection, all SFT targets, per-epoch history
    report.md          RSS run report (bootstrap + per-round tables)
    live.json, live.html, live.png, makespan_by_round.png, best_trace.json
    rounds.jsonl, proposals.jsonl, offline_observed_best_by_round.jsonl, turn_absorption.csv
    record_config.json, init_witness.json, protocol.json, terminal.log
    record.sqlite.xz   compressed full record database
    SHA256SUMS
```

## Reading the distillation record

- `bootstrap.json -> registered[0]`: `pool` (plans sampled), `completed` (plans that
  completed in the simulator), `distinct_completed_orders`, `kept` (SFT targets kept
  after the 0.5 fraction filter and keep cap), `J_best` / `J_median` / `selection.J_kept_worst`,
  `seconds` (pool simulation time), `prompt_sha`, `mask`.
- `bootstrap.json -> registered[0].sft`: `epochs` (5), `examples`, `lr`, `batch`,
  `targets`, `seconds`, `adapter_before` / `adapter_after` (adapter hashes before and
  after the SFT), `history` — one row per epoch with `nll`, `grad_norm`, `steps`.
- `bootstrap.json -> B0`: best makespan seeded into round 1 after distillation;
  `B0_draw` names which pool draw produced it.
- `distillation.csv` flattens the above, one row per task, one column triple per epoch.

## Status

Batch launched 2026-12-19 00:46 UTC as a sequential queue in tmux session `rss_v21_96r_b5`,
driver `/home/kyle/RSS_github/runs/RSS_21b2291_RSS_V2.1_alltasks_96r_b5_s1/run_batch.py`.
Tasks are appended to `summary.csv` / `distillation.csv` as each finishes.
Raw run directories (including uncompressed `record.sqlite`) stay under
`/home/kyle/RSS_github/runs/RSS_21b2291_RSS_V2.1_alltasks_96r_b5_s1/results/<instance>/`.

## ChenFig6_444 is an imported run, not a rerun

By instruction `ChenFig6_444` is **not** rerun in this batch. Its cell is the finished
run `RSS_21b2291_ChenFig6_444_96r_s1` (same commit 21b2291, 96 rounds, 16 slots, seed 1),
imported on 2026-12-19 with `import_444.py`: B0 123 -> makespan 70, improvement 43.09%.
Its bootstrap self-distillation used **3 epochs**, while the other RSS_V2.1 cells use
5; `summary.csv` / `distillation.csv` / `result.json` / `distillation.md` for this cell
carry `bootstrap_epochs = 3` and the `reused_from` field. The batch driver was told to
skip this task (its raw slot `results/ChenFig6_444` is a plain marker file).

`summary.csv` and `distillation.csv` are rebuilt from all `*/result.json` files by
`rebuild_tables.py` after the batch finishes, so the imported cell stays in the tables.
