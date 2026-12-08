# Provenance — `runs/table_rss/ChenFig5_44`

Table row (4,4) of `latex/content/main_table.tex`, run from scratch.

| | |
|---|---|
| commit | `9371f8d` (last commit before this export) |
| branch | `RSS-V2` |
| instance | `ChenFig5_44`, Sys1-Chen 21x14x10, lot size (4,4), H=48, 14 transitions |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive (`B0=None`) |
| seed | 1 |
| budget | 48 rounds x 16 slots = 768 proposals, `--update-every 1` |
| wall clock | 959 s (~20 s per round) |
| checkpoints | none (`--checkpoint-every 0`), only `final_adapter.pt` (66,223,427 B) |

Exact command (from `runs/table_rss_logs/ChenFig5_44.log`):

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
python -u -m rss --search-policy evolve \
  --instance ChenFig5_44 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 0 --save-final-adapter \
  --out runs/table_rss/ChenFig5_44
```

## Result

- **104** (round 1), `offline_best` **100** — observed in a rollout but never committed
  as a record. 47 rounds without a record. Only **2** update blocks, 2 positive-advantage
  samples in 768 proposals.
- **Only 10 / 768 proposals (1.3 %) produced a valid schedule; 758 deadlocked.** This is
  the failure mode of the run: with almost no feasible sample, there is no advantage
  signal, so the policy stops updating (2 updates in 48 rounds) and the search collapses
  onto whatever the base model happens to emit.
- **Worse than the published table entry (RSS 70)** and worse than every learned column:
  MCTS 69, PPO 81, DQN 82. It only beats LPT 110, which is a dispatching rule that
  ignores the resource constraints here.

## Why it degrades

The round log shows the exact mechanism again and again, e.g. round 47:

```
[r47/48] 本轮最低 NA | 104.0 -> 104.0 | 精确 0/16 完工 0/16
```

16 proposals, 0 feasible, 0 exact. `report.md` states the same: 1,897 generated
segments, 9 retained openings, **0** same-state comparisons, **2** accepted updates.
On H=48 firings with 14 transitions the 4B base model cannot keep a consistent
resource-constrained order for 48 steps, and because RSS only trains on
positive-advantage samples, a 1.3 % feasibility rate starves the update loop instead of
driving it. The 100 that was seen offline shows the mechanism occasionally produces a
good schedule, but 48 rounds x 16 slots is not enough sampling at this rate.

## Files

- `README.md`, `summary.json`, `rounds.csv`, `report.md`, `record_config.json`,
  `live.png`, `terminal.log`, `record.sqlite.gz`
  (2.55 MB, sha256 `5daecfc7f4beb6a4328765eb4082087f10c88e86ce58e8b0a3db28534a661dec`;
  verified: `pragma integrity_check` ok, 48 rounds, 768 draws, 768 `proposal_decision`,
  768 `system_outcome`, 1 record, final 104).
- `final_adapter.pt` stays on the server.
