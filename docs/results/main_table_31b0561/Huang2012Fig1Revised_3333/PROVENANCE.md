# Provenance — `runs/verify/Huang2012Fig1Revised_3333_31b0561`

Third of the four-instance chain run on
[`31b0561`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/31b0561)
(*Show measured replay handoffs and remaining times in fresh dispatch prompts*).
First recorded RSS run on this instance.

| | |
|---|---|
| commit | `31b0561` |
| branch | `RSS-V2` |
| instance | `Huang2012Fig1Revised_3333`, Sys3-Huang, lot size (3,3,3,3) |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B → 384 bootstrap proposals → SFT 3 epochs → online |
| seed | 1 |
| budget | 384 bootstrap proposals + 48 rounds x 16 slots |
| wall clock | 6380 s (~133 s per round) |
| checkpoints | none (`--checkpoint-every 0`), **no adapter written** (`weight_files=0`) |

Exact command (`/tmp/chain_31b0561.sh`, log in `terminal.log`):

```bash
python -u -m rss --search-policy evolve \
  --instance Huang2012Fig1Revised_3333 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --bootstrap-pool 384 --bootstrap-keep 48 --bootstrap-epochs 3 \
  --bootstrap-fraction 0.5 --checkpoint-every 0 \
  --out runs/verify/Huang2012Fig1Revised_3333_31b0561
```

Phase 0 on this instance is the strongest of the four: **384 of 384 bootstrap proposals
completed and verified** - 327 distinct firing orders - 48 kept as SFT targets,
`B0 = 2053`.

## Result

- **B0 = 2053 -> online best 1106 (round 33) -> final 1106**, a 46 % reduction on the
  bootstrap best. Sixteen records: 1925 (r1) -> 1795 (r2) -> 1673 (r8) -> 1596 (r10) ->
  1455 (r11) -> 1411 (r16) -> 1392 (r18) -> 1371 (r20) -> 1354 (r25) -> 1254 (r29) ->
  1139 (r30) -> 1134 (r31) -> **1106 (r33)**.
- `offline_best = 1106`, gap 0.
- **1095 / 1095 draws feasible (100 %)**, **0 deadlocks**, **48 / 48 accepted updates**,
  628 distinct makespan values, and every third of the run at 256 / 256 feasible.
- Round 48: 16 / 16 feasible with 1106 as its best proposal - the record itself.
- Revision work: 248 proposals revised a complete draft, 214 chose more than one cut, 95
  re-sampled at least two, and **18 completed exactly and beat their own draft**;
  `system_revision_interval` holds 684 rows. 432 fresh proposals started from the initial
  marking, 420 of them read a same-state completion contrast, and 2 matched or beat the
  pre-round record.

### What 100 % feasibility changes

With zero deadlocks the failure-contrast machinery has nothing to work on:
`system_feas_pair` is empty for this run. The 48 / 48 update rounds are therefore
carried entirely by the other credit channels (terminal fresh credit, start-point credit
and local revision credit), which is worth knowing - on a large instance the
deadlock-driven parts of the design become inert and the run still improves
monotonically.

## Audits

```
python tools/check_failure_ledger.py runs/verify/Huang2012Fig1Revised_3333_31b0561/record.sqlite Huang2012Fig1Revised_3333
{}
```

The audit reports no entries because there are no deadlocks to audit - `draw` contains
1095 rows with a makespan and none without.

## Files

- `README.md`, `summary.json`, `rounds.csv`, `report.md`, `record_config.json`,
  `live.png`, `terminal.log`, `bootstrap.json`, `record.sqlite.gz`
  (30,020,833 B, sha256
  `31da3b3b5ca40639ab888bf233f4dfe42d2cc5cb0daeaabecfc95c7120bcb4b2`;
  verified after gunzip: `pragma integrity_check` ok, 48 rounds, 1095 draws, 1095 exact,
  684 `system_revision_interval`, 16 records).
- No model file is kept: `weight_files=0`.
