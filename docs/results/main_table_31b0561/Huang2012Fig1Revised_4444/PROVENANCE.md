# Provenance — `runs/verify/Huang2012Fig1Revised_4444_31b0561`

Fourth of the four-instance chain run on
[`31b0561`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/31b0561)
(*Show measured replay handoffs and remaining times in fresh dispatch prompts*).
This is the largest instance in the suite (H=96, 38 transitions).

| | |
|---|---|
| commit | `31b0561` |
| branch | `RSS-V2` |
| instance | `Huang2012Fig1Revised_4444`, Sys3-Huang, lot size (4,4,4,4) |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B → 384 bootstrap proposals → SFT 3 epochs → online |
| seed | 1 |
| budget | 384 bootstrap proposals + 48 rounds x 16 slots |
| wall clock | 7705 s (~161 s per round) |
| checkpoints | none (`--checkpoint-every 0`), **no adapter written** (`weight_files=0`) |

Exact command (`/tmp/chain_31b0561.sh`, log in `terminal.log`):

```bash
python -u -m rss --search-policy evolve \
  --instance Huang2012Fig1Revised_4444 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --bootstrap-pool 384 --bootstrap-keep 48 --bootstrap-epochs 3 \
  --bootstrap-fraction 0.5 --checkpoint-every 0 \
  --out runs/verify/Huang2012Fig1Revised_4444_31b0561
```

Phase 0: **384 of 384 bootstrap proposals completed and verified** - 344 distinct firing
orders - 48 kept as SFT targets, `B0 = 2888`.

## Result — a new best on the largest instance

- **B0 = 2888 -> online best 1543 (round 33) -> final 1543**, a 47 % reduction on the
  bootstrap best. Thirteen records: 2578 (r1) -> 2406 (r3) -> 2318 (r4) -> 2205 (r5) ->
  2003 (r5) -> 1837 (r8) -> 1795 (r17) -> 1723 (r20) -> 1719 (r22) -> 1642 (r27) ->
  1613 (r28) -> **1543 (r33)**.
- `offline_best = 1484`, gap 59 - the observed-edge graph still holds a better schedule
  than any online run committed.
- **1112 / 1112 draws feasible (100 %)**, **0 deadlocks**, **48 / 48 accepted updates**,
  713 distinct makespan values, every third at 256 / 256 feasible.
- Round 48: 16 / 16 feasible, best 1646 - slightly worse than the r33 record, i.e. the
  policy does not hold its best at the end here.
- Revision work: 300 proposals revised a complete draft, 290 chose more than one cut, 120
  re-sampled at least two, and **68 completed exactly and beat their own draft** - by far
  the highest yield of any run so far; `system_revision_interval` holds 976 rows. 414
  fresh proposals started from the initial marking, all 414 read a same-state completion
  contrast, and 2 matched or beat the pre-round record.

### Every RSS run recorded on this instance

| run | committed best |
|---|---:|
| `huang_4444_dispatch_d92929a` | 2512 |
| `huang_4444_own_fork_ab4545f_online` | 2435 |
| `huang_4444_decision_waves_edf1830` | 1745 |
| `huang_4444_role_3c1cc7b` | 1735 |
| `huang_4444_evolve_branches_4e0ce3b` | 1726 |
| `huang_4444_revisit_b3383d9` | 1695 |
| `huang_4444_evolve_43484c9` (previous best) | 1627 |
| **`verify_Huang2012Fig1Revised_4444_31b0561`** | **1543** |

1543 is **84 better than the previous best** (1627 under `43484c9`) and 949 better than
the first evolve run. For reference, PPO reaches 1093-1120 on this instance
(`baselines_ppo_dqn.md`), so RSS is 423-450 above the strongest classical baseline on
committed best, while its terminal feasibility is now 100 %.

### What 100 % feasibility changes

As on Huang 3333, there are no deadlocks at all, so `system_feas_pair` is empty and the
failure-contrast machinery stays inert; the 48 / 48 update rounds are carried by terminal
fresh credit, start-point credit and local revision credit. The revision channel is
unusually productive here: 68 of 300 draft revisions completed exactly and beat their own
draft, against 4-11 on the Chen instances.

## Audits

```
python tools/check_failure_ledger.py runs/verify/Huang2012Fig1Revised_4444_31b0561/record.sqlite Huang2012Fig1Revised_4444
{}
```

No entries because there are no deadlocks: all 1112 `draw` rows carry a makespan.

## Files

- `README.md`, `summary.json`, `rounds.csv`, `report.md`, `record_config.json`,
  `live.png`, `terminal.log`, `bootstrap.json`, `record.sqlite.gz`
  (41,787,899 B, sha256
  `e388f9f346618d7b8649f54522c9c3adfb2310da4b0dc3b3cdc60c1e08bb8a5d`;
  verified after gunzip: `pragma integrity_check` ok, 48 rounds, 1112 draws, 1112 exact,
  976 `system_revision_interval`, 13 records).
- No model file is kept: `weight_files=0`.
