# Provenance — `runs/huang_revisit_s1`

| | |
|---|---|
| commit | `b3383d9` (`Revisit failed continuations with their original timed-state reference`) |
| branch | `RSS-V2` |
| search policy | `evolve` + `system_continuation_failure` revisits |
| online update | `--update-every 1` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive |
| machine | RTX 4090 24 GB, conda `base`, Python 3.14.4, torch 2.13.0+cu130 |
| instance | `Huang2012Fig1Revised_4444`, H=96, 38 transitions, `--index-mode none` |
| seed | 1 |
| wall clock | 8132 s (48 rounds, 150-200 s per round) |

## Command

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507

python -m rss --search-policy evolve \
  --instance Huang2012Fig1Revised_4444 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 8 --save-final-adapter \
  --out runs/huang_revisit_s1
```

No `--init-ckpt`: the run starts from the base model with a zero-initialised LoRA and an
empty archive (verified by the startup line `[rss] no adapter checkpoint: starting from
the base model ...`).

## Result

- 48 rounds x 16 slots, **768 / 768 proposals executed exactly**, 48 / 48 update blocks.
- **17 records, all `source = system`.**
- Record path: 3190 -> 2582 (r1) -> 2371 (r2) -> 2228 (r3) -> **2102 (r4)** ->
  2061 (r15) -> 1979 (r17) -> 1890 (r18) -> 1781 (r28) -> **1695 (r28)**.
- `offline_best = 1669` (26 shorter than the committed record, never read online).
- Best retained opening 1695, worst 2501; 24 openings, 24 resource-opening families.

## The new failure table, as measured

`system_continuation_failure` — 304 rows, **all completed** (no interrupted proposals in
this run), 139 distinct timed states, `overrun` median **338**, mean 356, max 1160.

| field | meaning | measured |
|---|---|---|
| `reference_draw`, `reference_cut` | the history trace and cut chosen **at selection time** | fixed at selection, never re-derived |
| `selected_J`, `actual_J` | what the agent got vs the reference | `overrun = actual_J - reference_J` |
| `detail_json.shared` | identical firings from the join point before the first rewrite | **0** in 243 cases, 1 in 35, 2 in 12, 3 in 7, 4 in 6, 6 in 1 |
| `detail_json.actual_window`, `ref_window` | four firings after divergence, each with its wait | see example |
| `detail_json.wait_delta` | wait difference over that window | median 0, mean +12 |

So 80 % of the failures diverge on the **very first firing** after the join point
(`shared = 0`), and 303 of 304 within four firings — the failures are immediate, not
gradual, which is exactly what makes them useful as prompts.

Example row (round 1):

```json
{"shared": 0,
 "actual_step": 3, "ref_step": 3,
 "actual_window": [[0, 0.0], [1, 69.0], [0, 0.0], [1, 0.0]],
 "ref_window":    [[1, 69.0], [0, 0.0], [1, 69.0], [0, 0.0]],
 "wait_delta": -69.0}
```

The two continuations wait identically over the four-step window and still finish 338
apart on median, i.e. the damage is in **which** resource is taken, not in how long the
agent waits.

## Where the records came from

Cut = firings inherited from the parent before the rewritten action:

```
[0, 0, 0, 0, 0, 0, 0, 0, 9, 96, 96, 12, 0, 16, 61, 62, 62]
```

Nine records are full regenerations from the initial marking; the deep cuts (61, 62, 96)
appear only after round 15, when the archive had converged and the revisits started
rewriting the tail of a complete schedule.

## Comparison

| round | `43484c9` | `4e0ce3b` | `edf1830` | `b3383d9` |
|---:|---:|---:|---:|---:|
| 1 | 2984 | 2895 | 2652 | **2582** |
| 2 | 2984 | 2632 | 2442 | **2371** |
| 4 | 2621 | 2626 | 2351 | **2102** |
| 8 | 2430 | 2443 | 2184 | 2102 |
| 10 | 2430 | 2443 | **2031** | 2102 |
| 14 | 2034 | 2196 | **1903** | 2102 |
| 18 | 2034 | 2196 | 1801 | 1890 |
| 20 | 1892 | 2196 | **1745** | 1890 |
| 28 | **1627** | 1980 | 1745 | 1695 |
| 48 | **1627** | 1726 | 1745 | **1695** |

- **Best first four rounds of any configuration** (2102 at r4, against 2228 for
  `edf1830` and 2621 for `43484c9`), and the best final result of the three
  post-`43484c9` commits: 1695 vs 1745 (`edf1830`) and 1726 (`4e0ce3b`).
- It still does not beat `43484c9` (1627): it loses 322 rounds-14-to-20 where `43484c9`
  broke through twice, then recovers with records at r28 (1890 -> 1781 -> 1695).
- Its own `offline_best` (1669) is 26 better than what it committed, versus 125 for
  `edf1830` — the commitment gap narrowed but did not close.

## Files

- `README.md` (exporter summary), `summary.json`, `rounds.csv`, `report.md`,
  `record_config.json`, `live.png`, `terminal.log` (ends with
  `[rss] done: final=1695.0 offline_best=1669.0 weight_files=7 8132s`).
- `record.sqlite.gz` — full database including `system_continuation_failure` and
  `system_visit`; gzip level 9, **27,711,144 bytes**, sha256
  `7736b5941c097ac4d8e4445b45ba3ae084764032049152cd483a416354691552`; verified after
  compression (`integrity_check` ok, 20 tables, 48 rounds, 768 draws, 768 exactly
  executed, 17 records, 304 failure rows, final 1695).
- `final_adapter.pt` (64 MB) stays on the server in `runs/huang_revisit_s1/`.
