# Provenance — `runs/huang_evolve_s1`

| | |
|---|---|
| commit | `43484c9` (`Evolve diverse self-generated schedules from timed resource feedback`) |
| branch | `RSS-V2` |
| search policy | `evolve` (`--search-policy evolve`) |
| online update | `--update-every 1` |
| start | **base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive** (no `--init-ckpt`) |
| machine | RTX 4090 24 GB, conda `base`, Python 3.14.4, torch 2.13.0+cu130 |
| model | `/home/kyle/models/Qwen3-4B-Instruct-2507` |
| instance | `Huang2012Fig1Revised_4444`, H=96, 38 transitions, `--index-mode none` |
| seed | 1 |
| wall clock | 4553 s (48 rounds, 88-95 s per round) |

## Command

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507

python -m rss --search-policy evolve \
  --instance Huang2012Fig1Revised_4444 --index-mode none \
  --model "$RSS_MODEL" \
  --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 8 --save-final-adapter \
  --out runs/huang_evolve_s1
```

No adapter is loaded, so the frozen KL anchor is the base model itself
(`[rss] no adapter checkpoint: starting from the base model with a zero-initialised LoRA
delta`). LPT, DQN and every earlier RSS run were used only **after** the run, for
comparison; the search itself saw nothing but the Petri net and its own verified records.

## Result

- 48 rounds x 16 slots, **768 / 768 proposals executed exactly**, 48 / 48 update blocks.
- **16 records, all `source = system`**, i.e. every record was produced by the
  state-segment channel; no record came from a prefix rule or an archived splice.
- Record path: 3291 -> 2984 (r1) -> 2678 (r3) -> 2621 (r4) -> 2587/2543 (r6) ->
  2430 (r7) -> 2340 (r11) -> 2327 (r13) -> 2034 (r14) -> 1892 (r19) -> 1739 (r22) ->
  **1627** (r26), then 22 rounds without a new record.
- `offline_best = 1620` (7 shorter than the committed record, never read online).
- Best opening retained: 1627; worst of the 24 retained openings: 2528.

## Does the early part actually get rearranged?

This was the open question after the previous run, whose 12 archived traces shared their
first 80 firings and could only diverge at clock 2185.

| measurement | value |
|---|---|
| retained openings (`system_opening`) | 24 |
| LCP of the best opening against the other 23 | min 0, **median 4**, max 6 |
| max reused prefix per round | 30-50 firings (median ~42) of 96 |
| proposals that started at the initial marking | 392 of 768 (8 per round guaranteed, more allowed) |
| proposals that inherited an early prefix | 376 |

The cuts at which records were created (firings kept from the parent before the rewritten
action): `[0, 0, 0, 0, 3, 3, 24, 3, 3, 0, 49, 4, 4, 4, 4, 16]` — **8 of the 16 records
diverge within the first 8 firings**, and the two largest single improvements of the run
(2327 -> 2034 and 1892 -> 1739) both came from cut 4.

So the archive is no longer one deep branch plus tail edits: any two retained openings
differ from the 4th firing onward, and the records themselves are regenerated early.

## Experience archive

| table | rows | meaning |
|---|---:|---|
| `system_state_action` | 42,790 | (timed state, action) pairs observed |
| `system_evidence` | 2,808 | same-state action comparisons with the completed makespan difference |
| `system_outcome` | 768 | one row per proposal: parent, cut, `local_gain`, `global_gain`, exactness |
| `system_opening` | 24 | retained openings with their action and cut sequences |

2,808 comparisons, **990 the alternate action finished shorter**, 1,742 longer, 76 tied;
17 proposals improved the global record.

## Files

- `README.md` (exporter summary), `summary.json`, `rounds.csv` (per-round: fresh / repair
  slots, segments, max reused prefix, cumulative comparisons and wins),
  `report.md` (the run's own report), `record_config.json`, `live.png`,
  `terminal.log` (complete stdout, ends with
  `[rss] done: final=1627.0 offline_best=1620.0 weight_files=7 4553s`).
- `record.sqlite.gz` — the complete database, gzip level 9, **9,148,686 bytes**,
  sha256 `c529f26fc896b73054f2c6bf1392bef9846e5d006e924ecd339eca6439f4ff35`.
  Verified after compression: `pragma integrity_check` = ok, 48 rounds, 768 draws,
  768 exactly executed, 16 records, final 1627.
- `final_adapter.pt` (64 MB) stays on the server in `runs/huang_evolve_s1/`.

## Comparison (evaluated after the run)

| policy | makespan | notes |
|---|---:|---|
| lower bound | 692 | |
| DQN | 1195 | best of the learned baselines, trained separately |
| LPT | 1325 | dispatch rule |
| **RSS `evolve` (this run)** | **1627** | base model, 48 rounds, no external reference |
| RSS `legacy` online (`ab4545f`) | 2435 | started from a fine-tuned adapter |
| RSS `dispatch` (`d92929a`) | 2512 | started from a fine-tuned adapter |
| RSS `legacy` frozen (`ab4545f`) | 2725 | control |

The evolve run is **808 shorter than the best previous RSS run** (1627 vs 2435) and
**302 above LPT** (1325). It is not yet competitive with DQN (1195), and it still uses
48 rounds x 16 proposals to get there.
