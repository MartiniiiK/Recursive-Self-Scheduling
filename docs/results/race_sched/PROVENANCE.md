# RACE-Sched on `ChenFig5_22` and `ChenFig6_222`

Two single-episode RACE-Sched runs, executed on the RSS timed Petri net by
`race_sched_reproduction/run_pn.py` from branch `repro/race-sched` at commit
[`5eeefc9`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/5eeefc93a992617370873e6e0a689d94e84f7b17),
driving the local Qwen3-4B-Instruct-2507.

| | `ChenFig5_22` | `ChenFig6_222` |
|---|---:|---:|
| outcome | completed | completed |
| **makespan** | **48.0** | **68.0** |
| decisions / clock increments | 24 | 32 |
| Σ increments | 48.0 (matches) | 68.0 (matches) |
| replay verified | **True** | **True** |
| action mask | `live` | `live` |
| filtered choices | 4 | 1 |
| seed | 7 | 7 |
| model calls | 6 | 6 |
| candidates evaluated | 2 | 2 |
| generated rule decisions | 0 | 0 |
| rule versions used | `[0]` | `[0]` |
| `pn_sha256` init | `a0f9dc64…10fa` | `8a8bdeeb…45eb` |
| `pn_sha256` matrix | `671a7da9…47cb` | `7bcf4245…7041` |

Exact commands:

```bash
# ChenFig5_22 - instance files ship with the branch
python -u run_pn.py race --instance ChenFig5_22 \
  --model-dir /home/kyle/models/Qwen3-4B-Instruct-2507 \
  --output runs/race/ChenFig5_22

# ChenFig6_222 - instance files come from the RSS PNfiles directory
python -u run_pn.py race --instance ChenFig6_222 \
  --pn-files /home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles \
  --model-dir /home/kyle/models/Qwen3-4B-Instruct-2507 \
  --output runs/race/ChenFig6_222
```

`pn_instances/` on the branch only carries `ChenFig5_11/22/33`, so `ChenFig6_222`
was run against the same `*_init.txt` / `*_matrix.txt` pair the RSS suite uses.
The recorded `pn_sha256` values above pin exactly which files were executed.

## Both rule proposals were rejected

| instance | decision | incumbent makespan / flow | candidate | verdict |
|---|---:|---|---:|---|
| `ChenFig5_22` | 0 | 27.0 / 72.0 | 37.0 / 98.0 | reject (+37 %) |
| `ChenFig5_22` | 8 | 27.0 / 72.0 | 35.0 / 92.0 | reject (+30 %) |
| `ChenFig6_222` | 0 | 27.0 / 72.0 | 35.0 / 92.0 | reject (+30 %) |
| `ChenFig6_222` | 8 | 27.0 / 72.0 | 35.0 / 81.0 | reject (+12 % flow, +30 % makespan) |

`rule_version_by_decision` stays `0` for all 24 and all 32 decisions, so the
zero-shot priority function produced by the model never displaced the initial rule.
Both runs are therefore "RACE-Sched with its first-round rule only", not a run that
adopted a learned rule.

Candidate acceptance is decided on the two validation instances `ChenFig5_11` and
`ChenFig5_33` from scratch with independent replay, which is why the incumbent column
reads 27.0 / 72.0 in both runs.

## Environment and provenance

- branch `repro/race-sched`, commit `5eeefc9` (`Dispatch eight scheduling policies on the
  native RSS Petri net with verified replay`), checked out as a separate git worktree so
  the `RSS-V2` working tree was not disturbed.
- upstream sources pinned by `upstream.py`; only the two that the `race` path loads were
  fetched:

| key | repository | pinned commit |
|---|---|---|
| `bench` | `dsbx7/DynaSchedBench` | `08975bf4a0473c5dff9177393bc6743db9ddc946` |
| `race` | `cls1277/RACE-Sched` | `e44c3aa92f29d93208c3942d6d704216c1d06e62` |

  **Disclosure:** the direct link from this host to GitHub measured 18-45 KiB/s (also
  confirmed against a non-GitHub endpoint at 43 KiB/s, so it is the host's egress, not
  GitHub). The two checkouts were therefore fetched through the `ghfast.top` GitHub
  mirror at 360-884 KiB/s. Because that is third-party transit, the pinned revisions
  were re-verified with `git rev-parse HEAD` **after** the fetch and both match the
  values in `upstream.py`, so the executed code is the published code.
- Python 3.14.4, numpy 2.5.2, torch 2.13.0+cu130, transformers 5.23.0.
  `requirements.txt` pins `numpy>=1.26,<2`, `scipy==1.14.1`, `matplotlib==3.9.4`; those
  have no wheels for Python 3.14, so the remaining requirements were installed without
  touching numpy/torch (`pandas 3.1.1`, `scipy 1.18.0`, `matplotlib` current). The two
  RACE runs completed and replayed exactly under this stack.
- `pymoo` is not installed, so the log carries
  `moo_calibrator_v3 disabled` and `hybrid_calibrator will not work`. The runs above did
  not need them; a run that relies on MOO calibration would.

## Files

- `ChenFig5_22/race.json` - sha256
  `ad00340c024c7f133f587a8e71db7ce0064f0de3a0b7e683b3719375e6487e62`
- `ChenFig6_222/race.json` - sha256
  `7580e36d1e9dc13e56e25c95c74c02cd74559f143647fb6da51ea6898b94919d`

Each JSON carries `outcome`, `makespan`, `transitions` (0-based, 24 and 32 entries),
`deltas`, `decisions`, `action_mask`, `filtered_choices`, `instance`, `pn_sha256`,
`seed`, `method`, `updates` (with the full candidate code, evaluation and critique),
`rule_version_by_decision`, `candidates_evaluated`, `generated_rule_decisions`,
`model_calls`, `backend` and `model`. Both were re-checked here: the transition lists sum
to the reported makespan (48.0 and 68.0) and `replay_verified` is `True` for both.
