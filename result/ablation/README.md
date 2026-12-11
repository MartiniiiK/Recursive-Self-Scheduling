# Main-table RSS ablations

This directory is the final destination for the 16-instance component study. The matrix contains Full RSS, w/o Self-Distillation, w/o Trajectory Reuse and w/o Policy Update on each of the five ChenFig5, four ChenFig6, four blocking Huang and three Chen2011Big instances. Each variant gets 384 bootstrap proposals and 48 online rounds of 16 proposals.

## Remote execution

Use the existing RSS environment, RSS_MODEL and RSS_PN_ROOT, including the blocking Huang PN files. From a separate checkout of this revision, invoke `tools/run_table_ablations.py` with Python. Pass the completed four-stage workspace as `--handoff-work` (it contains `protocol.json` and `pilot/comparison.csv`). An optional `--work` specifies a persistent scratch directory, default `runs/all_task_ablations`. Preserve both directories until publication.

The runner follows the four original pilot paths, verifies their configuration, recomputes metrics from their databases and reconciles them with the published pilot. Restore the original pilot run paths if moved. For other Full cells it checks the Chen main-table proposal archives or the original blocking Huang batch, including configuration, online budget and score. Incompatible or unavailable Full records are recomputed. The three remaining arms run for each of the other 15 instances. All arms use seed 1. Partial or unsolved trajectories remain in the proposal denominator. A completed budget with no verified schedule is a valid result with an empty makespan.

Use one dispatcher per workspace. If it exits, inspect the active cell's process.log and restart with the same working directory. Completed cells have verified.json receipts. A finished attempt can be recovered before starting another one. Keep interrupted attempts for diagnosis. The scheduler never uses the original nonblocking Huang cases or changes the baseline tables.

## Completion and publication

After all 64 cells validate, the runner writes the following files alongside this README:

| File | Contents |
|---|---|
| `summary.csv` | 64 instance/arm rows with initial makespan, best online makespan, verified completions, total proposals, feasible fraction and first round attaining the final online best |
| `rounds.csv` | 3,072 instance/arm/round rows giving feasible counts, round best, best online so far and incumbent including the bootstrap. With no feasible candidate the corresponding score is empty |
| `configs.json` | Effective arm configurations, instance hashes, code tree and source run for each cell |
| `Ablation.tex` | Standalone LaTeX table of best online makespan and feasible percentage for every instance and variant; requires booktabs |

The remote Agent should check for 16 unique instances with four arms apiece, 48 rounds per cell, and 49,152 online proposals overall. Commit these four files together to RSS-V2 under `result/ablation/`, preserving other results. Report the published commit and directory, the number of reused and newly executed cells by source, and any cells with zero completions. If the push fails, retain the files and retry publication without restarting training.
