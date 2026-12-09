# Sixteen tasks, seven methods

Every run in this table lives under `runs/<METHOD>/<family>/<index>/` in the
working tree (`runs/` is git-ignored): one folder per method, one folder per
task, each holding the record, the per-decision trace, the command line and a
log. `runs/README.md` documents the layout and the protocols.

Sixteen tasks: `ChenFig5_{11,22,33,44,55}`, `ChenFig6_{111,222,333,444}`,
`Huang2012Fig1Revised_{1111,2222,3333,4444}`, `Chen2011Big_{11112,22222,33333}`.

## Makespan

`deadlock` means the schedule never reached the goal marking, so the makespan is
undefined; every record still carries the full transition list and the clock
increments up to the deadlock.

| task | RSS | RACE | DAN | IDDQN | PPO-OC | HMPSAC | PNC-GAPPO |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ChenFig5_11` | **21** | 27 | 23 | 21 | 29 | 35 | 31 |
| `ChenFig5_22` | **35** | deadlock | deadlock | deadlock | deadlock | 70 | 70 |
| `ChenFig5_33` | **59** | deadlock | deadlock | deadlock | deadlock | 105 | 105 |
| `ChenFig5_44` | **83** | deadlock | deadlock | deadlock | deadlock | 138 | 140 |
| `ChenFig5_55` | **108** | deadlock | deadlock | deadlock | deadlock | 172 | 175 |
| `ChenFig6_111` | **21** | 41 | 28 | 29 | 38 | 47 | 39 |
| `ChenFig6_222` | **44** | 68 | deadlock | deadlock | 69 | 83 | 86 |
| `ChenFig6_333` | **67** | deadlock | deadlock | deadlock | deadlock | 116 | 141 |
| `ChenFig6_444` | **86** | deadlock | deadlock | deadlock | deadlock | 152 | 188 |
| `Huang2012Fig1Revised_1111` | **425** | 1081 | 1036 | 459 | 1013 | 975 | 936 |
| `Huang2012Fig1Revised_2222` | **918** | 2162 | 1997 | 690 | 1938 | 2056 | 2070 |
| `Huang2012Fig1Revised_3333` | **1106** | 3243 | 3042 | 1043 | 2945 | 3031 | 3105 |
| `Huang2012Fig1Revised_4444` | **1543** | 4324 | 4129 | 1365 | 3876 | 4034 | 4140 |
| `Chen2011Big_11112` | **44** | 97 | 72 | 54 | 82 | 90 | 92 |
| `Chen2011Big_22222` | running | deadlock | running | 77 | deadlock | 125 | 176 |
| `Chen2011Big_33333` | queued | deadlock | deadlock | deadlock | deadlock | deadlock | 264 |

`Chen2011Big_22222` (RSS) started 12:53 UTC and `Chen2011Big_33333` (RSS) is
queued behind it; both write into `runs/RSS/Chen2011Big/`. `DAN Chen2011Big_22222`
was interrupted: the live reachability index for that instance does not terminate
(5.3 M markings after 8 minutes, 4.8 GB), and the unfiltered rerun has not been
issued yet.

## Protocol, and why the action space is unfiltered

All six non-RSS methods ran with `--action-mask enabled`, `--seed 7`,
`--max-steps 4000`. That is the same action space RSS sees with
`--index-mode none`, which compiles no reachability index. The filtered variant
(`--action-mask live`, which drops transitions whose successor cannot reach the
goal) is recorded beside the primary run as `<method>.live.json` wherever it
terminates; on `Huang2012Fig1Revised_3333/4444` and `Chen2011Big_22222/33333` it
does not, because the live index enumerates millions of markings.

Deadlocks are therefore a real property of the policies under an unfiltered
action space, not a runner artifact: `DAN` on `ChenFig5_22` starts four new jobs
in a row (transitions 8,0,1,0,2) and then has no enabled transition left with
10 of 24 dispatches done. RSS never commits such a schedule because every
proposal is replayed from the initial marking and rejected if it does not reach
the goal.

## Methods

| method | what ran |
|---|---|
| `RSS` | `rss --search-policy evolve --rounds 48 --slots 16 --update-every 1 --bootstrap-pool 384`, branch `RSS-V2` at `31b0561`, Qwen3-4B-Instruct-2507 as the proposer |
| `RACE` | the pinned upstream controller `cls1277/RACE-Sched@e44c3aa` (planner, coder, critic, JMS acceptance test) driving the PN through `run_pn.py race --race-sync-interval 8`, branch `repro/race-sched` at `9d5676c` |
| `DAN` | the released `wrqccc/FJSP-DRL@2cf81b1` network and SD2 10x5 weights, no training |
| `IDDQN` | re-implementation in `race_sched_reproduction/learning.py`, trained 2000 episodes on a held-out set |
| `PPO-OC` | re-implementation, trained 2000 episodes on the held-out set |
| `HMPSAC` | re-implementation, trained 500 episodes per objective worker on the held-out set |
| `PNC-GAPPO` | `MartiniiiK/PNC-GAPPO@62f07a0`, repo defaults (`random_gen`, 5000 episodes, seed 42, MLP actor-critic), greedy evaluation |

The held-out training set is `ChenFig5_66`, `ChenFig5_77`, `ChenFig5revised_11`,
`ChenFig5revised_22`, `ChenFig6_112`, `ChenFig6_121`, `ChenFig6_221`,
`ChenFig6_555` - disjoint from all sixteen test tasks.

## RACE, in detail

16 runs, 151 model calls, 108 candidate rules put through the authors' paired
validation, **0 accepted**.

| quantity | value |
|---|---|
| mean input tokens per call | 2459 |
| mean output tokens per call | 475 |
| total model calls | 151 |
| candidate rules evaluated | 108 |
| candidates accepted | 0 |
| calls by role | planner / coder / critic, 1 : 2 : 1 |

Every reply carried at least one formatting slip that the upstream coder rejects:
a duplicated colon in the signature (`def optimized_priority(obs, action, env)::`)
or a double-escaped newline. `pn_race.py` retries such a reply after undoing only
those two patterns and records each repair in `code_repairs`, so the schedule
below is RACE's own acceptance decision on repaired-but-unaltered rule text.

Because no candidate passed, `rule_version_by_decision` is `0` for all 12-112
dispatches and the schedule is the initial PN-SPT priority function. That is the
honest reading of the RACE row: with a 4B proposer, RACE's rule search contributed
nothing on these instances, and its makespans are the PN-SPT baseline plus the
deadlocks that an unfiltered action space allows.

`prompts.jsonl` in each RACE leaf holds every prompt, the raw reply, the token
counts and the wall time, in case the prompts themselves are needed in the write-up.

## PNC-GAPPO: watch the checkpoint

The numbers above come from the repository defaults: `AC_NET_TYPE = "mlp"`,
`TRAIN_MODE = "random_gen"`, 5000 episodes, seed 42. Under that model
`ChenFig5_11` is 31, while the values supplied for this table are
`21 / 42 / 62 / 83 / 104` for `ChenFig5`, `21 / 30 / 55 / 71` for `ChenFig6` and
`37 / 58 / 87` for `Chen2011Big`. Our reproduction is uniformly ~1.7x higher, so
it is **not** the checkpoint behind those numbers.

The Huang rows must therefore be read with that caveat: they were produced by the
50-epoch-default MLP model, not by the model that produced 21/42/62/83/104. If the
Huang numbers have to sit in one table with those values, the evaluation should be
re-run with the original checkpoint:

```bash
python /tmp/gappo_eval.py <path-to-original>.pth <tag>
```

which rewrites `runs/PNC-GAPPO/<family>/<index>/pnc-gappo.json`. The training
recipe that came closest in our hands (GAT actor-critic) hit CUDA OOM while RACE
and RSS were holding the GPU and has not been retried.

## Where the intermediate results are

| method | per-run files |
|---|---|
| `RSS` | `record.sqlite` (every proposal, round, score), `rounds.jsonl`, `proposals.jsonl`, `report.md`, `live.json`, `live.png`, `bootstrap.json`, `best_trace.json`, `offline_observed_best_by_round.jsonl`, `record_config.json`, `log.txt` |
| `RACE` | `race.json` (updates, rollouts, per-decision rule version, token aggregates), `prompts.jsonl` (all prompts and replies), `pn-rules.json`, `run.log` |
| `DAN`, `IDDQN`, `PPO-OC`, `HMPSAC` | `<method>.json`, `decisions.jsonl` (every candidate row, the chosen transition, the clock increment), `run.log` |
| `PNC-GAPPO` | `pnc-gappo.json`, `decisions.jsonl` |

Each leaf also carries `cmd.txt` with the exact command line and, where a second
action space was measured, `*.live.json` / `*.enabled.json` beside the primary
record.
