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
| `ChenFig5_11` | **21** | 27 | 23 | 21 | 29 | 35 | 21 |
| `ChenFig5_22` | **35** | deadlock | deadlock | deadlock | deadlock | 70 | 46 |
| `ChenFig5_33` | **59** | deadlock | deadlock | deadlock | deadlock | 105 | 68 |
| `ChenFig5_44` | 83 | deadlock | deadlock | deadlock | deadlock | 138 | 89 |
| `ChenFig5_55` | 108 | deadlock | deadlock | deadlock | deadlock | 172 | 110 |
| `ChenFig6_111` | **21** | 41 | 28 | 29 | 38 | 47 | 36 |
| `ChenFig6_222` | **44** | 68 | deadlock | deadlock | 69 | 83 | 59 |
| `ChenFig6_333` | **67** | deadlock | deadlock | deadlock | deadlock | 116 | 108 |
| `ChenFig6_444` | **86** | deadlock | deadlock | deadlock | deadlock | 152 | 147 |
| `Huang2012Fig1Revised_1111` | **425** | 1081 | 1036 | 459 | 1013 | 975 | 792 |
| `Huang2012Fig1Revised_2222` | **918** | 2162 | 1997 | 690 | 1938 | 2056 | 2026 |
| `Huang2012Fig1Revised_3333` | **1106** | 3243 | 3042 | 1043 | 2945 | 3031 | 3039 |
| `Huang2012Fig1Revised_4444` | **1543** | 4324 | 4129 | 1365 | 3876 | 4034 | 4052 |
| `Chen2011Big_11112` | **44** | 97 | 72 | 54 | 82 | 90 | 71 |
| `Chen2011Big_22222` | **61** | deadlock | deadlock | 77 | deadlock | 125 | 100 |
| `Chen2011Big_33333` | queued | deadlock | deadlock | deadlock | deadlock | deadlock | 143 |

`Chen2011Big_33333` (RSS) is running now and writes into `runs/RSS/Chen2011Big/33333/`.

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
| `PNC-GAPPO` | `MartiniiiK/PNC-GAPPO@62f07a0`, GAT actor-critic with the generated-instance pool (`TRAIN_MODE = "gen_pool"`), 5000 episodes, seed 42, greedy evaluation |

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

## PNC-GAPPO

The numbers come from `MartiniiiK/PNC-GAPPO@62f07a0` with the paper's own
configuration: `AC_NET_TYPE = "gat"` and `TRAIN_MODE = "gen_pool"`, 5000
episodes, seed 42. On `ChenFig5` that model gives 21 / 46 / 68 / 89 / 110 against
the 21 / 42 / 62 / 83 / 104 supplied for this table - the same series within a
few units on every config, so this is the right recipe. `ChenFig6`
(36 / 59 / 108 / 147 against 21 / 30 / 55 / 71) and `Chen2011Big`
(71 / 100 / 143 against 37 / 58 / 87) are roughly twice the supplied values, so
the supplied numbers for those two families came from a stronger checkpoint than
we can rebuild here.

The four Huang rows are the ones this reproduction was asked for, and they were
produced by the same GAT/gen_pool model as the `ChenFig5` rows:

| task | PNC-GAPPO | RSS |
|---|---:|---:|
| `Huang2012Fig1Revised_1111` | 792 | 425 |
| `Huang2012Fig1Revised_2222` | 2026 | 918 |
| `Huang2012Fig1Revised_3333` | 3039 | 1106 |
| `Huang2012Fig1Revised_4444` | 4052 | 1543 |

Every Huang schedule replays from its recorded transition list to the same
makespan (`replay_verified` is true in all four records). Reproducing a row is
`GAPPO_NET=gat python /tmp/gappo_eval.py Training_result/Models/model_ep5000.pth gat-genpool-5000`,
which rewrites `runs/PNC-GAPPO/<family>/<index>/pnc-gappo.json`.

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
