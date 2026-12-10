# Toy example: RSS and six baselines

The two-phase fixture shop from `toy example/` — 28 places, 19 transitions, three
housings, three valves and two base plates on five machines, a capacity-1
inspection buffer and two shared precision fixtures. Reachable markings are
11,743 (before the event) and 18,574 (after). The certified optima are 98 for the
first phase and 118 for the second.

## RSS

`python -u "toy example/run_shift.py" --model /home/kyle/models/Qwen3-4B-Instruct-2507
--seed 17 --rounds 48 --slots 16 --out "runs/toy example/RSS"`, i.e. the README
command with no adapter checkpoint, so the policy starts from the base model with
a zero-initialised LoRA.

| phase | draws | completed | replayed | best makespan | OPT | gap |
|---|---:|---:|---:|---:|---:|---:|
| `FixtureBase` (rounds 1-24) | 384 | 384 | 384 | **126** | 98 | +28.6 % |
| `FixtureShift` (rounds 25-48) | 384 | 384 | 384 | **145** | 118 | +22.9 % |

All 768 proposals reach the goal marking and replay from the initial marking to
the same makespan; `guided` and `open` lanes both contribute (126 vs 127 in phase
one, 148 vs 145 in phase two). The order/routing event keeps the same in-memory
policy, and the carried priority sequences are decoded and re-executed on the
changed net instead of being reused blindly.

## The six baselines

The baselines have no cross-phase mechanism, so each fixture is a separate task:
`run_pn.py <method> --instance FixtureBase|FixtureShift --pn-files "runs/toy example/_pn"`.
They were trained on the same held-out Chen set as the sixteen-task table and are
greedy at evaluation.

| method | `FixtureBase` | `FixtureShift` | verified |
|---|---:|---:|---|
| **HMPSAC** | **100** | **137** | both |
| PPO-OC | 101 | 137 | both |
| RSS | 126 | 145 | both |
| IDDQN | 137 | 249 | both |
| RACE | 149 | 235 | both |
| DAN | 161 | 203 | both |
| PNC-GAPPO | 155 | deadlock (26 / 55 dispatches) | both |

These numbers use the filtered action space (`--action-mask live`), which is cheap
here — 11,743 and 18,574 markings — and is what lets the rule-based policies
finish. Under the unfiltered mask RSS uses (`--action-mask enabled`) the same
methods deadlock almost immediately on this net: RACE after 4 dispatches on both
fixtures, IDDQN after 10, DAN after 4 (38 on the first phase), PPO-OC after 33/38,
while HMPSAC is unaffected (100/137) and PNC-GAPPO still solves the first phase
(155) but deadlocks on the second. Both records are kept, the filtered one as
`<method>.json` and the unfiltered one as `<method>.enabled.json`.

RACE ran the pinned upstream controller with `--race-sync-interval 8`; the toy
example gives it only two fixtures, so validation is one sibling fixture plus
`ChenFig5_11` and `ChenFig5_22` (the upstream acceptance test needs three distinct
instances).

## What this says

On the sixteen large instances RSS is ahead of every baseline; on this small,
tightly coupled shop it is third, behind HMPSAC (100 vs 126) and PPO-OC (101 vs
126), and the gap is larger in the shifted phase (145 vs 137). The toy shop has a
capacity-1 buffer and two shared fixtures, so a single bad early dispatch strands
the shop; the learned policies were trained with a deadlock penalty on exactly
that structure, while RSS searches by generating full priority functions and has
no model of infeasibility beyond replaying what it proposes.

## Files

`runs/toy example/<METHOD>/` — `RSS/` holds `figure1_data.json`, `phase.json`,
`event_revalidation.json` and each phase's `record.sqlite`; every baseline folder
holds `FixtureBase/` and `FixtureShift/` with the record, the per-decision
candidate trace, `cmd.txt` and the log. `docs/results/toy_example/` mirrors the
same tree without the sqlite databases.
