# Recursive Self-Scheduling (RSS)

A scheduling agent that improves the schedules it generates while it generates
them. The problem is a job shop with re-entrant, machine-dependent routes: each
order is a token in a timed Petri net, and a schedule is the sequence of
transitions that carries every token to its completion place. The agent generates
a batch of schedules from the current policy, executes and verifies them against
the simulator, keeps what it measured as reusable experience, and takes one
policy-gradient step on the rows that survived replay.

The repository is one package, `rss/`, and one entry point, `python -m rss`. The
layout and its rationale are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md);
the version history is in [`CHANGELOG.md`](CHANGELOG.md).

## Install

```bash
pip install -r requirements.txt
```

Set `RSS_PN_ROOT` to the simulator checkout containing `LlamawithLora/` and
`PNfiles/`. On the remote machine, verify the two instance files before
starting a run.

```bash
export RSS_PN_ROOT=/path/to/PN_SPIRAL
```

The LLM path uses Qwen3-4B-Instruct-2507 in BF16 with rank-16 LoRA. Start
with small generation and training batches on a 24 GB GPU. The CPU regression
path (`--no-model`) uses a scripted policy.

## Run

### Sys2-Chen (29 × 20 × 13) on the 4090

From the repository root on `RSS-V2`, use the existing Qwen environment with
`RSS_MODEL` and `RSS_PN_ROOT` set to the model and simulator directories.

```bash
python -u tools/run_sys2.py
```

This starts only `ChenFig6_444` in a new directory under `runs/`. Defaults are
seed 1, 384 startup proposals, up to 48 self-distillation targets, three epochs,
then 48 rounds of 16 proposals with one update opportunity per round.
`--rounds L` sets the horizon before launch. Use `--dry-run` to inspect the
command or `--out PATH` to name a new or empty experiment directory.

The launcher prints the path to `run/live.html`. It reloads `live.png` every
five seconds. View it alongside the PNG in the same directory. The image
and `live.json` update after bootstrap and immediately after each round commits,
before the LoRA update. Points show each round's best verified completion.
The staircase shows the best delivered makespan including bootstrap. Crosses
mark rounds without completions. `terminal.log` and `protocol.json` are in the
parent directory. The final database, checkpoint and report are under `run/`.

This run starts from scratch. The `absolute_makespan_turn_v2` protocol uses
the shorter of two draws from the frozen historical distribution for its
auxiliary utility. It evaluates that expectation exactly with no new proposals.
After each online update, `terminal.log` reports the signed change in the
Turn objective and `record.sqlite` records each executed choice. The report
writes `run/turn_absorption.csv` at the report interval and on completion.
Filter on `status=accepted` and inspect `advantage`, `delta_logp` and
`direction`. A negative-advantage Turn is aligned when its likelihood **falls**.

The rollback name **RSS-RL V2.1** refers to code `21b2291` and its results
snapshot `db7c7dd`. The new [second-wave protocol](docs/WAVE_TWO.md) keeps
the first wave and Turn objective intact. Include `run/prompt_samples.md`
with the results. It contains one actual input per stage and wave, including
the latest replay planning and scheduling examples when available.

See [Turn credit and audit](docs/TURN_OBJECTIVE.md) for formulas, database
fields, replay checks and the RSS-L and RSS-77 rollback points. The older four-instance
96-round queue is a separate command in `tools/run_sys2_96.py`.

### Single instance

```bash
# one instance, CPU, no model: mechanics, replay and reporting only
python -m rss --instance Huang2012Fig1Revised_4444 --index-mode none \
    --no-model --rounds 2 --seed 999 --out runs/demo

# one instance from a trained adapter
python -m rss --instance Huang2012Fig1Revised_4444 --index-mode none \
    --init-ckpt runs/huang_sft/huang_base_4444.pt --rounds 48 --out runs/r01

# CPU-assisted evolution from verified rule seeds
python -m rss --instance Huang2012Fig1Revised_4444 --index-mode none \
    --no-model --rounds 48 --slots 16 --seed 1 --prefix-rollouts 16 --out runs/huang_prefix
```

`--prefix-rollouts` adds a separately counted CPU budget after the policy slots.
Verified improvements become available as parents in the next round. The report
shows their source and the best policy proposal separately.

`--index-mode` selects how the marking graph is compiled: `forward` enumerates
every reachable marking, `live` enumerates only the co-reachable set (one byte per
place, for instances too large to enumerate forwards), `none` compiles nothing.
`none` is what the published runs use: the decoder no longer needs the index, and
the shielding it provided was measured to reject zero proposals.

A run never writes weights unless asked, and never appends to an existing
directory. `report.md` inside the output directory is rebuilt from the run's
SQLite store, so every number it prints traces back to a committed row.

### 4090 run on Huang1111 using only RSS's own proposals

Set the simulator and model paths on the server. `evolve` starts from the base
model with a fresh LoRA. At round zero the policy proposes 384 whole plans under
the job-flow mask. RSS executes them on the timed Petri net and independently
replays the completed firing orders. Orders that require inserted firings are
ineligible. RSS deduplicates verified executions and trains on the original
proposal tokens for the fastest half of the distinct orders (at most 48) for
three epochs. Each trajectory contributes its mean token loss. All distinct
verified orders are available for agent-selected replay beginning in round one.
The best initializes the incumbent B0. Online proposal scores are tracked separately.
The trained adapter becomes the initial KL reference. This stage uses only
the model's own proposals. The run records its targets and training history in
`bootstrap.json`. With 48 rounds of 16 slots the total budget is 384 startup
and 768 online proposals. Set `--bootstrap-pool 0` for a cold-start control.
A resumed checkpoint continues from the saved policy and archive.

The live policy directs each pair of online proposal slots. It can start fresh, inspect individual
completed or failed schedules by round, or select a recorded timing or completion
contrast. It chooses up to two source cases and a witnessed decision in either case,
or the initial marking. Larger menus use addressable pages. The siblings can choose
the same legal actions. The proposal budget remains fixed. Reading the archive adds
batched one-token model decisions.

Within each round the first wave executes before the second wave chooses its starts.
Both waves use the same adapter. The second wave sees the first wave's outcomes,
ancestry, common prefix length and frozen timing references. Historical cases
come from committed earlier rounds. Reading a case still allows starting from
the initial marking. Each candidate cut shows a physical finish lower bound,
the fastest observed tail if available, and recent lineage outcomes.

The final start menu records its options, sampled token, log probability
and adapter version. Navigation and the shared start choice are logged.
Only freely sampled scheduling actions enter the Turn update. A record
round allows two additional measured-KL backtracks at the same tolerance.
Rejected steps are rolled back without reusing the sample in a later block.

Planning and dispatch receive the measured shop state, legal actions and the selected
cases. A case supplies local wait and remaining time when its timed state matches.
The agent can request a grounded resource-policy menu for a measured pair it selected.
Each draw records the named cases, optional contrast, and the prompt hashes and
selected labels of archive decisions in `anchor_json.system`. A historical best
at the selected state is kept for replay evidence. A verified prefix of a failed
case can be resumed even when that state has no known completion. No makespan is
assigned to the failed parent.

The paper and the current `evolve` profile agree on startup self-distillation.
The following distinctions matter when interpreting a run.

| Mechanism | Implemented in the online `evolve` loop |
| --- | --- |
| Dynamic replay | The agent chooses historical cases and a witnessed cut. The simulator restores the prefix and the policy writes a continuation. The paper's explicit tree retrieval modes and direct suffix recombination belong to the legacy path. |
| Intention feedback | Plans and resource clauses can guide dispatch. Siblings can share a plan. The paper's guided/open comparison and per-intention feedback update run in the legacy intention arm. |
| Policy update | The live adapter generates dispatch actions. The default online update uses PG with KL checks and credits verified actions. The natural-language planner runs with the adapter disabled. Whole-plan SFT trains action-label generation at startup. |

```bash
git pull --ff-only origin RSS-V2
bash tools/run_huang1111.sh
```

The launcher uses the simulator and model locations from the previous 4090 run.
Set `RSS_PN_ROOT` and `RSS_MODEL` to override them. It runs 48 rounds of 16 slots
with seed 1, updates every round and saves the terminal log, database, final
adapter and reports under `runs/huang1111_coordination_s1`. Supply a fresh output directory
as the first argument for another run.

Each checkpoint contains the committed database and the training state for that
round. Resume in a new output directory. The checkpoint supplies the model and
search configuration. Resume evolve runs with the original horizon and the
same Turn protocol. Old checkpoints require the corresponding old code.

```bash
python -m rss --resume-from runs/huang1111_coordination_s1/checkpoints/round-0008 \
    --rounds 48 --save-final-adapter --out runs/huang1111_coordination_s1_continued
```

For analysis, keep the terminal log, `record.sqlite`, `record_config.json`,
`report.md`, and `best_trace.json` when the run produced a verified schedule.
Keep `final_adapter.pt` to reuse the learned policy.

For replay, the existing planning call can induce a resource policy from two verified
continuations with the same marking and residual clocks. RSS aligns them at
successive shared states and measures both elapsed times from the divergence.
A permutation that rejoins at equal elapsed time earns zero local credit.
A terminal-only rejoin supports a statement about the complete interval.
Differences in the transition multiset are logged as route changes.

The planner specifies a trigger, an optional observed resource condition, an
intended effect and an abort condition. The current vocabulary covers releasing
capacity for a ready waiter and starting processing during an active operation.
Dispatch resolves roles against its legal menu and checks the guard again.
A prompt can include one measured option and a matching failure from prior
rounds. Evidence from distinct later states and rounds can raise its priority.
The planner chooses one token from a per-example menu of grounded policies and PASS.
The dispatch policy may select any offered action. To exercise the production decoder
with a pretrained Qwen and planning contrasts from a prior run, use
`python tools/check_qwen_policy_menu.py MODEL_PATH RUN/record.sqlite --device cuda`.

Fresh and replay deadlocks retain each executed firing, its physical marking,
residual clocks, enabled actions, and clock increment in `draw.anchor_json.system.failed_steps`.
The terminal marking and the sampled failure segment are stored separately from the
actually executed suffix. A deadlock has no makespan. `system_feas_visit` compares
executions by physical marking. `system_feas_pair` links the last marking on a failed
continuation also visited in a completed one to a witnessed alternative.
These observations remain available to replay. A physical deadlock has zero
delivery gain and nonpositive Turn advantages. No separate feasibility bonus
is applied.

On each round boundary, new completions are compared with slower historical
continuations at matching markings and residual clocks. RSS skips shared
firings and time-neutral permutations, measures time to rejoin, and bounds the
retained lead at every later shared endpoint and completion. The ledger stores
one witnessed comparison per qualifying divergence in `system_retained_interval`. Its
measured timing and overlap can enter a matching prompt in the following round.

Fresh and replay proposals share the [Turn objective](docs/TURN_OBJECTIVE.md).
Only verified proposals that beat the incoming record share the measured
reduction. A second signal compares a proposal's terminal utility with a
pre-Turn prediction fitted on prior rounds of this run. The archive keeps
measured elapsed times and losses in `system_replay_loss`, including cases
where an early lead disappears.

The per-round `metrics.system.fresh_quality` and `report.md` cover every
proposal generated from the initial state. They include completion rate,
fixed-target hit rate, median and empirical lower quartile of completed
makespans. The evaluation target freezes after two rounds with verified
fresh completions. Both rates include failed proposals in the denominator.

The `system_coordination` table stores both witnesses, cut and rejoin clocks,
work, overlap, route flag, final gap and local credit bound. Join
`system_coordination_junction` to the replay draw's anchor to identify the
source of a recalled cut. Link `system_resource_contrast`,
`system_resource_proposal` and `system_resource_use` to trace a policy from
its source through execution on replay.
The per-round report includes fresh-start best and median makespan.
The `draw` table retains the inherited prefix, reference witness, sampled
branch, segment prompts and masks, and final action sequence and makespan.
The `round` table records agent-selected case pairs, fresh starts,
replayed states, verified distinct branches and decision credit. Compare
LPT, DQN or other baselines after the run using the verified final makespan.
The standalone `--replay tree` splice channel is available in legacy runs.
Earlier experiments use `--search-policy dispatch` or `--search-policy legacy`.

## Check

Run these before any GPU work; they need no model and no GPU.

```bash
for t in check_plan_step check_replay_backend check_intention check_flexible \
         check_checkpoint check_system_training check_dispatch_training check_briefing \
         check_own_forks check_edit_preferences \
         check_dynamic_replay check_graph_feedback check_agent_proposal_v2; do
  printf '%-28s' "$t"
  python tools/$t.py > /dev/null 2>&1 && echo OK || echo FAIL
done
```

Two same-seed runs agree on every plan; only `seconds`, `metrics.timing` and
`out_dir` differ. To prove that on your machine:

```bash
for d in a b; do python -m rss --instance ChenFig5_11 --index-mode none \
    --no-model --rounds 2 --seed 999 --out /tmp/det_$d > /dev/null; done
diff <(jq -S . /tmp/det_a/proposals.jsonl) <(jq -S . /tmp/det_b/proposals.jsonl)
```

## Rerun Opt, FIFO, SPT and LPT for the main table

With `RSS_PN_ROOT` set as above, the default CPU run covers the 12 Chen and four
`Huang2012Fig1RevisedBlocking` instances in the current main table:

```bash
python tools/main_table_classical.py --seconds 600
```

`--seconds` is the Opt search budget **per instance** (default 600).
Use `--instances ChenFig5_11 ChenFig6_111` for a subset or `--pn-files DIR`
for a separate benchmark input directory. Each run writes a fresh
`runs/classical-*/table.csv` and one JSON per instance with input hashes,
statuses and firing sequences for replay.

Opt minimizes makespan over all simulator-enabled firings using Dijkstra's
algorithm on the full timed state. A numeric Opt requires a goal removed from
the minimum-cost queue and a successful replay. An expired budget gives
`timeout`; exhausting the reachable states without a goal gives `infeasible`.
Historical Opt rows produced with the earlier first-goal stopping rule require
a fresh run for certification.

The three dispatch rules act at the earliest possible firing time. FIFO ranks
jobs by when they became ready for their next operation, including jobs ready
at time zero. SPT and LPT rank the processing time of the operation started by
the firing in ascending and descending order, respectively. An instantaneous
transfer has duration zero. Ties use the smallest transition index. Each
rule runs once; a deadlocked trajectory is recorded as `deadlock`.

## ChenFig component ablations

The [remote experiment checklist](docs/REMOTE_EXPERIMENTS.md) covers the current
Huang blocking run, the target-trained baselines and the single-instance pilot.

With the same GPU environment, `RSS_PN_ROOT` and `RSS_MODEL` as the main
table, run the ChenFig6_111 pilot:

```bash
python -u tools/run_chenfig_ablations.py
```

Each instance and seed (1, 2, 3) gets four independent base-model runs.
All use 384 bootstrap proposals and 48 rounds of 16 online proposals.
The three comparisons with Full RSS change one setting each:

| Arm | Setting | Effect |
| --- | --- | --- |
| `no_distillation` | `--bootstrap-epochs 0` | Register the same startup pool and initial record; skip startup SFT. |
| `no_trajectory_reuse` | `--trajectory-reuse off` | Start every online slot at the initial state with current-state prompts; omit archived cases, prefixes, draft edits and historical hints. Keep online scoring and updates. |
| `no_online_update` | `--update-every 0` | Freeze the distilled policy while continuing to generate schedules and use the growing archive. |

`runs/chenfig_ablations/comparison.csv` records the initial best, online best
verified makespan, and verified completions out of all 768 online slots for
each run. Repeating the command skips completed runs and starts interrupted
ones in fresh attempt directories. Use `--seeds 1` for one paired pass.

## Reference numbers

For `Huang2012Fig1Revised_1111`, the final `report.md` compares the delivered
RSS makespan with the following observed results. The final
`makespan_by_round.png` labels both references after training.

| Comparison set | Best observed makespan | Method |
| --- | ---: | --- |
| Five RSS deterministic dispatch rules | 415 | LPT |
| Best during training across seeds 0/1/2, 1,000 episodes per seed | 350 | PPO (GAE) |

Running `tools/pdr_table.py --instances Huang2012Fig1Revised_1111` with the
server PN files gives FIFO 524, SPT 1081, LPT 415, SRPT 1001 and LRPT 582
(all completed, default unshielded dispatch). PPO reached 350, 350 and 374
during training; greedy evaluations reached 355, 350 and 377.
See the [PPO and DQN protocols and results](docs/results/baselines_ppo_dqn.md).
In the earlier comparison, taking the minimum of
the `SUCCESS` rows in `PN_GAT_PPO/Eval_result/<method>/Huang2012Fig1Revised_1111.csv`
gives PNC-MLPPO 431, PNC-GAPPO 432, PNC-GADQN 453, PNC-MLPDQN 751 and
PN-GAPPO 843, matching the project's `Eval_result/MSP_Summary.csv`. The PN
init and matrix files match byte-for-byte across those two checkouts.

On `Huang2012Fig1Revised_4444` (making-span; lower is better):

| Method | Makespan |
| --- | --- |
| PPO (GAE, best during training across three seeds) | 1124 |
| DQN (historical configuration) | 1195 |
| LPT | 1325 |
| PPO (historical configuration) | 1432 |
| MCTS | 1907 |
| RSS, historical system adapter, 48 rounds | 2551 |
| RSS-V2, historical mixed-parent run, 48 rounds | 1315 |

The baselines are produced by `tools/mcts_table.py`, `tools/train_rl_state.py`,
`tools/pdr_table.py` and `tools/optimum.py`. The RSS row is produced by
`python -m rss`; the exact-optimum column for `Huang2012Fig1Revised_1111` is not
yet valid (see the known-issues section of `docs/ARCHITECTURE.md`).

## Layout at a glance

```
rss/core        simulator, schedule net, decoder, roller, recording task
rss/policy      local instruction model with LoRA head and grammar mask
rss/distill     bootstrap SFT and plan-token GRPO
rss/replay      executor and verifier, prefix tree, observed graph, evidence
rss/intention   relation posterior over candidate prefixes
rss/evolve      the self-scheduling loop
rss/baselines   PDR rules, MCTS, state-level RL
rss/report      per-run report writer
rss/cli         argument surface (`python -m rss`)
tools/          checks, baseline generators, instance utilities, fleet scripts
docs/           architecture, work logic, requirements, ablations
```

`import rss` must precede `import torch` in any new entry point: `rss/__init__.py`
preloads the interpreter's own `libstdc++` and imports `sqlite3` first, which is
what keeps `CXXABI_1.3.15 not found` from appearing at import time.

## Instances

Instances are read from the simulator's `PNfiles` directory, whose path is set in
`rss/core/sim.py`. The published set is built by `tools/make_lotsize_variants.py`
and by the vendored nets already in that directory; `tools/count_markings.py` and
`tools/reachable.py` report how large each one is before you run it.

### Revising a self-generated schedule

In `--search-policy evolve` the agent may start fresh, generate a suffix, or
choose a completed archive case as a draft. It selects the first edit and
can nominate additional edits farther along that draft. At each edit it samples from
the full legal action menu. If execution rejoins a later draft marking with
identical residual clocks, the authorized intervening portion (or final tail)
is executed on the live clock. A missed rejoin leaves the policy in control.
Each revision uses one existing slot. Warm-up and the round budget are unchanged.

`draw.anchor_json.system.revision` records the draft, requested cuts and spans
actually copied. Sampled actions remain in `system.segments`. The
`system_revision_interval` table records elapsed times between matching pairs
of timed states, even when the faster segment belongs to a slower schedule.
These comparisons are available in the following round's archive menu.
Copied actions and forced firings are excluded from the proposal gradient.
Interval measurements remain available for replay, prompts and audit.

### Fresh scheduling from resource and completion evidence

The live schedule adapter reads the initial state and proposes an executable
sequence of firing labels. This first segment runs immediately. Each further
segment uses the updated simulated state. Fresh slots use neither a separate
prose-planning call nor a menu of previously successful clauses.
At existing decision prompts the model sees the live queues and two kinds of
observations from completed schedules available before the round:

- At the exact marking and residual timers, RSS compares the current clock plus
  the best witnessed remaining duration for different legal choices. If some
  can match the previous record and some have only slower witnesses, both are
  shown. An unobserved action remains available.
- Across different timed states, RSS compares actions with the same resource
  roles and capacity conditions. The measurements concern releasing capacity
  for a ready waiter, starting work while another operation is running, or
  dispatching one of two ready jobs competing for scarce machine capacity.
  The prompt maps roles onto live equipment and actions and reports how often
  the local effect, time to a shared endpoint and remaining makespan improved
  together. Mixed and contrary observations remain in the counts; each source
  state votes once. No historical action sequence is required for a match.

Each executed segment receives a Turn advantage across its freely sampled
firings, including the first executable segment. Historical opportunity
and resource comparisons inform the prompt. They supply no separate reward.

In `draw.anchor_json.system`, `proposal_mode=executable_fresh` identifies
this path. Each segment stores its prompt hash, executed labels, sampled
log probabilities and boundaries. Join its draw and policy version to
`block.stats_json.turn_credit` to inspect each Turn, its eligible actions
and its advantage. The block status indicates whether the update was accepted.
