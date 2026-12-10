# Architecture

The project is one Python package, `rss/`, and it has exactly one entry point,
`python -m rss`. Everything else is either a regression check, a baseline
generator, or an instance utility under `tools/`.

## Why it looks like this

Before v0.5.0 the repository carried three generations of code side by side:
`rsi/` (generation one: forge, evolve, harness, the seed library), `lab/` (the
2026-11-28 redesign) and a top-level `core.py`. A reader could not tell which
module the published table actually runs through, and every import had to be
checked by hand before touching anything. The surviving generation is the
recursive self-scheduling loop; it was moved into `rss/` with import rewrites
only, and the two older generations were deleted.

The rule that keeps it clean is simple: **a folder answers "what does this code
do", never "when was it written"**.

## The folders

| Folder | Contains | Depends on |
| --- | --- | --- |
| `rss/core` | The problem and the environment. `sim` loads the timed Petri net from the simulator, `full_schedule` defines the schedule net, the decoder and the marking index, `rollout` is the deterministic roller, `traj` records one episode, `agent` is the rule-program proposer, `features`/`program` are the small feature and dispatch-program helpers, `ppo` is the legacy policy-gradient helper used by the PPO row. | nothing |
| `rss/policy` | What proposes schedules. `llm` is the local instruction model with its LoRA head and the grammar mask; `scripted` is the model-free policy used for CPU mechanics runs. | `core` |
| `rss/distill` | The two distillation paths: `schedule_sft` builds the bootstrap pool and the supervised warm start, `schedule_grpo` does plan-token GRPO with the post-step KL gate. | `core`, `policy` |
| `rss/replay` | Everything that turns an executed schedule into reusable experience: `exec` (executor and replay verifier), `tree` (protected prefix tree), `observed_graph` (states, edges, junctions, reusable segments), `dynamic_replay` (the replay kernel), `evidence` (prompt evidence rendering), `witness`, `ledger`, `composition`, `critical`, `hypothesis`, `round_thought`, `dist`, `spec`, `reachability`. | `core` |
| `rss/intention` | `intention` holds the relation posterior, the candidate pairs, the selection rule and the realisation; it decides which prefix to keep before a continuation is generated. | `core`, `replay` |
| `rss/evolve` | The self-evolution loop. `runner` is the agentic runner (slots, judgements, reflection), `sampling` is the record-search runner used by the CPU path and the ablations. | all of the above |
| `rss/baselines` | The comparison rows of the paper table: `rules` (the exact dispatching rules), `pdr` (the older PDR helper), `mcts`, `state_rl`. | `core` |
| `rss/report` | `report` writes the per-run report and the incremental line the console shows. | `replay` |
| `rss/cli` | `run_rss` is the argument surface. `rss/__main__.py` forwards to it. | `evolve` |

`import rss` must come before `import torch` in every entry point: `rss/__init__.py`
loads the interpreter's own `libstdc++.so.6` with `RTLD_GLOBAL` and then imports
`sqlite3`. Without it, torch binds that soname first and the later `import sqlite3`
fails with `CXXABI_1.3.15 not found`.

## The tools

`tools/` keeps only what the method is checked or reported with:

| Group | Files |
| --- | --- |
| Entry-adjacent checks | `check_plan_step`, `check_replay_backend`, `check_intention`, `check_no_index_decode`, `check_flexible`, `check_dynamic_replay`, `check_graph_feedback`, `check_agent_proposal`, `check_agent_proposal_v2` |
| Index diagnostics | `check_live_index`, `count_markings`, `index_size`, `reachable` |
| Baselines and table rows | `pdr_table`, `mcts_table`, `train_rl_state`, `optimum` |
| Instance construction | `make_lotsize_variants` |
| Repository hygiene | `audit_imports` (import closure and orphans), `restructure_r1` (the move that produced v0.5.0) |
| Fleet | `fleet_*.sh`, `rl_fleet.sh`, `rl_state_*.sh` |

Run the whole check set before any GPU work:

```bash
for t in check_plan_step check_replay_backend check_intention \
         check_no_index_decode check_flexible check_dynamic_replay \
         check_graph_feedback check_agent_proposal check_agent_proposal_v2; do
  python tools/$t.py > /dev/null && echo "$t OK" || echo "$t FAIL"
done
```

## How a run is wired

```mermaid
flowchart LR
    CLI["python -m rss"] --> EV["rss.evolve<br/>runner / sampling"]
    EV --> POL["rss.policy.llm<br/>or scripted"]
    EV --> DEC["rss.core.full_schedule<br/>decode"]
    EV --> EXE["rss.replay.exec<br/>execute + verify"]
    EV --> TRE["rss.replay.tree / observed_graph"]
    EV --> INT["rss.intention"]
    EV --> DIS["rss.distill<br/>SFT / GRPO"]
    EXE --> REP["rss.report"]
    DIS --> POL
```

A round does five things: sample slots from the current policy, execute and
verify each schedule against the environment, fold the verified routes into the
observed graph and the prefix tree, select the next prompt material from that
evidence (optionally through the intention posterior), and take one on-policy
gradient step over the accepted rows. The report is rebuilt from the run's
SQLite store, so every number in `report.md` traces back to a committed row.

## Known issues

- `check_live_index` reports one extra co-reachable marking on `ChenFig5_11`
  (49 vs 48). It is unreachable from the start, so the decoder never visits it;
  the check asserts containment for that reason.
- The archived Opt value of 417 for `Huang2012Fig1Revised_1111` is invalid:
  MCTS reached 372 and PPO reached 350. The historical search could stop when
  it generated a goal. Rerun `tools/main_table_classical.py` to obtain a
  certified value or a timeout for the current simulator and input files.
