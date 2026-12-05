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

The Petri-net simulator is a separate checkout, not a package on PyPI. This
repository expects it at `/home/kyle/PN_SPIRAL_ext/PN_SPIRAL`; point
`RSS_PN_ROOT` somewhere else and nothing else has to change:

```bash
export RSS_PN_ROOT=/path/to/PN_SPIRAL
```

A single 24 GB GPU is enough for the LLM path (Qwen3-4B-Instruct-2507 with a
LoRA delta, rank 16). The CPU path (`--no-model`) needs no model at all and is
what the regression checks use.

## Run

```bash
# one instance, CPU, no model: mechanics, replay and reporting only
python -m rss --instance Huang2012Fig1Revised_4444 --index-mode none \
    --no-model --rounds 2 --seed 999 --out runs/demo

# one instance from a trained adapter
python -m rss --instance Huang2012Fig1Revised_4444 --index-mode none \
    --init-ckpt runs/huang_sft/huang_base_4444.pt --rounds 48 --out runs/r01
```

`--index-mode` selects how the marking graph is compiled: `forward` enumerates
every reachable marking, `live` enumerates only the co-reachable set (one byte per
place, for instances too large to enumerate forwards), `none` compiles nothing.
`none` is what the published runs use: the decoder no longer needs the index, and
the shielding it provided was measured to reject zero proposals.

A run never writes weights unless asked, and never appends to an existing
directory. `report.md` inside the output directory is rebuilt from the run's
SQLite store, so every number it prints traces back to a committed row.

## Check

Run these before any GPU work; they need no model and no GPU.

```bash
for t in check_plan_step check_replay_backend check_intention \
         check_no_index_decode check_flexible check_dynamic_replay \
         check_graph_feedback check_agent_proposal check_agent_proposal_v2; do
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

## Reference numbers

On `Huang2012Fig1Revised_4444` (making-span; lower is better):

| Method | Makespan |
| --- | --- |
| DQN | 1195 |
| LPT | 1325 |
| PPO | 1432 |
| MCTS | 1907 |
| RSS, system adapter, 48 rounds | 2551 |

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
