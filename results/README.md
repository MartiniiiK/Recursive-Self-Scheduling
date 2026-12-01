# Archived runs

Two single-seed runs of the method described in the top-level [`README.md`](../README.md), on
the instance `Chen2011Big_11112`. They are shipped because every number in the reports can be
recomputed from them without a GPU and without a model.

| Run | Seed | `B0` | Final | Records (round) | Archive optimum `Z_T` | Gap | Weight files | Wall clock |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| [`run01`](Chen2011Big_11112/run01) | 71408 | 43 | **38** | 43→40 (round 11), 40→38 (round 24) | 38 | **0** | 0 | 1517 s |
| [`run02`](Chen2011Big_11112/run02) | 61386 | 40 | **39** | 40→39 (round 35) | 39 | **0** | 0 | 1500 s |

Read this table as follows.

* **`B0`** is not a parameter. Round zero samples 384 schedules with the starting policy,
  verifies them, keeps the best 48, and registers the best verified execution as the witness the
  loop must beat. Because that pool is re-drawn per seed, `B0` varies between runs (40–45 across
  ours). The column that matters for "did the loop work" is `B0 → final`, not `final`.
* **Gap = 0** means the delivered schedule is as short as any legal splice of the run's own
  archive. In other words the loop extracted the whole recombination potential of what it
  produced, and the interesting remaining question is why the archive stopped improving.
* Both runs wrote **zero weight files**. The starting adapter is identified by sha256 in
  `bootstrap.json`; nothing else was persisted.

## Did the archive ever lead the model?

`tools/graph_gain.py` recomputes, for every round, the exact optimum over the archive *as it
stood at that round*, and compares it with the shortest single execution produced by then. The
difference is the part of the archive's potential that no single proposal had realised yet.

| Run | Rounds where the archive was strictly better | Largest lead | Archive reached its final value | The model reached it |
|---|---:|---:|---:|---:|
| `run01` | 8 of 48 | 2 | round 21 | round 24 |
| `run02` | 0 of 48 | 0 | round 35 | round 35 |

In `run01` the archive could already support a makespan of 38 at round 21, but the model only
delivered one at round 24: the material existed three rounds before the proposal did. That is
the gap the judgement is supposed to close, and in this run it closed with a three-round delay.
In `run02` the archive never led: the model's best draw was always the archive's best as well.

This measurement is offline by construction (it runs after the final round and is never read by
the loop), and it is the closest thing in the repository to a direct probe of "is the loop
extracting what it already knows?".

## What each run directory contains

| File | Contents |
|---|---|
| `report.md` | round table, per-round judgement table, record chain with plan vs. execution, one composition chain, per-block training table, offline comparison, figure |
| `rounds.jsonl` | per round: metrics, `thought` (judgement + whether its observation was checkable), `recap` (facts only), `retrieval` (materials read, position query, prompt hashes, timings) |
| `proposals.jsonl` | per slot: mode, plan, actual execution, replay status, `J`, training eligibility, group |
| `record.sqlite.gz` | the full record, gzipped: `draw`, `proposal_decision` (per-stage menu choices and `thought_id`), `route`, `record`, `block`, `prompt` (verbatim prompts by kind), `round` |
| `best_trace.json` | the delivered schedule: transition sequence, per-step durations, provenance |
| `offline_observed_best_by_round.jsonl` | agent best vs. archive optimum, computed **after** the run |
| `record_config.json` | the exact configuration, including `protocol`, `seed`, `kl_coef`, budgets |
| `seed.json`, `bootstrap.json`, `init_witness.json` | seed provenance, round-zero pool statistics and the registered witness |
| `makespan_by_round.png` | the figure used in the report |
| `run.log` | the console transcript of the run |

## A note on the report headers

`report.md` is the artefact as the run produced it, so its first line still carries the
internal protocol identifier (`agent_proposal/v2.2`). That identifier is the historical name of
this method; everything user-facing — this README, the top-level documentation, the report title
of any *new* run — says **RSS**. See Appendix C of the top-level `README.md`.

## Verifying a run

```bash
# 1. archive optimum computed independently from the committed draws
python tools/graph_gain.py results/Chen2011Big_11112/run01

# 2. the delivered schedule, replayed from the initial marking
python - <<'PY'
import json
from lab.full_schedule import Net, build_index, decode
net = Net.read("Chen2011Big_11112")
best = json.load(open("results/Chen2011Big_11112/run01/best_trace.json"))
dec = decode(net, best["actions"], build_index(net))
print("recorded", best["J"], "replayed", dec.J)     # must agree
PY
```

To read the database:

```bash
gzip -dc results/Chen2011Big_11112/run01/record.sqlite.gz > /tmp/run01.sqlite
sqlite3 /tmp/run01.sqlite "select round_id, old_J, new_J, source from record order by seq"
sqlite3 /tmp/run01.sqlite "select round_id, slot, mode, thought_id from proposal_decision limit 5"
```

## What these two runs do not show

Two seeds are an existence demonstration, not an effect size: `B0` alone moves by five units
across seeds, which is the same order as the improvement measured. The repository ships no
best-of-`N` baseline at matched compute. Any quantitative claim needs paired seeds with a fixed
round-zero witness, and that experiment has not been run.
