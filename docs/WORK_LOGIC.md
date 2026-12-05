# RSS working logic (as implemented, 2026-12-05)

This document mirrors the code. Entry point: `tools/run_rss.py`.

## 1. Static compile — `lab/full_schedule.py::Net.read`

From the instance files (`<name>_init.txt`, `<name>_matrix.txt`) it builds the
incidence matrices and classifies places into job places and resource places
(a place is a resource exactly when its start and goal token counts are equal and
non-zero).

It then assigns a **level** to every job place:

- fixed-route net: exactly one depth per place; `H` firings finish a schedule;
- flexible-route net (a job may reach its completion place by more than one
  route): a place can sit at several depths. `_levels` records the full depth
  set, uses the minimum as `level`, and sets `net.flexible`.

Derived quantities:

| field | meaning |
| --- | --- |
| `H` | firings of a complete schedule on the shortest route |
| `H_max` | firings on the longest route |
| `H_bound` | `H_max` if flexible else `H`; used for every token budget and step cap |
| `levels` | place -> tuple of reachable depths |
| `flexible` | whether any job has alternative routes |

## 2. Shield index (optional) — `build_index` / `build_live_index` / none

The decoder can be given a precomputed set of live markings, but it does not
need one:

- `--index-mode forward` — enumerate markings from the start, keep edges and the
  live set. Cost is proportional to the whole reachable graph.
- `--index-mode live` — enumerate backwards from the goal, keep only the live
  set packed one byte per place.
- `--index-mode none` — compile nothing. `decode` follows the plan on the
  simulator; correctness comes from replay verification.

Measurements that justify `none` as the default choice for large instances:

- every instance that can be enumerated has zero dead markings, i.e. the live
  set equals the reachable set;
- 3,161 recorded plans decode identically with and without the index
  (`tools/check_no_index_decode.py`);
- 16,459 proposals across 21 runs all completed; no deadlock ever occurred.

## 3. Prompt and job-flow mask

Generation is autoregressive over transition labels. The mask projects the
incidence matrices onto job places and allows a transition when its job
pre-place is marked (`abstract_enabled` / `abstract_fire`). Resources are not
resolved during generation; they are resolved at execution.

Prompt wording:

- fixed-route net: "exactly {H} labels";
- flexible-route net: "between {H} and {H_bound} labels according to the route
  you choose for each job".

The token budget passed to the policy is `H_bound` in both cases (equal to `H`
on fixed-route nets). Generation stops early when the job-flow abstract marking
reaches the goal, so a flexible plan may be shorter than the budget.

## 4. Deterministic decode — `lab/full_schedule.py::decode`

`P_rem` is the remaining ordered list of unconsumed proposed labels. At each
state the decoder fires the enabled transition whose first remaining occurrence
in `P_rem` is earliest, ties broken by transition id. A firing of a label that is
absent from `P_rem` is an **insertion**; it keeps the trajectory inspectable but
marks the plan inadmissible. Step cap is `4 * H_bound`.

## 5. Verification

The actual firing sequence is replayed from the initial marking. Enabling,
successor markings, clocks, time increments, goal attainment and the recomputed
makespan must all match. Only verified completions enter the trajectory tree;
this replay is the sole source of correctness for reported makespans.

## 6. Admissibility and self-distillation

A plan is eligible when it completed, used no inserted transition
(`repairs == 0`) and reproduced its makespan on re-execution. Eligible plans are
deduplicated on the realised firing order, kept by fewest insertions then
smallest makespan, ranked by makespan, and a fraction of the distinct orders is
retained (`--bootstrap-fraction`, default 0.5; 1.0 keeps all) up to
`--bootstrap-keep`. The supervision target is the order the model **proposed**,
not the reordered execution.

In-run bootstrap: sample `--bootstrap-pool` plans, select as above, fine-tune
`--bootstrap-epochs` epochs, optionally write the adapter with
`--save-bootstrap`.

## 7. Evolution loop

Every 8 rounds one on-policy gradient step is taken on the plan tokens with a
post-step forward-KL gate (`--target-kl`), the trajectory tree supplies reusable
prefixes/suffixes, and the intention module (`lab/intention.py`) supplies
resource-order relations and a Beta posterior over them.

## 8. Per-system adapter (mandated protocol)

A system is evaluated only after it has its own starting adapter, produced by
self-distillation from **zero LoRA**:

1. chain every instance of the system (`--rounds 1` is enough for the adapter
   stage, or run full rounds for a stronger adapter), each step saving the
   adapter with `--save-bootstrap` and feeding it to the next instance;
2. the first instance passes no `--init-ckpt`;
3. reusing another system's adapter is not allowed.

The adapter is initialisation only. Only the final incumbent of the subsequent
48 self-evolution rounds is comparable with baselines.
