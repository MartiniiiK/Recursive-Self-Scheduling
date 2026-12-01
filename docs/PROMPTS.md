# Prompt catalogue

Every prompt RSS sends is stored verbatim in the run database (`prompt` table, one row per
call, keyed by `kind`). This document reproduces each template, one real example per kind
taken from `results/Chen2011Big_11112/run02`, and the rule that decides what the program does
with the answer.

Seven calls per round, in this order:

| # | `kind` | Who answers | Answer type | Cost |
|---|---|---|---|---|
| 1 | `catalog` | model | one label | one screen, paginated over round ranges |
| 2 | `material` | model | up to 3 labels | one screen of ≤ 8 routes |
| 3 | `position` | model | one label (optional) | skipped if no material has shared states |
| 4 | `position_step` | model | one label (optional) | only after 3 |
| 5 | `thought` | model | 4 labelled lines | 90 words, frozen adapter off |
| 6 | `mode` | model × 16 | one label each | `GENERATE` / `COMPOSE` |
| 7 | `generate` / `pointer` | model × slots | a plan, or a sequence of menu choices | masked |

Design rules that hold for all of them:

* **Nothing is read that was not asked for.** Calls 1–4 exist so the model, not the program,
  decides which part of the archive enters the prompt.
* **The answer space is enumerated.** Calls 1–4 and 6–7 answer with a single label from a
  masked vocabulary; the model cannot answer with a free-form id that does not resolve.
* **No causal language is generated except in the judgement.** Everything else the model sees
  is a measured fact with its provenance; everything else it emits is either a label or a
  firing sequence.
* **The program never repairs an answer.** An unparseable judgement is retried once for
  *format* and then recorded as missing; a plan that does not replay is recorded as a failure.

---

## 1. `catalog` — which part of the library to open

The screen enumerates round ranges (round 0 alone, then blocks of eight), the number of routes
in each, and the cheapest makespan in each. The last option is the globally cheapest route.
Pagination adds `turn to the next page` cards; the range set always covers round zero, so a
late round can reach the beginning of the run.

**Template**

```
Instance {instance}: {T} transitions, {H} firings to finish.

# Recorded library through round {t-1}: {n} verified routes in {r} round ranges (page {p}/{q})
A) round 0 (bootstrap): {n0} routes, cheapest J={j0} at round 0
B) rounds 1-8: {n1} routes, cheapest J={j1} at round {r1}
...
Z) the cheapest route anywhere: round {rb} J={jb} ({origin})
[turn to the next page]

Choose which part of the recorded library to open.

Answer with one option label only.
```

**Real example (round 1)**

```
Instance Chen2011Big_11112: 38 transitions, 36 firings to finish.

# Recorded library through round 0: 2 verified routes in 1 round ranges (page 1/1)
A) round 0 (bootstrap): 2 routes, cheapest J=40 at round 0
B) the cheapest route anywhere: round 0 J=40 (bootstrap)

Choose which part of the recorded library to open.

Answer with one option label only.
```

**Handling.** The chosen label becomes a range; `turn` labels move the page and re-ask. The
choice is recorded in `rounds.jsonl → metrics.retrieval.reads[0]`.

---

## 2. `material` — which routes to read

Up to eight routes from the chosen range, cheapest first, each with its round, origin,
makespan and length. The model is asked for up to three labels; repeating a label means it
wants fewer.

**Template**

```
Instance {instance}: {T} transitions, {H} firings to finish.

# Routes recorded in {range} ({n} shown, cheapest first)
A) {route_id} round {r} {origin} J={J}, {H} firings
B) ...

Choose up to {k} materials to read. Write {k} labels; repeating a label means you want to
read fewer.

Answer with one option label only.
```

**Real example (round 2)**

```
# Routes recorded in rounds 1-8 (8 shown, cheapest first)
A) 1dd5836455d5420c round 1 compose J=40, 36 firings
B) 444df5f28df68281 round 4 generate J=43, 36 firings
C) 15737cd175403f22 round 1 compose J=46, 36 firings
D) 409815b72fb1a71e round 5 generate J=49, 36 firings
E) b9f4bbb63f8a5a4f round 5 generate J=52, 36 firings
F) 2337731d282ae3e3 round 4 generate J=53, 36 firings
G) 56f9ca8aad9f0558 round 1 generate J=55, 36 firings
H) 6bbe3818de8cd4af round 2 generate J=58, 36 firings
```

**Handling.** Distinct labels become materials `m1, m2, m3`. Each is then read from the
archive, which attaches the measured facts the judgement may cite: the executed order, the
plan the model originally wrote (when it differs), and the exact states it shares with other
routes.

---

## 3–4. `position` and `position_step` — one exact state, on request

This is the only call that answers a question about the archive that the model could not
already see. It is offered only when a chosen material passes through a state that another
recorded route also reached, and it is answered only for the position the model names.

**Templates**

```
# Positions you may read: {k} material(s) have states another recorded route also reached
A) skip this step
B) m1 route {route_id}: shared states at steps {k1, k2, ...}

Read the routes that reached one exact state, or skip.
```

```
# Cut points of m1 (route {route_id})
A) step 1
B) step 2
...

Choose the one position to read.
```

**Real examples**

```
# Positions you may read: 1 material(s) have states another recorded route also reached
A) skip this step
B) m1 route 0db5cdac3578616b: shared states at steps 2, 3
```

```
# Cut points of m1 (route fec3b45ecf7821c2)
A) step 1
B) step 2
C) step 3
D) step 4
E) step 5
F) step 6
```

**Answer injected into the judgement prompt** (when the model does not skip):

```
# Position read: route {r} at step {k} (state {short}), measured arrival {g}, remaining {R}
{n} recorded route(s) reached this exact state; {f} arrived earlier than this one.
- {r'} round {t'} step {k'}: arrival {g'}, remaining {R'}, J={J'}
...
```

The reply is a sorted list of measurements. It does **not** rank compositions, propose a
splice, or compute a shortest path.

---

## 5. `thought` — the round's judgement

One call, before any slot is sampled, shared by all sixteen slots. The model sees the library
size, the previous round's measurements, the materials it asked for, and the exact answer
format.

**Template**

```
Instance {instance}: {T} transitions, {H} firings to finish.

# What the library contains right now
{n} recorded routes through round {t-1}; cheapest so far {J}

# Previous round, measured
{p: round p: best of this round {J_p} ({draw}), new complete routes {n_new} (their best {J_new}),
 incumbent {J_prev} → {J_now}}
[records: {old}→{new} by {lane} in slot {s}]
[the judgement's observation ({obs}) was measurable: {value}]

# Materials you asked to read
m1) route {route_id} from round {r} ({origin}), replayed J={J}, {H} firings
   executed order: T.. T.. T.. …
   what the model wrote that round: T.. T.. T.. …
   measured cut points: step {k} state {short} arrival {g} remaining {R} shared by {c}
   other route(s); ...
m2) ...

# Answer format (write these four lines and nothing else)
EVIDENCE: <ids you used, from m1, m2; write none if you used none>
OBSERVE: <one measurable comparison, or none>
PLAN: <how the sixteen schedules of this round will use it>
FALSIFY: <what measurement this round would change your mind>
A measurable comparison names a material and a field, for example `m1 arrival step 34` or
`m2 j`. Keep the whole answer under 90 words and write the four lines in this order.
```

**Real example (round 21)** — note that a round-20 model reads a round-0 route, and that the
previous round's *measurement* (not a summary written by a model) is what it argues with:

```
# What the library contains right now
275 recorded routes through round 20; cheapest so far 40

# Previous round, measured
round 20: best of this round 46.0 (r20-generate-1), new complete routes 12 (their best 46.0),
incumbent 40.0 → 40.0
the judgement's observation (m2 arrival step 4 > m1 arrival step 3 despite same remaining
cost at step 4) was measurable: 3.0

# Materials you asked to read
m1) route 0db5cdac3578616b from round 0 (bootstrap), replayed J=40, 36 firings
   executed order: T16 T32 T0 T22 T10 T17 T5 T11 T12 T13 T33 T32 …
   what the model wrote that round: T16 T32 T0 T32 T22 T10 T17 T5 T11 T12 T13 T33 …
   measured cut points: step 1 state f7b46501 arrival 0 remaining 40 shared by 36 other
   route(s); step 2 state 2d2a5065 arrival 0 remaining 40 shared by 25 other route(s);
   step 3 state d029926f arrival 0 remaining 40 shared by 26 other route(s); step 4 state
   eb6fa608 arrival 0 remaining 40 shared by 8 other route(s)
```

**Real answer that round (and all sixteen slots) was conditioned on:**

```
EVIDENCE: m1
OBSERVE: m1 step 4 arrival 5 remaining 42 < m3 step 4 arrival 5 remaining 43
PLAN: Use m1’s step 4 state as a target for early arrival and low remaining cost; adjust
      scheduling to prioritize T32 and T16 early to match m1’s path
FALSIFY: If any schedule reaches step 4 with arrival 5 and remaining > 42, then m1’s path is
      not optimal and early T32/T16 prioritization fails
```

**Handling.** The parser searches each label anywhere in the answer (models sometimes wrap it
in prose or bold), keeps only cited ids that were actually shown, drops the rest into
`uncited`, and binds the observation to a measured number via the material's arrival vector:

| Observation text | Bound to |
|---|---|
| `m1 arrival step 34` | `g_{m1}(34)` |
| `m1 remaining step 34` | `J_{m1} - g_{m1}(34)` |
| `m2 j` / `m2 makespan` | `J_{m2}` |
| `m1 step 4` (no field named) | arrival at step 4 |
| anything else | `unverified: names no measured field` |

If `PLAN` is missing, the format is retried once; if it is still missing, the round is
recorded with `ok: false`, its raw text is kept, and the prompt for that round says
"No valid judgement was written this round". Nothing is invented.

**Who writes it.** The schedule adapter is fine-tuned on transition labels only, so with the
LoRA delta enabled any prose prompt is continued as a label sequence. The judgement is
therefore generated with the delta temporarily disabled, and the record says so
(`written_by: base_instruct(no_adapter)`). The text is the model's own; it is just not the
schedule head's.

---

## 6. `mode` — generate or compose, per slot

One prompt, sampled sixteen times (one label per slot).

```
# How to propose this round
A) GENERATE: write a complete firing order from the initial state.
B) COMPOSE: pick a meeting state, then name real recorded pieces left and right of it yourself.
Verified routes: {n}; meeting states between two of them: {m}.
Answer with one option label only.
```

If the archive contains no state shared by two routes, `COMPOSE` is masked out entirely and
the round records the reason (`no_junction_between_two_routes`).

---

## 7a. `generate` — a complete firing order

```
[evidence {evidence_id} / snapshot {snapshot} / through round {t-1}]
# This round's judgement ({thought_id}, shared by all slots)
I used: {evidence ids}
Judgement: {p_t}
Observation I am acting on: {o_t}
What would change it: {f_t}

# Recorded library through round {t-1}: ...        (the catalogue screen)
# Routes recorded in {range} ...                   (the material screen)
# What you read
m1) route ... (facts)
# Previous round, measured
...
# Transition labels
A=T0, B=T1, C=T2, …, Z=T25, a=T26, …, l=T37

Emit the complete firing sequence: one transition label per firing, exactly 36 labels, in the
order the transitions should fire.
```

The literal text above is the round-1 prompt stored by run02 (1 875 characters). The label
table maps one token to one transition, so the model's answer is a `H`-token string, decoded
under the enabled-set mask.

**Prompt budget.** When a prompt exceeds 2 600 tokens, whole evidence sections are dropped —
never the tail. The rule is: keep the first block, the judgement, the label table and the emit
instruction; drop the middle sections until the budget is met. The acceptance suite asserts
that the emit instruction survives, so a prompt can never end mid-evidence with no instruction.

---

## 7b. `pointer` — choose a piece of a recorded schedule

Composition is a sequence of small menus, each one screen of eight cards:

| Stage | Question | Cards |
|---|---|---|
| `junction` | "Choose the meeting state where the two sides of your route will meet." | exact states shared by ≥ 2 routes, with arrival/remaining ranges |
| `method` | "How do you want to build this schedule?" | prefix-first / suffix-first / multi-piece |
| `side` | "Choose the complete left (right) side." | real prefixes/suffixes from the junction |
| `interval` | "Choose which stretch to fill next." | stretches that actually contain recorded pieces |
| `piece` | "Choose one recorded piece." | real segments starting at the exact state |

Every card is a real, verified object; the number of options equals the number of legal
continuations at that state. When a candidate would close the route onto an execution that is
already archived, it is removed **before pagination** and the menu says why:

```
(1 further right side(s) were left out: their complete firing order is already recorded)
```

**Real example (round 1, junction stage)**

```
# Composition
meeting state None at step None; filled so far: nothing yet

Current choice stage: junction; partial left interval [0,None), right cursor None (multi-piece
mode only).

Choose the meeting state where the two sides of your route will meet.

A) d029926f step 3: 2 routes, arrival 0..0, remaining 40..46, 2 distinct next actions, newest
   round 0
B) 2d2a5065 step 2: 2 routes, arrival 0..0, remaining 40..46, 1 distinct next actions, newest
   round 0

Answer with one option label only.
```

---

## Anti-patterns (things these prompts deliberately do not do)

| Not done | Why |
|---|---|
| Inject the program's best prefix at the top of every prompt | it makes the judgement a re-ranking of the program's suggestion and hides early material |
| Ask the model to "summarise the round" | unverifiable causal prose; the recap is measurements, produced by the program |
| Offer a menu entry with no measured object behind it | a slot then spends its budget to discover the entry was empty |
| Accept an id the program cannot resolve | silently turns a hallucination into evidence |
| Repair an illegal plan in the decoder | an unverified "improvement" is worse than a failure |
| Let the model write the reward or the makespan | the only source of `J` is the simulator |
