# Recursive Self-Scheduling (RSS)

**A language-model agent that improves its own scheduling proposals by reading its own verified
history.**

RSS is a self-evolution loop for combinatorial scheduling. Every round, a local
instruction-tuned model reads a *catalogue* of its own previously verified schedules, writes a
short **judgement** about what to try next, and then fills sixteen proposal slots with complete
schedules — either written from the initial state, or assembled out of recorded pieces of
earlier schedules. Every proposal is executed on a timed Petri-net simulator and replayed
independently; only proposals whose replay is bit-exact are allowed into the archive, the
delivery ledger, or the training set. Every eight rounds the model is updated with a
plan-level GRPO step that is anchored to a frozen copy of itself.

The method is called *recursive* for a precise reason: the artefact that improves is the same
artefact that proposes. The archive is built from the model's own output, the judgement is
written from the archive, the proposals are conditioned on the judgement, and the gradient is
computed on the proposals. Nothing in the loop injects a schedule the model did not produce.

---

## 0. Status

| | |
|---|---|
| Instance | `Chen2011Big_11112` (38 transitions, `H = 36` firings, 80 276 reachable markings) |
| Budget | 48 rounds × 16 proposal slots, one GRPO block every 8 rounds, 6 blocks total |
| Policy | Qwen3-4B-Instruct-2507 + LoRA (r = 16, α = 32), 252 adapted modules |
| Runs shipped | `results/Chen2011Big_11112/run01`, `run02` (single seed each, seeds 71408 / 61386) |
| Delivered makespan | 43 → **38** (run01), 40 → **39** (run02) |
| Achieved vs. archive optimum | **0** in both runs (the loop extracted everything the archive admits) |
| Weight files written | **0** in both runs |
| Compute | one RTX 4090 (24 GB); ≈ 25 min per run |

This repository is research code, not a product. The two runs above are the evidence we ship;
the CPU acceptance suite (8 groups) is the correctness argument. See
[§11](#11-experiments) for what these numbers do and do not establish.

---

## Contents

1. [Why recursive self-scheduling](#1-why-recursive-self-scheduling)
2. [Setting, in one page](#2-setting-in-one-page)
3. [One round, end to end](#3-one-round-end-to-end)
4. [Memory and retrieval](#4-memory-and-retrieval)
5. [The round-level judgement](#5-the-round-level-judgement)
6. [Two proposal channels](#6-two-proposal-channels)
7. [Settlement, novelty, recap](#7-settlement-novelty-recap)
8. [Learning from the loop](#8-learning-from-the-loop)
9. [What the design guarantees](#9-what-the-design-guarantees)
10. [Prompting](#10-prompting)
11. [Experiments](#11-experiments)
12. [Design log: what we tried and dropped](#12-design-log-what-we-tried-and-dropped)
13. [Reproducing](#13-reproducing)
14. [Repository map and artefacts](#14-repository-map-and-artefacts)
15. [Limitations and open problems](#15-limitations-and-open-problems)
- [Appendix A. Notation](#appendix-a-notation)
- [Appendix B. CPU acceptance tests](#appendix-b-cpu-acceptance-tests)

---

## 1. Why recursive self-scheduling

Sampling a schedule from a language model and keeping the best of `N` is a search, not a
learning loop. It has three structural gaps, and RSS is organised around closing them.

**(i) The search has no memory of *why* something worked.** A best-of-`N` loop remembers a
number. It cannot say which earlier proposal taught it what, so an experience from round 3
cannot influence round 40, and a lucky sample in round 12 is indistinguishable from a
systematic insight.

**(ii) Recombination is not improvement.** Splitting recorded schedules at a shared state and
gluing two halves produces, by construction, only orders whose *material* already existed. It
is a powerful extractor of the archive's frontier and a weak creator of new information.

**(iii) Unverified improvement is not improvement.** Any loop that trusts a model's claim of
a better schedule, or a decoder that silently repairs an illegal order, will report progress
that does not replay. The ledger must be fed only by executions, never by plans.

RSS closes (i) with a **round-level judgement** written from an explicitly retrieved slice of
the archive, and with a *recap* that reports only measured facts. It closes (ii) by treating
composition and generation as two channels of one settlement, with composition's ceiling made
explicit and measured. It closes (iii) by replaying every proposal from the initial marking
with an independent executor before any bookkeeping touches it.

The non-obvious consequence, and the reason the design is worth describing carefully: **the
reward signal can only come from the channel that creates information.** Composition produces
no trainable tokens, so all learning flows through generation; composition is an amplifier
whose ceiling is a property of the archive. Measured on the shipped runs, that ceiling is
reached — the loop ends with a gap of zero between the delivered schedule and the best order
that any legal splice of the archive can produce.

---

## 2. Setting, in one page

A timed Petri net with places `P`, transitions `T`, weights `W`, place latencies `τ`, marking
`M` and resource clocks `R`. A **schedule** is a firing sequence

$$
s = (t_1, \dots, t_H), \qquad
M_k = \delta(M_{k-1}, t_k), \qquad
t_k \in \mathrm{En}(M_{k-1}),
$$

that is legal at every step and ends in the goal marking. Its **makespan** is the completion
clock, and the objective is to minimise it:

$$
J(s) = \max_{p \in P} R_H(p),
\qquad
s^{\ast} = \arg\min_{s \in \mathcal{S}} J(s).
$$

For learning we use the bounded utility

$$
u(s) = -\frac{J(s)}{\sigma}, \qquad \sigma = \sum_{p \in P} \tau(p),
$$

which is a monotone rescaling of `-J`; it exists only so that advantages have a
comparable magnitude across instances and across rounds.

Two facts about this setting drive the whole design.

* **The feasible set is finite.** `|S|` is enormous but finite, so "strictly improving
  records" can happen only finitely often and the delivered makespan is monotone. This is what
  makes the loop's stopping behaviour meaningful ([Prop. 1](#9-what-the-design-guarantees)).
* **Exact state matters, not just marking.** Two schedules can reach the same marking with
  different resource clocks. Only a state `(M, R)` that matches *exactly* permits a legal
  splice, because the downstream timing of the second half depends on the clocks it inherits.
  Composition in RSS is therefore defined on `(M, R)`, which makes the splice set much smaller
  than a marking-level formulation suggests — an empirical fact that shapes
  [§6](#6-two-proposal-channels).

The rest of the repository (`env/`, `lab/full_schedule.py`) implements this simulator, a
grammar-masked decoder, and an independent replay executor. We treat them as infrastructure
and do not elaborate further.

---

## 3. One round, end to end

```mermaid
flowchart LR
    A[freeze snapshot<br/>rounds 0..t-1] --> B[catalogue:<br/>round ranges]
    B --> C[agent picks up to 3<br/>materials + optional<br/>position read]
    C --> D[judgement g_t<br/>EVIDENCE / OBSERVE /<br/>PLAN / FALSIFY]
    D --> E[16 slots:<br/>GENERATE or COMPOSE]
    E --> F[execute + independent replay]
    F --> G[settle in slot order:<br/>records, novelty, duplicates]
    G --> H[recap: facts only]
    H --> A
    G --> I{every 8 rounds}
    I --> J[plan-token GRPO<br/>+ frozen anchor]
    J --> A
```

Formally, let `A_t` be the archive after round `t`, `θ_t` the policy, and `g_t` the round's
judgement. A round is a map

$$
(A_{t-1}, \theta_t) \quad \longmapsto\quad  (A_t, g_t, r_t),
$$

where `r_t` is the record set of the round. The map has seven stages, each with a single
responsibility.

| Stage | Who acts | What is decided | What may *not* happen here |
|---|---|---|---|
| 1. Snapshot | program | the archive is frozen at rounds `0 … t-1` | no route from round `t` can appear |
| 2. Catalogue & read | model | which round ranges and which materials to open | nothing is read that was not asked for |
| 3. Judgement | model | four labelled lines, shared by all slots | the program never writes or repairs the judgement |
| 4. Proposals | model | per slot: `GENERATE` or `COMPOSE`, then the content | the decoder never reorders or repairs a plan |
| 5. Execution | simulator | `J`, exact states, clocks | a failed replay is never counted as a proposal |
| 6. Settlement | program | records, novelty, duplicates, in slot order | the incumbent never increases |
| 7. Learning | program + gradient | one GRPO block every 8 rounds | `COMPOSE` rows never enter the loss |

Two invariants are worth stating because they are enforced in code, not merely intended:

* **The group is fixed before any makespan is known.** Slots are segmented into comparison
  groups by their *conditions* (round, group id, policy version, temperature); a group with a
  failure or a missing terminal label is marked untrainable and is never re-cut with the
  survivors.
* **The ledger is fed only by executions.** `lab/exec.py` replays the emitted action sequence
  from the initial marking and reports disagreements; a proposal whose replay fails is
  recorded as a failure, not as a schedule.

---

## 4. Memory and retrieval

### 4.1 The archive

The archive is the set of *distinct* verified executions:

$$
\mathcal{A}_t = \left\lbrace  s \quad :\quad  \text{replayed exactly from } M_0,\quad  J(s)\ \text{measured},\quad 
\text{committed in a round} \le t \right \rbrace,
$$

indexed by the content identity

$$
c(s) = H(\text{instance}, a_{1:H}),
$$

where `H` is a cryptographic hash of the fired transition sequence. Identity is on the
*execution*, not on the draw: two slots may propose the same order, and a composed order may
coincide with a generated one; the archive stores it once. Every archived route also keeps the
plan the model actually wrote, its per-step clocks, and the pieces it was assembled from, so
provenance survives.

### 4.2 Why the catalogue is bucketed by round range

An early, unremarkable route is exactly the kind of evidence a later round needs, and it is
exactly what a recency-ordered prompt throws away. The catalogue therefore enumerates
**round ranges**, and round 0 is always its own range:

$$
\mathrm{Cat}(\mathcal{A}_t) = \left\lbrace  (\ell_b, h_b, |\mathcal{A}_t^{(b)}|, \min J):\quad 
b = 0 \quad \text{or}\quad  \ell_b = 8(b-1)+1 \right \rbrace,
$$

so that the reachable set of rounds grows linearly with the horizon rather than being clipped
to a window of size `K`. With 48 rounds there are 7 ranges and one screen shows them all; for
longer horizons the same screen paginates, so the property is "reachable in at most
`⌈R/8⌉` pages", not "reachable in one page".

The model then picks up to three *materials* — one concrete route each — from the chosen
range, and may spend one extra choice to ask a **position query**: *"does anyone else reach
exactly this state at this step, and how fast?"*. That last query is the only place where the
program answers a question about the archive that the model did not already see, and it is
issued on an index the model itself chose:

$$
\mathrm{Pos}(r, k) = \left\lbrace  (r', k', g_{r'}(k'), J(r')) \quad :\quad  \Sigma_{r'}(k') =
\Sigma_r(k) \right \rbrace,
$$

with `Σ_r(k) = (M, R)` the exact state after `k` firings of route `r`, and `g` the measured
clock. The reply is a list of measurements, sorted by clock; it does not propose a splice and
it does not rank compositions. The choice of what to do with the fact stays with the model.

### 4.3 What retrieval deliberately does not do

* No shortest-path computation runs online. The observed-graph optimum is an **offline**
  measurement produced after the run, in `tools/graph_gain.py` and
  `lab/observed_graph.py::solve`; it is never read by the loop.
* No automatic "best prefix" is pinned into the prompt. A previous version injected the
  fastest prefix it could find at every round for the rest of the run; that crowds out
  whatever the model wanted to look at, and it silently converts the judgement into a
  re-ranking of the program's own suggestion.
* No per-round sweep over the archive. Reads are on demand, at most three materials plus one
  position query, so the cost of a round does not grow with `|A_t|`.

---

## 5. The round-level judgement

### 5.1 Definition

The judgement is one short text per round, written **before any slot is sampled** and shared by
all sixteen slots:

$$
g_t \quad \sim\quad  \pi_\theta\left(\cdot \mid \mathrm{Cat}(\mathcal{A}_{t-1}),
\lbrace m_i \rbrace_{i \le 3}, \rho_{t-1}\right),
\qquad
g_t = (E_t, o_t, p_t, f_t),
$$

with four fields: the evidence ids it used `E_t`, one measurable observation `o_t`, the plan
`p_t` for this round's batch, and the falsifier `f_t` — what measurement would change its mind.
Every slot's prompt is then conditioned on the same `g_t`.

The falsifier is not decoration. It gives the recap something to check, and it makes the
judgement falsifiable in the ordinary scientific sense: a statement that no measurement could
contradict is not a judgement about the system.

### 5.2 Validation, and what happens when it fails

The program checks only what it can check:

* the cited ids must be among the materials actually shown (an id that does not resolve is
  dropped and recorded as `uncited`, never silently accepted);
* the four fields must parse;
* the observation, if it names a material and a field, is resolved to a *measured* number
  (arrival at a step, remaining time, makespan); anything else is stored as
  `unverified: names no measured field`.

If the answer is unusable, the program retries the format **once** and then records the round
as having no valid judgement — `ok: false`, with the raw text — and continues. It does not
invent a judgement, and it does not quietly drop the round. In the shipped runs, 48/48
(run02) and 41/48 (run01) rounds produced a valid judgement; the failures are visible in
`rounds.jsonl` and in `report.md`.

### 5.3 Why the judgement is not trained

`g_t` is context, not an action: it carries no terminal label, no makespan and no per-token
old probability, so it cannot enter a GRPO ratio without inventing one. It is therefore
excluded from every gradient. What the loop *learns* is the conditional distribution of
schedules under the judgements it writes — i.e. the judgement steers the proposal distribution
in-context, and the proposal distribution is what the gradient changes.

One implementation note, because it surprised us and will surprise a reader who tries to
reproduce it: the schedule adapter is fine-tuned on transition-label tokens only, and with it
enabled every prompt — including a prose prompt — is continued as a label sequence. Free-text
judgements are therefore written with the LoRA delta temporarily disabled
(`StepLoRAPolicy.base_text_mode()`), and the record says so (`written_by:
base_instruct(no_adapter)`). The judgement is still the model's own text; it is just not the
schedule head's text.

---

## 6. Two proposal channels

### 6.1 Generation

A generation slot emits one schedule token per firing, decoded under a hard grammar mask:

$$
\log \pi_\theta(s \mid g_t) = \sum_{k=1}^{H} \log \pi_\theta\left(a_k \mid a_{<k}, g_t\right),
\qquad a_k \in \mathrm{En}(M_{k-1}).
$$

The mask is a single-label vocabulary (`A…Z, a…l` for 38 transitions); the decoder fires the
chosen transition and recomputes the enabled set. The plan the model wrote is kept verbatim
next to the execution, because the two differ whenever the mask forces a different firing
order — a fact the report exposes rather than hides.

### 6.2 Composition, and its algebra

A composition slot names pieces of archived routes. With pieces `(r_j, ℓ_j, h_j)` sorted by
position, the assembly is legal iff

$$
\ell_1 = 0, \qquad h_m = H, \qquad \ell_{j+1} = h_j,
\qquad \Sigma_{r_j}(h_j) = \Sigma_{r_{j+1}}(\ell_{j+1}),
$$

where the last condition is **exact state equality**, including clocks. The expander
(`lab/composition.py::expand_segments`) refuses anything else; it never reorders, never
repairs, and never joins on a marking match alone.

Because a legal assembly is fully determined by the pieces, its identity is known *before* it
is executed:

$$
c\left(\textstyle\sum_j r_j[\ell_j{:}h_j]\right)
= H\left(\text{instance}, a_1, \dots, a_H\right).
$$

That is what makes pre-submission de-duplication possible. When the model is about to choose
the *last* piece, every candidate is expanded and its identity computed; candidates whose
assembly is already in `A_{t-1}` are removed from the menu **before pagination**, so a page
full of duplicates cannot hide a fresh option behind it:

$$
\mathrm{Offer}_{t}(P) = \left\lbrace  x \in \mathrm{Cands} \quad :\quad  c(P \oplus x) \notin
\lbrace c(s) : s \in \mathcal{A}_{t-1} \rbrace \right \rbrace.
$$

If every ending of the chosen first side is a duplicate, the slot is told why and gets its
choice back *inside the same budget* — it may pick another prefix or another meeting state.
The number of such backtracks and the number of filtered candidates are reported per round.

Partial pieces are never filtered: reusing a prefix or a suffix is the whole point of the
archive. Only a *complete* concatenation that reproduces a recorded execution is redundant.

### 6.3 Why the two channels are not symmetric

| | `GENERATE` | `COMPOSE` |
|---|---|---|
| Model output | `H` schedule tokens | a sequence of `(route, ℓ, h)` pointers |
| Old per-token probability | defined | **undefined** |
| Enters the GRPO loss | yes (`plan_tokens`) | **no** (`segment_refs`) |
| Can create material not in `A_{t-1}` | yes | **no** |
| Ceiling | `min J` over new executions | the archive's splice optimum `Z_{t-1}` |

The last two rows are the design's central asymmetry. Composition is a *consumer* of the
archive and an *amplifier* of its frontier; generation is the only *producer*. A loop that
spends proposal budget on composition without keeping generation sharp is optimising the
extractor while starving the source — which is exactly the failure mode we measured and fixed
in [§12](#12-design-log-what-we-tried-and-dropped).

---

## 7. Settlement, novelty, recap

### 7.1 Slot order, strict improvement

All sixteen proposals of a round are produced first, then settled in **slot order**, so the
outcome cannot depend on which channel happened to run first:

$$
J_t^{\ast} = J_{t-1}^{\ast}, \qquad
\text{for } i = 1..16:\quad  \text{if } J_{t,i} < J_t^{\ast} \text{ then record } i, \quad 
J_t^{\ast} \leftarrow J_{t,i}.
$$

A record stores the predecessor explicitly (`old_J`, `new_J`, source lane, slot, draw id), and
the report reconstructs the chain from committed rounds rather than from a field that could
have been overwritten.

### 7.2 Novelty accounting

Three different things are counted separately, because conflating them is how a loop reports
progress it did not make:

* **history duplicate** — the execution is already in `A_{t-1}` (identity, not makespan: two
  different orders with the same `J` are distinct);
* **same-round duplicate** — two slots produced the same new execution in this round; the first
  in slot order is the discovery, the rest are duplicates;
* **new complete route** — first appearance, `c(s) ∉ A_{t-1}`.

Reusing a route is neither a discovery nor a failure: it is labelled `reuse` and can still be
the delivered schedule, but it never counts as this round's finding.

### 7.3 The recap

The recap is written by the program, not by the model, and contains only measurements:

$$
\rho_t = \left(\min_i J_{t,i},\quad  \mathrm{count}\lbrace \text{new routes} \rbrace,\quad  \min\lbrace J : \text{new} \rbrace,\quad 
J_{t-1}^{\ast} \to J_t^{\ast},\quad  \text{records},\quad  \text{observation status}\right).
$$

It is shown to the next round as context, and it is what the next judgement argues with. No
second model call is made at round end: a model asked to "summarise the round" will produce
causal language the loop cannot verify, which is precisely the sort of unverified claim
[§1](#1-why-recursive-self-scheduling) rules out.

---

## 8. Learning from the loop

### 8.1 Eligibility

A draw is trainable iff `training_protocol = plan_tokens`, i.e. it is a complete generated
schedule with a measured makespan and a recorded behaviour log-probability. This is a filter
on an explicit field, not on a lane name, not on the makespan, and not on the presence of
actions.

### 8.2 Groups are fixed before the reward is known

Slots are segmented by condition,

$$
g = (\text{round},\ \text{group id},\ \text{policy version},\ \text{temperature}),
$$

so two proposals that answered different prompts, or one that saw a later policy, never share
a baseline. A group with a failure or a missing terminal label is untrainable as a whole; it is
never re-cut with its survivors and no extra draw is requested to fill it. This removes the
selection effect that makes naive group baselines optimistic.

### 8.3 Advantage

For a group with utilities `u_1 … u_n`, let

$$
B_i = u_i - \frac{1}{n-1}\sum_{j \ne i} u_j,
\qquad
T_i = 4 \cdot \mathbb{E}_{S \subset [n]\setminus\lbrace i \rbrace, |S| = 3}
\left[\max\left(0,\quad  u_i - \max_{j \in S} u_j\right)\right],
$$

$$
A_i = B_i \quad \text{for } n \le 3,
\qquad\qquad
A_i = \tfrac{1}{2}\left(B_i + T_i\right) \quad \text{for } n \ge 4 .
$$

`B_i` is the leave-one-out mean baseline; `T_i` is a positive-part term that rewards beating
the best of a random triple of peers, scaled so that its weight does not depend on how many
slots the model happened to spend on generation in that round. Both terms are invariant to
adding a constant to all utilities and equivariant to permutation
([Prop. 3](#9-what-the-design-guarantees)), which matters because utilities are negative and
their absolute level shifts with `σ`.

### 8.4 Clipped objective and the frozen anchor

With `ℓ_i` the plan log-probability under the live policy, `ℓ_i^{beh}` the value recorded when
the plan was sampled, and `ε = 0.2`:

$$
\rho_i = \exp\left(\ell_i - \ell_i^{beh}\right),
\qquad
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \min\left(\rho_i A_i,\quad 
\mathrm{clip}(\rho_i, 1-\varepsilon, 1+\varepsilon) A_i\right) +
\beta \widehat{\mathrm{KL}} .
$$

The denominator `ρ_i` is recomputed from the same forward pass that produces the gradient, so
`ρ = 1` at the first chunk by construction; `clip_frac = 0` is therefore *not* evidence that
the policy is frozen, and the code says so in `stats["ratio_note"]`.

The anchor is a **frozen copy** of the adapter the run started from — not the live policy with
`requires_grad=False`, which is value-zero and gradient-equals-entropy, and not a copy that is
re-snapshotted per block. The distinction is not academic: an earlier build silently fell back
to scoring the live policy, so `KL ≡ 0` for six blocks while the report claimed an anchor was
active.

### 8.5 The KL estimator

With `d_i = ℓ_i - ℓ_i^{ref}` and `ρ_i = p_θ(a)/p_{beh}(a)`, RSS uses the sampling-corrected
estimator on the plan-level log-probabilities:

$$
\widehat{\mathrm{KL}} = \frac{1}{|K|}\sum_{i \in K} \rho_i
\left(e^{-d_i} - 1 + d_i\right).
$$

It is unbiased for `KL(p_θ ‖ q_ref)`, because for any `a`

$$
\mathbb{E}_{a \sim p_{beh}}\left[\frac{p_\theta(a)}{p_{beh}(a)}
\left(\frac{q(a)}{p_\theta(a)} - 1 + \log\frac{p_\theta(a)}{q(a)}\right)\right]
= \sum_a q(a) - \sum_a p_\theta(a) + \mathrm{KL}(p_\theta ‖ q)
= \mathrm{KL}(p_\theta ‖ q),
$$

using `Σ_a q = Σ_a p_θ = 1`. The `ρ` factor is what makes a behaviour sample usable; without it
the estimator would be biased by the mismatch between the sampling distribution and the `p_θ`
inside the bracket. `|K|` is capped by a row budget drawn from a recorded seed, so the estimate
is reproducible.

Two honest caveats, both visible in the shipped runs. First, `e^{-d}` grows exponentially when
the reference assigns much less mass than the live policy, so the estimator has heavy tails;
the per-plan values reach tens of nats/plan. Second, `β` multiplies a *per-plan* quantity, so
with `β = 0.02` and `KL ≈ 20` the anchor term is an order of magnitude larger than the policy
term (which is ≈ 0.02). This is a real open issue, not a tuning detail; see
[§15](#15-limitations-and-open-problems).

### 8.6 The audit gate

Before an update is applied, every sampled plan is re-scored with the live policy and compared
to the behaviour log-probability it was recorded with:

$$
\left| \ell_i - \ell_i^{beh} \right| \big/ \left|a_i\right| \le 0.02 \ \text{nats/token},
$$

as a median over the block (with a looser per-plan total tolerance). A mismatch means the
sampler and the scorer disagree about the plan law — the one failure mode that would corrupt
every gradient silently — so the block is abandoned and the weights are left untouched. This
check is a CPU test ([Appendix B](#appendix-b-cpu-acceptance-tests)), not a comment.

### 8.7 The block protocol

Rounds `8k+1 … 8k+8` form block `k`. Draws and decisions are committed first; the block row is
written as `pending`; the update reads only committed rounds; then the row becomes `done` with
its statistics and the new policy version. Interrupting a run therefore cannot produce a block
that was trained on data it did not have.

---

## 9. What the design guarantees

**Proposition 1 (monotone delivery).** Let `J_t^{\ast}` be the delivered makespan after round
`t`. Then `J_{t+1}^{\ast} \le J_t^{\ast}`, and the sequence reaches a fixed point after
finitely many strict improvements.

*Proof.* A record is written only when `J_{t,i} < J_t^{\ast}`, and the ledger's best is
replaced by the smaller value; otherwise it is unchanged. The set of legal schedules is finite,
and each strict improvement strictly decreases an element of a finite set of measured values,
so there can be only finitely many. ∎

This is a statement about the *ledger*, not about the policy: the loop may stop improving while
the policy keeps changing. Distinguishing the two is the point of reporting the archive
optimum.

**Proposition 2 (composition ceiling).** Let

$$
Z_t = \min\left\lbrace  J(s) \quad :\quad  s \text{ is a legal splice of pieces of } \mathcal{A}_t \right \rbrace.
$$

Then every composition proposed in round `t+1` satisfies `J ≥ Z_t`, and the reported gap
`J_t^{\ast} - Z_t` is a lower bound on what the loop is leaving unextracted at time `t`.

*Proof.* A composition is, by construction, a legal splice of archived pieces, so its makespan
belongs to the set that defines `Z_t`; the minimum of a set is a lower bound for its elements.
∎

`Z_t` is computed **offline** by an exact dynamic program over the observed graph. It is
reported, never used online. In both shipped runs the final gap is zero: the loop extracted the
whole splice potential of the archive it built.

**Proposition 3 (advantage invariances).** For all `c ∈ ℝ` and `λ > 0`, the advantage vector
satisfies `A(u + c·1) = A(u)` and `A(λu) = λA(u)`, and is equivariant under permutation of the
group.

*Proof.* `B_i` is a difference of utilities; `T_i` is a maximum of differences of utilities, so
both are invariant to a common shift and homogeneous of degree one; the mixture preserves both.
Permutation equivariance holds because both terms are defined symmetrically over the other
members. ∎

**Proposition 4 (KL unbiasedness).** The estimator of §8.5 is an unbiased estimator of
`KL(p_θ ‖ q_ref)` under samples from `p_beh`. *Proof:* the displayed expectation, term by
term. ∎

**Remark (where the learning signal is).** Only `GENERATE` rows carry `plan_tokens`; therefore

$$
\nabla_\theta \mathcal{L} = -\frac{1}{N}\sum_{i \in \text{GENERATE}}
\nabla_\theta \left[\min(\rho_i A_i, \mathrm{clip}(\rho_i) A_i)\right] +
\beta \nabla_\theta \widehat{\mathrm{KL}},
$$

so every improvement in proposal quality must arrive through generation, and composition can
only convert archived material into delivered schedules. This is why the two channels are
budgeted together but interpreted separately.

---

## 10. Prompting

All prompts are stored verbatim in the run database (`prompt` table, `kind` ∈ `{catalog,
material, position, position_step, thought, mode, generate, pointer}`), so any claim about
what the model saw can be checked against the artefacts. The full catalogue with real examples
is in [`docs/PROMPTS.md`](docs/PROMPTS.md); three excerpts follow.

### 10.1 The catalogue screen

```
# Recorded library through round 0: 2 verified routes in 1 round ranges (page 1/1)
A) round 0 (bootstrap): 2 routes, cheapest J=40 at round 0
B) the cheapest route anywhere: round 0 J=40 (bootstrap)

Choose which part of the recorded library to open.

Answer with one option label only.
```

### 10.2 The judgement request

```
# What the library contains right now
2 recorded routes through round 0; cheapest so far 40

# Previous round, measured
no previous round

# Materials you asked to read
m1) route 0db5cdac3578616b from round 0 (bootstrap), replayed J=40, 36 firings
   executed order: T16 T32 T0 T22 T10 T17 T5 T11 T12 T13 T33 T32 …
   what the model wrote that round: T16 T32 T0 T32 T22 T10 T17 T5 T11 T12 T13 T33 …
   measured cut points: step 2 state 2d2a5065 arrival 0 remaining 40 shared by 1 other
   route(s); step 3 state d029926f arrival 0 remaining 40 shared by 1 other route(s)

# Answer format (write these four lines and nothing else)
EVIDENCE: <ids you used, from m1; write none if you used none>
OBSERVE: <one measurable comparison, or none>
PLAN: <how the sixteen schedules of this round will use it>
FALSIFY: <what measurement this round would change your mind>
```

The answer that round produced, and that all sixteen slots were conditioned on:

```
EVIDENCE: m1
OBSERVE: m1 step 4 arrival 5 remaining 42 < m3 step 4 arrival 5 remaining 43
PLAN: Use m1's step 4 state as a target for early arrival and low remaining cost; adjust
      scheduling to prioritize T32 and T16 early to match m1's path
FALSIFY: If any schedule reaches step 4 with arrival 5 and remaining > 42, then m1's path is
      not optimal and early T32/T16 prioritization fails
```

### 10.3 The generation prompt

Every slot's prompt carries the judgement, the evidence it was written from, the label table
and the emit instruction:

```
[evidence ev001 / snapshot 2eab138b1b50 / through round 0]
# This round's judgement (th001, shared by all slots)
I used: m1
Judgement: Use step 3 arrival as anchor; adjust schedules to match state d029926f at step 3 …
Observation I am acting on: m1 arrival step 3 state 2d2a5065 remaining 40 (measured 0)
What would change it: If any schedule reaches step 3 with remaining <40, reject current path …

# Transition labels
A=T0, B=T1, … l=T37

Emit the complete firing sequence: one transition label per firing, exactly 36 labels, in the
order the transitions should fire.
```

The prompt budget is enforced by dropping **whole evidence sections**, never by truncating the
tail: the label table and the emit instruction always survive, and the acceptance suite asserts
exactly that.

---

## 11. Experiments

### 11.1 Setup

| | |
|---|---|
| Instance | `Chen2011Big_11112`, `H = 36`, 38 transitions, 80 276 reachable markings, 79 952 live |
| Round | 48 rounds × 16 slots; one GRPO block every 8 rounds (6 blocks) |
| Sampling | temperature 0.9, `top_p` 0.95, grammar mask, 2600-token prompt budget |
| Optimisation | AdamW, lr `2e-4`, micro-batch 32, clip 0.2, `β = 0.02`, plan-level KL, audit gate 0.02 nats/token |
| Composition | 8 cards per menu, 24 pieces max, 32 choices max per slot |
| Retrieval | 3 materials max, one optional position query |
| Seeds | one OS-drawn seed per run: 71408 (run01), 61386 (run02) |
| Hardware | 1 × RTX 4090 24 GB; 1517 s and 1500 s |

Round zero is not a free parameter: the loop samples 384 schedules with the starting policy,
verifies them, keeps the best 48 as self-distillation material, and registers the best verified
one as the round-zero witness `B0`. Because the pool is re-drawn per seed, `B0` itself varies
(40–45 across our runs), which is why the table reports `B0 → final` rather than `final`.

### 11.2 Results

| Run | Seed | `B0` | Final | Records (round) | Archive optimum `Z_T` | Gap | Weight files |
|---|---:|---:|---:|---|---:|---:|---:|
| `run01` | 71408 | 43 | **38** | 43→40 (11), 40→38 (24) | 38 | **0** | 0 |
| `run02` | 61386 | 40 | **39** | 40→39 (35) | 39 | **0** | 0 |

Both runs end at the archive's splice optimum: no legal recombination of the material they
produced is shorter than what they delivered. Read in the other direction, the archive stopped
improving before the loop stopped running, which is the interesting failure to chase
([§15](#15-limitations-and-open-problems)).

The offline measurement also shows **when** the archive led the model. In `run01` the archive
could already support a makespan of 38 at round 21, while the shortest single execution at that
point was 40; the model delivered 38 at round 24. The material existed three rounds before the
proposal did, and closing that delay with the round-level judgement is precisely the mechanism
this design is betting on. In `run02` the archive never led the model (0 of 48 rounds), which is
why that run's single record came so late (round 35).

### 11.3 Where the improvement came from

| Run | Records | Source | Compose slots | Compose completed | Candidates filtered as already-recorded | Backtracks | Generate completed |
|---|---:|---|---:|---:|---:|---:|---:|
| `run01` | 2 | generate | 103 | 19 | 5 851 | 79 | 665 |
| `run02` | 1 | generate | 126 | 22 | 2 991 | 82 | 642 |

Every record came from generation. Composition completed 19/103 and 22/126 slots, and the
filter rejected thousands of *candidate closures* whose assembly reproduced an archived
execution — i.e. the channel was busy, and what it produced was overwhelmingly history. That is
the asymmetry of §6.3, measured.

### 11.4 Training dynamics

| Block | Rounds | Samples | Group sizes | `KL` (nats/plan) | `‖∇‖` | Audit median (nats/token) |
|---|---:|---:|---|---:|---:|---:|
| 1 | 1–8 | 112 | 11–16 | 0.00 | 1.85 | 0.0027 |
| 2 | 9–16 | 107 | 12–15 | 36.60 | 21.12 | 0.0032 |
| 3 | 17–24 | 114 | 11–16 | 22.36 | 11.56 | 0.0026 |
| 4 | 25–32 | 117 | 10–15 | 15.41 | 7.03 | 0.0023 |
| 5 | 33–40 | 108 | 11–16 | 11.67 | 4.97 | 0.0019 |
| 6 | 41–48 | 107 | 10–14 | 8.00 | 2.48 | 0.0020 |

(`run01`. `run02` has the same shape with larger KL: 0.01, 74.25, 56.70, 45.17, 27.48, 11.15.)

The first block reports `KL = 0` because the policy *is* the anchor at that point; the anchor
then dominates the gradient (‖∇‖ jumps from 1.9 to 21) and the KL decays as the policy is
pulled back. The audit never fails: sampling and scoring agree to ≈ 3 × 10⁻³ nats/token.

### 11.5 What these numbers do and do not establish

They establish that the loop runs end to end, that every delivered makespan replays exactly,
that no weight file is written, that the judgement is written and used, and that the loop
exhausts the archive's recombination potential on this instance.

They do **not** establish a comparison against a best-of-`N` baseline at equal compute, nor a
multi-seed claim: two seeds is an existence demonstration, not an effect size. `B0` alone moves
by five units across seeds, which is the same order as the improvement we measure. Any claim
about the method must be made with paired seeds and a fixed round-zero witness.

---

## 12. Design log: what we tried and dropped

We record these because each one was a real failure with a measurable signature, and because a
reader reproducing the repo will otherwise re-introduce them.

**A pinned "fastest prefix".** An earlier build extracted, at every record, the largest
measured arrival improvement over earlier rounds and injected it at the top of every prompt for
the rest of the run. It compresses the archive into one program-chosen fact, crowds out what
the model asked to read, and makes the judgement a re-ranking of the program's own suggestion.
Replaced by on-demand retrieval ([§4](#4-memory-and-retrieval)).

**Composition menus that offered impossible stretches.** The interval menu used to list
stretches with no recorded material. Slots spent their whole choice budget and then failed with
"no recorded piece continues either side" (70 such failures in one run, 10 % compose success).
Filtering the menu by *reachability* before pagination raised compose success from ≈ 10 % to
≈ 78 % without touching the policy — an implementation defect, not a method effect, and worth
stating as such.

**De-duplication after execution instead of before.** Checking duplicates only after expanding
and replaying protects the database but wastes the slot: the model spends pointers to
re-submit history. Moving the identity check to the last choice ([§6.2](#62-composition-and-its-algebra))
is what makes the channel honest about what it produced.

**A KL term whose reference was the live policy.** `plan_logps(..., requires_grad=False)` gives
`KL ≡ 0` in value and an entropy gradient: six blocks reported an anchor that did not exist.
The anchor must be a frozen copy, and the code must refuse to run without one
(acceptance test ④).

**A per-plan KL with a per-token coefficient.** With `β = 0.02` on per-plan nats, the anchor
term is `≈ 0.4` while the policy term is `≈ 0.02`: the update is 95 % "return to the anchor".
The runs in this repository still use that coefficient; see §15. This is the single change we
would make first in a follow-up.

**Free-text judgement with the adapter enabled.** The schedule adapter emits label sequences
for any prompt; see §5.3. The fix is `base_text_mode()`, which disables the LoRA delta for the
prose call only.

**A retriever keyed on "which kind of history" rather than "which rounds".** Asking the model
to choose among `new / arrival / remaining / previous` gives it a menu of *viewpoints* while
the decision that matters — how far back to look — is made by the program. The catalogue of
round ranges makes the horizon the model's decision, which is what
[§1](#1-why-recursive-self-scheduling) (i) requires.

---

## 13. Reproducing

### 13.1 Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # torch, transformers, numpy, matplotlib
```

The simulator is vendored under `env/` (`PN.py`, `Network.py`, …) together with
`env/PNfiles/` (instance definitions). Import order matters: every entry point imports `lab`
before `torch`, because `lab/__init__.py` preloads the conda `libstdc++` that the simulator's
extension needs.

### 13.2 Weights

Two artefacts are needed for the full pipeline and **neither is distributed here** (they are
large; see [`weights/README.md`](weights/README.md)):

```
weights/base/          Qwen3-4B-Instruct-2507 snapshot (config, tokenizer, *.safetensors)
weights/sft/adapter.pt the LoRA adapter that the loop starts from (r = 16, α = 32)
```

Point the code at them with environment variables or flags:

```bash
export RSS_MODEL=$PWD/weights/base          # HF-style directory, or a hub id
# --init-ckpt weights/sft/adapter.pt        # or nothing, to start from the base model
```

### 13.3 Three ways to start

**From the shipped adapter (recommended).**

```bash
python rss/cli/run_rss.py --instance Chen2011Big_11112 \
    --init-ckpt weights/sft/adapter.pt \
    --out runs/rss_run01
```

**From the base model (no adapter).** Omit `--init-ckpt` (or pass a path that does not exist):
the policy starts as the base instruct model with a zero-initialised LoRA delta, and the frozen
anchor is therefore the base model. This is the honest "from zero" setting of this repository:
the loop still needs round zero (384 sampled plans, 48 kept) to have an archive to read.

```bash
python rss/cli/run_rss.py --instance Chen2011Big_11112 --init-ckpt "" --out runs/rss_scratch
```

**Without a model (CPU, mechanics only).**

```bash
python rss/cli/run_rss.py --instance Chen2011Big_11112 --no-model --rounds 2 \
    --out runs/rss_smoke
```

`--no-model` runs the entire loop with a scripted policy: catalogue, judgement, both channels,
settlement, recap, and reporting. It is the fastest way to see the machinery, and it is what
the acceptance suite uses.

### 13.4 Budget and cost

The shipped settings are the ones in [§11.1](#111-setup): 48 rounds, 16 slots, one block per 8
rounds, ≈ 25 min and ≈ 14 GiB of GPU memory on a 24 GB card. Two concurrent runs do not fit;
run them sequentially. No weight file is written, so a run's output directory stays under
50 MB before compression.

### 13.5 Verifying an archived run

```bash
python tools/graph_gain.py results/Chen2011Big_11112/run01     # archive optimum vs best draw
```

The gzipped `record.sqlite.gz` in each run directory is the authoritative record; decompress it
to inspect `draw`, `proposal_decision`, `route`, `record`, `block` and `prompt`.

---

## 14. Repository map and artefacts

```
lab/                the loop
  agent_proposal.py   round driver: retrieval, judgement binding, both channels, settlement
  round_thought.py    catalogue, on-demand reads, judgement prompt/parse/validation, recap
  composition.py      route index, exact splice algebra, menu construction, closure identity
  observed_graph.py   offline observed-graph index and exact DP (never used online)
  schedule_grpo.py    groups, advantage, plan-level GRPO, KL, audit gate
  record_search.py    the shared runner: snapshot, bootstrap, storage, ledger plumbing
  report.py           report and figures, everything read back from committed tables
  exec.py             the independent replay executor
  full_schedule.py    grammar-masked decoder, abstract state, schedule utilities
  spec.py, ledger.py, dist.py, critical.py, evidence.py, hypothesis.py, intent.py, pdr.py,
  reachability.py, tree.py, schedule_sft.py   support: the parent loop and its bookkeeping
rsi/                policy and environment interface
  lora_lm.py          LoRA-wrapped instruction model, masked sampling, frozen reference, prose mode
  rollout.py          simulator wrapper used by the loop
env/                vendored timed Petri-net simulator + PNfiles/ (instances)
tools/
  run_rss.py          the entry point (this repository)
  check_agent_proposal_v2.py   8-group CPU acceptance suite
  graph_gain.py       offline: archive optimum, per-round gain, best-graph trace
  segments_needed.py  offline: how many recorded segments an optimum needs
  replay_observed_graph.py      offline: replay a saved graph trace
results/Chen2011Big_11112/{run01,run02}/
docs/PROMPTS.md     every prompt template with a real example
weights/            where the two weight artefacts go (not distributed)
```

Per-run artefacts:

| File | Contents |
|---|---|
| `report.md` | round table, per-round judgement table, record chain with plan vs. execution, one real composition chain, per-block training table, offline table, figure |
| `rounds.jsonl` | one row per round: metrics, `thought`, `recap`, `retrieval` (materials, position query, prompt shas), timing |
| `proposals.jsonl` | one row per slot: mode, plan, actual, replay status, `J`, training eligibility, group |
| `record.sqlite.gz` | the full record: `draw`, `proposal_decision` (per-stage choices, `thought_id`), `route`, `record`, `block`, `prompt` (verbatim, per kind) |
| `best_trace.json` | the delivered schedule: actions, per-step durations, provenance |
| `offline_observed_best_by_round.jsonl` | agent best vs. archive optimum per round, produced **after** the run |
| `record_config.json`, `seed.json`, `bootstrap.json` | exact configuration, seed, round-zero registration and pool statistics |
| `makespan_by_round.png` | the figure used in the report |

---

## 15. Limitations and open problems

1. **The anchor is too strong.** `β = 0.02` multiplies a per-plan KL of tens of nats, so the
   update is dominated by "stay near the anchor" rather than by "produce shorter schedules";
   `‖∇‖` rises from 1.9 to 21 when the anchor turns on. Fixing the unit (per-token mean, or
   `β ≈ 5 × 10⁻⁴` per plan) is the first experiment we would run.
2. **The KL estimator has heavy tails.** `e^{-d}` explodes when the reference assigns small
   mass; per-plan values of 74 nats are not a stable estimate. Exact per-token KL is affordable
   here (≤ 38 candidates × 36 steps), and would make the coefficient meaningful.
3. **The archive saturates before the loop ends.** Both runs finish with gap 0, i.e. the loop
   stopped creating material that composition could use. Diagnosing *why* generation stops
   producing near-frontier diversity is the main scientific question this repository poses.
4. **The composition channel carries no training signal.** Its mode choice is sampled but
   never learned, and it consumes 10–20 % of the proposal budget. A learned gate — spend a
   compose slot only when a computable predicate says the menu contains a piece that beats the
   incumbent's remaining time — is an obvious next step.
5. **Round zero sets the level.** `B0` varies by five units across seeds, the same order as
   the improvement being measured. Paired seeds with a fixed round-zero witness are required
   for any quantitative claim.
6. **One instance, one horizon.** Nothing here establishes behaviour on larger nets, and the
   prompt budget (2600 tokens) is close to the instance size; longer schedules will need a
   different packing strategy than "drop whole evidence sections".
7. **The judgement is not evaluated as a prediction.** We record whether its observation was
   checkable and what it measured, but we do not score whether judgements that are later
   falsified are followed by better proposals. That analysis is available in the artefacts and
   is not yet done.

---

## Appendix A. Notation

| Symbol | Meaning |
|---|---|
| `M`, `R` | marking and resource clocks; the exact state is `(M, R)` |
| `H` | number of firings in a complete schedule |
| `s`, `a_k` | a schedule and its `k`-th fired transition |
| `J(s)` | makespan, the completion clock |
| `σ` | `Σ_p τ(p)`, the instance's total place latency (constant) |
| `u(s)` | `-J(s)/σ`, the bounded utility used for advantages |
| `A_t` | archive of distinct verified executions after round `t` |
| `c(s)` | content identity: hash of the fired transition sequence |
| `g_t` | the round's judgement `(E_t, o_t, p_t, f_t)` |
| `ρ_t` | the round's recap (measurements only) |
| `Z_t` | archive splice optimum (offline) |
| `ρ_i`, `ℓ_i`, `d_i` | probability ratio, plan log-probability, live-vs-reference gap |
| `β`, `ε` | anchor coefficient, clipping range |

## Appendix B. CPU acceptance tests

`python tools/check_agent_proposal_v2.py` runs eight groups and exits non-zero on any
violation. They are the correctness argument for everything above that can be checked without
a GPU:

| Group | Claim |
|---|---|
| ① | fill order does not change the assembly; four pieces over two cut points work; a marking match with different clocks is refused |
| ② | every meeting state is reachable through pages of eight; a non-first card is a real, referenceable piece |
| ③ | sixteen slots share one judgement, written before sampling; the judgement reaches the generation prompt; the answer instruction survives prompt trimming; the recap is facts only |
| ④ | advantages for `n = 2, 3, 4` and their order invariance; micro-batch invariance of the gradient; the KL estimator equals the enumerated KL and is zero at equality; the audit gate leaves weights untouched; a policy without a frozen scorer is refused |
| ⑤ | eight rounds and one block train 128 plans, write zero weight files, and refuse a non-empty output directory |
| ⑥ | a late round retrieves an early, non-record route through the normal entry, cites it in its judgement, and all slots share that judgement |
| ⑦ | the online loop never calls the shortest-path solver or the automatic prefix extractor (both are replaced by throwing stubs during the round) |
| ⑧ | a recorded splice is filtered out before the last choice while partial prefixes stay available; the filter compares firing order, not makespan |

## Appendix C. A note on naming

The protocol identifier stored in archived runs is `agent_proposal/v2.2`. It denotes exactly
this method; the version is an internal research label that predates the name RSS and is kept
in `record_config.json` so that the shipped artefacts stay self-describing. In code, the class
is `AgentProposalV2Runner` and the profile flag is `agent_proposal_v2`.
