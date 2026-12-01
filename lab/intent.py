"""The proposal layer: what the agent decides to try *before* it starts acting.

The previous loop gave every episode of a round the same graph summary.  That summary
is a *reading* of history, and GRPO had no way to compare two readings of it: with one
shared context, all thirty-two rollouts of a group differed only in the action draws,
so the only thing the gradient could teach was "which transition in this state", never
"what to attempt given what the graph says".  The capability the whole exercise is
about -- proposing something better after reading past attempts -- was not represented
anywhere in the parameters.

This module makes the intention an explicit, sampled, trainable object ``z``.  It is
free text written by the model from the round graph, not a choice from a list of rules
authored here: a program-authored menu would hand the proposing back to the program,
which is the failure mode this change exists to avoid.  The only thing this module
imposes is a length bound and a "starts with ``INTENT:``" convention, so that the text
can be cut deterministically and so that an empty generation is visible as such.

The proposal is scored by ``log P(z | G_r)`` summed over its own tokens, and it is
inserted into every action prompt of that attempt.  The graded object of one episode is
therefore the pair ``(z, tau)`` with

    log P(z, tau | G_r) = log P(z | G_r) + sum_t log P(a_t | G_r, z, h_t),

which is exactly what the training step differentiates: one sequence-level ratio for the
proposal and one per-decision ratio for the actions, both credited by the same verified
terminal outcome.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

INTENT_PREFIX = "INTENT:"
MAX_INTENT_TOKENS = 48
MAX_INTENT_WORDS = 40

SYSTEM_INTENT = """You schedule jobs on a timed Petri net. You do not act in this step.
You write one concrete intention for the next complete attempt."""

_INTENT_TASK = """# Task
Write one intention that says how you want to schedule this instance on the next
attempt, so that a single attempt becomes measurably shorter than the ones recorded
above.

Rules:
- At most {max_words} words, one paragraph, starting with the word INTENT:
- Name at least one concrete element from the graph above: a path id, a job or chain,
  a resource, or a transition id.
- State a priority relation or a timing condition ("start X before Y", "hold Z until
  the shared machine frees", "keep the last stage of chain B late").
- Do not restate the problem, do not list alternatives, do not hedge.

Reply with one line: INTENT: <your intention>"""


def build_intent_messages(round_context: str, *, max_words: int = MAX_INTENT_WORDS
                          ) -> List[dict]:
    """The proposal prompt: the round graph, then the instruction to write ``z``."""
    body = "\n\n".join([round_context.strip(),
                        _INTENT_TASK.format(max_words=int(max_words))])
    return [{"role": "system", "content": SYSTEM_INTENT},
            {"role": "user", "content": body}]


_ECHO = re.compile(r"^\s*(?:INTENT|Intention|intention)\s*:\s*", re.I)


def normalize_intent(text: str) -> str:
    """One line, ``INTENT:`` normalised, trailing noise dropped.

    Free text is kept as the model wrote it -- rewriting it would destroy the object
    whose probability is being trained.  The only edits are the ones needed to make
    the string usable in a prompt: collapse whitespace, take the first line, strip a
    leading ``INTENT:`` so the template can add it back, and cut at the word bound.
    """
    line = " ".join((text or "").split())
    line = _ECHO.sub("", line).strip()
    if not line:
        return ""
    words = line.split(" ")
    if len(words) > MAX_INTENT_WORDS:
        line = " ".join(words[:MAX_INTENT_WORDS])
    return line


def intent_render(text: str) -> str:
    """How the intention appears in every action prompt of that attempt."""
    body = normalize_intent(text)
    if not body:
        return "# Stated intention for this attempt\n(none stated: decide from the " \
               "state and the enabled set alone)"
    return ("# Stated intention for this attempt (your own proposal; the environment "
            "decides legality)\n" + INTENT_PREFIX + " " + body)


def intent_diagnostics(text: str, section_ids: Sequence[int] = (),
                       path_ids: Sequence[int] = ()) -> Dict[str, int]:
    """Cheap facts about a proposal, recorded for the report -- never used to filter.

    ``names_evidence`` is the fraction of proposals that quote something from the graph
    they were given; it is the difference between "the model read the graph" and "the
    model wrote a plausible-looking sentence".  Nothing here rejects a proposal: a
    filter authored in this file would decide for the model what is worth trying.
    """
    body = normalize_intent(text)
    low = body.lower()
    hit = 0
    if re.search(r"path\s*#?\d+", low) and path_ids:
        hit = 1
    elif re.search(r"\b(?:chain|job|resource|machine|transition|T\d+)\b", low):
        hit = 1
    return {"words": len(body.split()) if body else 0,
            "empty": int(not body),
            "names_evidence": hit,
            "mentions_path": int(bool(re.search(r"path\s*#?\d+", low)))}


def sample_intents(policy, round_context: str, n: int, *,
                   temperature: float = 0.9,
                   max_new_tokens: int = MAX_INTENT_TOKENS,
                   batch_size: int = 8) -> List[dict]:
    """Draw ``n`` proposals from one round graph.

    All ``n`` share the prompt, so they are independent draws from the same conditional
    law.  That is the object the intent-level comparison needs: several different
    readings of the same history, each of which is then executed.
    """
    msgs = build_intent_messages(round_context)
    prompts = [policy.encode_intent_prompt(msgs) for _ in range(int(n))]
    if not prompts:
        return []
    got = policy.sample_intents(prompts, temperature=temperature,
                               max_new_tokens=max_new_tokens,
                               batch_size=batch_size)
    out = []
    for i, (text, cont_ids, logq) in enumerate(got):
        out.append({"intent_id": f"z{i}", "text": normalize_intent(text),
                    "raw_text": text, "cont_ids": list(cont_ids),
                    "prompt_ids": list(prompts[i]), "logq": float(logq),
                    "temperature": float(temperature)})
    return out


# --------------------------------------------------------------- plan intentions
# The SFT checkpoint is specialised to answer one token at a time from the enabled set;
# asked for prose it continues the code-like resource orders in the evidence ("36:0-34-
# 34-20") and emits digit-and-letter strings.  A proposal therefore has to be written in
# the language the model already speaks: a short opening plan of concrete transitions,
# chosen with the same head, from the initial state, after reading the round graph.
#
# This is not a menu of strategies authored here.  The alphabet is the instance's own
# enabled sets, the walk is the model's, and the resulting plan may follow a recorded
# path, splice two of them, or leave every recorded path immediately.  What the program
# contributes is only the mechanics: which transitions are enabled at each step of the
# plan the model itself is writing.
def render_plan(actions: Sequence[int]) -> str:
    """The intention as a readable sequence of transition ids."""
    acts = [int(a) for a in actions]
    if not acts:
        return ""
    return "planned opening: " + " > ".join(f"T{a}" for a in acts)


def sample_plan_intents(policy, instance: str, round_context: str, n: int, *,
                        steps: int = 8, temperature: float = 0.9,
                        max_steps: int = 4000, seed: int = 0,
                        batch_size: int = 8) -> List[dict]:
    """Draw ``n`` proposals, each a plan of at most ``steps`` firings from ``s0``.

    The plan is produced by executing the model's own choices on a scratch copy of the
    simulator, so every step it names is legal by construction and the plan is a
    concrete object that can be replayed.  ``epsilon`` is zero here: a proposal should
    be the model's own preference, not an exploration mixture, and a plain softmax keeps
    ``log P(z)`` exactly the sum of the recorded per-step log-probabilities.
    """
    from .exec import collect_root_rollouts          # circular at module import time

    groups = collect_root_rollouts(
        policy, None, instance, None,
        [{"group_id": "plan", "size": int(n),
          "rng": __import__("numpy").random.default_rng(int(seed))}],
        sampling={"temperature": float(temperature), "epsilon": 0.0,
                  "max_steps": int(steps), "graph_round": 0, "novel_weight": 1.0},
        context_text=round_context, context_id="plan", policy_version="plan")
    out: List[dict] = []
    for grp in groups:
        for ep in grp.episodes:
            acts = [int(a) for a in ep.actions]
            rows = []
            for d in ep.decisions:
                oid = d.get("observation_id")
                ids = ep.observations.get(oid) if oid else None
                if d.get("forced") or ids is None:
                    continue
                rows.append({"ids": list(ids),
                             "n_cands": int(len(d["enabled_ids"])),
                             "selected": int(d["selected_idx"]),
                             "temperature": float(d.get("temperature", temperature)),
                             "logq": float(d["logq_old_selected"])})
            out.append({"intent_id": f"z{len(out)}", "actions": acts,
                        "text": render_plan(acts), "rows": rows,
                        "steps": len(acts),
                        "temperature": float(temperature)})
    return out
