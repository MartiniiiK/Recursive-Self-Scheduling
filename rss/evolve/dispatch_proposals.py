"""Execute a model-selected resource decision before sampling its continuation."""

from __future__ import annotations

import math

import numpy as np

from rss.core.full_schedule import State, remaining_bound
from rss.evolve.briefing import resource_block
from rss.intention.dispatch_experience import dispatch_state_key
from rss.policy.llm import choice_label


DISPATCH_LANE = "dispatch"


def sample_dispatch_proposals(runner, r: int, slots, targets, behaviour_version: str) -> list[dict]:
    """Sample one dispatch action and remaining schedule in each allocated slot.

    A proposal has two behavior contexts: the menu over currently legal
    competitors and the continuation prompt after the selected firing. The
    selected action is already in the latter prompt's prefix and is trained via
    its own menu choice, so it is credited only once.
    """
    if len(slots) != len(targets):
        raise ValueError("each dispatch slot needs one target")
    if not slots:
        return []
    roller = runner._roll()
    shape = np.asarray(roller.R0).shape
    specs, decisions, finished = {}, {}, {}
    for slot, target in zip(slots, targets):
        prefix = [int(t) for t in target.prefix]
        address = f"dispatch:{target.state_key}"
        before = runner.replay_anchor_spec(address, prefix)["state"]
        if (dispatch_state_key(before.marking, before.residual) != target.state_key
                or not math.isclose(before.clock, target.arrival, abs_tol=1e-6, rel_tol=0.0)):
            raise ValueError(f"dispatch prefix does not reproduce its timed state at {address}")
        if not math.isfinite(target.reference_j) or target.reference_j < before.clock - 1e-6:
            raise ValueError(f"invalid dispatch reference at {address}")
        marking = np.asarray(before.marking, dtype=np.int64)
        residual = np.asarray(before.residual, dtype=np.float64).reshape(shape)
        legal = runner.net.enabled(marking)
        options = list(dict.fromkeys(t for t in map(int, target.actions)
                                     if 0 <= t < runner.net.n_t and legal[t]))
        if len(options) < 2:
            continue

        state_description = (
            f"Current clock {before.clock:g}. The best verified historical continuation "
            f"would finish at {target.reference_j:g} from this clock."
        )
        machines = resource_block(runner.net, before, top=4)
        cards = []
        for i, t in enumerate(options):
            history = " This was the parent order." if t == target.historical_action else ""
            cards.append(f"{choice_label(i)}) fire T{t} (schedule label {choice_label(t)}) "
                         f"next.{history} {target.cards.get(t, '')}")
        best = runner.ledger.best_J
        objective = "Minimize the final makespan. " + state_description
        if best is not None:
            objective += f" Current record {best:g}."
        if machines:
            objective += "\n\n" + machines
        idx, choice = runner._choose_menu(
            r, "\n".join(cards), "Choose the next firing for this resource conflict.",
            len(options), "dispatch_choice", objective=objective)
        if idx is None:
            continue

        action = options[idx]
        delta, done, _success, marking_after, residual_after = roller.step_at(
            marking, residual, action)
        runner.cost["sim_firings"] += 1
        if not math.isfinite(delta) or delta < 0:
            raise ValueError(f"invalid increment for dispatch firing T{action} at {address}")
        state = State(tuple(int(x) for x in np.asarray(marking_after).ravel()),
                      tuple(float(x) for x in np.asarray(residual_after).ravel()),
                      before.clock + float(delta))
        full_prefix = prefix + [action]
        budget = remaining_bound(runner.net, state.marking)
        decision = {
            "state_key": target.state_key, "cut": len(prefix), "action": action,
            "actions": options, "parent_draw": target.parent_draw,
            "reference_j": float(target.reference_j), "arrival": float(before.clock),
            "lower_bound": float(target.lower_bound), "historical_action": target.historical_action,
            "pattern": target.patterns[action], "card": target.cards.get(action, ""),
            "support": int(target.support.get(action, 0)),
            "clock_advance": float(delta), "clock_after": state.clock,
            "choice": {k: choice[k] for k in ("prompt_sha", "label", "logq", "menu", "idx")},
        }
        spec = runner._anchor_spec(
            address, full_prefix, state, budget, address,
            extra={"J": target.reference_j, "parent_draw": target.parent_draw,
                   "position": len(prefix), "heuristic": DISPATCH_LANE, "dispatch": decision})
        decisions[slot] = decision

        if done or not budget or not np.any(runner.net.enabled(state.marking)):
            # A terminal first firing is a real choice with no suffix tokens.
            # Keep dead ends as attempted proposals as well.
            finished[slot] = {
                "slot": int(slot), "lane": DISPATCH_LANE, "plan": full_prefix,
                "label_ids": [], "anchor_state": state, "anchor": spec["anchor_metadata"],
                "draw_id": f"r{r:02d}-{DISPATCH_LANE}-{slot}",
                "context_sha": choice["prompt_sha"], "origin_reason": address,
                "parent_J": float(target.reference_j), "parent_draw": target.parent_draw,
                "position": len(prefix), "heuristic": DISPATCH_LANE,
                "training_protocol": "anchor_suffix",
            }
            continue

        guidance = ("# Executed resource decision\n"
                    f"T{action} ({choice_label(action)}) has already fired as part of "
                    f"the fixed prefix. It advanced the clock by {delta:g}. Continue "
                    "from the updated machine and job state and finish the schedule.")
        _, continuation = runner.encode_replay_anchor_prompts(spec, "", guidance)
        ids, sha = continuation
        specs[slot] = dict(spec, prompt_ids=ids, prompt_sha=sha)

    if specs:
        drawn = runner.sample_plans([spec["prompt_ids"] for spec in specs.values()],
                                    [DISPATCH_LANE] * len(specs), list(specs), r,
                                    anchor_specs=specs)
        finished.update({draw["slot"]: draw for draw in drawn})

    rows = []
    for slot in slots:
        if slot not in finished:
            continue
        row = runner._evaluate_plan(dict(finished[slot], policy_id=behaviour_version), r)
        decision = decisions[slot]
        cut = decision["cut"]
        exact = bool(row.get("exact") and row.get("replay_ok") and row.get("J") is not None
                     and row.get("outcome") == "completed" and row["actual"] == row["plan"]
                     and len(row["actual"]) > cut and row["actual"][cut] == decision["action"]
                     and not row.get("inserted") and not row.get("moved"))
        row.update(mode="generate", parents=[], exact=exact, dispatch=decision)
        rows.append(row)
    return rows
