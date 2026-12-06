"""Direct existing proposal slots to verified forks found in RSS's own history."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Optional, Tuple

from rss.core.full_schedule import remaining_time_bound
from rss.policy.llm import choice_label
from rss.replay.composition import RouteRef
from rss.replay.own_forks import OwnFork, find_own_forks


@dataclass(frozen=True)
class ForkOpportunity:
    fork: OwnFork
    prefix: Tuple[RouteRef, int]
    suffix: Tuple[RouteRef, int]
    remaining_lower_bound: Optional[float]

    @property
    def arrival(self) -> float:
        return self.prefix[0].arrival(self.prefix[1])

    @property
    def best_remaining(self) -> float:
        return self.suffix[0].remaining(self.suffix[1])

    @property
    def finish(self) -> float:
        return self.arrival + self.best_remaining

    def describe(self, incumbent) -> dict:
        return {**self.fork.to_dict(), "projected_J": self.finish,
                "prefix_draw": self.prefix[0].draw_id, "prefix_cut": self.prefix[1],
                "prefix_arrival": self.arrival, "historical_best_draw": self.suffix[0].draw_id,
                "best_historical_remaining": self.best_remaining,
                "remaining_lower_bound": self.remaining_lower_bound,
                "gap_to_incumbent": None if incumbent is None else self.finish - incumbent}


def _witnesses(view, state, round_id):
    return [(view.routes[route_id], cut) for route_id, cut in view.routes_through(state)
            if view.routes[route_id].round < round_id and cut < view.routes[route_id].n]


def _opportunity(runner, fork, round_id, residual_shape):
    earlier = _witnesses(runner.view, fork.state, round_id)
    prefix = min(earlier, key=lambda p: (p[0].arrival(p[1]), p[0].route_id, p[1]))
    suffix = min(earlier, key=lambda p: (p[0].remaining(p[1]), p[0].route_id, p[1]))
    try:
        bound = remaining_time_bound(runner.net, *fork.state, tail=runner._tail,
                                     shape=residual_shape)
    except (IndexError, ValueError):
        bound = math.nan
    # Never prune on a malformed bound or one contradicted by a verified completion.
    if not 0 <= bound <= suffix[0].remaining(suffix[1]) + 1e-9:
        bound = None
    return ForkOpportunity(fork, prefix, suffix, bound)


def select_own_fork(runner, r: int):
    # Exact window execution by itself only certifies the generated head. Require
    # the full executed plan to match, and only use first firings the policy chose.
    ranges = {}
    for route_id, frames, labels in runner.store.con.execute(
        "select route.route_id, draw.anchor_json, draw.label_json from route "
        "join draw on draw.draw_id=route.draw_id "
        "where route.origin='generate' and draw.round_id between 1 and ? "
        "and draw.exact=1 and draw.rss_proposed=1 and draw.replay_ok=1 "
        "and draw.terminal='completed' and draw.inserted=0 and draw.moved=0 "
        "and draw.plan_json=draw.actual_json and draw.training_protocol in ('plan_tokens','anchor_suffix')",
        (r - 1,),
    ):
        prefix = len(json.loads(frames).get("prefix", ())) if frames else 0
        ranges[route_id] = (prefix, prefix + len(json.loads(labels or "[]")))
    shortlist = find_own_forks(runner.view, before_round=r, limit=128,
                               decision_ranges=ranges)
    stats = {"eligible_routes": len(ranges), "compared_forks": len(shortlist),
             "pruned_by_bound": 0, "offered": []}
    if not shortlist:
        stats["reason"] = "no comparable fork"
        return None, stats
    incumbent = runner.ledger.best_J
    residual_shape = runner._roll().R0.shape
    opportunities = [_opportunity(runner, fork, r, residual_shape) for fork in shortlist]
    feasible = [item for item in opportunities
                if incumbent is None or item.remaining_lower_bound is None
                or item.arrival + item.remaining_lower_bound < incumbent - 1e-9]
    stats["pruned_by_bound"] = len(opportunities) - len(feasible)
    if not feasible:
        stats["reason"] = "all shortlisted forks excluded by lower bound"
        return None, stats

    def rank(item):
        return item.finish, -item.fork.gain, item.fork.key

    feasible.sort(key=rank)
    capacity = min(8, runner.net.n_t, len(feasible))
    menu = feasible[:capacity]
    if capacity > 1:
        # Keep at least one unexplored state available when the ranked frontier repeats.
        visited = Counter()
        for (raw,) in runner.store.con.execute(
            "select metrics_json from round where round_id < ? order by round_id desc limit 64", (r,),
        ):
            selected = (json.loads(raw or "{}").get("own_fork") or {}).get("selected") or {}
            if selected.get("state_id"):
                visited[selected["state_id"]] += 1
        explore = min(feasible, key=lambda item: (visited[item.fork.key], rank(item)))
        if explore not in menu:
            menu[-1] = explore

    text = []
    for i, item in enumerate(menu):
        fork = item.fork
        short, long = choice_label(fork.fast_action), choice_label(fork.slow_action)
        lo = ("unavailable" if item.remaining_lower_bound is None
              else f"{item.arrival + item.remaining_lower_bound:g}")
        text.append(f"{choice_label(i)}) state {fork.key}, observed {short}: "
                    f"{fork.fast_remaining:g} remaining, {long}: {fork.slow_remaining:g} "
                    f"remaining. Earliest archived arrival {item.arrival:g}. Fastest "
                    f"archived remaining {item.best_remaining:g}, projected finish "
                    f"{item.finish:g}, finish lower bound {lo}.")
        if incumbent is not None:
            text[-1] += f" Projected finish minus record: {item.finish - incumbent:+g}."
    picked, choice = runner._choose_menu(
        r, "\n".join(text), "Which verified fork should you revisit to discover a shorter "
        "complete schedule?", len(menu), "own_fork_choice",
        objective=f"Current best makespan: {runner.ledger.best_J}.")
    stats["offered"] = [item.describe(incumbent) for item in menu]
    if picked is None:
        stats["reason"] = "no valid fork choice"
        return None, stats
    opportunity = menu[picked]
    stats.update(selected=opportunity.describe(incumbent),
                 selection_prompt_sha=choice["prompt_sha"],
                 selection={key: choice[key] for key in ("menu", "idx", "label", "logq")})
    return opportunity, stats


def sample_own_fork(runner, r: int, slots, opportunity, stats):
    # Use exactly the full-history prefix and suffix scored in the menu.
    fork = opportunity.fork
    parent, cut = opportunity.prefix
    prefix = parent.actions[:cut]
    spec = runner.replay_anchor_spec(f"own-fork:{fork.key}", prefix)
    state = spec["state"]
    if (state.marking, state.residual) != fork.state:
        raise ValueError("replayed fork prefix does not reach its indexed timed state")
    earlier = _witnesses(runner.view, fork.state, r)
    fastest, fast_cut = opportunity.suffix
    best_remaining = opportunity.best_remaining
    past_suffixes = {tuple(route.trace.actions[pos:]) for route, pos in earlier}
    spec["anchor_metadata"].update(
        J=state.clock + best_remaining, parent_draw=f"fork:{fork.key}",
        parent_suffix=fastest.actions[fast_cut:], heuristic="own_fork")
    guidance = (
        "# Measured branching evidence\n"
        f"From this timed state, a verified continuation starting with "
        f"{choice_label(fork.fast_action)} took {fork.fast_remaining:g} remaining time. "
        f"Another starting with {choice_label(fork.slow_action)} took "
        f"{fork.slow_remaining:g}. All later choices contribute to these outcomes. "
        "Use the comparison to devise a new complete continuation.")
    open_prompt, guided_prompt = runner.encode_replay_anchor_prompts(spec, "", guidance)
    spec["anchor_metadata"]["position"] = cut
    lanes = ["fork_guided" if i % 2 == 0 else "fork_open" for i in range(len(slots))]
    prompts = [guided_prompt if lane == "fork_guided" else open_prompt for lane in lanes]
    specs = {slot: dict(spec, prompt_ids=ids, prompt_sha=sha)
             for slot, (ids, sha) in zip(slots, prompts)}
    draws = runner.sample_plans([ids for ids, _ in prompts], lanes, slots, r,
                                anchor_specs=specs)

    stats.update(prefix_draw=parent.draw_id, prefix_cut=cut, arrival=state.clock,
                 best_historical_remaining=best_remaining,
                 historical_suffixes=len(past_suffixes))
    rows = []
    for draw in draws:
        row = runner._evaluate_plan(dict(draw, context_sha=draw["prompt_sha"]), r)
        suffix = tuple(row["actual"][cut:])
        exact = bool(row["replay_ok"] and row["J"] is not None and row["actual"] == row["plan"]
                     and not row["inserted"] and not row["moved"])
        reproduced = bool(exact and suffix in past_suffixes)
        row.update(mode="generate", parents=[], exact=exact, own_fork=True,
                   own_fork_novel=bool(exact and not reproduced),
                   own_fork_reproduced=reproduced, fork_suffix=suffix if exact else ())
        rows.append(row)
    return rows


def finish_fork_metrics(stats: dict, rows, incumbent_before) -> None:
    if "arrival" not in stats:
        return
    stats["arms"] = {}
    all_novel = {}
    cutoff = stats["arrival"] + stats["best_historical_remaining"]
    for lane in ("fork_guided", "fork_open"):
        mine = [row for row in rows if row["lane"] == lane]
        novel = {row["fork_suffix"]: row["J"] for row in mine if row["own_fork_novel"]}
        best = min(novel.values(), default=None)
        all_novel.update(novel)
        stats["arms"][lane] = {
            "attempts": len(mine), "exact": sum(row["exact"] for row in mine),
            "reproduced": sum(row["own_fork_reproduced"] for row in mine),
            "novel_unique": len(novel), "best_novel_J": best,
            "novel_beats_history": sum(J < cutoff - 1e-9 for J in novel.values()),
            "novel_beats_incumbent": sum(incumbent_before is not None
                                        and J < incumbent_before - 1e-9 for J in novel.values()),
            "records": sum(bool(row.get("is_record")) for row in mine),
        }
    best = min(all_novel.values(), default=None)
    stats["selection_outcome"] = {
        "distinct_new_suffixes": len(all_novel), "best_J": best,
        "gain_over_history": None if best is None else cutoff - best,
        "gain_over_incumbent": None if best is None or incumbent_before is None
        else incumbent_before - best}
