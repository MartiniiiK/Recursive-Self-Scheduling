"""Let the scheduling policy address the archive and select measured experience."""

from __future__ import annotations

import string
from dataclasses import dataclass

from .dynamic_replay import ReplayCandidate, ReplayRecord, ReplayResult


LABELS = string.ascii_uppercase + string.ascii_lowercase
DIRECTORY_WIDTH = 12


@dataclass(frozen=True)
class ReplayTemplate:
    record: ReplayRecord
    candidate: ReplayCandidate

    def to_dict(self) -> dict:
        return {"source": self.record.segment.to_dict(), "source_node": self.record.node,
                "parents": [segment.to_dict() for segment in self.candidate.parents],
                "cut": len(self.candidate.actions) - self.record.segment.length,
                "expected_makespan": self.candidate.expected_cost}


@dataclass(frozen=True)
class ReplayContext:
    result: ReplayResult | None = None
    evidence: str = ""
    selected: tuple[ReplayTemplate, ...] = ()
    navigation: tuple[dict, ...] = ()
    route_id: str | None = None
    cut: int | None = None
    request_prompt: str | None = None
    reuse_prompt: str | None = None

    def to_dict(self) -> dict:
        query = self.result.to_dict() if self.result is not None else {}
        return {**query, "route_id": self.route_id, "cut": self.cut,
                "navigation": list(self.navigation), "request_prompt": self.request_prompt,
                "reuse_prompt": self.reuse_prompt}


class ReplayController:
    """Use label decisions to address any archived firing prefix and pick suffixes."""

    def __init__(self, memory, draw, instance_line: str, labels: str, *, prompt_fits=None):
        self.memory = memory
        self.draw = draw
        self.instance_line = instance_line
        self.labels = dict(enumerate(labels))
        self.prompt_fits = prompt_fits or (lambda messages: True)

    def _messages(self, feedback, *sections):
        return [{"role": "system", "content": "Consult verified scheduling experience for a timed Petri net. "
                 "Choose records relevant to the current scheduling feedback."},
                {"role": "user", "content": "\n\n".join((self.instance_line, feedback, *sections))}]

    def _actions(self, actions):
        return " ".join(self.labels[t] for t in actions)

    def _address(self, count, describe, kind, question, feedback, navigation):
        """Narrow contiguous IDs without filtering any from the address space."""
        lo, hi = 0, count
        while hi - lo > 1:
            size = hi - lo
            width = min(DIRECTORY_WIDTH, size)
            while True:
                edges = [lo + size * i // width for i in range(width + 1)]
                ranges = list(zip(edges, edges[1:]))
                cards = [describe(start) if end - start == 1 else
                         f"{end - start} entries, {describe(start)} through {describe(end - 1)}"
                         for start, end in ranges]
                menu = "\n".join(f"{LABELS[i]} = {card}" for i, card in enumerate(cards))
                messages = self._messages(feedback, menu, question + " Return one label.")
                if width == 2 or self.prompt_fits(messages):
                    break
                width = max(2, width // 2)
            choice, sha = self.draw(messages, kind, 1, width, lambda prefix: list(range(width)))
            navigation.append({"kind": kind, "range": [lo, hi], "options": width,
                               "selected": list(ranges[choice[0]]), "prompt": sha})
            lo, hi = ranges[choice[0]]
        return lo

    def _route_card(self, ordinal):
        route = self.memory.route_at(ordinal)
        start = self._actions(route.trace.actions[:4])
        return (f"route {ordinal} ({route.route_id}, round {route.round}, {route.origin}, "
                f"makespan {route.J:g}, begins {start})")

    def _cut_card(self, node, depth):
        facts = self.memory.describe(node)
        action = self.labels[facts["action"]] if facts["action"] is not None else "initial state"
        return (f"cut {depth} (node {node}, after {action}, elapsed {facts['g']:g}, "
                f"best recorded remainder {facts['D']:g}, {facts['child_count']} next firings, "
                f"{facts['state_count']} prefixes at the timed state)")

    def request(self, feedback: str) -> ReplayContext:
        if not self.memory.inspection_limit or not self.memory.route_count:
            return ReplayContext(evidence="No historical records requested.")
        navigation = []
        ordinal = self._address(self.memory.route_count, self._route_card, "replay_route",
                                "Choose an archived route or narrow the archive range.",
                                feedback, navigation)
        route = self.memory.route_at(ordinal)
        nodes = self.memory.path_nodes(route.route_id)
        route_context = f"{feedback}\nSelected {self._route_card(ordinal)}."
        cut = self._address(len(nodes), lambda d: self._cut_card(nodes[d], d), "replay_cut",
                            "Choose the decision point to investigate or narrow the depth range.",
                            route_context, navigation)
        node = nodes[cut]
        anchor = self._cut_card(node, cut)
        budgets = ", ".join(f"{LABELS[n]}={n}" for n in range(self.memory.inspection_limit + 1))
        messages = self._messages(route_context, anchor,
                                  "Mode A compares continuations of the same prefix. Mode B compares "
                                  "continuations from identical timed states reached by different prefixes.",
                                  f"Inspection budgets: {budgets}. Return mode and budget labels. "
                                  "Zero skips inspection.")
        n_budget = self.memory.inspection_limit + 1
        plan, sha = self.draw(messages, "replay_request", 2, max(2, n_budget),
                              lambda prefix: list(range(n_budget if prefix else 2)))
        result = self.memory.query(node, ("branch", "state")[plan[0]], plan[1])
        evidence = self.memory.render(result, self.labels, action_limit=12)
        reference = self.memory.anchor_segment(result) if result.records else None
        if reference is not None:
            evidence += (f"\nCached anchor continuation {reference.render()} has remaining time "
                         f"{self.memory.describe(node)['D']:g}.")
        selected, reuse_sha = self._select_suffixes(result, anchor, route_context)
        return ReplayContext(result, evidence, selected, tuple(navigation), route.route_id,
                             cut, sha, reuse_sha)

    def _select_suffixes(self, result, anchor, feedback):
        templates = []
        for record in result.records:
            candidate = self.memory.reuse_plan(result, record)
            if candidate is not None:
                templates.append(ReplayTemplate(record, candidate))
        if not templates:
            return (), None
        suffixes = [self.memory.actions(t.record.segment) for t in templates]
        action_count = max(map(len, suffixes))
        while True:
            cards = ["A = finish or abstain"]
            for i, (template, actions) in enumerate(zip(templates, suffixes), 1):
                record = template.record
                preview = self._actions(actions[:action_count])
                card = (f"{LABELS[i]} = {record.segment.render()}, {record.segment.length} firings, "
                        f"remaining {record.cost:g}, makespan with this prefix "
                        f"{template.candidate.expected_cost:g}")
                if preview:
                    label = "suffix" if action_count >= len(actions) else "starts"
                    card += f", {label} {preview}"
                cards.append(card)
            messages = self._messages(feedback, anchor, "\n".join(cards),
                                      "Select the continuations worth reusing as schedule templates. "
                                      "Order them by relevance and finish with A. You may abstain.")
            if action_count == 0 or self.prompt_fits(messages):
                break
            action_count //= 2
        n = len(cards)

        def available(prefix):
            return [0] if 0 in prefix else [0] + [i for i in range(1, n) if i not in prefix]

        plan, sha = self.draw(messages, "replay_reuse", n, n, available)
        return tuple(templates[i - 1] for i in plan[:plan.index(0)]), sha

    def render_template(self, template: ReplayTemplate) -> str:
        split = len(template.candidate.actions) - template.record.segment.length
        prefix = self._actions(template.candidate.actions[:split])
        suffix = self._actions(template.candidate.actions[split:])
        return (f"Selected reusable suffix {template.record.segment.render()} at cut {split}. "
                f"Anchor prefix: {prefix or '(initial state)'}. Suffix: {suffix}. "
                f"Expected makespan of the complete template: {template.candidate.expected_cost:g}.")
