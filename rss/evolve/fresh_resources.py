"""Resource-role evidence from pairs of verified executions at shared timed states."""
from collections import defaultdict
from statistics import median
import json

import numpy as np

from rss.evolve.coordination import bindings
from rss.evolve.plan_experience import describe


def role(binding):
    return (binding["guard"], tuple(sorted(binding["conditions"])), bool(binding["lost_ready_start"]))


def competing_starts(exp, marking, timers, offered):
    """Distinct ready jobs that cannot both start on the remaining machine capacity."""
    net = exp.net
    marking = np.asarray(marking)
    timers = np.asarray(timers).reshape(exp.shape)
    ready = {}
    for t in offered:
        durations = [net.op_time[p] for p in exp.job_output[t] if net.op_time[p] > 0]
        if exp.takes[t] and durations and exp._wait(t, marking, timers) <= 1e-9:
            ready[t] = max(durations)
    for t, duration in ready.items():
        for u, other in ready.items():
            if t == u or any(marking[j] < net.minus[j,t]+net.minus[j,u]
                             for j in exp.job_input[t]):
                continue
            for place in exp.takes[t]:
                if place not in exp.takes[u] or marking[place] >= net.minus[place,t]+net.minus[place,u]:
                    continue
                size = "longer" if duration>other else "shorter" if duration<other else "equal"
                yield dict(guard="CONTENDED_START", first=int(t), waiter=int(u), place=int(place),
                           conditions=[size], lost_ready_start=True)


def measurements(fact):
    # A route change or incomparable endpoint would confound time saved with
    # different work. Both arms must have measured the physical event.
    if fact["route"] or not fact["join_state"]:
        return
    for binding in fact.get("competing_starts", ()):
        extra = fact["arm"]["overlap"] - fact["other"]["overlap"]
        yield binding, extra, fact["lead"], fact["finish"]
    for binding in fact["effects"]:
        if binding["effect"] is not None:
            yield binding, binding["effect"], fact["lead"], fact["finish"]


class ResourceMemory:
    def __init__(self):
        self.through = 0
        self.by_role = defaultdict(lambda: defaultdict(set))
        self.cache = {}
        self.summaries = {}

    def refresh(self, con, rr):
        for raw, in con.execute("select facts from system_coordination where round_id>? and round_id<?",
                                (self.through, rr)):
            fact = json.loads(raw)
            for binding, effect, lead, finish in measurements(fact):
                observations = self.by_role[role(binding)][fact["state"]]
                observations.add((effect, lead, finish))
        self.through = rr - 1
        self.cache.clear()
        self.summaries.clear()

    def matches(self, experience, state, marking, timers, offered):
        if not self.by_role or len(offered) < 2:
            return []
        key = state, tuple(sorted(offered))
        if key in self.cache:
            return self.cache[key]
        matches = []
        live = bindings(experience, marking, timers, offered)
        live.extend(competing_starts(experience, marking, timers, offered))
        for binding in live:
            signature = role(binding)
            states = self.by_role.get(signature, {})
            # One vote per different source state. Keep sources with failed or
            # mixed outcomes. A common archival trajectory cannot vote repeatedly.
            group = signature, state if state in states else None
            if group not in self.summaries:
                summaries = []
                for source, observations in states.items():
                    if source != state:
                        support = all(min(obs) > 0 for obs in observations)
                        summaries.append((median(o[0] for o in observations),
                                          median(o[2] for o in observations), support, source))
                self.summaries[group] = (dict(states=len(summaries),
                    supported=sum(r[2] for r in summaries), effect=median(r[0] for r in summaries),
                    finish=median(r[1] for r in summaries),
                    support_state=min((r[3] for r in summaries if r[2]), default=None),
                    other_state=min((r[3] for r in summaries if not r[2]), default=None))
                    if summaries else None)
            summary = self.summaries[group]
            if summary:
                matches.append(dict(binding=binding, **summary))
        self.cache[key] = matches
        return matches


def resource_text(cards):
    lines = []
    for c in cards:
        b = c["binding"]
        metric = "waiter start delay saved" if b["guard"] == "READY_WAITER" else "extra processing overlap"
        capacity = "another ready start loses capacity" if b["lost_ready_start"] else "no other ready start displaced"
        if b["guard"] == "CONTENDED_START":
            decision = (f"T{b['first']} vs ready T{b['waiter']} compete for P{b['place']}; "
                        f"chosen operation duration {b['conditions'][0]} relative to rival")
            metric = "extra parallel processing to the shared endpoint"
        else:
            decision = describe(b)
            if b["conditions"]:
                decision += " with " + ", ".join(c.lower().replace("_", " ") for c in b["conditions"])
        lines.append(f"{decision} ({capacity}). In other states with these roles, "
                     f"median {metric} {c['effect']:+g}, remaining makespan saved {c['finish']:+g}. "
                     f"Both improved consistently, with an endpoint lead, in {c['supported']}/{c['states']} states.")
    if lines:
        lines.insert(0, "Observed resource tradeoffs. Different states can have different outcomes:")
    return "\n".join(lines)


def fresh_resource_credit(parts, con):
    # Attribute physical evidence only after executing the action; resemblance
    # to a historical contention pattern alone has no reward.
    by_draw = defaultdict(dict)
    for part in parts:
        if part.get("fresh_root") and part.get("step_logps"):
            for k, action in enumerate(part["plan"]):
                by_draw[part["unit"]][part["start"]+k] = (part, k, action)
    audit = []
    for draw, tokens in by_draw.items():
        choices = defaultdict(list)
        for raw, in con.execute("select facts from system_coordination where draw_id=? and round_id=?",
                                (draw, next(iter(tokens.values()))[0]["fresh_round"])):
            fact = json.loads(raw)
            arm, other = fact["arm"], fact["other"]
            if arm["cut"] not in tokens:
                continue
            part, k, action = tokens[arm["cut"]]
            if action != arm["action"] or other["action"] not in part["allowed"](part["plan"][:k]):
                continue
            for b, effect, lead, finish in measurements(fact):
                if not (min(effect, lead, finish)>0 or max(effect, lead, finish)<0):
                    continue
                scale = max(1., arm["remaining"], other["remaining"])
                gain = min(abs(effect), abs(lead), abs(finish)) / scale
                choices[arm["cut"]].append(dict(draw=draw, cut=arm["cut"], action=action,
                    role=b["guard"], conditions=b["conditions"], lost_ready_start=b["lost_ready_start"],
                    rival=other["draw"], effect=effect,
                    endpoint_lead=lead, finish_lead=finish, advantage=gain if finish>0 else -gain))
        for cut, examples in choices.items():
            signs = {e["advantage"]>0 for e in examples}
            if len(signs)!=1:
                continue
            detail = min(examples,key=lambda e:(abs(e["advantage"]), e["role"], e["rival"]))
            part,k,_ = tokens[cut]
            # Existing interval evidence has priority. Sharing an action never
            # creates a second loss row or a second reward for the same evidence.
            detail["shown"] = k == 0 and any(
                card["binding"]["first"] == detail["action"] and card["binding"]["guard"] == detail["role"]
                and card["binding"]["conditions"] == detail["conditions"]
                and card["binding"]["lost_ready_start"] == detail["lost_ready_start"]
                for card in part.get("resource_cards", ()))
            value = detail["advantage"]/len(choices)
            if part.get("revision_weights") and part["revision_weights"][k]:
                if part["revision_weights"][k] * value > 0:
                    audit.append(dict(detail, weight=part["revision_weights"][k], shared_interval=True))
                continue
            if part.get("decision_mask") and part["decision_mask"][k]:
                if part["decision_advantage"] * value > 0:
                    audit.append(dict(detail, shared_interval=True))
                continue
            part.setdefault("opportunity_weights",[0.]*len(part["plan"]))[k] = value
            audit.append(dict(detail,weight=value))
    return audit
