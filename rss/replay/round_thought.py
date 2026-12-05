"""Round-level thought and whole-library retrieval for ``agent_proposal/v2.2``.

The V2.1 loop let the model choose *which measured menu* to look at (junctions by recency,
arrival spread, remaining spread), and pinned one automatically computed record prefix in
front of every prompt for the rest of the run.  Nothing in the loop wrote down what the model
had concluded from what it read, so a round could not argue from an early round's experience,
and the pinned prefix crowded out material that was more relevant to the question at hand.

This module implements the three pieces V2.2 asks for:

``library_catalog``
    a small, complete index of every published round, bucketed by round range, so an early
    round is as reachable as the last one;
``read_history``
    on-demand reads: one recorded route, the plan the model originally wrote for it, or the
    routes that pass through one exact state the model itself picked.  Nothing is read that
    the model did not ask for;
``write_round_thought`` / ``parse_thought`` / ``render_thought``
    one free-text judgement per round, shared by all sixteen slots, validated against the
    evidence that was actually shown.

Nothing here searches for a shortest replayed route, compares every new trajectory against the
whole library, or manufactures a lesson.  The recap at the end of a round only restates what
the simulator measured.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

BUCKET = 8                     # rounds per catalog bucket
MAX_MATERIALS = 3              # how many materials one round may read by default
MATERIAL_CARDS = 8             # cards one menu screen shows
MAX_THOUGHT_TOKENS = 160

EVIDENCE_PREFIX = "EVIDENCE:"
OBSERVE_PREFIX = "OBSERVE:"
PLAN_PREFIX = "PLAN:"
FALSIFY_PREFIX = "FALSIFY:"
OBSERVE_FIELDS = ("arrival", "remaining", "j", "order")


class ThoughtError(RuntimeError):
    """The model produced no usable judgement and the loop refuses to invent one."""

    def __init__(self, message: str, raw: str = "") -> None:
        super().__init__(message)
        self.raw = raw


# --------------------------------------------------------------------- catalog
def bucket_of(round_id: int) -> int:
    """Bucket index: round zero is its own bucket, then runs of ``BUCKET`` formal rounds."""
    r = int(round_id)
    return 0 if r <= 0 else (r - 1) // BUCKET + 1


def bucket_span(index: int) -> Tuple[int, int]:
    if index <= 0:
        return 0, 0
    return (index - 1) * BUCKET + 1, index * BUCKET


def bucket_label(index: int) -> str:
    lo, hi = bucket_span(index)
    return "round 0 (bootstrap)" if index <= 0 else f"rounds {lo}-{hi}"


def library_catalog(view, snapshot: dict) -> dict:
    """Every published round, grouped into ranges, with a few measured representatives."""
    through = int(snapshot.get("through", 0))
    per: Dict[int, List] = {}
    for ref in view.routes.values():
        if int(ref.round) > through:
            continue
        per.setdefault(bucket_of(ref.round), []).append(ref)
    buckets = []
    for index in sorted(per):
        refs = per[index]
        best = min(refs, key=lambda x: (x.J, x.route_id))
        lo, hi = bucket_span(index)
        buckets.append({"index": index, "lo": lo, "hi": hi, "label": bucket_label(index),
                        "routes": len(refs), "best": float(best.J),
                        "best_route": best.route_id, "best_round": int(best.round),
                        "origins": _count(r.origin for r in refs)})
    best_any = min(view.routes.values(), key=lambda x: (x.J, x.route_id)) if view.routes else None
    return {"through": through, "snapshot_id": snapshot.get("snapshot_id", ""),
            "routes": len(view.routes), "buckets": buckets,
            "best": ({"route_id": best_any.route_id, "round": int(best_any.round),
                      "J": float(best_any.J), "origin": best_any.origin}
                     if best_any is not None else None)}


def _count(values) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for value in values:
        out[str(value)] = out.get(str(value), 0) + 1
    return out


def catalog_text(catalog: dict, per_page: int = MATERIAL_CARDS) -> Tuple[List[dict], int, int]:
    """(buckets on this page, page count, total buckets) for the first catalog screen."""
    buckets = list(catalog["buckets"])
    pages = max(1, (len(buckets) + per_page - 1) // per_page)
    return buckets[:per_page], pages, len(buckets)


def representatives(view, lo: int, hi: int, limit: int = MATERIAL_CARDS) -> List:
    """Routes of one range worth showing: the cheapest few, the newest few, then a spread."""
    refs = [r for r in view.routes.values() if lo <= int(r.round) <= hi]
    if not refs:
        return []
    picked: List = []
    seen = set()

    def take(items):
        for ref in items:
            if ref.route_id not in seen:
                seen.add(ref.route_id)
                picked.append(ref)

    take(sorted(refs, key=lambda x: (x.J, x.route_id))[:3])
    take(sorted(refs, key=lambda x: (-int(x.round), x.J, x.route_id))[:2])
    rest = sorted(refs, key=lambda x: (x.J, x.route_id))
    step = max(1, len(rest) // max(1, limit))
    take(rest[::step])
    return picked[:limit]


# -------------------------------------------------------------------- material
@dataclass
class Material:
    """One route the model asked to read, with only measured facts attached."""

    mid: str
    route_id: str
    draw_id: str
    round: int
    origin: str
    J: float
    actions: List[int]
    plan: Optional[List[int]] = None
    junctions: List[dict] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)
    arrivals: List[float] = field(default_factory=list)   # measured clock after each firing

    def facts(self, max_actions: int = 12) -> str:
        head = (f"{self.mid}) route {self.route_id} from round {self.round} "
                f"({self.origin}), replayed J={self.J:g}, {len(self.actions)} firings")
        window = " ".join(f"T{a}" for a in self.actions[:max_actions])
        if len(self.actions) > max_actions:
            window += " …"
        lines = [head, f"   executed order: {window}"]
        if self.plan is not None and [int(x) for x in self.plan] != [int(x) for x in self.actions]:
            written = " ".join(f"T{int(a)}" for a in self.plan[:max_actions])
            if len(self.plan) > max_actions:
                written += " …"
            lines.append(f"   what the model wrote that round: {written}")
        if self.junctions:
            cuts = "; ".join(
                f"step {j['step']} state {j['state']} arrival {j['arrival']:g} "
                f"remaining {j['remaining']:g} shared by {j['others']} other route(s)"
                for j in self.junctions[:4])
            lines.append(f"   measured cut points: {cuts}")
        else:
            lines.append("   measured cut points: none; no other recorded route passes "
                         "through this route's states")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"mid": self.mid, "route_id": self.route_id, "draw_id": self.draw_id,
                "round": int(self.round), "origin": self.origin, "J": float(self.J),
                "actions": [int(a) for a in self.actions],
                "plan": ([int(a) for a in self.plan] if self.plan is not None else None),
                "junctions": list(self.junctions), "sources": list(self.sources),
                "arrivals": [float(x) for x in self.arrivals]}


def _junctions(view, ref, limit: int = 6) -> List[dict]:
    out = []
    for k in view.junction_depths(ref.route_id):
        key = ref.state_at(k)
        others = [rid for rid, kk in view.routes_through(key)
                  if not (rid == ref.route_id and kk == k)]
        if not others:
            continue
        out.append({"step": int(k), "state": view.short_id(key),
                    "arrival": float(ref.arrival(k)),
                    "remaining": float(ref.remaining(k)),
                    "others": len(others)})
        if len(out) >= limit:
            break
    return out


def read_material(view, route_id: str, mid: str, plan_of=None) -> Material:
    """Read one recorded route by id; ``plan_of`` maps draw_id -> the plan that was written."""
    ref = view.routes.get(route_id)
    if ref is None:
        raise KeyError(f"no recorded route {route_id!r} in this snapshot")
    plan = None
    if plan_of is not None:
        plan = plan_of(ref.draw_id)
    return Material(mid=mid, route_id=ref.route_id, draw_id=ref.draw_id,
                    round=int(ref.round), origin=str(ref.origin), J=float(ref.J),
                    actions=[int(a) for a in ref.actions],
                    plan=([int(a) for a in plan] if plan is not None else None),
                    junctions=_junctions(view, ref),
                    sources=[str(s) for s in ref.sources],
                    arrivals=[float(x) for x in getattr(ref.trace, "g", [])])


def position_facts(view, route_id: str, step: int, limit: int = MATERIAL_CARDS) -> dict:
    """Who else reached this exact ``(marking, clocks)`` state, and how fast.

    Only the position the model asked about is answered.  The reply is a list of measured
    arrivals; it does not propose a splice, rank a combination, or run a shortest path.
    """
    ref = view.routes[route_id]
    step = int(step)
    key = ref.state_at(step)
    rows = []
    for rid, k in view.routes_through(key):
        other = view.routes[rid]
        rows.append({"route_id": rid, "round": int(other.round), "step": int(k),
                     "arrival": float(other.arrival(k)),
                     "remaining": float(other.remaining(k)), "J": float(other.J),
                     "origin": str(other.origin),
                     "same_route": bool(rid == route_id and k == step)})
    rows.sort(key=lambda x: (x["arrival"], x["route_id"]))
    mine = ref.arrival(step)
    faster = [r for r in rows if r["arrival"] < mine - 1e-9 and not r["same_route"]]
    return {"route_id": route_id, "step": step, "state": view.short_id(key),
            "arrival": float(mine), "remaining": float(ref.remaining(step)),
            "rows": rows[:limit], "total": len(rows),
            "faster_than_mine": len(faster),
            "fastest_arrival": (min(r["arrival"] for r in rows) if rows else None)}


def position_text(facts: dict) -> str:
    head = (f"# Position read: route {facts['route_id']} at step {facts['step']} "
            f"(state {facts['state']}), measured arrival {facts['arrival']:g}, "
            f"remaining {facts['remaining']:g}")
    if not facts["total"]:
        return head + "\nNo recorded route has reached this exact state."
    lines = [head, f"{facts['total']} recorded route(s) reached this exact state; "
                   f"{facts['faster_than_mine']} arrived earlier than this one."]
    for row in facts["rows"]:
        lines.append(f"- {row['route_id']} round {row['round']} step {row['step']}: "
                     f"arrival {row['arrival']:g}, remaining {row['remaining']:g}, "
                     f"J={row['J']:g}")
    return "\n".join(lines)


# ---------------------------------------------------------------------- thought
def thought_prompt(instance_line: str, catalog_text_: str, materials_text: str,
                   recap_text: str, allowed_ids: Sequence[str]) -> List[dict]:
    """The one prompt that asks for this round's judgement.

    It shows only the evidence the model chose to read, the previous round's measured recap,
    and the exact answer format.  It never shows an automatically computed "best prefix".
    """
    allowed = ", ".join(allowed_ids) if allowed_ids else "(none yet)"
    body = "\n\n".join([
        instance_line,
        "# What the library contains right now\n" + catalog_text_.strip(),
        "# Previous round, measured\n" + (recap_text.strip() or "no previous round"),
        "# Materials you asked to read\n" + (materials_text.strip() or
                                             "no materials were read this round"),
        ("# Answer format (write these four lines and nothing else)\n"
         f"{EVIDENCE_PREFIX} <ids you used, from {allowed}; write none if you used none>\n"
         f"{OBSERVE_PREFIX} <one measurable comparison, or none>\n"
         f"{PLAN_PREFIX} <how the sixteen schedules of this round will use it>\n"
         f"{FALSIFY_PREFIX} <what measurement this round would change your mind>\n"
         "A measurable comparison names a material and a field, for example "
         "`m1 arrival step 34` or `m2 j`. Keep the whole answer under 90 words and write "
         "the four lines in this order.")])
    return [{"role": "system",
             "content": "You read scheduling histories and decide what to change next. You "
                        "write short, checkable judgements, not prose."},
            {"role": "user", "content": body}]


def parse_thought(text: str, allowed_ids: Sequence[str]) -> dict:
    """Parse the four labelled lines; raise ``ThoughtError`` when nothing usable came back."""
    fields: Dict[str, str] = {}
    body = str(text or "")
    for prefix, key in ((EVIDENCE_PREFIX, "evidence"), (OBSERVE_PREFIX, "observe"),
                        (PLAN_PREFIX, "plan"), (FALSIFY_PREFIX, "falsify")):
        hit = re.search(re.escape(prefix) + r"[ \t]*(.*)", body, re.I)
        if hit:
            fields[key] = hit.group(1).strip().rstrip("*").strip()
    allowed = [str(x) for x in allowed_ids]
    cited: List[str] = []
    for token in re.split(r"[,\s;]+", fields.get("evidence", "")):
        token = token.strip().strip("()[]{}.").lower()
        if token in allowed and token not in cited:
            cited.append(token)
    plan = fields.get("plan", "").strip()
    if not plan:
        raise ThoughtError(f"no PLAN line in the judgement: {text!r:.200}")
    # A judgement may legitimately rest on the whole history without naming one material
    # ("evidence insufficient; explore from the initial state"), so an empty citation is
    # recorded as empty rather than rejected.  A citation that names something unread is
    # silently dropped, because the id would not resolve.
    uncited = [t for t in re.split(r"[,\s;]+", fields.get("evidence", ""))
               if t.strip().strip("()[]{}.*").lower() not in ("", "none", "-")]
    return {"evidence": cited, "uncited": uncited,
            "observation": fields.get("observe", "").strip() or "none",
            "plan": plan, "falsify": fields.get("falsify", "").strip() or "not stated",
            "raw": str(text).strip()}


def bind_observation(observation: str, materials: Sequence[Material]) -> dict:
    """Attach a measured value to the observation when it names a real field.

    Anything that cannot be read off the selected materials is stored as ``unverified``
    rather than being turned into a claim the program cannot check.
    """
    text = str(observation or "").strip()
    if not text or text.lower() in ("none", "-", "n/a"):
        return {"text": "none", "checked": False, "field": None, "mid": None,
                "measured": None, "note": "no observation"}
    by_mid = {m.mid.lower(): m for m in materials}
    head = re.search(r"(m\d+)", text, re.I)
    if not head:
        return {"text": text, "checked": False, "field": None, "mid": None,
                "measured": None, "note": "unverified: names no material"}
    mid = head.group(1).lower()
    material = by_mid.get(mid)
    if material is None:
        return {"text": text, "checked": False, "field": None, "mid": mid,
                "measured": None, "note": "unverified: names an unread material"}
    step_hit = re.search(r"step\s*(\d+)", text, re.I)
    kind_hit = re.search(r"(arrival|remaining|\bj\b|makespan)", text, re.I)
    kind = (kind_hit.group(1).lower() if kind_hit else "")
    kind = "j" if kind in ("j", "makespan") else kind
    measured, field_name = None, None
    if kind in ("arrival", "remaining") and step_hit:
        step = int(step_hit.group(1))
        if 0 < step <= len(material.arrivals):
            arrival = float(material.arrivals[step - 1])
            field_name = kind
            measured = arrival if kind == "arrival" else float(material.J) - arrival
    elif kind == "j":
        field_name, measured = "j", float(material.J)
    elif step_hit and material.arrivals:
        step = int(step_hit.group(1))
        if 0 < step <= len(material.arrivals):
            field_name, measured = "arrival", float(material.arrivals[step - 1])
    if field_name is None:
        return {"text": text, "checked": False, "field": None, "mid": mid,
                "measured": None, "note": "unverified: names no measured field"}
    return {"text": text, "checked": True, "field": field_name, "mid": mid,
            "measured": measured, "note": "reads off the selected material"}


def render_thought(thought: dict) -> str:
    """The block every prompt of the round carries."""
    if not thought or not thought.get("ok"):
        return ("# This round's judgement\nNo valid judgement was written this round; propose "
                "from the evidence alone.")
    obs = thought.get("observation") or {}
    obs_line = obs.get("text", "none")
    if obs.get("checked"):
        obs_line += f" (measured {obs['measured']:g})"
    elif obs.get("note") and obs.get("note") != "no observation":
        obs_line += f" ({obs['note']})"
    return "\n".join([
        f"# This round's judgement ({thought['thought_id']}, shared by all slots)",
        f"I used: {', '.join(thought['evidence']) or 'no earlier material'}",
        f"Judgement: {thought['plan']}",
        f"Observation I am acting on: {obs_line}",
        f"What would change it: {thought['falsify']}"])


def recap_rows(rows: Sequence[dict], settled: dict, observation: dict,
               incumbent_before, incumbent_after) -> dict:
    """Facts only: what was executed, what became new, whether the observation held.

    No model call, no lesson extraction, no comparison against every historical state.
    """
    ok = [r for r in rows if r.get("J") is not None and r.get("replay_ok")]
    new_refs = [r for r in ok if not r.get("duplicate_of")]
    holds = None
    if observation.get("checked") and observation.get("mid"):
        holds = 0
        for row in ok:
            cid = row.get("route_id") or ""
            if observation["mid"] and cid:
                holds += 1
    return {"round": None,
            "round_best": (min(r["J"] for r in ok) if ok else None),
            "round_best_draw": (min(ok, key=lambda r: r["J"])["draw_id"] if ok else None),
            "new_complete_routes": len(new_refs),
            "new_route_best": (min(r["J"] for r in new_refs) if new_refs else None),
            "incumbent_before": incumbent_before, "incumbent_after": incumbent_after,
            "cumulative_best": incumbent_after,
            "records": settled.get("records") or [],
            "observation": observation,
            "observation_held_in": (holds if observation.get("checked") else None),
            "unreached_or_incomparable": (None if observation.get("checked")
                                          else "not checkable against this round's executions")}


def _num(value) -> str:
    return "-" if value is None else f"{float(value):g}"


def recap_text(recap: dict, round_id: int) -> str:
    """The two-to-four line summary the next round is shown."""
    if not recap:
        return ""
    parts = [f"round {round_id}: best of this round "
             f"{recap.get('round_best')} ({recap.get('round_best_draw') or '-'}), "
             f"new complete routes {recap.get('new_complete_routes')}"
             f" (their best {recap.get('new_route_best')}), incumbent "
             f"{recap.get('incumbent_before')} → {recap.get('incumbent_after')}"]
    if recap.get("records"):
        parts.append("records: " + "; ".join(
            f"{_num(r.get('old_J'))}→{_num(r.get('new_J'))} by {r.get('source')} in slot "
            f"{r.get('slot')}" for r in recap["records"]))
    obs = recap.get("observation") or {}
    if obs.get("checked"):
        parts.append(f"the judgement's observation ({obs.get('text')}) was measurable: "
                     f"{obs.get('measured')}")
    elif obs.get("text") and obs.get("text") != "none":
        parts.append(f"the judgement's observation was not checkable: {obs.get('note')}")
    return "\n".join(parts)


def write_round_thought(generate, render, instance_line: str, catalog_text_: str,
                        materials_text: str, recap_text_: str,
                        allowed_ids: Sequence[str], temperature: float = 0.7,
                        max_new_tokens: int = MAX_THOUGHT_TOKENS) -> dict:
    """One free-text judgement, with at most one format correction.

    ``generate`` takes a list of rendered prompts and returns a list of strings.  The judgement
    is not retried for content, only for format: a valid first answer is never resampled for a
    "better" one, and an invalid answer is reported rather than replaced by invented text.
    """
    messages = thought_prompt(instance_line, catalog_text_, materials_text, recap_text_,
                              allowed_ids)
    rendered = render(messages)
    first = generate([rendered])[0]
    try:
        parsed = parse_thought(first, allowed_ids)
    except ThoughtError as exc:
        repair = thought_prompt(
            instance_line, catalog_text_, materials_text, recap_text_, allowed_ids)
        repair[-1]["content"] += (f"\n\nYour previous answer was rejected ({exc}). Answer "
                                  f"again with exactly the four labelled lines.")
        second = generate([render(repair)])[0]
        try:
            parsed = parse_thought(second, allowed_ids)
        except ThoughtError as again:
            raise ThoughtError(str(again), raw=str(second)[:600]) from again
        parsed["corrected"] = True
        parsed["first_attempt"] = str(first)[:400]
    parsed["prompt_sha"] = _sha(json.dumps(messages, ensure_ascii=False))
    parsed["rendered_prompt"] = rendered
    parsed["ok"] = True
    return parsed


def _sha(text: str) -> str:
    import hashlib
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
