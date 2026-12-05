"""Proposers: the mutation operator that the RSI loop applies to a dispatch program.

Two implementations share one interface:

* ``EvoProposer``  -- deterministic, operator-based, always available.  It samples a
  mutation operator whose probability is maintained by the *meta-reflection* step, so
  the improver itself improves.
* ``LLMProposer``  -- asks an OpenAI-compatible chat model to diagnose a failure trace
  and emit a JSON patch.  Falls back to ``EvoProposer`` whenever the model is absent or
  returns something unusable, so the loop never stalls.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .features import FEATURE_NAMES
from .program import DispatchProgram

OPERATORS = ["w_tilt", "w_random", "w_swap", "ove_search", "ove_drop", "combo"]


# --------------------------------------------------------------------------- brief
@dataclass
class Brief:
    instance: str
    baseline_makespan: float
    parent: Dict[str, object]
    parent_makespan: float
    improvement_pct: float
    bottleneck: List[dict]
    history: List[dict]
    insights: List[str]
    operator_hint: str
    archive_top: List[dict]
    feature_names: List[str]
    feature_gradient: Dict[str, float] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(self.__dict__, ensure_ascii=False, indent=1)


def build_bottleneck_report(run, pf, top_k: int = 6) -> List[dict]:
    """Steps where the schedule spends the most clock time -- the actionable evidence."""
    if not run.trace:
        return []
    rows = sorted(run.trace, key=lambda r: -r.delta)[:top_k]
    out = []
    for r in rows:
        out.append({
            "step": r.step,
            "chosen": r.chosen,
            "n_enabled": r.enabled_count,
            "clock_advance": round(r.delta, 3),
            "makespan_after": round(r.makespan_after, 3),
            "alternatives": [c for c in r.candidates if c != r.chosen][:6],
        })
    return out


# ---------------------------------------------------------------------- evolution
class EvoProposer:
    """Operator-based mutation driven by a learned operator prior."""

    def __init__(self, rng: random.Random, prior: Optional[Dict[str, float]] = None):
        self.rng = rng
        self.prior = dict(prior or {op: 1.0 / len(OPERATORS) for op in OPERATORS})

    def sample_operator(self, hint: Optional[str] = None) -> str:
        ops = list(self.prior.keys())
        w = [max(self.prior[o], 1e-3) for o in ops]
        if hint in self.prior:
            w[ops.index(hint)] *= 3.0
        return self.rng.choices(ops, weights=w, k=1)[0]

    def propose(self, parent: DispatchProgram, ctx) -> Tuple[DispatchProgram, str, str]:
        op = self.sample_operator(getattr(ctx, "operator_hint", None))
        child = parent.clone(generation=parent.generation + 1, parent=parent.name, operator=op)
        insight = ""

        if op == "w_tilt":
            grad: Dict[str, float] = getattr(ctx.memory, "feature_dir", {}) if hasattr(ctx, "memory") else {}
            ws = [1.0 + 4.0 * abs(grad.get(f, 0.0)) for f in FEATURE_NAMES]
            f = self.rng.choices(FEATURE_NAMES, weights=ws, k=1)[0]
            g = grad.get(f, 0.0)
            sign = (1.0 if g > 0 else -1.0) if abs(g) > 1e-6 else self.rng.choice([-1, 1])
            delta = sign * self.rng.choice([0.15, 0.3, 0.5, 0.8])
            child.weights[f] = child.weights.get(f, 0.0) + delta
            insight = f"tilt {f} by {delta:+.2f}"

        elif op == "w_random":
            for f in self.rng.sample(FEATURE_NAMES, k=min(3, len(FEATURE_NAMES))):
                child.weights[f] = child.weights.get(f, 0.0) + self.rng.gauss(0.0, 0.35)
            insight = "gaussian perturbation of three feature weights"

        elif op == "w_swap":
            f = self.rng.choice(FEATURE_NAMES)
            child.weights[f] = self.rng.choice([-1.5, -0.8, -0.4, 0.4, 0.8, 1.5])
            insight = f"reset weight of {f} to {child.weights[f]:+.2f}"

        elif op == "ove_search":
            step, act = ctx.best_override(parent)
            if step is None:
                f = self.rng.choice(FEATURE_NAMES)
                child.weights[f] = child.weights.get(f, 0.0) + self.rng.gauss(0.0, 0.35)
                insight = "override probe found no gain; perturbed weights instead"
            else:
                child.overrides[int(step)] = int(act)
                insight = f"force action {act} at step {step}"

        elif op == "ove_drop":
            if not child.overrides:
                f = self.rng.choice(FEATURE_NAMES)
                child.weights[f] = child.weights.get(f, 0.0) + self.rng.gauss(0, 0.4)
                insight = "no override to drop; perturbed weights instead"
            else:
                k = self.rng.choice(list(child.overrides))
                del child.overrides[k]
                insight = f"drop override at step {k}"

        else:  # combo
            f = self.rng.choice(FEATURE_NAMES)
            child.weights[f] = child.weights.get(f, 0.0) + self.rng.gauss(0.0, 0.4)
            step, act = ctx.best_override(parent)
            if step is not None:
                child.overrides[int(step)] = int(act)
                insight = f"perturb {f} and override step {step} with action {act}"
            else:
                insight = f"perturb {f}; no single-step override was profitable"

        child.name = f"{parent.name}#{op}"
        return child.project(), op, insight


# ---------------------------------------------------------------------------- LLM
SYSTEM_PROMPT = """You are the mutation operator of a recursive self-improvement loop for
Petri-net scheduling. You improve a *dispatch program*: it scores every enabled transition
with a linear combination of interpretable features and fires the best one. Lower makespan
is better; any deadlock is a catastrophic failure.

You are given:
  - the parent program (weights + forced-action overrides) and the makespan it achieves,
  - the bottleneck report (steps where the simulated clock advanced most),
  - the mutation history with measured outcomes (accepted / rejected / neutral),
  - accumulated insights from earlier instances,
  - the best programs found so far.

Return ONE JSON object, no prose outside it:
{
 "diagnosis": "why the parent loses time, referencing concrete steps/features",
 "insight": "one reusable lesson, phrased so it transfers to other Petri nets",
 "operator": "w_tilt | w_random | w_swap | ove_search | combo",
 "weights": {"<feature>": <number>, ...},   // FULL replacement set, omit to keep
 "overrides": {"<step>": "<transition>"}    // optional, replaces the parent's set
}

Rules:
  - feature names must come from the provided list; unknown names are dropped;
  - weights are clamped to [-5, 5]; keep the neural prior b_nn unless you have evidence
    that a structural feature should dominate;
  - an override is only legal if that transition is enabled at that step; prefer weight
    changes, which transfer across instances, over instance-specific overrides;
  - do not repeat a mutation that the history already marked as worse."""


class LLMProposer:
    def __init__(self, rng: random.Random, model: str, base_url: str, api_key: str,
                 timeout: float = 120.0, temperature: float = 0.9):
        self.rng = rng
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.fallback = EvoProposer(rng)
        self.calls = 0
        self.failures = 0

    @staticmethod
    def from_env(rng: random.Random) -> Optional["LLMProposer"]:
        base = os.environ.get("RSI_LLM_BASE_URL", "")
        model = os.environ.get("RSI_LLM_MODEL", "")
        key = os.environ.get("RSI_LLM_API_KEY", "")
        if not (base and model and key):
            return None
        return LLMProposer(rng, model=model, base_url=base, api_key=key)

    def _chat(self, brief: Brief) -> Optional[str]:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": brief.to_json()},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = json.loads(r.read().decode())
            self.calls += 1
            return body["choices"][0]["message"]["content"]
        except Exception as exc:  # pragma: no cover - network dependent
            self.failures += 1
            print(f"[LLMProposer] call failed: {exc}")
            return None

    def propose(self, parent: DispatchProgram, ctx) -> Tuple[DispatchProgram, str, str]:
        brief = ctx.build_brief(parent)
        raw = self._chat(brief)
        if not raw:
            return self.fallback.propose(parent, ctx)

        obj = _extract_json(raw)
        if not isinstance(obj, dict):
            return self.fallback.propose(parent, ctx)

        op = str(obj.get("operator", "llm_patch"))
        child = parent.clone(generation=parent.generation + 1, parent=parent.name, operator=op)

        w = obj.get("weights") or obj.get("set_weights")
        if isinstance(w, dict) and w:
            new_w: Dict[str, float] = {}
            for k, v in w.items():
                k = str(k)
                if k not in FEATURE_NAMES:
                    continue
                try:
                    new_w[k] = float(v)
                except (TypeError, ValueError):
                    continue
            if new_w:
                child.weights = new_w

        ov = obj.get("overrides")
        if isinstance(ov, dict):
            parsed: Dict[int, int] = {}
            for k, v in ov.items():
                try:
                    parsed[int(k)] = int(v)
                except (TypeError, ValueError):
                    continue
            if parsed:
                child.overrides = parsed

        if child.weights == parent.weights and child.overrides == parent.overrides:
            return self.fallback.propose(parent, ctx)

        child.name = f"{parent.name}#llm"
        child.note = str(obj.get("diagnosis", ""))[:300]
        return child.project(), op, str(obj.get("insight", ""))[:200]


def _extract_json(text: str) -> Optional[dict]:
    start = text.find("{")
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:
                        break
        start = text.find("{", start + 1)
    return None
