"""Diagnosers: turn an evidence package into concrete, executable edits.

Two implementations share one interface, because the paper has to separate "the frozen
model is doing something" from "the evidence pipeline is doing something":

* :class:`RuleDiagnoser` -- hand-written operator library.  No language model at all.
  This is the D-arm and the control for P3.
* :class:`LLMDiagnoser`  -- a frozen instruct model reading the rendered package.

Both emit :class:`Edit` objects.  Nothing here is allowed to touch the simulator: an edit
is a proposal, and only the simulator decides whether it helped.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .backends import ChatBackend
from .evidence import EvidencePackage, fit_weights
from .harness import EDIT_OPS, Harness

SKIP_FEATURES = ("b_nn",)


@dataclass
class Edit:
    op: str
    payload: dict = field(default_factory=dict)
    why: str = ""
    source: str = "rule"
    refs: Dict[str, float] = field(default_factory=dict)

    def key(self) -> str:
        """Identity used to avoid re-proposing an edit that was already measured.

        Canonical per op: the raw proposal and its legalised form must hash the same,
        otherwise a rejected edit is proposed again every time the queue drains.
        """
        p = self.payload or {}
        if self.op == "set_weight":
            ch = {str(k): round(float(v), 3) for k, v in (p.get("changes") or {}).items()}
            canon = [self.op, sorted(ch.items())]
        elif self.op == "fit_rule":
            feats = sorted(str(f) for f in (p.get("features") or []))
            canon = [self.op, feats, round(float(p.get("l2", 0.0)), 4),
                     str(p.get("source", "cf"))]
        else:
            canon = [self.op, sorted((str(k), v) for k, v in p.items())]
        return json.dumps(canon, sort_keys=True, default=str)

    def to_dict(self) -> dict:
        return {"op": self.op, "payload": self.payload, "why": self.why,
                "source": self.source}


class Diagnoser:
    name = "base"

    def propose(self, pkg: EvidencePackage, harness: Harness, k: int,
                rejected: Optional[Sequence[Edit]] = None) -> List[Edit]:
        raise NotImplementedError


# ------------------------------------------------------------------ hand-written
class RuleDiagnoser(Diagnoser):
    """Deterministic operator library.

    Reads exactly the same summary the language model reads (``direction`` / ``support``)
    and applies three fixed operators.  It exists so that P3 -- "the model beats a hand
    written operator library" -- is testable rather than asserted.
    """

    name = "rule"

    #: regularisation ladder.  The response is strongly non-monotone: at l2=0.05 the
    #: fitted rule was 5.7% worse than the seed, at l2=0.2 it was 13.1% better, so trying
    #: a small ladder is an operator in its own right, not a hyper-parameter detail.
    L2_LADDER = (0.05, 0.2, 0.5)

    def __init__(self, min_support: float = 0.6, min_margin: float = 0.12):
        self.min_support = min_support
        self.min_margin = min_margin

    def propose(self, pkg, harness, k, rejected=None):
        ctrl = harness.controller
        banned = {e.key() for e in (rejected or [])}
        out: List[Edit] = []

        ranked = sorted(((f, v) for f, v in pkg.direction.items() if f not in SKIP_FEATURES),
                        key=lambda kv: -abs(kv[1]))
        strong = [(f, v) for f, v in ranked
                  if abs(v) >= self.min_margin
                  and pkg.support.get(f, 0.0) >= self.min_support]

        # op 1 -- fit the whole vector, at several strengths, from either evidence source
        if "fit_rule" in harness.edit_grammar and (len(pkg.pairs) >= 12 or pkg.path_pairs):
            ladder = [("cf", self.L2_LADDER[0]), ("cf", self.L2_LADDER[1]),
                      ("path", 0.2), ("cf", self.L2_LADDER[2]), ("path", 0.05)]
            for source, l2 in ladder[: max(1, k - 2)]:
                if source == "path" and not pkg.path_pairs:
                    continue
                out.append(Edit("fit_rule", {"l2": l2, "source": source},
                                why=f"rank the {source} preference pairs at l2={l2}",
                                refs={f: v for f, v in strong[:4]}))

        # op 2 -- tilt the dominant feature when the evidence names one
        if "set_weight" in harness.edit_grammar and strong:
            f, v = strong[0]
            delta = float(np.clip(0.35 * np.sign(v), -ctrl.max_abs_delta, ctrl.max_abs_delta))
            out.append(Edit("set_weight", {"changes": {f: round(delta, 3)}},
                            why=f"direction {v:+.2f} with support "
                                f"{pkg.support.get(f, 0.0):.2f} favours a higher weight",
                            refs={f: v}))

        # op 3 -- change how the evidence budget is allocated.  A sharper rule narrows the
        # tree (measured: the searched best got worse when the rule got better), so the
        # exploration temperature is the lever that has to move when rule edits stall.
        if "search_config" in harness.edit_grammar:
            if pkg.reduction < 0.02:
                out.append(Edit("search_config",
                                {"cf_per_round": int(ctrl.cf_per_round * 1.5)},
                                why=f"search reduced the seed by only {pkg.reduction*100:.1f}%",
                                refs={"reduction": pkg.reduction}))
            else:
                out.append(Edit("search_config",
                                {"prior_temperature": round(min(3.0, ctrl.prior_temperature * 1.8), 3)},
                                why="the rule steers rollouts sharply, which narrows the tree; "
                                    "flatten the prior so the collector explores more",
                                refs={"reduction": pkg.reduction}))

        return [e for e in out if e.key() not in banned][:k]


# ------------------------------------------------------------------------- LLM
_JSON_RE = re.compile(r"\{.*\}", re.S)


class LLMDiagnoser(Diagnoser):
    """Frozen instruct model reading the evidence package.

    One call per round, never per step.  The model writes *prescriptions* (weight edits,
    a request to fit, a search-config change), and the simulator checks them; the model
    never sees a score it did not earn.
    """

    name = "llm"

    def __init__(self, backend: ChatBackend, temperature: float = 0.7,
                 max_new_tokens: int = 640, fallback: Optional[Diagnoser] = None):
        self.backend = backend
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.fallback = fallback
        self.calls = 0
        self.parsed = 0
        self.last_lesson = ""

    # ------------------------------------------------------------------ parsing
    def _parse(self, text: str, harness: Harness) -> List[Edit]:
        if not text:
            return []
        m = _JSON_RE.search(text)
        if not m:
            return []
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return []
        self.last_lesson = str(obj.get("lesson", "")).strip()[:400]
        out: List[Edit] = []
        for raw in obj.get("edits") or []:
            if not isinstance(raw, dict):
                continue
            op = str(raw.get("op", "")).strip()
            if op not in EDIT_OPS or op not in harness.edit_grammar:
                continue
            why = str(raw.get("why", "")).strip()[:300]
            if op == "set_weight":
                ch = raw.get("changes") or raw.get("weights") or {}
                if not isinstance(ch, dict) or not ch:
                    continue
                clean = {}
                for f, d in ch.items():
                    try:
                        clean[str(f)] = float(d)
                    except (TypeError, ValueError):
                        continue
                if not clean:
                    continue
                out.append(Edit("set_weight", {"changes": clean}, why=why, source="llm"))
            elif op == "fit_rule":
                feats = raw.get("features") or []
                if not isinstance(feats, list):
                    feats = []
                try:
                    l2 = float(raw.get("l2", harness.controller.l2))
                except (TypeError, ValueError):
                    l2 = harness.controller.l2
                source = str(raw.get("source", "cf")).strip().lower()
                if source not in ("cf", "path"):
                    source = "cf"
                out.append(Edit("fit_rule",
                                {"features": [str(f) for f in feats], "l2": l2,
                                 "source": source},
                                why=why, source="llm"))
            elif op == "search_config":
                pay = {}
                for key in ("cf_per_round", "c_puct"):
                    if key in raw:
                        try:
                            pay[key] = float(raw[key])
                        except (TypeError, ValueError):
                            pass
                if not pay:
                    continue
                out.append(Edit("search_config", pay, why=why, source="llm"))
        if out:
            self.parsed += 1
        return out

    # ------------------------------------------------------------------ propose
    def propose(self, pkg, harness, k, rejected=None):
        banned = {e.key() for e in (rejected or [])}
        rejected_txt = "none"
        if rejected:
            rejected_txt = json.dumps([{"edit": e.to_dict()["payload"], "why": e.why}
                                       for e in list(rejected)[-4:]], ensure_ascii=False)
        msgs = [
            {"role": "system", "content": harness.system_prompt()},
            {"role": "user", "content":
                "Evidence package:\n" + pkg.render()
                + "\n\nEdits already measured and rejected (do not repeat, they are in "
                  "the ledger):\n" + rejected_txt
                + f"\n\nWrite at most {k} edits."},
        ]
        text = self.backend.chat(msgs, max_new_tokens=self.max_new_tokens,
                                 temperature=self.temperature, json_only=True)
        self.calls += 1
        edits = [e for e in self._parse(text, harness) if e.key() not in banned]
        if not edits and self.fallback is not None:
            return self.fallback.propose(pkg, harness, k, rejected)
        return edits[:k]


# ------------------------------------------------------------------- apply logic
def legalize(edit: Edit, harness: Harness, pkg: EvidencePackage) -> Optional[Edit]:
    """Grammar check + magnitude clamp.  Returns None when the edit cannot be executed.

    Two failure modes are deliberately hard-wired here because both were observed:
    unbounded deltas deadlock whole families, and edits that touch many features at once
    cannot be attributed to any piece of evidence.
    """
    ctrl = harness.controller
    if edit.op not in harness.edit_grammar:
        return None
    if edit.op == "set_weight":
        ch = edit.payload.get("changes") or {}
        items = sorted(((abs(float(d)), f, float(d)) for f, d in ch.items()
                        if f not in SKIP_FEATURES), reverse=True)
        if not items:
            return None
        keep = items[: max(1, ctrl.max_feature_edits)]
        clean = {}
        for _, f, d in keep:
            d = float(np.clip(d, -ctrl.max_abs_delta, ctrl.max_abs_delta))
            if abs(d) > 1e-6:
                clean[f] = round(d, 3)
        if not clean:
            return None
        return Edit("set_weight", {"changes": clean}, why=edit.why, source=edit.source,
                    refs=edit.refs)
    if edit.op == "fit_rule":
        feats = [f for f in (edit.payload.get("features") or [])
                 if f not in SKIP_FEATURES and f in pkg.direction]
        l2 = float(np.clip(float(edit.payload.get("l2", ctrl.l2)), 1e-3, 1.0))
        source = str(edit.payload.get("source", "cf"))
        if source not in ("cf", "path"):
            source = "cf"
        if source == "cf" and len(pkg.pairs) < 8:
            return None
        if source == "path" and len(pkg.path_pairs) < 8:
            return None
        return Edit("fit_rule", {"features": feats, "l2": l2, "source": source},
                    why=edit.why, source=edit.source, refs=edit.refs)
    if edit.op == "search_config":
        pay = dict(edit.payload)
        if "cf_per_round" in pay:
            pay["cf_per_round"] = int(np.clip(float(pay["cf_per_round"]),
                                              ctrl.cf_per_round * 0.5,
                                              ctrl.cf_per_round * 4.0))
        if "c_puct" in pay:
            pay["c_puct"] = round(float(np.clip(float(pay["c_puct"]), 0.1, 5.0)), 3)
        if "prior_temperature" in pay:
            pay["prior_temperature"] = round(
                float(np.clip(float(pay["prior_temperature"]), 0.1, 3.0)), 3)
        if "seeds" in pay:
            seeds = [str(s) for s in (pay["seeds"] or [])
                     if str(s) in ("harness", "SPT", "SRPT", "LRPT", "FIFO")]
            if not seeds:
                pay.pop("seeds")
            else:
                pay["seeds"] = seeds[:4]
        if not pay:
            return None
        return Edit("search_config", pay, why=edit.why, source=edit.source, refs=edit.refs)
    return None


def realize_rule(edit: Edit, harness: Harness, pkg: EvidencePackage) -> Dict[str, float]:
    """The rule that results from applying ``edit`` to the harness's current rule."""
    base = dict(harness.rule)
    if edit.op == "set_weight":
        for f, d in edit.payload["changes"].items():
            base[f] = float(np.clip(float(base.get(f, 0.0)) + float(d), -5.0, 5.0))
    elif edit.op == "fit_rule":
        allowed = edit.payload.get("features") or None
        w = fit_weights(pkg, allowed=allowed,
                        l2=float(edit.payload.get("l2", 0.05)),
                        source=str(edit.payload.get("source", "cf")))
        for f, v in w.items():
            base[f] = float(v)
        if "b_nn" not in base:
            base["b_nn"] = 0.0
    return base
