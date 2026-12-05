"""Priority-dispatching reference values, for display only.

The four reference rules (SPT / SRPT / LRPT / FIFO) and the shipped PPO network's
greedy rollout are reported next to the run's final makespan so a reader can
calibrate how good a result is.  They are **not** an input to anything: the agent
never sees them, the controller never sees them, they do not select candidates,
and they do not set the stopping rule.  They are computed after a run, or at the
end of it, and written only into the report.

SPT is the classic greedy shortest-processing-time rule, so ``SPT`` covers the
"greedy dispatching" row; ``PPO-greedy`` is the learned baseline decoded with
argmax, which is a different and stronger reference.
"""

from __future__ import annotations

from typing import Dict, Optional

from rss.replay.exec import run_rule

REFERENCE_RULES = ("SPT", "SRPT", "LRPT", "FIFO")
_CACHE: Dict[str, dict] = {}


def reference_table(instance: str, include_ppo: bool = True) -> dict:
    """Makespans of the reference dispatchers on one instance (cached)."""
    key = (instance, include_ppo)
    if key in _CACHE:
        return _CACHE[key]
    out: Dict[str, Optional[float]] = {}
    for name in REFERENCE_RULES:
        tr = run_rule(instance, name)
        out[name] = tr.J
    if include_ppo:
        try:
            from rss.core.sim import Sim, make_agent, make_nn_policy, rollout
            res = rollout(Sim(instance), make_nn_policy(make_agent(instance)))
            out["PPO-greedy"] = (float(res["makespan"])
                                 if res.get("success") else None)
        except Exception:
            out["PPO-greedy"] = None
    rules = [v for k, v in out.items() if k in REFERENCE_RULES and v is not None]
    out["best_PDR"] = min(rules) if rules else None
    allv = [v for k, v in out.items()
            if k not in ("best_PDR", "best_any") and v is not None]
    out["best_any"] = min(allv) if allv else None
    _CACHE[key] = out
    return out


def best_pdr(instance: str) -> Optional[float]:
    return reference_table(instance).get("best_PDR")
