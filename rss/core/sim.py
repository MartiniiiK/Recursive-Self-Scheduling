"""Shared utilities: load the frozen policy, run deterministic rollouts, quick lookahead oracles.

Everything here is *read-only* with respect to the original project: we only import
PN / Environment / Network and never modify them in place.
"""
from __future__ import annotations

import importlib
import os
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# The simulator is a separate checkout, not a dependency of this repository.  The
# default is where it lives on this machine; set RSS_PN_ROOT to point anywhere else
# without editing code.
_PN_ROOT = os.environ.get("RSS_PN_ROOT", "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL")
SRC = os.path.join(_PN_ROOT, "LlamawithLora")
PNF = os.path.join(_PN_ROOT, "PNfiles")
MODELS = os.path.join(SRC, "summary/Training_result_03/Models")

if SRC not in sys.path:
    sys.path.insert(0, SRC)
import torch  # noqa: E402

Config = importlib.import_module("Config").Config
Config.PN_FILES_DIR = PNF
Config.USE_LLM_CRITIC = False  # shipped checkpoints were trained without the LLM critic
Config.AC_NET_TYPE = "gat"
PPOAgent = importlib.import_module("Agent").PPOAgent
PN_Environment = importlib.import_module("Environment").PN_Environment
PN = importlib.import_module("PN").PN

_AGENT_CACHE: Dict[str, object] = {}


def make_agent(pn_name: str):
    if pn_name in _AGENT_CACHE:
        return _AGENT_CACHE[pn_name]
    ckpt = os.path.join(MODELS, f"model_best_{pn_name}.pth")
    agent = PPOAgent()
    state = torch.load(ckpt, map_location=Config.DEVICE, weights_only=False)
    agent.net.load_state_dict(state, strict=False)
    agent.net.eval()
    _AGENT_CACHE[pn_name] = agent
    return agent


@torch.no_grad()
def nn_logits(agent, obs, action_mask: np.ndarray) -> np.ndarray:
    dyn, ctx = obs
    s = torch.tensor(np.asarray(dyn, dtype=np.float32), device=Config.DEVICE).unsqueeze(0)
    ctx_b = agent._stack_context([ctx])
    am = torch.tensor(np.asarray(action_mask, dtype=np.float32), device=Config.DEVICE).unsqueeze(0)
    logits, values = agent.net(s, ctx_b, am)
    return logits.squeeze(0).float().cpu().numpy(), float(values.item())


class Sim:
    """Thin wrapper that exposes cheap snapshot / restore on top of PN_Environment."""

    __slots__ = ("pn", "M", "R", "env", "t")

    def __init__(self, pn_name: str):
        self.pn = PN(pn_name)
        self.env = PN_Environment(pn_instance=self.pn)
        self.env.name = pn_name
        self.env.reset()
        self.M = self.env.state_M
        self.R = self.env.state_R
        self.t = 0

    def clone(self) -> "Sim":
        s = Sim.__new__(Sim)
        s.pn = self.pn
        s.env = None
        s.M = self.M
        s.R = self.R
        s.t = self.t
        return s

    def _sync_env(self):
        # PN_Environment.step only needs the PN object and M/R state.
        if self.env is None:
            self.env = PN_Environment(pn_instance=self.pn)
        self.env.state_M = self.M
        self.env.state_R = self.R

    def obs(self):
        self._sync_env()
        self.env.state_M = self.M
        self.env.state_R = self.R
        self.env._context_cache = self.env._context_cache or self.env._build_context()
        return self.env._get_obs(), self.env.get_action_mask()

    def step(self, action: int):
        self._sync_env()
        obs, am, r, done, info = self.env.step(int(action))
        self.M = self.env.state_M
        self.R = self.env.state_R
        self.t += 1
        return obs, am, r, done, info


Policy = Callable[[Sim, object, np.ndarray], int]


def make_nn_policy(agent, k: int = 0) -> Policy:
    """Greedy policy over network logits restricted to the top-k actions (k=0 -> all)."""

    def _policy(sim: Sim, obs, am: np.ndarray) -> int:
        logits, _ = nn_logits(agent, obs, am)
        valid = np.where(np.asarray(am) > 0)[0]
        if valid.size == 0:
            return 0
        order = valid[np.argsort(-logits[valid])]
        if k > 0:
            order = order[:k]
        return int(order[0])

    return _policy


def rollout(sim: Sim, policy: Policy, max_steps: int = 2000, until_goal_only: bool = True) -> dict:
    """Run to completion. Returns status / makespan / number of decision steps."""
    steps = 0
    info: dict = {}
    done = False
    while not done and steps < max_steps:
        obs, am = sim.obs()
        action = policy(sim, obs, am)
        obs, am, r, done, info = sim.step(action)
        steps += 1
    return {
        "success": bool(info.get("success", False)),
        "deadlock": bool(info.get("deadlock", False)),
        "timeout": bool(info.get("timeout", False)),
        "makespan": float(info["makespan"]) if info.get("success") else None,
        "steps": steps,
    }


def score_of(res: dict) -> float:
    """Scalar objective: feasible makespan, heavily penalised otherwise."""
    if res.get("success") and res.get("makespan") is not None:
        return float(res["makespan"])
    return 1e6 + 1e3 * float(res.get("steps", 0))
