"""A DQN baseline that shares everything with the PPO baseline but the update.

Fairness is the whole point of this file.  The agent sees exactly the same
candidate feature matrix, uses exactly the same candidate scorer
(:class:`rsi.ppo.CandidatePolicy`, whose single output per candidate is read as a
logit by PPO and as an action value here), is trained on exactly the same episode
loop (:func:`rsi.traj.run_episode`) and receives exactly the same reward
(``-delta / norm``, which telescopes to ``-J / norm`` and scores a deadlock as
``-1``).  The only difference is the learning rule: off-policy Q-learning with a
replay buffer and a target network instead of on-policy policy gradients.

Why the target is unbiased here
-------------------------------
The reward of a step is the negative clock advance divided by a per-instance
constant, so the undiscounted return of an episode is exactly its negative
normalised makespan.  With ``gamma = 1`` the Bellman target
``r + max_a' Q_target(s', a')`` therefore estimates that same quantity, and the
terminal target reduces to ``r`` with no bootstrap.  Nothing is shaped: "good"
means "finishes and finishes early", in the same units PPO optimises.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .ppo import CandidatePolicy, PPOPolicy, Standardizer, _pad

DEVICE = "cpu"


@dataclass
class DQNConfig:
    seed: int = 0
    lr: float = 5e-4
    hidden: int = 128
    gamma: float = 1.0
    batch: int = 64
    buffer: int = 50_000
    target_sync: int = 200          # gradient steps between target copies
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.6     # fraction of the budget spent annealing
    train_every: int = 1            # gradient steps per collected episode
    double: bool = True             # Double DQN target
    huber: float = 1.0


class DQNPolicy:
    """epsilon-greedy over action values, trained off-policy from replay."""

    def __init__(self, n_feat: int, cfg: Optional[DQNConfig] = None,
                 device: str = "cpu"):
        self.cfg = cfg or DQNConfig()
        torch.manual_seed(self.cfg.seed)
        self.device = device
        self.net = CandidatePolicy(n_feat, self.cfg.hidden).to(device)
        self.target = copy.deepcopy(self.net).to(device)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.scaler = Standardizer(n_feat)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)
        self.buffer: List[tuple] = []
        self.steps = 0
        self.updates = 0
        self.eps = self.cfg.eps_start
        self.losses: List[float] = []

    # ------------------------------------------------------------------ helpers
    def fit_scaler(self, matrices: Sequence[np.ndarray]) -> None:
        self.scaler.fit(matrices)

    def set_eps(self, eps: float) -> None:
        self.eps = float(eps)

    def sync_target(self) -> None:
        self.target.load_state_dict(self.net.state_dict())

    @torch.no_grad()
    def q_values(self, feats: np.ndarray) -> np.ndarray:
        x, m = _pad([self.scaler(feats)])
        q, _ = self.net(x.to(self.device), m.to(self.device))
        return q[0].masked_fill(~m[0], -1e30).cpu().numpy()

    # ---------------------------------------------------------------- inference
    @torch.no_grad()
    def act(self, feats: np.ndarray, rng: np.random.Generator,
            temperature: float = 1.0, greedy: bool = False,
            eps: Optional[float] = None):
        """Return ``(index, behaviour_prob, value, 0.0)`` like ``PPOPolicy.act``.

        ``temperature`` is accepted for interface compatibility and ignored: a
        greedy policy over action values has no temperature.  Exploration is the
        epsilon schedule instead, which is the standard DQN behaviour rule.
        """
        q = self.q_values(feats)
        k = q.shape[0]
        e = self.eps if eps is None else float(eps)
        if greedy or k == 1 or e <= 0.0:
            idx = int(np.argmax(q))
            prob = 1.0
        elif rng.random() < e:
            idx = int(rng.integers(k))
            prob = e / k
        else:
            idx = int(np.argmax(q))
            prob = 1.0 - e + e / k
        return idx, float(prob), float(q[idx]), 0.0

    # ----------------------------------------------------------------- training
    def observe(self, episodes: Sequence) -> int:
        """Push every transition of these episodes into the replay buffer."""
        added = 0
        for ep in episodes:
            steps = ep.steps
            for i, s in enumerate(steps):
                nxt = steps[i + 1]["_feat"] if i + 1 < len(steps) else None
                self.buffer.append((s["_feat"], int(s["chosen_index"]),
                                    float(ep.rewards[i]), nxt,
                                    i + 1 == len(steps)))
                added += 1
        if len(self.buffer) > self.cfg.buffer:
            del self.buffer[: len(self.buffer) - self.cfg.buffer]
        self.steps += added
        return added

    def _batched_target(self, batch) -> torch.Tensor:
        live = [b for b in batch if not b[4] and b[3] is not None]
        r = torch.tensor([b[2] for b in batch], dtype=torch.float32,
                         device=self.device)
        if not live:
            return r
        nx, nm = _pad([self.scaler(b[3]) for b in live])
        nx, nm = nx.to(self.device), nm.to(self.device)
        if self.cfg.double:
            q_online, _ = self.net(nx, nm)
            q_online = q_online.masked_fill(~nm, -1e30)
            pick = q_online.argmax(dim=1, keepdim=True)
        q_targ, _ = self.target(nx, nm)
        q_targ = q_targ.masked_fill(~nm, -1e30)
        if not self.cfg.double:
            pick = q_targ.argmax(dim=1, keepdim=True)
        best = q_targ.gather(1, pick).squeeze(1).detach()
        out = r.clone()
        mask = torch.tensor([(not b[4]) and b[3] is not None for b in batch],
                            dtype=torch.bool, device=self.device)
        out[mask] = r[mask] + self.cfg.gamma * best
        return out

    def update(self, n_steps: int = 1) -> Dict[str, float]:
        if len(self.buffer) < self.cfg.batch:
            return {"skipped": 1.0}
        cfg = self.cfg
        total, q_mean = 0.0, 0.0
        done = 0
        for _ in range(n_steps):
            idx = np.random.randint(0, len(self.buffer), size=cfg.batch)
            batch = [self.buffer[int(i)] for i in idx]
            x, m = _pad([self.scaler(b[0]) for b in batch])
            x, m = x.to(self.device), m.to(self.device)
            q_all, _ = self.net(x, m)
            pos = torch.tensor([b[1] for b in batch], dtype=torch.long,
                               device=self.device).unsqueeze(1)
            q_sa = q_all.gather(1, pos).squeeze(1)
            target = self._batched_target(batch)
            loss = torch.nn.functional.smooth_l1_loss(
                q_sa, target, beta=cfg.huber)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
            self.opt.step()
            total += float(loss.detach())
            q_mean += float(q_sa.detach().mean())
            done += 1
            self.updates += 1
            if self.updates % cfg.target_sync == 0:
                self.sync_target()
        self.losses.append(total / max(1, done))
        return {"dqn_loss": total / max(1, done), "q_mean": q_mean / max(1, done),
                "updates": float(self.updates)}

    # --------------------------------------------------------------- persistence
    def save(self, path: str, extra: Optional[dict] = None) -> None:
        blob = {"cfg": self.cfg.__dict__,
                "state": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
                "scaler": {"mean": self.scaler.mean, "std": self.scaler.std},
                "extra": extra or {}}
        torch.save(blob, path)
