"""Learning baselines whose observation is the raw Petri-net state, S = (M, R).

The earlier baselines in this repository scored *candidate transitions* described by
eleven hand-engineered scheduling features (critical path, remaining work, slack,
blocking, ...).  Those features are what makes a priority rule a priority rule, so
that formulation measures the quality of the feature basis as much as the learning
algorithm -- a random linear rule over the same features already reaches the exact
optimum on several instances.

Here the agent gets nothing but the state it must act from:

* ``M`` -- the token count of every place, ``n_p`` numbers;
* ``R`` -- the remaining time of every token in every place, ``n_p * MAX_TOK_PA``
  numbers (``R`` has to be included: ``M`` alone is not Markov for a timed net).

and the network emits one value per transition, masked to the transitions that are
enabled in that state.  There is no per-candidate feature construction anywhere in
the path, so a result cannot be attributed to expert input design.

Everything else is held identical to the feature-based baselines: the same episode
loop (:class:`rsi.traj.EpisodeTask`, which also produces the reward), the same
reward (``-delta / norm``, telescoping to ``-J / norm`` with a deadlock scored
``-1``), and the same two update rules (clipped policy gradient with GAE, and
vanilla epsilon-greedy Q-learning with a replay buffer and a target network).

The two algorithms are the textbook versions, not tuned variants: PPO uses
``gamma=0.99`` with GAE ``lambda=0.95`` and bootstrapped value targets; DQN uses
the plain ``r + gamma * max_a Q(s', a)`` target with an MSE loss (no double
estimator, no Huber).  ``returns="mc"``/``gamma=1.0`` and ``double=True``/
``huber=1.0`` reproduce the earlier, stronger variants for comparison.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


def state_scales(n_p: int, max_tok: int, op_time: np.ndarray) -> Tuple[float, float]:
    """Fixed, data-independent scales for the two blocks of the input.

    The marking is divided by the largest token count any place can hold at the
    start or the goal (a property of the instance file, not of the learned
    policy) and the remaining times by the longest operation.  Nothing here is
    fitted from data, so the observation stays raw.
    """
    return float(max(1, int(max_tok))), float(max(1.0, float(np.max(op_time))))


def encode_state(M: Sequence[int], R: Sequence[float], m_scale: float,
                 r_scale: float, n_p: int, n_tok: int) -> np.ndarray:
    """Flatten (M, R) into the vector the network consumes."""
    m = np.asarray(M, dtype=np.float64).ravel()[:n_p] / m_scale
    r = np.asarray(R, dtype=np.float64).ravel()[: n_p * n_tok] / r_scale
    return np.concatenate([m, r]).astype(np.float32)


class StateNet(nn.Module):
    """MLP over the flattened state; one output per transition, plus a value."""

    def __init__(self, n_in: int, n_t: int, hidden: int = 128):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(n_in, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.policy = nn.Linear(hidden, n_t)
        self.value = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor):
        h = self.trunk(x)
        return self.policy(h), self.value(h).squeeze(-1)


def _masked(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask, torch.finfo(logits.dtype).min)


@dataclass
class RLStateConfig:
    seed: int = 0
    lr: float = 1e-3
    hidden: int = 128
    # Textbook PPO / DQN settings: gamma 0.99 and GAE(lambda=0.95) as in the
    # original papers.  ``returns="mc"`` with ``gamma=1.0`` reproduces the
    # earlier "undiscounted Monte-Carlo return" variant.
    gamma: float = 0.99
    returns: str = "gae"          # "gae" | "mc"
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 6
    minibatch: int = 256
    value_coef: float = 0.5
    entropy_coef: float = 0.02
    max_grad_norm: float = 1.0
    # DQN only.  ``double=False`` and ``huber=0`` is the plain DQN of Mnih et al.
    batch: int = 64
    buffer: int = 50_000
    target_sync: int = 200
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.6
    double: bool = False
    huber: float = 0.0


class _Base:
    def __init__(self, n_in: int, n_t: int, cfg: RLStateConfig, device: str,
                 m_scale: float = 1.0, r_scale: float = 1.0, n_p: int = 0,
                 n_tok: int = 1):
        self.cfg = cfg
        self.device = device
        self.n_t = n_t
        self.m_scale = float(m_scale)
        self.r_scale = float(r_scale)
        # Numerical conditioning of the critic only: returns are divided by this
        # constant before they are fitted and before the advantage is formed.
        # The reward itself is untouched (it stays -tau per step), and because the
        # advantage is standardised inside a batch this changes nothing about the
        # policy gradient direction -- without it a raw-reward return of order J
        # makes the value loss dominate and the policy collapses.
        self.ret_scale = 1.0
        self.n_p = int(n_p)
        self.n_tok = int(n_tok)
        torch.manual_seed(cfg.seed)
        self.net = StateNet(n_in, n_t, cfg.hidden).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)

    def _tensor(self, states: Sequence[np.ndarray], acts: Sequence[Sequence[int]]):
        x = torch.from_numpy(np.stack(states)).to(self.device)
        mask = torch.zeros((len(states), self.n_t), dtype=torch.bool,
                           device=self.device)
        for i, a in enumerate(acts):
            mask[i, list(a)] = True
        return x, mask


    def _mask_matrix(self, rows: Sequence[Sequence[int]]) -> torch.Tensor:
        """Boolean mask of the enabled set for each recorded step."""
        m = torch.zeros((len(rows), self.n_t), dtype=torch.bool,
                        device=self.device)
        for i, acts in enumerate(rows):
            m[i, list(acts)] = True
        return m

    def _vec(self, rec) -> np.ndarray:
        """The observation of one recorded decision: (M, R), rescaled."""
        return encode_state(rec["state"]["marking"], rec["state"]["remaining"],
                            self.m_scale, self.r_scale, self.n_p, self.n_tok)


class PPOStatePolicy(_Base):
    """Clipped policy gradient on the raw state, GAE(0.99, 0.95) advantages."""

    def act(self, state: np.ndarray, acts: Sequence[int],
            rng: np.random.Generator, temperature: float = 1.0,
            greedy: bool = False):
        with torch.no_grad():
            x, mask = self._tensor([state], [acts])
            logits, value = self.net(x)
            logits = _masked(logits, mask)[0].double()
            if greedy:
                idx = int(torch.argmax(logits).item())
                p = torch.softmax(logits, dim=-1)
            else:
                z = logits / max(temperature, 1e-6)
                p = torch.softmax(z, dim=-1)
                idx = int(torch.multinomial(p, 1).item())
            ent = float(-(p * torch.log(p.clamp(min=1e-12))).sum().item())
        # the index is within the full transition space, not the candidate list
        return idx, float(p[idx].item()), float(value[0].item()), ent

    def update(self, episodes: Sequence) -> Dict[str, float]:
        cfg = self.cfg
        states, acts, old_lp, advs, rets = [], [], [], [], []
        for ep in episodes:
            if not ep.steps:
                continue
            T = len(ep.steps)
            base = np.asarray(ep.values, dtype=np.float64)
            if cfg.returns == "gae":
                # GAE(gamma, lambda) with the value baseline; the last step of an
                # episode is terminal (completion or deadlock), so it does not
                # bootstrap.
                adv = np.zeros(T)
                ret = np.zeros(T)
                run = 0.0
                for t in reversed(range(T)):
                    nonterm = 0.0 if t == T - 1 else 1.0
                    next_v = base[t + 1] if t + 1 < T else 0.0
                    delta = (ep.rewards[t] + cfg.gamma * next_v * nonterm
                             - base[t])
                    run = delta + cfg.gamma * cfg.gae_lambda * nonterm * run
                    adv[t] = run
                    ret[t] = run + base[t]
            else:
                g, ret = 0.0, np.zeros(T)
                for t in reversed(range(T)):
                    g = ep.rewards[t] + cfg.gamma * g
                    ret[t] = g
                adv = ret - base
            ret = ret / max(1e-6, self.ret_scale)
            adv = adv / max(1e-6, self.ret_scale)
            for t, rec in enumerate(ep.steps):
                states.append(self._vec(rec))
                acts.append([int(c["transition"]) for c in rec["feasible"]])
                old_lp.append(ep.log_probs[t])
                advs.append(adv[t])
                rets.append(ret[t])
        if not states:
            return {}
        a = np.asarray(advs)
        a = (a - a.mean()) / (a.std() + 1e-8)
        x = torch.from_numpy(np.stack(states)).to(self.device)
        mask = self._mask_matrix(acts)
        chosen = torch.tensor([int(ep["chosen"]) for ep_ in episodes
                               for ep in ep_.steps], dtype=torch.long,
                              device=self.device)
        old = torch.tensor(old_lp, dtype=torch.float32, device=self.device)
        adv_t = torch.tensor(a, dtype=torch.float32, device=self.device)
        ret_t = torch.tensor(np.asarray(rets), dtype=torch.float32,
                             device=self.device)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0}
        nb = 0
        n = x.shape[0]
        for _ in range(cfg.epochs):
            perm = torch.randperm(n, device=self.device)
            for s in range(0, n, cfg.minibatch):
                idx = perm[s:s + cfg.minibatch]
                logits, value = self.net(x[idx])
                logits = _masked(logits, mask[idx]).double()
                # normalise over the *enabled set only*, which is the same law the
                # sampler used; normalising over all transitions would change the
                # ratio by a state-dependent constant and silently break PPO.
                logp = torch.log_softmax(logits, dim=-1)
                lp = logp.gather(1, chosen[idx].unsqueeze(1)).squeeze(1)
                ratio = torch.exp(lp.float() - old[idx])
                u = ratio * adv_t[idx]
                c = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv_t[idx]
                ploss = -torch.min(u, c).mean()
                vloss = ((value - ret_t[idx]) ** 2).mean()
                p = torch.softmax(logits, dim=-1)
                ent = -(p * torch.log(p.clamp(min=1e-12))).sum(-1).mean()
                loss = ploss + cfg.value_coef * vloss - cfg.entropy_coef * ent
                if not torch.isfinite(loss):
                    self.opt.zero_grad()
                    continue
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    stats["policy_loss"] += float(ploss)
                    stats["value_loss"] += float(vloss)
                    stats["entropy"] += float(ent)
                    stats["kl"] += float((old[idx] - lp.float()).mean())
                    nb += 1
        if nb:
            for k in stats:
                stats[k] /= nb
        return stats


class DQNStatePolicy(_Base):
    """epsilon-greedy Q-learning over the raw state, replay + target network."""

    def __init__(self, n_in, n_t, cfg, device, **kw):
        super().__init__(n_in, n_t, cfg, device, **kw)
        self.target = copy.deepcopy(self.net).to(device)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.buffer: List[tuple] = []
        self.eps = cfg.eps_start
        self.updates_done = 0

    def set_eps(self, eps: float) -> None:
        self.eps = float(eps)

    def act(self, state: np.ndarray, acts: Sequence[int],
            rng: np.random.Generator, temperature: float = 1.0,
            greedy: bool = False):
        with torch.no_grad():
            x, mask = self._tensor([state], [acts])
            logits, _ = self.net(x)
            q = _masked(logits, mask)[0].cpu().numpy()
        cand = list(acts)
        k = len(cand)
        e = self.eps
        if greedy or k == 1 or e <= 0.0:
            idx = int(cand[int(np.argmax(q[cand]))])
            prob = 1.0
        elif rng.random() < e:
            idx = int(cand[int(rng.integers(k))])
            prob = e / k
        else:
            idx = int(cand[int(np.argmax(q[cand]))])
            prob = 1.0 - e + e / k
        return idx, float(prob), float(q[idx]), 0.0

    def observe(self, episodes: Sequence) -> int:
        added = 0
        for ep in episodes:
            for i, rec in enumerate(ep.steps):
                last = i + 1 == len(ep.steps)
                nxt = None if last else self._vec(ep.steps[i + 1])
                nxt_acts = (None if last else
                            [int(c["transition"])
                             for c in ep.steps[i + 1]["feasible"]])
                self.buffer.append((self._vec(rec), int(rec["chosen"]),
                                    float(ep.rewards[i]), nxt, last,
                                    nxt_acts))
                added += 1
        if len(self.buffer) > self.cfg.buffer:
            del self.buffer[: len(self.buffer) - self.cfg.buffer]
        return added

    def update(self, n_steps: int = 1) -> Dict[str, float]:
        cfg = self.cfg
        if len(self.buffer) < cfg.batch:
            return {"skipped": 1.0}
        total, q_mean, done = 0.0, 0.0, 0
        for _ in range(n_steps):
            pick = np.random.randint(0, len(self.buffer), size=cfg.batch)
            batch = [self.buffer[int(i)] for i in pick]
            x = torch.from_numpy(np.stack([b[0] for b in batch])).to(self.device)
            q_all, _ = self.net(x)
            pos = torch.tensor([b[1] for b in batch], dtype=torch.long,
                               device=self.device).unsqueeze(1)
            q_sa = q_all.gather(1, pos).squeeze(1)
            r = torch.tensor([b[2] for b in batch], dtype=torch.float32,
                             device=self.device)
            live = [(i, b) for i, b in enumerate(batch)
                    if not b[4] and b[3] is not None]
            target = r.clone()
            if live:
                rows = [i for i, _ in live]
                nx = torch.from_numpy(np.stack([b[3] for _, b in live])).to(self.device)
                # The enabled set is part of the action space, so it masks the
                # bootstrap pick exactly as it masks the acting policy.
                nmask = torch.zeros((len(live), self.n_t), dtype=torch.bool,
                                    device=self.device)
                for j, (_, b) in enumerate(live):
                    nmask[j, list(b[5] or [])] = True
                q_t, _ = self.target(nx)
                if cfg.double:
                    q_on, _ = self.net(nx)
                    best = _masked(q_on, nmask).argmax(dim=1, keepdim=True)
                else:
                    best = _masked(q_t, nmask).argmax(dim=1, keepdim=True)
                boot = q_t.gather(1, best).squeeze(1).detach()
                idx_t = torch.tensor(rows, dtype=torch.long, device=self.device)
                target[idx_t] = r[idx_t] + cfg.gamma * boot
            if cfg.huber > 0:
                loss = torch.nn.functional.smooth_l1_loss(q_sa, target,
                                                          beta=cfg.huber)
            else:
                loss = torch.nn.functional.mse_loss(q_sa, target)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
            self.opt.step()
            total += float(loss.detach())
            q_mean += float(q_sa.detach().mean())
            done += 1
            self.updates_done += 1
            if self.updates_done % cfg.target_sync == 0:
                self.target.load_state_dict(self.net.state_dict())
        return {"dqn_loss": total / max(1, done), "q_mean": q_mean / max(1, done),
                "updates": float(self.updates_done)}
