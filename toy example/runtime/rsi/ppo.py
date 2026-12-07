"""A deliberately simple PPO baseline for Petri-net dispatching.

Scope note: this is *not* meant to be a strong RL baseline.  Its only job is to
be a policy that can be sampled repeatedly to produce a large, diverse pool of
scheduling trajectories.  So there is no graph encoder, no per-instance
pretraining, and no tuning beyond PPO defaults; the policy is a
permutation-invariant scorer over the feasible-candidate feature vectors that the
simulator already provides.

Why the reward is dense without being arbitrary: a trajectory's makespan is the
sum of the clock advances of its steps, so ``r_t = -delta_t / W`` telescopes to
``-J / W`` exactly.  A deadlocked episode therefore receives
``-(partial / W) - 2``, which is strictly worse than any completed schedule
because a completed schedule costs at most about one work unit.  No shaping
heuristics are involved.

The policy head is a scorer rather than a fixed-size categorical layer, so the
same weights handle states with 1 to 7 feasible candidates and are invariant to
the order in which the simulator lists them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

# ``b_nn`` is the frozen external-policy logit; this baseline has no external
# policy, so feeding a constant column would only waste capacity.
POLICY_FEATURES = (
    "t_op", "t_cp", "t_ops", "t_jobrem", "t_delta", "t_slack",
    "t_newly", "t_block", "t_conflict", "t_queued", "t_fifo",
)

DEADLOCK_PENALTY = 2.0


class Standardizer:
    """Per-feature affine scaling fitted on collected candidates.

    Without this the raw features span orders of magnitude (``t_op`` is a few
    units, ``t_cp`` can be hundreds), the first linear layer sees huge
    activations, and PPO diverges within one iteration.  Scaling is fitted once on
    a warm-up pool and then frozen, so it never adapts to the policy.
    """

    def __init__(self, n_feat: int):
        self.mean = np.zeros(n_feat, dtype=np.float64)
        self.std = np.ones(n_feat, dtype=np.float64)
        self.clip = 8.0
        self.fitted = False

    def fit(self, matrices: Sequence[np.ndarray]) -> "Standardizer":
        mats = [m for m in matrices if m.size]
        if not mats:
            return self
        allf = np.concatenate(mats, axis=0)
        self.mean = allf.mean(axis=0)
        std = allf.std(axis=0)
        std[std < 1e-6] = 1.0
        self.std = std
        self.fitted = True
        return self

    def __call__(self, m: np.ndarray) -> np.ndarray:
        z = (np.asarray(m, dtype=np.float64) - self.mean) / self.std
        return np.clip(z, -self.clip, self.clip)


@dataclass
class PPOConfig:
    hidden: int = 128
    lr: float = 1e-3
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 512
    gamma: float = 1.0
    lam: float = 0.95
    entropy_coef: float = 0.02
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    seed: int = 0


def feature_matrix(feats: Dict[str, np.ndarray], acts: Sequence[int],
                   names: Sequence[str] = POLICY_FEATURES) -> np.ndarray:
    """Stack the per-candidate feature dict into an ``(n_cand, n_feat)`` matrix."""
    cols = []
    for n in names:
        col = np.asarray(feats[n], dtype=np.float64).ravel()
        cols.append(col)
    m = np.stack(cols, axis=1)
    if len(acts) != m.shape[0]:
        # candidate_features returns arrays aligned with ``acts``; a mismatch means
        # the caller handed us something inconsistent, so fail loudly.
        raise ValueError(f"acts={len(acts)} but features give {m.shape[0]} rows")
    return m


class CandidatePolicy(nn.Module):
    """Score each feasible candidate, then softmax over the candidates."""

    def __init__(self, n_feat: int, hidden: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_feat, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.scorer = nn.Linear(hidden, 1)
        self.value_head = nn.Sequential(
            nn.Linear(hidden * 2 + 1, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.log_std = nn.Parameter(torch.zeros(1))

    def encode(self, x: torch.Tensor, mask: torch.Tensor):
        """x: (B, K, F), mask: (B, K) bool -> (h (B,K,H), pooled (B,2H+1)).

        The mask value must stay well inside the float32 range: ``tanh`` bounds
        the encoder output to (-1, 1), so ``-1e9`` is unreachable by any real
        candidate, while filling with ``finfo.min`` makes the subsequent sum
        overflow to ``-inf`` and poisons the value head.
        """
        h = self.encoder(x)
        neg = -1e9
        hm = h.masked_fill(~mask.unsqueeze(-1), neg)
        mean = hm.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        mx = hm.max(dim=1).values
        cnt = mask.sum(1, keepdim=True).to(h.dtype) / 10.0
        pooled = torch.cat([mean, mx, cnt], dim=1)
        return h, pooled

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        h, pooled = self.encode(x, mask)
        logits = self.scorer(h).squeeze(-1)
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        value = self.value_head(pooled).squeeze(-1)
        return logits, value


def _pad(batch: List[np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor]:
    kmax = max(b.shape[0] for b in batch)
    nf = batch[0].shape[1]
    x = np.zeros((len(batch), kmax, nf), dtype=np.float32)
    m = np.zeros((len(batch), kmax), dtype=bool)
    for i, b in enumerate(batch):
        x[i, :b.shape[0]] = b
        m[i, :b.shape[0]] = True
    return torch.from_numpy(x), torch.from_numpy(m)


@dataclass
class Episode:
    """One sampled scheduling episode, in the form PPO needs."""
    instance: str
    steps: List[dict]          # enriched per-decision records (see traj module)
    outcome: str               # "completed" | "deadlock"
    makespan: Optional[float]
    log_probs: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    entropies: List[float] = field(default_factory=list)
    work_total: float = 1.0
    # True when a completed schedule was slower than the instance's own reference
    # scale and its score was therefore clamped to just above the deadlock sentinel.
    saturated: bool = False


class PPOPolicy:
    """Wraps the network with sampling / evaluation helpers over a live Roller."""

    def __init__(self, n_feat: int = len(POLICY_FEATURES), cfg: Optional[PPOConfig] = None,
                 device: str = "cpu"):
        self.cfg = cfg or PPOConfig()
        torch.manual_seed(self.cfg.seed)
        self.net = CandidatePolicy(n_feat, self.cfg.hidden).to(device)
        self.scaler = Standardizer(n_feat)
        self.device = device
        # One optimizer for the whole run.  Rebuilding Adam per update throws
        # away its momentum and turns a monotone descent into a random walk,
        # which is fatal when training is supposed to converge.
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)
        self.updates = 0
        self.entropy_coef = self.cfg.entropy_coef

    def fit_scaler(self, matrices: Sequence[np.ndarray]) -> None:
        self.scaler.fit(matrices)

    # ---------------------------------------------------------------- inference
    @torch.no_grad()
    def probs(self, feats: np.ndarray) -> np.ndarray:
        x, m = _pad([self.scaler(feats)])
        logits, _ = self.net(x.to(self.device), m.to(self.device))
        return torch.softmax(logits[0].double(), dim=-1).cpu().numpy()

    @torch.no_grad()
    def act(self, feats: np.ndarray, rng: np.random.Generator,
            temperature: float = 1.0, greedy: bool = False):
        x, m = _pad([self.scaler(feats)])
        logits, value = self.net(x.to(self.device), m.to(self.device))
        logits = logits[0].double()
        if greedy:
            idx = int(torch.argmax(logits).item())
            p = torch.softmax(logits, dim=-1)
        else:
            z = logits / max(temperature, 1e-6)
            p = torch.softmax(z, dim=-1)
            idx = int(torch.multinomial(p, 1).item())
        ent = float(-(p * torch.log(p.clamp(min=1e-12))).sum().item())
        return idx, float(p[idx].item()), float(value[0].item()), ent

    # ----------------------------------------------------------------- training
    def update(self, episodes: List[Episode]) -> Dict[str, float]:
        cfg = self.cfg
        xs, ms, acts, old_lp, advs, rets = [], [], [], [], [], []
        for ep in episodes:
            if not ep.steps:
                continue
            T = len(ep.steps)
            # The reward telescopes exactly to -J/W when gamma = 1, so every step
            # of one episode shares the same total return.  What separates a good
            # step from a bad one is therefore the comparison *across* episodes,
            # against the learned value.  Standardising inside an episode would
            # divide that signal away and leave only a positional gradient -- with
            # it, the policy reliably learns to gamble on deadlocks.
            g, ret = 0.0, np.zeros(T, dtype=np.float64)
            for t in reversed(range(T)):
                g = ep.rewards[t] + cfg.gamma * g
                ret[t] = g
            base = np.array(ep.values, dtype=np.float64)
            adv = ret - base
            for t, rec in enumerate(ep.steps):
                xs.append(self.scaler(rec["_feat"]))
                acts.append(rec["chosen_index"])
                old_lp.append(ep.log_probs[t])
                advs.append(adv[t])
                rets.append(ret[t])
        if not xs:
            return {}

        adv_arr = np.asarray(advs, dtype=np.float64)
        adv_arr = (adv_arr - adv_arr.mean()) / (adv_arr.std() + 1e-8)
        advs = adv_arr.tolist()

        x, m = _pad(xs)
        act_t = torch.tensor(acts, dtype=torch.long, device=self.device)
        old_t = torch.tensor(old_lp, dtype=torch.float32, device=self.device)
        adv_t = torch.tensor(advs, dtype=torch.float32, device=self.device)
        ret_t = torch.tensor(rets, dtype=torch.float32, device=self.device)

        opt = self.opt
        n = x.shape[0]
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0}
        nb = 0
        for _ in range(cfg.epochs):
            perm = torch.randperm(n, device=self.device)
            for s in range(0, n, cfg.minibatch):
                idx = perm[s:s + cfg.minibatch]
                logits, value = self.net(x[idx].to(self.device), m[idx].to(self.device))
                logp = torch.log_softmax(logits, dim=-1)
                lp = logp.gather(1, act_t[idx].unsqueeze(1)).squeeze(1)
                ratio = torch.exp(lp - old_t[idx])
                a = adv_t[idx]
                unclipped = ratio * a
                clipped = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a
                ploss = -torch.min(unclipped, clipped).mean()
                vloss = ((value - ret_t[idx]) ** 2).mean()
                p = torch.softmax(logits, dim=-1)
                ent = -(p * torch.log(p.clamp(min=1e-12))).sum(-1).mean()
                loss = ploss + cfg.value_coef * vloss - self.entropy_coef * ent
                if not torch.isfinite(loss):
                    opt.zero_grad()
                    continue
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    stats["policy_loss"] += float(ploss)
                    stats["value_loss"] += float(vloss)
                    stats["entropy"] += float(ent)
                    stats["kl"] += float((old_t[idx] - lp).mean())
                    nb += 1
        if nb:
            for k in stats:
                stats[k] /= nb
        self.updates += 1
        return stats

    def set_lr(self, lr: float) -> None:
        for g in self.opt.param_groups:
            g["lr"] = lr

    def bc_update(self, episodes: List[Episode], epochs: int = 4,
                  minibatch: int = 512) -> Dict[str, float]:
        """Distil completed trajectories into the policy, weighted by quality.

        Trajectories produced by the Agent are **not** on-policy samples of this
        policy: their actions were chosen by a different decision maker, so the
        importance ratio a policy-gradient update would need is undefined.  Feeding
        them to ``update`` anyway (their recorded probability is 1.0, so the ratio
        is wrong by construction) silently corrupts the gradient.

        Supervised imitation is the honest alternative: maximise the log-likelihood
        of the actions that produced a good schedule, with the weight given by how
        much better than the worst accepted trajectory it is.  This is the same role
        the cold-start SFT stage plays in SkillRL, and it lets the PPO base absorb
        what the Agent found without pretending those actions were its own.
        """
        scored = []
        for ep in episodes:
            if ep.outcome != "completed" or not ep.steps:
                continue
            scored.append((-ep.makespan / ep.work_total, ep))
        if not scored:
            return {}
        worst = min(s for s, _ in scored)
        best = max(s for s, _ in scored)
        span = max(best - worst, 1e-9)

        xs, acts, ws = [], [], []
        for s, ep in scored:
            w = 0.25 + 0.75 * (s - worst) / span     # never discard a good path entirely
            for rec in ep.steps:
                xs.append(self.scaler(rec["_feat"]))
                acts.append(rec["chosen_index"])
                ws.append(w)
        x, m = _pad(xs)
        act_t = torch.tensor(acts, dtype=torch.long, device=self.device)
        w_t = torch.tensor(ws, dtype=torch.float32, device=self.device)

        n = x.shape[0]
        stats = {"bc_loss": 0.0, "bc_acc": 0.0}
        nb = 0
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for s in range(0, n, minibatch):
                idx = perm[s:s + minibatch]
                logits, _v = self.net(x[idx].to(self.device), m[idx].to(self.device))
                logp = torch.log_softmax(logits, dim=-1)
                lp = logp.gather(1, act_t[idx].unsqueeze(1)).squeeze(1)
                loss = -(w_t[idx] * lp).mean()
                if not torch.isfinite(loss):
                    self.opt.zero_grad()
                    continue
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    acc = (logits.argmax(-1) == act_t[idx]).float().mean()
                    stats["bc_loss"] += float(loss)
                    stats["bc_acc"] += float(acc)
                    nb += 1
        if nb:
            for k in stats:
                stats[k] /= nb
        self.updates += 1
        return stats

    # ------------------------------------------------------------------ persist
    def save(self, path: str, extra: Optional[dict] = None) -> None:
        torch.save({"state_dict": self.net.state_dict(), "cfg": self.cfg.__dict__,
                    "scaler_mean": self.scaler.mean, "scaler_std": self.scaler.std,
                    "scaler_fitted": self.scaler.fitted, "updates": self.updates,
                    "extra": extra or {}}, path)

    def load(self, path: str) -> None:
        blob = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(blob["state_dict"])
        self.scaler.mean = np.asarray(blob["scaler_mean"], dtype=np.float64)
        self.scaler.std = np.asarray(blob["scaler_std"], dtype=np.float64)
        self.scaler.fitted = bool(blob.get("scaler_fitted", True))
        self.updates = int(blob.get("updates", 0))
