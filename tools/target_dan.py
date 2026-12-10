"""DAN's released architecture, trained on the native PN residual-shop projection."""
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.distributions import Categorical


class TargetDAN:
    def __init__(self):
        from upstream import check_revision, location
        from pn_env import PNNetwork
        check_revision("dan")
        sys.path.insert(0, str(location("dan")))
        with patch.object(sys, "argv", ["dan", "--device", "cpu"]):
            from fjsp_env_same_op_nums import FJSPEnvForSameOpNums
            from model.PPO import PPO_initialize

        # Same zero sentinel as the released PN evaluation adapter.
        class ResidualEnv(FJSPEnvForSameOpNums):
            @property
            def pt_lower_bound(self):
                return self._origin

            @pt_lower_bound.setter
            def pt_lower_bound(self, value):
                self._origin = min(0., value)

        self.env_class = ResidualEnv
        self.ppo = PPO_initialize()
        self.policy = self.ppo.policy
        self.policy.eval()  # identical dropout law for sampling and likelihood replay
        self.adapter = PNNetwork.__new__(PNNetwork)
        self.adapter.net = self

    def forward(self, state, pairs):
        mask = torch.ones_like(state.dynamic_pair_mask_tensor, dtype=torch.bool)
        jobs, machines = zip(*pairs)
        mask[0, jobs, machines] = False
        probs, value = self.policy(fea_j=state.fea_j_tensor, op_mask=state.op_mask_tensor,
            candidate=state.candidate_tensor, fea_m=state.fea_m_tensor,
            mch_mask=state.mch_mask_tensor, comp_idx=state.comp_idx_tensor,
            dynamic_pair_mask=mask, fea_pairs=state.fea_pairs_tensor)
        return Categorical(probs=probs.reshape(mask.shape[1:])[jobs, machines]), value.squeeze()

    @torch.no_grad()
    def rank_pairs(self, lengths, times, pairs):
        env = self.env_class(n_j=len(lengths), n_m=len(times[0]))
        state = env.set_initial_data([np.asarray(lengths)], [np.asarray(times, dtype=float)])
        dist, value = self.forward(state, pairs)
        action = dist.sample() if self.training else dist.probs.argmax()
        self.decision = (state, pairs, action, dist.log_prob(action), value)
        return int(action)

    def episode(self, task, train):
        from pn_env import finished, fire, menu
        self.training = train
        history = []
        while not finished(task):
            self.decision = None
            choice = self.adapter.choose(task, menu(task))
            before = task.clock
            fire(task, choice)
            reward = (before - task.clock) / max(task.W, 1.)
            if finished(task) and task.makespan is None:
                reward -= 1.
            history.append((self.decision, reward))
        if not train:
            return
        samples = []
        ret = 0.
        for decision, reward in reversed(history):
            ret = reward + self.ppo.gamma * ret
            if decision is not None:
                samples.append((*decision, ret))
        if not samples:
            return
        # Residual PN projections change shape at each firing. Evaluate them
        # individually and average their clipped PPO losses in one episode.
        for _ in range(self.ppo.k_epochs):
            self.ppo.optimizer.zero_grad()
            for state, pairs, action, old_logp, old_value, target in samples:
                dist, value = self.forward(state, pairs)
                ratio = (dist.log_prob(action) - old_logp).exp()
                advantage = target - old_value
                clipped = ratio.clamp(1-self.ppo.eps_clip, 1+self.ppo.eps_clip)
                loss = (-self.ppo.ploss_coef * torch.minimum(ratio * advantage, clipped * advantage)
                        + self.ppo.vloss_coef * (value-target).square()
                        - self.ppo.entloss_coef * dist.entropy())
                (loss / len(samples)).backward()
            self.ppo.optimizer.step()
