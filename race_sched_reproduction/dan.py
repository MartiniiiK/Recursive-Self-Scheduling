"""Project released DAN weights onto the residual visible shop at each dispatch."""
import sys

import numpy as np
import torch

from upstream import check_revision, location


class DAN:
    def __init__(self, checkpoint=None):
        check_revision("dan")
        directory = location("dan")
        sys.path.insert(0, str(directory))
        original = sys.argv
        try:
            sys.argv = ["DAN", "--device", "cpu"]
            from fjsp_env_same_op_nums import FJSPEnvForSameOpNums
            from model.PPO import PPO_initialize
            # DAN uses normalized zero to mean "ineligible". A dense residual
            # instance has no zero sentinel of its own, so anchor its scale at zero.
            class ResidualEnv(FJSPEnvForSameOpNums):
                @property
                def pt_lower_bound(self):
                    return self._scale_origin

                @pt_lower_bound.setter
                def pt_lower_bound(self, observed_minimum):
                    self._scale_origin = min(0.0, observed_minimum)

            self.environment = ResidualEnv
            self.policy = PPO_initialize().policy
        finally:
            sys.argv = original
        path = checkpoint or directory / "trained_network/SD2/10x5+mix.pth"
        self.policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.policy.eval()

    @torch.no_grad()
    def choose(self, env, candidates):
        if len(candidates) == 1:
            return candidates[0]
        sim = env._sim
        jobs = sorted({a.job for a in candidates})
        machines = sorted(sim.machines)
        lengths, times = [], []
        for jid in jobs:
            job = sim.jobs[jid]
            remaining = job.ops[job.current_op_index:]
            lengths.append(len(remaining))
            for op in remaining:
                times.append([op.proc_time.get(m, 0) for m in machines])
        indices = [(jobs.index(a.job), machines.index(a.machine)) for a in candidates]
        return candidates[self.rank_pairs(lengths, times, indices)]

    @torch.no_grad()
    def rank_pairs(self, lengths, times, indices):
        n_jobs, n_machines = len(lengths), len(times[0])
        residual = self.environment(n_j=n_jobs, n_m=n_machines)
        s = residual.set_initial_data([np.asarray(lengths)], [np.asarray(times, dtype=float)])
        # Only currently legal pairs are selectable even if the residual shop is idle in the projection.
        mask = torch.ones_like(s.dynamic_pair_mask_tensor, dtype=torch.bool)
        for j, m in indices:
            mask[0, j, m] = False
        probs, _ = self.policy(fea_j=s.fea_j_tensor, op_mask=s.op_mask_tensor, candidate=s.candidate_tensor,
                               fea_m=s.fea_m_tensor, mch_mask=s.mch_mask_tensor, comp_idx=s.comp_idx_tensor,
                               dynamic_pair_mask=mask, fea_pairs=s.fea_pairs_tensor)
        scores = probs.reshape(n_jobs, n_machines)
        if not torch.isfinite(scores).all():
            raise ArithmeticError("Non-finite DAN probabilities")
        return max(range(len(indices)), key=lambda i: float(scores[indices[i]]))
