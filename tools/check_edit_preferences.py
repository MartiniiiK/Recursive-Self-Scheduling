"""CPU regression for unequal-length preference pairs and optimizer rollback."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rss  # noqa: E402,F401
import torch  # noqa: E402

from rss.distill.edit_preferences import PreferenceExample, preference_step  # noqa: E402


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_choices = torch.nn.Parameter(torch.zeros(2))
        self.opt = torch.optim.AdamW(self.parameters(), lr=0.037)

    @property
    def model(self):
        return self

    def _distributions(self, labels, allowed, label_ids, temperature):
        for branch in labels:
            prefix = []
            out = []
            for tok in branch:
                support = allowed(prefix)
                lp = (self.lora_choices[support] / temperature).log_softmax(0)
                out.append((support, lp))
                prefix.append(label_ids.index(tok))
            yield out

    @torch.no_grad()
    def masked_distributions(self, prompts, labels, allowed, n_trans, *, temperature,
                             label_ids, **kwargs):
        return list(self._distributions(labels, allowed, label_ids, temperature))

    def score_schedule_tokens(self, prompts, labels, allowed, n_trans, *,
                              temperature, label_ids, **kwargs):
        return [torch.stack([lp[k.index(label_ids.index(tok))]
                             for (k, lp), tok in zip(row, branch)])
                for row, branch in zip(self._distributions(labels, allowed, label_ids, temperature),
                                       labels)]


def main():
    policy = TinyPolicy()
    policy.eval()
    # Transition 0 is forced after the fork; its log-probability must not make
    # the longer branch appear better when the initial distribution is uniform.
    pair = PreferenceExample([7], [0, 0], [1], lambda p: [0] if p else [0, 1], gain=25)
    accepted = preference_step(policy, [pair], 2, label_ids=[10, 11], lr=0.1,
                               target_kl_per_token=0.1)
    assert accepted["updated"], accepted
    assert math.isclose(accepted["pre"]["margin"], 0.0, abs_tol=1e-9)
    assert accepted["post"]["positive_first_p"] > accepted["pre"]["positive_first_p"]
    assert accepted["post"]["margin"] > accepted["pre"]["margin"]
    assert policy.opt.param_groups[0]["lr"] == 0.037 and not policy.training

    old = policy.lora_choices.detach().clone()
    old_opt = copy.deepcopy(policy.opt.state_dict())
    rejected = preference_step(policy, [pair], 2, label_ids=[10, 11], lr=0.1,
                               target_kl_per_token=1e-10)
    assert not rejected["updated"] and rejected["post_kl_per_token"] > 1e-10, rejected
    assert torch.equal(policy.lora_choices, old)
    current_opt = policy.opt.state_dict()
    assert current_opt["param_groups"] == old_opt["param_groups"]
    for index, old_entry in old_opt["state"].items():
        for key, value in old_entry.items():
            assert torch.equal(current_opt["state"][index][key], value)
    print("check_edit_preferences OK: decision-normalized learning, LR and optimizer rollback")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
