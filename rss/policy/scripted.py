"""A CPU-only policy that satisfies the schedule interface, for ``--no-model`` runs.

It exists so the entire loop — catalogue, judgement, both proposal channels, settlement,
recap, reporting and one GRPO block — can be exercised without a GPU and without a 4B model.
That matters for collaborators: a smoke test that needs weights is a smoke test nobody runs.

The "distribution" is a softmax over a trainable bias truncated to the number of candidates,
so gradients are real and an update can be observed to change a choice probability. Sampling
is deterministic given a hash of the prompt, so two runs with the same seed agree exactly.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import List, Optional, Sequence

import torch
import torch.nn as nn


class ScriptedPolicy(nn.Module):
    version = "scripted-cpu-v1"

    def __init__(self, n_out: int = 64, lr: float = 0.5, seed: int = 0) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(n_out))
        self.opt = torch.optim.SGD([self.bias], lr=lr)
        self.seed = int(seed)
        self.model = self

    # ------------------------------------------------------------- plumbing
    def named_parameters(self):
        return [("bias", self.bias)]

    def parameters(self):
        return [self.bias]

    def schedule_labels(self, n: int) -> List[int]:
        return list(range(int(n)))

    def encode_schedule_prompt(self, messages: Sequence[dict]) -> List[int]:
        text = "\x00".join(str(m.get("content", "")) for m in messages)
        digest = hashlib.sha256(f"{self.seed}|{text}".encode("utf-8")).digest()
        return list(digest[:64])

    encode_intent_prompt = encode_schedule_prompt
    def policy_choice_labels(self, n):
        return [1000 + i for i in range(n)]

    def render(self, messages: Sequence[dict]) -> str:
        return json.dumps(list(messages), ensure_ascii=False)

    def _probs(self, seed_text: str, n: int) -> torch.Tensor:
        h = int.from_bytes(hashlib.sha256(f"{self.seed}|{seed_text}".encode()).digest()[:8],
                           "little")
        g = torch.Generator().manual_seed(h)
        noise = torch.rand(int(n), generator=g) * 0.5
        return torch.softmax(self.bias[:int(n)] + noise, dim=0)

    def _pick_generator(self, seed_text: str) -> "torch.Generator":
        """A generator that depends only on the seed and the prompt.

        ``torch.multinomial`` without a generator draws from the global torch RNG,
        which nothing seeds in the ``--no-model`` path, so two runs with the same
        ``--seed`` used to produce different plans from an identical prompt.  A
        stateless generator derived from the prompt hash makes a CPU run
        reproducible without introducing any cross-call state.
        """
        h = int.from_bytes(
            hashlib.sha256(f"{self.seed}|{seed_text}|pick".encode()).digest()[:8],
            "little")
        return torch.Generator().manual_seed(h)

    def choice_distribution(self, prompt_ids, allowed, n_trans, temperature: float = 0.9,
                            label_ids=None):
        """The same softmax the sampler uses, normalised over the offered options only."""
        text = bytes([int(x) & 0xFF for x in prompt_ids]).decode("utf-8", "ignore")
        opts = [int(x) for x in allowed]
        if not opts:
            return []
        probs = self._probs(text, max(opts + [0]) + 1)
        w = torch.tensor([float(probs[o].detach()) for o in opts])
        return [float(x) for x in (w / w.sum()).tolist()]

    # ------------------------------------------------------------- sampling
    def sample_schedule_batch(self, prompts, allowed, n_steps: int, n_trans: int,
                              temperature: float = 0.9, label_ids=None,
                              batch_size: int = 16, stop_label: int = None, *, capture_choice=False):
        rows = []
        for i, ids in enumerate(prompts):
            fn = allowed[i] if isinstance(allowed, (list, tuple)) else allowed
            text = bytes([int(x) & 0xFF for x in ids]).decode("utf-8", "ignore")
            plan: List[int] = []
            for step in range(int(n_steps)):
                opts = [int(x) for x in fn(plan)]
                if not opts:
                    break
                if stop_label is not None and opts == [int(stop_label)]:
                    break
                probs = self._probs(f"{text}|{step}", max(opts + [0]) + 1)
                weights = torch.tensor([float(probs[o].detach()) for o in opts])
                pick = opts[int(torch.multinomial(weights / weights.sum(), 1,
                                                  generator=self._pick_generator(
                                                      f"{text}|{step}")).item())]
                plan.append(pick)
            rows.append({"prompt_ids": list(ids), "label_ids": list(plan), "plan": plan})
            if capture_choice:
                rows[-1]["label_ids"] = [label_ids[pick]]
                rows[-1]["choice_logq"] = float((weights[opts.index(pick)] / weights.sum()).log())
        return rows

    # -------------------------------------------------------------- scoring
    def score_schedule_tokens(self, prompts, labels, allowed=None, n_trans=None, *,
                              temperature: float = 0.9, requires_grad: bool = True,
                              batch_size: int = 8, label_ids=None,
                              return_tokens: bool = False):
        out = []
        for ids, label in zip(prompts, labels):
            # One differentiable pseudo log-probability per token, so the token-masked
            # objective and the KL probe have the same shape as the real policy's.
            if label_ids and label_ids[0] == 1000:
                text = bytes([int(x) & 0xFF for x in ids]).decode("utf-8", "ignore")
                probs = self._probs(f"{text}|0", len(label_ids))
                x = probs.log()[[label_ids.index(token) for token in label]]
            else:
                x = self.bias[0] * torch.ones(len(label), dtype=self.bias.dtype)
            x = x if requires_grad else x.detach()
            out.append(x if return_tokens else x.sum())
        return out

    def reference_schedule_tokens(self, prompts, labels, *args,
                                  return_tokens: bool = False, **kwargs):
        if return_tokens:
            return [torch.zeros(len(label), dtype=torch.float64) for label in labels]
        return [0.0 for _ in labels]

    # ------------------------------------------------------------ free text
    def generate(self, prompts: Sequence[str], temperature: float = 0.9,
                 max_new_tokens: Optional[int] = None, micro_batch: int = 8) -> List[str]:
        """A valid round-level judgement, citing whichever material it was shown."""
        out = []
        for prompt in prompts:
            mids = sorted(set(re.findall(r"(m\d+)\) route", str(prompt))))
            out.append(f"EVIDENCE: {mids[0] if mids else 'none'}\nOBSERVE: none\n"
                       f"PLAN: keep the measured cut point and write complete orders\n"
                       f"FALSIFY: every new order slower than the incumbent")
        return out

    def reset_optimizer(self, lr: float = None) -> dict:
        """Fresh SGD over the bias, matching the real policy's post-SFT reset."""
        lr = float(lr if lr is not None else self.opt.param_groups[0]["lr"])
        self.opt = torch.optim.SGD([self.bias], lr=lr)
        return {"reset": True, "lr": lr, "params": 1}

    def save(self, path: str, extra: dict = None) -> None:
        raise AssertionError("RSS never writes weight files")
