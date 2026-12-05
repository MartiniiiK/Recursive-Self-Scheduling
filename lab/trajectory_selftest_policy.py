"""A model-free policy that satisfies the rollout interface.

It exists so the whole round loop can be tested on CPU: the acceptance cases in the
specification (graph identity, sampling support, repeat samples, group labels, ratio
one, microbatch invariance, round transaction) are all properties of the loop, not of
Qwen, and a test that needs a GPU is a test nobody runs.

The distribution is a softmax over a small trainable bias, so gradients are real and
an update can be observed to change a probability.  The bias is truncated to the
number of candidates, which mirrors what the real head does (one logit per enabled
transition).
"""

from __future__ import annotations

import hashlib
from typing import List, Optional, Sequence

import torch
import torch.nn as nn


class StubPolicy(nn.Module):
    version = "stub-policy-v1"

    def __init__(self, n_out: int = 64, lr: float = 0.5, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.bias = nn.Parameter(torch.zeros(n_out))
        self.opt = torch.optim.SGD([self.bias], lr=lr)
        self._g = g
        self._z_calls = 0
        self.model = self

    # ------------------------------------------------------------- interface
    def named_parameters(self):
        return [("lora_bias", self.bias)]

    def parameters(self):
        return [self.bias]

    def encode_observation(self, messages: Sequence[dict]) -> List[int]:
        """A deterministic pseudo-id derived from the prompt text."""
        text = "\x00".join(str(m.get("content", "")) for m in messages)
        return list(hashlib.sha256(text.encode("utf-8")).digest()[:16])

    def _dist(self, n: int):
        return torch.log_softmax(self.bias[:int(n)], dim=-1)

    def choice_logprobs_ids(self, ids_list, n_cands_list, temperature: float = 1.0,
                            requires_grad: bool = False, batch_size: int = 8):
        if requires_grad:
            return [self._dist(n) for n in n_cands_list]
        with torch.no_grad():
            return [self._dist(n) for n in n_cands_list]

    def reference_choice_logprobs_ids(self, ids_list, n_cands_list,
                                      temperature: float = 1.0,
                                      batch_size: int = 8):
        with torch.no_grad():
            return [self._dist(n).detach() for n in n_cands_list]

    # --------------------------------------------------------- proposal layer
    def encode_intent_prompt(self, messages: Sequence[dict]) -> List[int]:
        text = "\x00".join(str(m.get("content", "")) for m in messages)
        return list(hashlib.sha256(("z|" + text).encode("utf-8")).digest()[:12])

    def sample_intents(self, prompt_ids_list, temperature: float = 0.9,
                       max_new_tokens: int = 48, batch_size: int = 8):
        """Deterministic pseudo-proposals, one per prompt, with a real log q.

        The stub cannot write prose, so it writes a different short token sequence per
        prompt and reports the log-probability of that sequence under its own bias. That
        is enough to exercise the plumbing: distinct proposals, a recorded behaviour
        log-probability, and a sequence that can be rescored through the same head.
        """
        out = []
        for i, p in enumerate(prompt_ids_list):
            # distinct proposals matter: with one repeated text the intent-level
            # comparison has nothing to compare and the test would prove nothing
            c = self._z_calls
            self._z_calls += 1
            k = 3 + ((int(p[0]) + c) % 3)
            cont = [(int(p[0]) + c) % 16, (int(p[1]) + 2 * c) % 16,
                    (int(p[2]) + 3 * c) % 16][:k]
            lp = float(self._seq_lp(cont))
            out.append((f"INTENT: stub-{c}-{cont}", list(cont), lp))
        return out

    def _seq_lp(self, cont):
        d = self._dist(len(self.bias))
        return sum(float(d[t]) for t in cont) if cont else 0.0

    def intent_logprobs_ids(self, prompt_ids_list, cont_ids_list,
                            temperature: float = 0.9,
                            requires_grad: bool = False, batch_size: int = 8):
        outs = []
        for c in cont_ids_list:
            d = self._dist(len(self.bias))
            s = d[torch.tensor([int(x) for x in c], dtype=torch.long)].sum()
            outs.append(s if requires_grad else s.detach())
        return outs

    def reference_intent_logprobs_ids(self, prompt_ids_list, cont_ids_list,
                                      temperature: float = 0.9,
                                      batch_size: int = 8):
        with torch.no_grad():
            return [x.detach() for x in
                    self.intent_logprobs_ids(prompt_ids_list, cont_ids_list,
                                             temperature=temperature,
                                             requires_grad=False)]

    # ----------------------------------------------------------------- misc
    def save(self, path: str, extra: dict = None) -> None:
        torch.save({"bias": self.bias.detach().clone(), "extra": extra or {}}, path)

    def generate(self, prompts, temperature: float = 0.9,
                 max_new_tokens: int = 32, micro_batch: int = 4):
        """Free text: a valid round-level judgement citing the material it was shown."""
        import re
        out = []
        for prompt in prompts:
            mids = sorted(set(re.findall(r"(m\d+)\) route", str(prompt))))
            out.append(f"EVIDENCE: {mids[0] if mids else 'none'}\nOBSERVE: none\n"
                       f"PLAN: keep the measured cut point and write complete orders\n"
                       f"FALSIFY: every new order slower than the incumbent")
        return out
