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

    def render(self, messages: Sequence[dict]) -> str:
        return json.dumps(list(messages), ensure_ascii=False)

    def _probs(self, seed_text: str, n: int) -> torch.Tensor:
        h = int.from_bytes(hashlib.sha256(f"{self.seed}|{seed_text}".encode()).digest()[:8],
                           "little")
        g = torch.Generator().manual_seed(h)
        noise = torch.rand(int(n), generator=g) * 0.5
        return torch.softmax(self.bias[:int(n)] + noise, dim=0)

    # ------------------------------------------------------------- sampling
    def sample_schedule_batch(self, prompts, allowed, n_steps: int, n_trans: int,
                              temperature: float = 0.9, label_ids=None,
                              batch_size: int = 16):
        rows = []
        for i, ids in enumerate(prompts):
            fn = allowed[i] if isinstance(allowed, (list, tuple)) else allowed
            text = bytes([int(x) & 0xFF for x in ids]).decode("utf-8", "ignore")
            plan: List[int] = []
            for step in range(int(n_steps)):
                opts = [int(x) for x in fn(plan)]
                if not opts:
                    break
                probs = self._probs(f"{text}|{step}", max(opts + [0]) + 1)
                weights = torch.tensor([float(probs[o]) for o in opts])
                pick = opts[int(torch.multinomial(weights / weights.sum(), 1).item())]
                plan.append(pick)
            rows.append({"prompt_ids": list(ids), "label_ids": list(plan),
                         "plan": list(plan)})
        return rows

    # -------------------------------------------------------------- scoring
    def score_schedule_tokens(self, prompts, labels, allowed=None, n_trans=None, *,
                              temperature: float = 0.9, requires_grad: bool = True,
                              batch_size: int = 8, label_ids=None):
        out = []
        for ids, label in zip(prompts, labels):
            x = self.bias[:len(label)].sum() * (0.01 / max(1, len(label)))
            out.append(x if requires_grad else x.detach())
        return out

    def reference_schedule_tokens(self, prompts, labels, *args, **kwargs) -> List[float]:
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

    def save(self, path: str, extra: dict = None) -> None:
        raise AssertionError("RSS never writes weight files")


class I2EScriptedPolicy(ScriptedPolicy):
    """Small trainable CPU policy with the same masked law for sampling and scoring."""

    def __init__(self, seed: int = 0):
        super().__init__(seed=seed)
        self.generator = torch.Generator().manual_seed(seed)

    @property
    def version(self):
        digest = hashlib.sha256(self.bias.detach().numpy().tobytes()).hexdigest()[:16]
        return f"scripted-i2e-{digest}"

    def _schedule_logps(self, prompt, prefix, allowed, n_trans, temperature):
        options = list(allowed(prefix)) or list(range(n_trans))
        context = str((list(prompt), len(prefix)))
        # _probs applies a deterministic context adjustment to the trainable bias.
        scores = self._probs(context, n_trans)[options].log() / max(1e-3, temperature)
        return options, torch.log_softmax(scores, dim=0)

    @torch.no_grad()
    def sample_schedule_batch(self, prompts, allowed, n_steps, n_trans, temperature=0.9,
                              label_ids=None, batch_size=16):
        vocabulary = list(range(n_trans)) if label_ids is None else label_ids
        samples = []
        for i, prompt in enumerate(prompts):
            mask = allowed[i] if isinstance(allowed, (list, tuple)) else allowed
            plan, logq = [], 0.0
            for _ in range(n_steps):
                options, logps = self._schedule_logps(prompt, plan, mask, n_trans, temperature)
                pick = int(torch.multinomial(logps.exp(), 1, generator=self.generator).item())
                plan.append(options[pick])
                logq += float(logps[pick])
            samples.append({"prompt_ids": list(prompt), "plan": plan,
                            "label_ids": [vocabulary[t] for t in plan], "temperature": temperature,
                            "logq_old": logq})
        return samples

    def score_schedule_tokens(self, prompts, labels, allowed, n_trans, *, temperature=0.9,
                              requires_grad=False, batch_size=8, label_ids=None):
        vocabulary = list(range(n_trans)) if label_ids is None else label_ids
        reverse = {token: t for t, token in enumerate(vocabulary)}
        with torch.set_grad_enabled(requires_grad):
            scores = []
            for i, (prompt, sequence) in enumerate(zip(prompts, labels)):
                mask = allowed[i] if isinstance(allowed, (list, tuple)) else allowed
                prefix, selected = [], []
                for token in sequence:
                    t = reverse[token]
                    options, logps = self._schedule_logps(prompt, prefix, mask, n_trans, temperature)
                    selected.append(logps[options.index(t)])
                    prefix.append(t)
                scores.append(torch.stack(selected))
        return scores
