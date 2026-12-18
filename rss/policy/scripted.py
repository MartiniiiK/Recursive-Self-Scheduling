"""A CPU-only policy that satisfies the schedule interface, for ``--no-model`` runs.

It exists so the entire loop — catalogue, judgement, both proposal channels, settlement,
recap, reporting and one GRPO block — can be exercised without a GPU and without a 4B model.
That matters for collaborators: a smoke test that needs weights is a smoke test nobody runs.

Sampling and training use the same masked softmax. A checkpointed draw counter
separates repeated copies of a prompt and preserves reproducibility across batches.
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
        self.snapshot_reference()
        self.opt = torch.optim.SGD([self.bias], lr=lr)
        self.seed = int(seed)
        self._scripted_draws = 0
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

    def snapshot_reference(self) -> None:
        self._reference_bias = self.bias.detach().clone()

    def _menu_logps(self, seed_text, opts, temperature, *, reference=False):
        """Sample and score the same prefix-dependent masked distribution."""
        if not opts or len(set(opts)) != len(opts) or min(opts) < 0 or max(opts) >= len(self.bias):
            raise ValueError("invalid scripted action menu")
        if not temperature > 0:
            raise ValueError("temperature must be positive")
        h = int.from_bytes(hashlib.sha256(f"{self.seed}|{seed_text}".encode()).digest()[:8],
                           "little")
        g = torch.Generator().manual_seed(h)
        noise = torch.rand(max(opts) + 1, generator=g) * 0.5
        bias = self._reference_bias if reference else self.bias
        return torch.log_softmax((bias[opts] + noise[opts]) / temperature, dim=0)

    def _pick_generator(self, seed_text: str, ordinal: int) -> "torch.Generator":
        """Split random draws by prompt occurrence, never the distribution itself."""
        if ordinal:
            seed_text += f"|draw={ordinal}"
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
        return self._menu_logps(f"{text}|0", opts, temperature).detach().exp().tolist()

    # ------------------------------------------------------------- sampling
    def sample_schedule_batch(self, prompts, allowed, n_steps: int, n_trans: int,
                              temperature: float = 0.9, label_ids=None,
                              batch_size: int = 16, stop_label: int = None, *, capture_choice=False):
        rows = []
        for i, ids in enumerate(prompts):
            ordinal = self._scripted_draws
            self._scripted_draws += 1
            fn = allowed[i] if isinstance(allowed, (list, tuple)) else allowed
            text = bytes([int(x) & 0xFF for x in ids]).decode("utf-8", "ignore")
            plan: List[int] = []
            excluded = []
            for step in range(int(n_steps)):
                opts = [int(x) for x in fn(plan)]
                if not opts:
                    break
                if stop_label is not None and opts == [int(stop_label)]:
                    break
                logps = self._menu_logps(f"{text}|{step}", opts, temperature).detach()
                if getattr(fn, "guard", None) is not None:
                    physical = fn.siphon_check(plan)["physical"]
                    lp = self._menu_logps(f"{text}|{step}", physical, temperature).detach()
                    excluded.append(min(1., sum(float(lp[i].exp()) for i,t in enumerate(physical) if t not in opts)))
                pick = opts[int(torch.multinomial(logps.exp(), 1,
                                                  generator=self._pick_generator(
                                                      f"{text}|{step}", ordinal)).item())]
                plan.append(pick)
            labels = [label_ids[t] for t in plan] if label_ids is not None else list(plan)
            rows.append({"prompt_ids": list(ids), "label_ids": labels, "plan": plan})
            if excluded:
                rows[-1]["excluded_mass"] = excluded
            if capture_choice:
                if len(plan) != 1:
                    raise ValueError("single-choice capture requires one sampled action")
                rows[-1]["choice_logq"] = float(logps[opts.index(pick)])
        return rows

    # -------------------------------------------------------------- scoring
    def score_schedule_tokens(self, prompts, labels, allowed=None, n_trans=None, *,
                              temperature: float = 0.9, requires_grad: bool = True,
                              batch_size: int = 8, label_ids=None,
                              return_tokens: bool = False):
        with torch.set_grad_enabled(requires_grad):
            return self._scores(prompts, labels, allowed, n_trans, label_ids, temperature, return_tokens, False)

    def _scores(self, prompts, labels, allowed, n_trans, label_ids, temperature, return_tokens, reference):
        if len(prompts) != len(labels):
            raise ValueError("one action sequence per prompt is required")
        out = []
        decode = {token: t for t, token in enumerate(label_ids)} if label_ids is not None else None
        for i, (ids, label) in enumerate(zip(prompts, labels)):
            fn = allowed[i] if isinstance(allowed, (list, tuple)) else allowed
            text = bytes([int(x) & 0xFF for x in ids]).decode("utf-8", "ignore")
            prefix, scores = [], []
            for step, token in enumerate(label):
                opts = ([int(t) for t in fn(prefix)] if fn is not None
                        else list(range(n_trans or len(decode or {}) or len(self.bias))))
                action = decode[token] if decode is not None else token
                lp = self._menu_logps(f"{text}|{step}", opts, temperature, reference=reference)
                scores.append(lp[opts.index(action)])
                prefix.append(action)
            x = torch.stack(scores) if scores else self.bias.new_empty((0,))
            out.append(x if return_tokens else x.sum())
        return out

    def reference_schedule_tokens(self, prompts, labels, allowed=None, n_trans=None, *,
                                  temperature=0.9, label_ids=None, return_tokens=False, **kwargs):
        with torch.no_grad():
            return self._scores(prompts, labels, allowed, n_trans, label_ids, temperature, return_tokens, True)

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
