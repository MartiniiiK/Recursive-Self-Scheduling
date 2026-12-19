"""A trainable LoRA policy on top of Qwen3-4B for step-level dispatching.

Why this exists
---------------
The proposal operators in ``rsi.propose`` call a *frozen* model through vLLM.  That
is enough to collect trajectories, but it cannot improve: the Agent never learns
from what it produced.  SkillRL's two training stages close that loop, and both are
implemented here:

* **SFT** -- imitate the actions of a good trajectory (the cold-start stage).
* **GRPO** -- group-relative policy optimisation on complete trajectories, where the
  group's own mean reward is the baseline and no value network is needed.

Why not vLLM
------------
vLLM owns the GPU and does not expose per-token gradients.  Training and generation
have to live in the same process for the policy gradient, so this module uses plain
``transformers`` with LoRA.  LoRA is mandatory rather than a preference: a 4B model
in bf16 needs about 32 GB for weights + gradients + Adam, which does not fit in
24 GB, while the adapter and its optimiser state fit in well under 1 GB.

Why the reference policy is free
--------------------------------
Switching the adapters off reproduces the pre-training model exactly, because the
LoRA ``B`` matrix is initialised to zero.  That gives the KL reference for GRPO
without keeping a second copy of the 4B weights in memory.

Action representation
---------------------
A decision's action is the canonical string ``CHOICE: T<id>``.  Whatever the model
emits is parsed to an id, and the *canonical* string is what all three policies
(sampling, reference, current) are scored on.  Using one fixed string for scoring
keeps the importance ratio in GRPO well defined; the free-form sampling text is only
used to pick a candidate.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import string
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

DEFAULT_MODEL = "/home/kyle/models/Qwen3-4B-Instruct-2507"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


@dataclass
class LoRAConfig:
    r: int = 16
    alpha: int = 32
    lr: float = 2e-4
    max_prompt_tokens: int = 3072
    max_new_tokens: int = 8


class LoRALinear(nn.Module):
    """``y = W x + (alpha/r) B A x`` with ``W`` frozen and ``B`` zero-initialised."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        dt, dev = base.weight.dtype, base.weight.device
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features, dtype=dt, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=dt, device=dev))
        nn.init.normal_(self.lora_A, std=0.02)
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        return out + torch.matmul(torch.matmul(x, self.lora_A.t()), self.lora_B.t()) * self.scale


def add_lora(model: nn.Module, r: int, alpha: int) -> int:
    n = 0
    for layer in model.model.layers:
        for name in TARGETS:
            parent = layer.self_attn if name in ATTN_TARGETS else layer.mlp
            mod = getattr(parent, name, None)
            if isinstance(mod, nn.Linear):
                setattr(parent, name, LoRALinear(mod, r, alpha))
                n += 1
    return n


def lora_modules(model: nn.Module) -> List[LoRALinear]:
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def set_lora(model: nn.Module, on: bool) -> None:
    for m in lora_modules(model):
        m.enabled = on


def canonical_choice(transition: int) -> str:
    return f"CHOICE: T{int(transition)}"


#: Fixed prefix every decision prompt ends with.  The action is the single token that
#: follows it, so the model's distribution over the enabled set is a plain categorical
#: and the sampler, the update and the KL all read the same object.
#:
#: The label has to be one token.  This tokenizer splits any multi-digit number into
#: separate digits and even splits a single digit after a space, so numbers cannot be
#: used; `` CHOICE:`` followed by a letter is exactly one extra token, for all 52
#: letters checked.  Since an instance has at most 38 transitions, 52 labels cover
#: every enabled set that can occur, and ``_choice_tokens`` asserts that rather than
#: assuming it.
CHOICE_PREFIX = " CHOICE:"
CHOICE_LABELS = string.ascii_uppercase + string.ascii_lowercase


def choice_label(i: int) -> str:
    """Label of the ``i``-th candidate in the printed table (zero-based)."""
    if not 0 <= i < len(CHOICE_LABELS):
        raise ValueError(f"candidate index {i} outside 0..{len(CHOICE_LABELS) - 1}")
    return CHOICE_LABELS[i]


INT_RE = re.compile(r"-?\d+")


def parse_transition(text: str, allowed: Sequence[int]) -> Optional[int]:
    allowed_set = {int(a) for a in allowed}
    m = re.search(r"CHOICE\s*:?\s*T?\s*(-?\d+)", text, re.I)
    cands = [int(m.group(1))] if m else []
    cands += [int(x) for x in INT_RE.findall(text)]
    for c in cands:
        if c in allowed_set:
            return c
    return None


class StepLoRAPolicy:
    """Qwen3-4B + LoRA, with batched generation and differentiable action scoring."""

    def __init__(self, model_path: str = DEFAULT_MODEL, cfg: Optional[LoRAConfig] = None,
                 device: str = "cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.cfg = cfg or LoRAConfig()
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # No ``device_map``: that path requires ``accelerate``, which is not part of
        # this environment.  Loading in bf16 and moving the whole model to the GPU is
        # equivalent here because there is exactly one device.
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
        self.model = self.model.to(device)
        self.model.config.use_cache = False
        # Activation checkpointing only engages while the module is in training mode.
        # Leaving the model in eval silently disables it and the first backward pass
        # then asks for more memory than the card has.
        self.gc_on = False
        try:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            self.gc_on = True
        except TypeError:
            self.model.gradient_checkpointing_enable()
            self.gc_on = True
        except Exception:
            self.gc_on = False
        self.model.eval()
        self.n_lora = add_lora(self.model, self.cfg.r, self.cfg.alpha)
        self._refresh_trainable()
        # Cached token ids of the fixed choice prefix; every decision prompt ends with
        # it, so the candidate tokens can be checked against it once instead of once
        # per forward pass.
        self._pre_ids = self.tok(CHOICE_PREFIX, add_special_tokens=False)["input_ids"]
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
                                     lr=self.cfg.lr, betas=(0.9, 0.99), weight_decay=0.0)

    # ------------------------------------------------------------------ plumbing
    def reset_optimizer(self, lr: Optional[float] = None) -> dict:
        """Rebuild AdamW from scratch, discarding every momentum buffer.

        The bootstrap SFT stage is a separate optimisation with its own objective; letting
        its AdamW moments carry into the online loop would make the first online step depend
        on how many SFT batches happened to run.  A restart from zero is the reproducible
        choice, and it is reported so a reader can see the loop started clean.
        """
        old = None
        if getattr(self, "opt", None) is not None and self.opt.param_groups:
            old = float(self.opt.param_groups[0]["lr"])
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
                                     lr=float(lr if lr is not None else (old or self.cfg.lr)),
                                     betas=(0.9, 0.99), weight_decay=0.0)
        return {"reset": True, "lr": float(self.opt.param_groups[0]["lr"]),
                "params": sum(1 for _ in self.opt.param_groups[0]["params"])}

    def _refresh_trainable(self) -> None:
        for n, p in self.model.named_parameters():
            p.requires_grad_("lora_" in n)

    def render(self, messages: Sequence[dict]) -> str:
        try:
            return self.tok.apply_chat_template(list(messages), tokenize=False,
                                                add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(list(messages), tokenize=False,
                                                add_generation_prompt=True)

    @contextlib.contextmanager
    def base_text_mode(self):
        """Temporarily switch the LoRA delta off so the base Instruct model writes prose.

        The schedule adapter is trained on transition-label tokens only, so with it enabled
        every prompt is continued as a label sequence -- free text is out of its distribution.
        The round-level judgement is not a trained output, so it is written by the base model
        and recorded as such, instead of pretending the adapter produced it.
        """
        mods = lora_modules(self.model)
        flags = [bool(m.enabled) for m in mods]
        try:
            for m in mods:
                m.enabled = False
            yield self
        finally:
            for m, flag in zip(mods, flags):
                m.enabled = flag

    @torch.no_grad()
    def generate(self, prompts: Sequence[str], temperature: float = 0.9,
                 max_new_tokens: Optional[int] = None,
                 micro_batch: int = 8) -> List[str]:
        """Free-form continuations, one per prompt.

        The prompt list is split into micro-batches.  Prefill attention cost grows with
        the square of the sequence length, so a batch of thirty 1300-token prompts
        needs several gigabytes for the attention scores alone and overruns the card.
        Eight at a time keeps that bounded while still filling the GPU, and the batch
        is halved again on an out-of-memory error instead of failing the run.

        The KV cache is switched on for this call only: training needs it off, but
        generating without it re-runs the whole prompt for every new token.
        """
        self.model.eval()
        prev_cache = self.model.config.use_cache
        self.model.config.use_cache = True
        out: List[str] = []
        try:
            i = 0
            bs = max(1, micro_batch)
            while i < len(prompts):
                chunk = list(prompts[i:i + bs])
                try:
                    enc = self.tok(chunk, return_tensors="pt", padding=True,
                                   return_token_type_ids=False, truncation=True,
                                   max_length=self.cfg.max_prompt_tokens).to(self.device)
                    gen = self.model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens or self.cfg.max_new_tokens,
                        do_sample=temperature > 1e-5,
                        temperature=max(temperature, 1e-5), top_p=0.95,
                        pad_token_id=self.tok.pad_token_id, use_cache=True)
                    new = gen[:, enc["input_ids"].shape[1]:]
                    # Count the generated continuation through the first EOS,
                    # excluding batch padding even when PAD and EOS coincide.
                    eos = self.model.generation_config.eos_token_id
                    stops = set(eos if isinstance(eos, (tuple, list)) else [eos])
                    self.text_tokens = getattr(self, "text_tokens", 0) + sum(
                        next((i for i, t in enumerate(row, 1) if t in stops), len(row))
                        for row in new.tolist())
                    out.extend(self.tok.decode(row, skip_special_tokens=True).strip()
                               for row in new)
                    i += len(chunk)
                    del enc, gen, new
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if bs == 1:
                        raise
                    bs = max(1, bs // 2)
            return out
        finally:
            self.model.config.use_cache = prev_cache
            torch.cuda.empty_cache()

    # ------------------------------------------- categorical head over the enabled set
    # Sampling, the policy update and the KL all go through `choice_logprobs`, so the
    # distribution that produced a decision and the distribution that is differentiated
    # are the same object.  The earlier version sampled free-form text and then scored
    # a teacher-forced canonical string: the behaviour distribution was never
    # evaluated, so the importance ratio exp(new - old) compared a probability of the
    # answer under one distribution with a number produced by another, and the KL
    # compared two quantities that were not log-probabilities of any distribution over
    # the action set.
    def _choice_tokens(self, n_cand: int) -> List[int]:
        """Token id of each of the first ``n_cand`` labels, each exactly one token."""
        if n_cand > len(CHOICE_LABELS):
            raise ValueError(f"{n_cand} candidates exceeds the {len(CHOICE_LABELS)} "
                             "single-token labels")
        pre = self._pre_ids
        out = []
        for i in range(n_cand):
            ids = self.tok(CHOICE_PREFIX + " " + choice_label(i),
                           add_special_tokens=False)["input_ids"]
            if ids[:len(pre)] != pre or len(ids) != len(pre) + 1:
                raise ValueError(
                    f"label {choice_label(i)!r} is not exactly one token after "
                    f"{CHOICE_PREFIX!r}; the categorical head needs a single-token "
                    "answer")
            out.append(int(ids[-1]))
        return out

    def encode_observation(self, messages: Sequence[dict]) -> List[int]:
        """The exact token ids that enter the model for one decision.

        This is the object the rollout loop persists as ``observation_id``: it is
        the prompt *after* truncation and after the fixed ``CHOICE: T`` prefix, so
        two decisions that would score identically share one id and one cache
        entry, and a decision can be rescored later from the bytes alone.
        """
        ids = self.tok(self.render(messages) + CHOICE_PREFIX,
                       add_special_tokens=False)["input_ids"]
        return [int(x) for x in ids[-self.cfg.max_prompt_tokens:]]

    @property
    def version(self) -> str:
        """Digest of the adapter weights, used to key score caches and samples."""
        h = hashlib.sha256()
        for n, p in self.model.named_parameters():
            if "lora_" in n:
                h.update(n.encode("utf-8"))
                h.update(p.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()[:24]

    # ----------------------------------------------------------- proposal layer
    # A proposal is a short piece of text the model writes for itself from the round
    # graph ("this time start the long chain before the shared machine frees up"), and
    # it conditions every later action decision of that attempt.  It has to be trainable
    # for the same reason actions are: the only way to learn "which intention to propose"
    # is to keep the probability of the intention itself in the objective.
    def encode_intent_prompt(self, messages: Sequence[dict]) -> List[int]:
        """Token ids of a proposal prompt (no action prefix, unlike observations)."""
        ids = self.tok(self.render(messages), add_special_tokens=False)["input_ids"]
        return [int(x) for x in ids[-self.cfg.max_prompt_tokens:]]

    def policy_choice_labels(self, size: int) -> List[int]:
        """Bare letters at the start of a chat answer, outside the dispatch PLAN prefix."""
        labels = [self.tok(choice_label(i), add_special_tokens=False)["input_ids"]
                  for i in range(size)]
        if any(len(ids) != 1 for ids in labels) or len({tuple(ids) for ids in labels}) != size:
            raise ValueError("policy choices require distinct single-token chat answers")
        return [ids[0] for ids in labels]

    @torch.no_grad()
    def sample_intents(self, prompt_ids_list: Sequence[Sequence[int]],
                       temperature: float = 0.9, max_new_tokens: int = 48,
                       batch_size: int = 8):
        """Draw one proposal per prompt and record the behaviour log-probability.

        Returns ``[(text, cont_ids, logq)]`` where ``logq`` is the sum of the sampled
        token log-probabilities under the same temperature-scaled law that produced
        them.  ``logq`` is later audited against a recomputation, never used as the
        ratio denominator (see ``lab.trajectory_grpo``).
        """
        self.model.eval()
        prev_cache = self.model.config.use_cache
        self.model.config.use_cache = True
        temp = max(float(temperature), 1e-3)
        out = []
        try:
            for s in range(0, len(prompt_ids_list), max(1, batch_size)):
                chunk = [list(map(int, x)) for x in prompt_ids_list[s:s + batch_size]]
                maxlen = max(len(x) for x in chunk)
                pad = self.tok.pad_token_id
                input_ids = torch.full((len(chunk), maxlen), pad, dtype=torch.long)
                attn = torch.zeros((len(chunk), maxlen), dtype=torch.long)
                for i, x in enumerate(chunk):
                    input_ids[i, maxlen - len(x):] = torch.tensor(x)
                    attn[i, maxlen - len(x):] = 1
                enc = self.model.generate(
                    input_ids=input_ids.to(self.device),
                    attention_mask=attn.to(self.device),
                    max_new_tokens=int(max_new_tokens), do_sample=True,
                    temperature=temp, top_p=1.0,
                    pad_token_id=pad, use_cache=True,
                    output_scores=True, return_dict_in_generate=True)
                seqs = enc.sequences[:, maxlen:]
                for i in range(len(chunk)):
                    cont = [int(t) for t in seqs[i].tolist()]
                    while cont and cont[-1] == pad:
                        cont.pop()
                    lp = 0.0
                    for t, tid in enumerate(cont):
                        step = enc.scores[t][i].float() / temp
                        lp += float(torch.log_softmax(step, dim=-1)[tid])
                    ids = cont + [self.tok.eos_token_id] if cont else []
                    if cont:
                        step = enc.scores[len(cont) - 1][i].float() / temp
                        lp += float(torch.log_softmax(step, dim=-1)[
                            self.tok.eos_token_id])
                    text = self.tok.decode(cont, skip_special_tokens=True).strip()
                    out.append((text, [int(x) for x in ids], float(lp)))
                del enc, seqs, input_ids, attn
        finally:
            self.model.config.use_cache = prev_cache
        return out

    def intent_logprobs_ids(self, prompt_ids_list: Sequence[Sequence[int]],
                            cont_ids_list: Sequence[Sequence[int]],
                            temperature: float = 0.9,
                            requires_grad: bool = False, batch_size: int = 8
                            ) -> List["torch.Tensor"]:
        """``log pi(proposal | graph)`` as one sum over the proposal's tokens.

        Teacher forcing on the persisted ids: the same bytes that were sampled are the
        bytes that get rescored, so a proposal can be replayed and its ratio is
        meaningful. Rows are right-aligned by left padding, which puts every scored
        position at a fixed offset from the end.
        """
        ctx = torch.enable_grad() if requires_grad else torch.no_grad()
        prev_mode = self.model.training
        if requires_grad:
            self.model.train()
        else:
            self.model.eval()
        temp = max(float(temperature), 1e-3)
        out: List["torch.Tensor"] = []
        try:
            with ctx:
                for s in range(0, len(prompt_ids_list), batch_size):
                    p_chunk = [list(map(int, x))[-self.cfg.max_prompt_tokens:]
                               for x in prompt_ids_list[s:s + batch_size]]
                    c_chunk = [list(map(int, x)) for x in cont_ids_list[s:s + batch_size]]
                    seqs, labels = [], []
                    for p, c in zip(p_chunk, c_chunk):
                        k = max(1, len(c))
                        seqs.append((p + c)[-(self.cfg.max_prompt_tokens + k):])
                        labels.append(c)
                    maxlen = max(len(x) for x in seqs)
                    pad = self.tok.pad_token_id
                    input_ids = torch.full((len(seqs), maxlen), pad, dtype=torch.long)
                    attn = torch.zeros((len(seqs), maxlen), dtype=torch.long)
                    for i, x in enumerate(seqs):
                        input_ids[i, maxlen - len(x):] = torch.tensor(x)
                        attn[i, maxlen - len(x):] = 1
                    input_ids = input_ids.to(self.device)
                    attn = attn.to(self.device)
                    hidden = self.model.model(input_ids=input_ids, attention_mask=attn,
                                              use_cache=False).last_hidden_state
                    for i, lab in enumerate(labels):
                        k = len(lab)
                        pos = torch.arange(maxlen - k - 1, maxlen - 1,
                                           device=self.device)
                        logits = self.model.lm_head(hidden[i, pos, :]).float()
                        lp = torch.log_softmax(logits / temp, dim=-1)
                        tgt = torch.tensor(lab, device=self.device)
                        out.append(lp.gather(1, tgt[:, None]).sum())
                    del input_ids, attn, hidden
                    if not requires_grad:
                        torch.cuda.empty_cache()
        finally:
            if prev_mode:
                self.model.train()
        return out

    def reference_intent_logprobs_ids(self, prompt_ids_list, cont_ids_list,
                                      temperature: float = 0.9,
                                      batch_size: int = 8):
        """The frozen post-SFT proposal law, for the KL term."""
        if getattr(self, "_ref_state", None) is None:
            from .lora import set_lora
            set_lora(self.model, False)
            try:
                return self.intent_logprobs_ids(
                    prompt_ids_list, cont_ids_list, temperature=temperature,
                    requires_grad=False, batch_size=batch_size)
            finally:
                set_lora(self.model, True)
        live = {k: v.detach().clone() for k, v in self.model.state_dict().items()
                if "lora_" in k}
        try:
            self.model.load_state_dict(self._ref_state, strict=False)
            return self.intent_logprobs_ids(
                prompt_ids_list, cont_ids_list, temperature=temperature,
                requires_grad=False, batch_size=batch_size)
        finally:
            self.model.load_state_dict(live, strict=False)

    def choice_logprobs_ids(self, ids_list: Sequence[Sequence[int]],
                            n_cands_list: Sequence[int], temperature: float = 1.0,
                            requires_grad: bool = False, batch_size: int = 8
                            ) -> List["torch.Tensor"]:
        """Score decisions from cached token ids instead of re-rendering prompts.

        The rollout loop needs the ids anyway (to persist them), and the update
        needs to rescore the *same* bytes; going through this entry point is what
        guarantees the two are scoring one and the same observation.
        """
        ctx = torch.enable_grad() if requires_grad else torch.no_grad()
        prev_mode = self.model.training
        if requires_grad:
            self.model.train()
        else:
            self.model.eval()
        temp = max(float(temperature), 1e-3)
        out: List["torch.Tensor"] = []
        try:
            with ctx:
                for s in range(0, len(ids_list), batch_size):
                    chunk = [list(map(int, x))[-self.cfg.max_prompt_tokens:]
                             for x in ids_list[s:s + batch_size]]
                    chunk_k = n_cands_list[s:s + batch_size]
                    maxlen = max(len(x) for x in chunk)
                    pad = self.tok.pad_token_id
                    input_ids = torch.full((len(chunk), maxlen), pad, dtype=torch.long)
                    attn = torch.zeros((len(chunk), maxlen), dtype=torch.long)
                    for i, x in enumerate(chunk):
                        input_ids[i, maxlen - len(x):] = torch.tensor(x)
                        attn[i, maxlen - len(x):] = 1
                    input_ids = input_ids.to(self.device)
                    attn = attn.to(self.device)
                    hidden = self.model.model(input_ids=input_ids, attention_mask=attn,
                                              use_cache=False).last_hidden_state
                    for i, n_cand in enumerate(chunk_k):
                        cid = self._choice_tokens(int(n_cand))
                        logits = self.model.lm_head(hidden[i, -1, :]).float()
                        sel = logits[torch.tensor(cid, device=self.device)]
                        out.append(torch.log_softmax(sel / temp, dim=-1))
                    del input_ids, attn, hidden
                    if not requires_grad:
                        torch.cuda.empty_cache()
        finally:
            if prev_mode:
                self.model.train()
        return out

    def choice_logprobs(self, messages_list: Sequence[Sequence[dict]],
                        n_cands_list: Sequence[int], temperature: float = 1.0,
                        requires_grad: bool = False, batch_size: int = 8
                        ) -> List["torch.Tensor"]:
        """``log pi(. | s)`` over exactly the enabled transitions of each decision.

        The prompt is extended with the fixed prefix ``CHOICE: T`` and only the next
        token is scored, so every candidate shares one prefill and the head costs a
        single vocabulary projection per decision.  ``temperature`` divides the logits
        before normalisation; the same value is used when sampling, when updating and
        when the reference is scored, which is what makes the three agree.

        Each returned tensor has one entry per enabled transition and sums to one after
        exponentiation, so it is a genuine distribution over the legal action set.
        """
        ctx = torch.enable_grad() if requires_grad else torch.no_grad()
        prev_mode = self.model.training
        if requires_grad:
            self.model.train()      # activation checkpointing only engages in train mode
        else:
            self.model.eval()
        temp = max(float(temperature), 1e-3)
        out: List[torch.Tensor] = []
        try:
            with ctx:
                for s in range(0, len(messages_list), batch_size):
                    chunk_m = messages_list[s:s + batch_size]
                    chunk_k = n_cands_list[s:s + batch_size]
                    seqs, cands = [], []
                    for m, n_cand in zip(chunk_m, chunk_k):
                        ids = self.tok(self.render(m) + CHOICE_PREFIX,
                                       add_special_tokens=False)["input_ids"]
                        seqs.append(ids[-self.cfg.max_prompt_tokens:])
                        cands.append(self._choice_tokens(int(n_cand)))
                    maxlen = max(len(x) for x in seqs)
                    pad = self.tok.pad_token_id
                    input_ids = torch.full((len(seqs), maxlen), pad, dtype=torch.long)
                    attn = torch.zeros((len(seqs), maxlen), dtype=torch.long)
                    for i, x in enumerate(seqs):
                        input_ids[i, maxlen - len(x):] = torch.tensor(x)
                        attn[i, maxlen - len(x):] = 1
                    input_ids = input_ids.to(self.device)
                    attn = attn.to(self.device)
                    hidden = self.model.model(input_ids=input_ids, attention_mask=attn,
                                              use_cache=False).last_hidden_state
                    for i, cid in enumerate(cands):
                        # Left padding, so the last row position is the last prompt
                        # token for every member of the chunk.
                        logits = self.model.lm_head(hidden[i, -1, :]).float()
                        sel = logits[torch.tensor(cid, device=self.device)]
                        out.append(torch.log_softmax(sel / temp, dim=-1))
                    del input_ids, attn, hidden
                    if not requires_grad:
                        torch.cuda.empty_cache()
        finally:
            if prev_mode:
                self.model.train()
        return out

    @torch.no_grad()
    def sample_choices(self, rng, messages_list: Sequence[Sequence[dict]],
                       n_cands_list: Sequence[int], temperature: float = 1.0
                       ) -> Tuple[List[int], List[float], List["torch.Tensor"]]:
        """Sample one enabled transition per decision and keep its whole distribution.

        The returned log-probability is read off the same tensor the sample came from,
        so it is the behaviour policy's value by construction rather than a re-scored
        approximation of it.  The full per-decision distribution is returned as well:
        the update needs it to evaluate ``pi_old`` at every candidate, and keeping it
        lets the ratio be checked against the sampler instead of assumed equal to it.
        """
        logp = self.choice_logprobs(messages_list, n_cands_list,
                                    temperature=temperature, requires_grad=False)
        idxs, vals, dists = [], [], []
        for lp in logp:
            p = np.asarray(torch.exp(lp).detach().float().cpu().numpy(), dtype=np.float64)
            p = np.clip(p, 0.0, None)
            tot = p.sum()
            p = p / tot if tot > 0 else np.full(len(p), 1.0 / len(p))
            j = int(rng.choice(len(p), p=p))
            idxs.append(j)
            vals.append(float(lp[j]))
            dists.append(lp.detach().float().cpu())
        return idxs, vals, dists

    def reference_choice_logprobs(self, messages_list, n_cands_list,
                                  temperature: float = 1.0,
                                  batch_size: int = 8) -> List["torch.Tensor"]:
        """The same categorical under the frozen reference policy."""
        ref = getattr(self, "_ref_state", None)
        if ref is None:
            set_lora(self.model, False)
            try:
                return self.choice_logprobs(messages_list, n_cands_list,
                                            temperature=temperature,
                                            requires_grad=False,
                                            batch_size=batch_size)
            finally:
                set_lora(self.model, True)
        live = {k: v.detach().clone() for k, v in self.model.state_dict().items()
                if "lora_" in k}
        try:
            self._load_adapter_state(ref)
            return self.choice_logprobs(messages_list, n_cands_list,
                                        temperature=temperature,
                                        requires_grad=False,
                                        batch_size=batch_size)
        finally:
            self._load_adapter_state(live)

    def reference_choice_logprobs_ids(self, ids_list, n_cands_list,
                                      temperature: float = 1.0,
                                      batch_size: int = 8):
        """The frozen reference law over the same cached observations.

        The reference has to be the *same prompt* as the behaviour law, so it goes
        through the same ids; only the adapter differs.  When no snapshot was taken
        the reference is the base model with the adapter switched off.
        """
        ref = getattr(self, "_ref_state", None)
        if ref is None:
            from .lora import set_lora
            set_lora(self.model, False)
            try:
                return self.choice_logprobs_ids(ids_list, n_cands_list,
                                                temperature=temperature,
                                                requires_grad=False,
                                                batch_size=batch_size)
            finally:
                set_lora(self.model, True)
        live = {k: v.detach().clone() for k, v in self.model.state_dict().items()
                if "lora_" in k}
        try:
            self._load_adapter_state(ref)
            return self.choice_logprobs_ids(ids_list, n_cands_list,
                                            temperature=temperature,
                                            requires_grad=False,
                                            batch_size=batch_size)
        finally:
            self._load_adapter_state(live)

    def score(self, messages_list: Sequence[Sequence[dict]],
              answers: Sequence[str], requires_grad: bool = False,
              batch_size: int = 16) -> List[float]:
        """Mean per-token log-probability of each canonical answer.

        Returns one float per (prompt, answer) pair.  The head is applied only to the
        answer positions, so a long prompt costs a forward pass but no vocabulary
        projection.
        """
        ctx = torch.enable_grad() if requires_grad else torch.no_grad()
        prev_mode = self.model.training
        self.model.eval()
        results: List[float] = []
        with ctx:
            for s in range(0, len(messages_list), batch_size):
                chunk_m = messages_list[s:s + batch_size]
                chunk_a = answers[s:s + batch_size]
                prompts = [self.render(m) for m in chunk_m]
                full, n_comp, pids = [], [], []
                for p, a in zip(prompts, chunk_a):
                    pt = self.tok(p, add_special_tokens=False)["input_ids"]
                    at = self.tok(" " + a, add_special_tokens=False)["input_ids"]
                    pt = pt[-self.cfg.max_prompt_tokens:]
                    full.append(pt + at)
                    n_comp.append(len(at))
                    pids.append(pt)
                maxlen = max(len(f) for f in full)
                pad = self.tok.pad_token_id
                input_ids = torch.full((len(full), maxlen), pad, dtype=torch.long)
                attn = torch.zeros((len(full), maxlen), dtype=torch.long)
                for i, f in enumerate(full):
                    input_ids[i, maxlen - len(f):] = torch.tensor(f)
                    attn[i, maxlen - len(f):] = 1
                input_ids = input_ids.to(self.device)
                attn = attn.to(self.device)
                hidden = self.model.model(input_ids=input_ids, attention_mask=attn,
                                          use_cache=False).last_hidden_state
                for i in range(len(full)):
                    nc = n_comp[i]
                    # The causal head maps position p to a distribution over token p+1,
                    # so the hidden states that predict the answer tokens sit one slot
                    # earlier than the tokens themselves.  Taking the tail directly
                    # would score each answer token against its own hidden state and
                    # fit a copy task instead of a next-token task.
                    h = hidden[i, maxlen - nc - 1:maxlen - 1, :]
                    logits = self.model.lm_head(h).float()
                    logp = torch.log_softmax(logits, dim=-1)
                    tgt = input_ids[i, maxlen - nc:]
                    picked = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                    results.append(float(picked.mean().detach()))
                del input_ids, attn, hidden
                if not requires_grad:
                    torch.cuda.empty_cache()
        if prev_mode:
            self.model.train()
        return results

    def score_tensor(self, messages_list: Sequence[Sequence[dict]],
                     answers: Sequence[str], batch_size: int = 2):
        """Same as ``score`` but returns differentiable scalars (for the loss)."""
        chunks = []
        self.model.train()          # required for activation checkpointing to apply
        for s in range(0, len(messages_list), batch_size):
            chunk_m = messages_list[s:s + batch_size]
            chunk_a = answers[s:s + batch_size]
            prompts = [self.render(m) for m in chunk_m]
            full, n_comp = [], []
            for p, a in zip(prompts, chunk_a):
                pt = self.tok(p, add_special_tokens=False)["input_ids"][-self.cfg.max_prompt_tokens:]
                at = self.tok(" " + a, add_special_tokens=False)["input_ids"]
                full.append(pt + at)
                n_comp.append(len(at))
            maxlen = max(len(f) for f in full)
            pad = self.tok.pad_token_id
            input_ids = torch.full((len(full), maxlen), pad, dtype=torch.long)
            attn = torch.zeros((len(full), maxlen), dtype=torch.long)
            for i, f in enumerate(full):
                input_ids[i, maxlen - len(f):] = torch.tensor(f)
                attn[i, maxlen - len(f):] = 1
            input_ids = input_ids.to(self.device)
            attn = attn.to(self.device)
            hidden = self.model.model(input_ids=input_ids, attention_mask=attn,
                                      use_cache=False).last_hidden_state
            per = []
            for i in range(len(full)):
                nc = n_comp[i]
                # Same one-slot shift as in ``score``: the hidden state at p predicts
                # the token at p+1.
                logits = self.model.lm_head(hidden[i, maxlen - nc - 1:maxlen - 1, :]).float()
                logp = torch.log_softmax(logits, dim=-1)
                tgt = input_ids[i, maxlen - nc:]
                picked = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                per.append(picked.mean())
            chunks.append(torch.stack(per))
        return torch.cat(chunks) if chunks else torch.zeros(0, device=self.device)
    # ------------------------------------------------------------------ training
    def _snapshot_adapter(self, target: str) -> Dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()
                if "lora_" in k and target in k}

    def snapshot_reference(self) -> None:
        """Freeze the current adapter as the KL reference.

        The reference has to be the *post-SFT* policy, not the base model.  Using the
        base model would penalise exactly the adaptation SFT just produced: after SFT
        the reference log-probability is far below the current one, and the KL term
        then fights the improvement instead of anchoring against drift.
        """
        self._ref_state = {k: v.detach().clone() for k, v in
                           self.model.state_dict().items() if "lora_" in k}

    def snapshot_improvement_reference(self) -> None:
        """Freeze the adapter that just produced a record as the KL reference.

        A KL against the post-SFT weights is a constraint toward the policy that writes
        a median 3745-makespan order; it cannot make the run better, it can only slow it
        down.  Anchoring to the last policy that actually shortened the schedule is the
        only version of this term that has a direction worth defending, and it still
        keeps the usual trust-region guarantee: the live policy may not drift far from
        the last known-good one.
        """
        self._ref_improve = {k: v.detach().clone() for k, v in
                             self.model.state_dict().items() if "lora_" in k}
        self.reference_source = "record"

    def _kl_reference(self) -> Optional[Dict[str, torch.Tensor]]:
        """The frozen weights the KL term measures against."""
        if getattr(self, "reference_source", "sft") == "record" \
                and getattr(self, "_ref_improve", None) is not None:
            return self._ref_improve
        return getattr(self, "_ref_state", None)

    def _load_adapter_state(self, state: Dict[str, torch.Tensor]) -> None:
        sd = self.model.state_dict()
        for k, v in state.items():
            sd[k].copy_(v)

    def reference_logprobs(self, messages_list, answers, batch_size: int = 16):
        """Log-probs under the frozen reference policy (the SFT checkpoint if set)."""
        ref = getattr(self, "_ref_state", None)
        if ref is None:
            # No SFT snapshot: fall back to the pre-training model, which switching
            # the adapters off reproduces exactly.
            set_lora(self.model, False)
            try:
                return self.score(messages_list, answers, requires_grad=False,
                                  batch_size=batch_size)
            finally:
                set_lora(self.model, True)
        live = {k: v.detach().clone() for k, v in self.model.state_dict().items()
                if "lora_" in k}
        try:
            self._load_adapter_state(ref)
            return self.score(messages_list, answers, requires_grad=False,
                              batch_size=batch_size)
        finally:
            self._load_adapter_state(live)

    def choice_sft_step(self, messages_list, n_cands_list, target_idx, weights=None,
                        temperature: float = 1.0, batch_size: int = 2) -> Dict[str, float]:
        """One imitation step on the same categorical the sampler uses.

        The target is the cross-entropy over the enabled set, not the likelihood of an
        answer string.  Training on the string and then sampling from the categorical
        would leave SFT and RL optimising two different functions of the same model, so
        the policy that GRPO starts from would not be the policy the demonstrations
        describe.
        """
        n = len(messages_list)
        if n == 0:
            return {}
        w_all = (torch.tensor(weights, dtype=torch.float32, device=self.device)
                 if weights is not None else torch.ones(n, device=self.device))
        self.opt.zero_grad(set_to_none=True)
        total, total_lp, chunks = 0.0, 0.0, 0
        for s in range(0, n, batch_size):
            lp = self.choice_logprobs(messages_list[s:s + batch_size],
                                      n_cands_list[s:s + batch_size],
                                      temperature=temperature, requires_grad=True,
                                      batch_size=batch_size)
            tgt = target_idx[s:s + batch_size]
            per = torch.stack([lp[i][int(tgt[i])] for i in range(len(lp))])
            w = w_all[s:s + batch_size]
            loss = -(w * per).sum() / w.sum().clamp(min=1e-6)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            total += float(loss.detach())
            total_lp += float(per.mean().detach())
            chunks += 1
        gn = nn.utils.clip_grad_norm_([p for p in self.model.parameters()
                                       if p.requires_grad], 1.0)
        self.opt.step()
        if not chunks:
            return {}
        return {"sft_loss": total / chunks, "grad_norm": float(gn),
                "mean_logprob": total_lp / chunks}

    def choice_grpo_step(self, messages_list, n_cands_list, target_idx, advantages,
                         logp_old, logp_ref, temperature: float = 1.0,
                         clip: float = 0.2, kl_coef: float = 0.02,
                         batch_size: int = 2, masks=None,
                         behaviour=None) -> Dict[str, float]:
        """One GRPO update with the ratio and the KL taken over the enabled set.

        ``behaviour`` carries, per decision, the evidence weights and the
        exploration share that produced ``logp_old``.  A proposal slot's law is
        that chain applied to the model's log-probs, not the model's softmax; if
        the new side is left as a raw softmax the importance ratio is not one
        even at identical weights, and the gradient leans towards whatever the
        prior prefers.  ``None`` entries are ordinary action decisions.

        ``logp_old`` holds the full behaviour distribution of each decision (not just
        the chosen entry), which is what makes the ratio ``pi_new(a)/pi_old(a)`` a
        genuine importance weight.  The KL is the exact divergence between the
        reference and the current categorical over the same candidates, so it needs no
        sampling estimate and cannot be dominated by one lucky draw.

        The KL covers the mass the two distributions place on the enabled transitions.
        It does not penalise mass the model would place on a transition that is not
        enabled: that mass is unreachable by construction, because the prompt fixes the
        candidate list and the answer is a single token from it.
        ``masks`` carries, per decision, the candidate indices that were still
        available when that decision was made; the proposal slot draws rows without
        replacement, so its behaviour law is the table distribution renormalised over
        the rows not yet spent.  When a mask is given, the new, old and reference
        categoricals are all restricted to it and renormalised, and ``target_idx`` is
        read as the position of the chosen row inside the mask.  With ``masks=None``
        the decision is the plain one over the whole enabled set.        """
        n = len(messages_list)
        if n == 0:
            return {"skipped": 1.0}
        adv_all = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        old_all = [t.detach().float().to(self.device) for t in logp_old]
        ref_all = [t.detach().float().to(self.device) for t in logp_ref]

        self.opt.zero_grad(set_to_none=True)
        agg = {"pg_loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "entropy": 0.0}
        chunks = 0
        n_chunks = max(1, (n + batch_size - 1) // batch_size)
        for s in range(0, n, batch_size):
            lp = self.choice_logprobs(messages_list[s:s + batch_size],
                                      n_cands_list[s:s + batch_size],
                                      temperature=temperature, requires_grad=True,
                                      batch_size=batch_size)
            pgs, kls, clips, ents = [], [], [], []
            for i in range(len(lp)):
                j = int(target_idx[s + i])
                new_d = lp[i]
                old_d = old_all[s + i]
                ref_d = ref_all[s + i]
                beh = behaviour[s + i] if behaviour is not None else None
                if beh:
                    from rss.replay.dist import behaviour_logp_t
                    new_d = behaviour_logp_t(new_d, beh.get("prior"),
                                             float(beh.get("eps", 0.0)))
                    ref_d = behaviour_logp_t(ref_d, beh.get("prior"),
                                             float(beh.get("eps", 0.0)))
                sel = masks[s + i] if masks is not None else None
                if sel is not None:
                    idx = torch.as_tensor(list(sel), device=self.device,
                                          dtype=torch.long)
                    new_d = torch.log_softmax(new_d.index_select(0, idx), dim=-1)
                    old_d = torch.log_softmax(old_d.index_select(0, idx), dim=-1)
                    ref_d = torch.log_softmax(ref_d.index_select(0, idx), dim=-1)
                ratio = torch.exp(new_d[j] - old_d[j])
                a = adv_all[s + i]
                pgs.append(-torch.min(ratio * a,
                                      torch.clamp(ratio, 1 - clip, 1 + clip) * a))
                kls.append((torch.exp(ref_d) * (ref_d - new_d)).sum())
                clips.append(((ratio - 1).abs() > clip).float())
                ents.append(-(torch.exp(new_d) * new_d).sum())
            pg = torch.stack(pgs).mean()
            kl = torch.stack(kls).mean()
            loss = pg + kl_coef * kl
            if not torch.isfinite(loss):
                continue
            (loss / n_chunks).backward()
            with torch.no_grad():
                agg["pg_loss"] += float(pg.detach())
                agg["kl"] += float(kl.detach())
                agg["clip_frac"] += float(torch.stack(clips).mean())
                agg["entropy"] += float(torch.stack(ents).mean())
            chunks += 1
        gn = nn.utils.clip_grad_norm_([p for p in self.model.parameters()
                                       if p.requires_grad], 1.0)
        self.opt.step()
        if not chunks:
            return {"skipped": 1.0}
        out = {k: v / chunks for k, v in agg.items()}
        out["grad_norm"] = float(gn)
        return out

    def sft_step(self, messages_list, answers, weights=None,
                 batch_size: int = 2) -> Dict[str, float]:
        """One gradient step, accumulated chunk by chunk.

        The backward pass is done per chunk rather than on one concatenated tensor:
        a group of four trajectories already spans about a hundred decisions, and a
        single graph over all of them holds activations for every one of them at once,
        which does not fit.
        """
        n = len(messages_list)
        if n == 0:
            return {}
        w_all = (torch.tensor(weights, dtype=torch.float32, device=self.device)
                 if weights is not None else torch.ones(n, device=self.device))
        self.opt.zero_grad(set_to_none=True)
        total_loss, total_lp, chunks = 0.0, 0.0, 0
        for s in range(0, n, batch_size):
            lp = self.score_tensor(messages_list[s:s + batch_size],
                                  answers[s:s + batch_size], batch_size=batch_size)
            w = w_all[s:s + batch_size]
            loss = -(w * lp).sum() / w.sum().clamp(min=1e-6)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            total_loss += float(loss.detach())
            total_lp += float(lp.mean().detach())
            chunks += 1
        gn = nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0)
        self.opt.step()
        if not chunks:
            return {}
        return {"sft_loss": total_loss / chunks, "grad_norm": float(gn),
                "mean_logprob": total_lp / chunks}

    def grpo_step(self, messages_list, answers, advantages, logp_old, logp_ref,
                  clip: float = 0.2, kl_coef: float = 0.02, batch_size: int = 2):
        """One GRPO update over step-level decisions grouped by trajectory.

        ``messages_list`` / ``answers`` are flattened over (trajectory, decision).
        ``advantages`` is one value per trajectory, broadcast to its decisions, and
        ``logp_old`` / ``logp_ref`` are the per-decision log-probs from the sampling
        policy and the frozen reference.
        """
        n = len(messages_list)
        if n == 0:
            return {"skipped": 1.0}
        adv_all = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        old_all = torch.tensor(logp_old, dtype=torch.float32, device=self.device)
        ref_all = torch.tensor(logp_ref, dtype=torch.float32, device=self.device)

        self.opt.zero_grad(set_to_none=True)
        agg = {"pg_loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "entropy_proxy": 0.0}
        chunks = 0
        for s in range(0, n, batch_size):
            sl = slice(s, s + batch_size)
            new = self.score_tensor(messages_list[sl], answers[sl], batch_size=batch_size)
            ratio = torch.exp(new - old_all[sl])
            a = adv_all[sl]
            pg = -torch.min(ratio * a,
                            torch.clamp(ratio, 1 - clip, 1 + clip) * a).mean()
            d = ref_all[sl] - new
            kl = (torch.exp(d) - d - 1.0).mean()
            loss = pg + kl_coef * kl
            if not torch.isfinite(loss):
                continue
            # Scale so that the accumulated gradient matches the mean over all chunks.
            (loss / max(1, (n + batch_size - 1) // batch_size)).backward()
            with torch.no_grad():
                agg["pg_loss"] += float(pg.detach())
                agg["kl"] += float(kl.detach())
                agg["clip_frac"] += float(((ratio - 1).abs() > clip).float().mean())
                agg["entropy_proxy"] += float(new.mean().detach())
            chunks += 1
        gn = nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0)
        self.opt.step()
        if not chunks:
            return {"skipped": 1.0}
        out = {k: v / chunks for k, v in agg.items()}
        out["grad_norm"] = float(gn)
        return out

    # --------------------------------------------------------------- persistence
    def save(self, path: str, extra: Optional[dict] = None) -> None:
        blob = {"cfg": self.cfg.__dict__,
                "state": {k: v.detach().cpu() for k, v in self.model.state_dict().items()
                          if "lora_" in k},
                "extra": extra or {}}
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(blob, path)

    def load(self, path: str) -> None:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        missing, unexpected = self.model.load_state_dict(blob["state"], strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected keys in adapter: {unexpected[:4]}")
        self._refresh_trainable()
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
                                     lr=self.cfg.lr, betas=(0.9, 0.99), weight_decay=0.0)


# ------------------------------------------------------- whole-schedule proposals
# A whole-schedule proposal is the entire event sequence of an instance: H tokens, one per
# firing, each naming a transition by a *stable* id->token map.  This is a different
# protocol from the action head, where the label denotes "the i-th enabled transition" and
# therefore means something different at every step.  The two must not be mixed: a schedule
# token that is interpreted as a position-dependent action label would be silently wrong.
SCHEDULE_PREFIX = " PLAN:"
SCHEDULE_PROTOCOL = "plan-v1"


class _GrammarMask:
    """Logits processor that keeps only the transitions the job flow still allows.

    The mask is recomputed from the plan prefix that has already been emitted, by replaying
    the same grammar the scorer will replay later.  Recomputing (rather than carrying hidden
    state) is what keeps sampling and scoring on one definition: both call the caller's
    ``allowed(prefix)``.
    """

    def __init__(self, label_ids, reverse, prompt_lens, allowed, n_steps,
                 stop_label=None):
        self.label_ids = list(label_ids)
        self.reverse = dict(reverse)
        self.prompt_lens = list(prompt_lens)
        self.allowed = allowed
        self.n_steps = int(n_steps)
        #: Label index meaning "the schedule is finished".  With it set, an empty
        #: grammar closes the schedule instead of reopening every label, which is what
        #: made the model write dead tokens after the job flow had already completed.
        self.stop_label = (None if stop_label is None else int(stop_label))

    def __call__(self, input_ids, scores):
        import torch

        masked = torch.full_like(scores, float("-inf"))
        for row in range(input_ids.shape[0]):
            plen = self.prompt_lens[row]
            prefix = [int(self.reverse[int(t)]) for t in input_ids[row, plen:].tolist()
                      if int(t) in self.reverse]
            # Two slots in the same stage can legitimately see different candidate sets
            # (their routes reached different states), so the mask is looked up per row
            # when the caller supplies one callable per prompt.
            fn = self.allowed[row] if isinstance(self.allowed, (list, tuple)) else self.allowed
            keep = fn(prefix)
            if not keep:
                keep = ([self.stop_label] if self.stop_label is not None
                        else list(range(len(self.label_ids))))
            idx = torch.tensor([self.label_ids[k] for k in keep], device=scores.device)
            masked[row, idx] = scores[row, idx]
        return masked


class StepScheduleMixin:
    """Methods added to :class:`StepLoRAPolicy` for whole-schedule proposals."""

    def schedule_labels(self, n_trans: int) -> List[int]:
        """Token id of each transition's label, asserted to be exactly one token."""
        if n_trans > len(CHOICE_LABELS):
            raise ValueError(f"{n_trans} transitions exceeds {len(CHOICE_LABELS)} labels")
        pre = self.tok(SCHEDULE_PREFIX, add_special_tokens=False)["input_ids"]
        out = []
        for i in range(int(n_trans)):
            ids = self.tok(SCHEDULE_PREFIX + " " + choice_label(i),
                           add_special_tokens=False)["input_ids"]
            if ids[:len(pre)] != pre or len(ids) != len(pre) + 1:
                raise ValueError(f"transition {i} label is not one token after "
                                 f"{SCHEDULE_PREFIX!r}")
            out.append(int(ids[-1]))
        if len(set(out)) != len(out):
            raise ValueError("schedule labels are not distinct tokens")
        return out

    def encode_schedule_prompt(self, messages: Sequence[dict]) -> List[int]:
        ids = self.tok(self.render(messages) + SCHEDULE_PREFIX,
                       add_special_tokens=False)["input_ids"]
        return [int(x) for x in ids[-self.cfg.max_prompt_tokens:]]

    @torch.no_grad()
    def choice_distribution(self, prompt_ids: Sequence[int], allowed: Sequence[int],
                            n_trans: int, temperature: float = 0.9,
                            label_ids: Optional[Sequence[int]] = None) -> List[float]:
        """Probability of each candidate label after one forward pass.

        ``allowed`` holds candidate indices; the return value is aligned with that order.
        This is the model prior ``P_r(h)`` over the intention menu, taken from the same
        masked softmax that sampling uses, so the recorded probability and the recorded
        choice are two views of one distribution rather than two separate estimates.
        """
        label_ids = list(label_ids or self.schedule_labels(n_trans))
        opts = [int(x) for x in allowed]
        if not opts:
            return []
        temp = max(float(temperature), 1e-3)
        self.model.eval()
        ids = [int(x) for x in list(prompt_ids)[-self.cfg.max_prompt_tokens:]]
        input_ids = torch.tensor([ids], device=self.device)
        attn = torch.ones_like(input_ids)
        hidden = self.model.model(input_ids=input_ids, attention_mask=attn,
                                  use_cache=False).last_hidden_state
        logits = self.model.lm_head(hidden[0, -1, :]).float() / temp
        idx = torch.tensor([label_ids[i] for i in opts], device=self.device)
        return [float(x) for x in torch.softmax(logits[idx], dim=-1).tolist()]

    @torch.no_grad()
    def sample_schedule_batch(self, prompt_ids_list: Sequence[Sequence[int]],
                              allowed, n_steps: int, n_trans: int,
                              temperature: float = 0.9,
                              label_ids: Optional[Sequence[int]] = None,
                              batch_size: int = 16,
                              stop_label: Optional[int] = None, *, capture_choice: bool = False,
                              capture_steps: bool = False
                              ) -> List[Dict[str, object]]:
        """Draw one complete schedule per prompt under the grammar mask.

        ``allowed(prefix)`` takes the transition ids already emitted and returns the ones
        that may follow.  Decoding is left to ``generate`` so that KV handling stays in one
        place. RSS re-scores the executed prefix with the same grammar. GRPO
        requests the actual masked sampling scores for its per-action ratios.
        """
        if capture_choice and n_steps != 1:
            raise ValueError("menu likelihood capture requires a single choice")
        self.model.eval()
        label_ids = list(label_ids or self.schedule_labels(n_trans))
        reverse = {tid: i for i, tid in enumerate(label_ids)}
        temp = max(float(temperature), 1e-3)
        prompts = [list(map(int, x)) for x in prompt_ids_list]
        if not prompts:
            return []
        # Chunking bounds the attention memory: these prompts are long and each row then
        # decodes ``n_steps`` tokens, so a batch of a hundred is not free even though the
        # model is small.
        if len(prompts) > int(batch_size):
            out: List[Dict[str, object]] = []
            per_row = isinstance(allowed, (list, tuple))
            for s0 in range(0, len(prompts), int(batch_size)):
                chunk = (list(allowed[s0:s0 + int(batch_size)]) if per_row else allowed)
                out.extend(self.sample_schedule_batch(
                    prompts[s0:s0 + int(batch_size)], chunk, n_steps, n_trans,
                    temperature=temperature, label_ids=label_ids,
                    batch_size=batch_size, stop_label=stop_label, capture_choice=capture_choice,
                    capture_steps=capture_steps))
            return out
        maxlen = max(len(x) for x in prompts)
        pad = self.tok.pad_token_id
        input_ids = torch.full((len(prompts), maxlen), pad, dtype=torch.long)
        attn = torch.zeros((len(prompts), maxlen), dtype=torch.long)
        for i, x in enumerate(prompts):
            input_ids[i, maxlen - len(x):] = torch.tensor(x)
            attn[i, maxlen - len(x):] = 1
        prev_cache = self.model.config.use_cache
        self.model.config.use_cache = True
        try:
            enc = self.model.generate(
                input_ids=input_ids.to(self.device),
                attention_mask=attn.to(self.device),
                max_new_tokens=int(n_steps),
                do_sample=True, temperature=temp, top_p=1.0, top_k=0,
                pad_token_id=pad, use_cache=True,
                logits_processor=[_GrammarMask(
                    label_ids, reverse, [maxlen] * len(prompts), allowed, n_steps,
                    stop_label=stop_label)],
                return_dict_in_generate=True, output_scores=capture_choice or capture_steps)
            seqs = enc.sequences[:, maxlen:]
            if capture_steps:
                # The actual masked and temperature-scaled generation scores,
                # before any update. Transfer only the chosen entries to CPU.
                picked = torch.stack([
                    torch.log_softmax(scores.float(), dim=-1).gather(1, seqs[:, k:k+1]).squeeze(1)
                    for k, scores in enumerate(enc.scores)], dim=1).tolist()
        finally:
            self.model.config.use_cache = prev_cache
        out: List[Dict[str, object]] = []
        for i in range(len(prompts)):
            label_seq = [int(t) for t in seqs[i].tolist()]
            trans = [int(reverse[t]) if t in reverse else -1 for t in label_seq]
            stopped = False
            if stop_label is not None:
                stop_at = next((k for k, t in enumerate(trans)
                                if t == int(stop_label)), len(trans))
                stopped = stop_at < len(label_seq)
                label_seq, trans = label_seq[:stop_at], trans[:stop_at]
            out.append({"prompt_ids": prompts[i], "label_ids": label_seq,
                        "plan": trans, "temperature": temp,
                        "valid_len": len(trans), "stopped": stopped,
                        "protocol": SCHEDULE_PROTOCOL})
            if capture_steps:
                out[-1]["behaviour_logps"] = picked[i][:len(label_seq)]
            if capture_choice:
                scores = torch.log_softmax(enc.scores[0][i].float(), dim=-1)
                out[-1]["choice_logq"] = float(scores[label_seq[0]])
        return out

    def reference_schedule_tokens(self, prompt_ids_list, label_lists, allowed, n_trans,
                                  temperature: float = 0.9, batch_size: int = 8,
                                  label_ids=None, return_tokens: bool = False):
        """Plan log-probabilities under the frozen reference adapter.

        The KL anchor has to be the post-SFT policy, so this swaps in the adapter that
        ``snapshot_reference`` froze, scores without gradients and restores the live weights.
        It returns one scalar per plan (the total), or the per-token vector when
        ``return_tokens`` is set -- the caller needs the latter to apply a token mask
        without paying for a second forward pass.
        """
        import torch as _torch

        def _score():
            out = self.score_schedule_tokens(
                prompt_ids_list, label_lists, allowed, n_trans, temperature=temperature,
                requires_grad=False, batch_size=batch_size, label_ids=label_ids,
                return_tokens=return_tokens)
            if return_tokens:
                return out
            return [float(x.sum()) for x in out]

        ref = self._kl_reference()
        if ref is None:
            # No snapshot at all: the base model is the reference, reached by switching
            # LoRA off, and that fact is reported rather than silently scoring zero.
            set_lora(self.model, False)
            try:
                return _score()
            finally:
                set_lora(self.model, True)
        live = {k: v.detach().clone() for k, v in self.model.state_dict().items()
                if "lora_" in k}
        try:
            self._load_adapter_state(ref)
            return _score()
        finally:
            self._load_adapter_state(live)

    def score_schedule_tokens(self, prompt_ids_list: Sequence[Sequence[int]],
                              label_lists: Sequence[Sequence[int]],
                              allowed, n_trans: int,
                              temperature: float = 0.9,
                              requires_grad: bool = False,
                              batch_size: int = 8,
                              label_ids: Optional[Sequence[int]] = None,
                              return_tokens: bool = False):
        """Teacher-forced log-probability of each plan token under the same mask.

        Returns one tensor per plan, of length ``len(plan)``, differentiable when asked.  The
        mask at position ``k`` is computed from the plan prefix of length ``k``, so the
        distribution that produced token ``k`` and the distribution being differentiated are
        the same object -- provided the plan ids are the ones that were sampled.

        With ``return_tokens`` the per-token vector is returned instead of its sum, so a
        caller can weight tokens (zeroing the prefix a suffix reproduces) while still
        auditing the unmasked total from one forward pass.
        """
        label_ids = list(label_ids or self.schedule_labels(n_trans))
        reverse = {tid: i for i, tid in enumerate(label_ids)}
        temp = max(float(temperature), 1e-3)
        ctx = torch.enable_grad() if requires_grad else torch.no_grad()
        prev_mode = self.model.training
        if requires_grad:
            self.model.train()
        else:
            self.model.eval()
        out: List["torch.Tensor"] = []
        try:
            with ctx:
                for s0 in range(0, len(prompt_ids_list), max(1, batch_size)):
                    ps = [list(map(int, x)) for x in prompt_ids_list[s0:s0 + batch_size]]
                    ls = [list(map(int, x)) for x in label_lists[s0:s0 + batch_size]]
                    rows, labels = [], []
                    for p, l in zip(ps, ls):
                        rows.append((p + l)[-(self.cfg.max_prompt_tokens + len(l)):])
                        labels.append(l)
                    maxlen = max(len(x) for x in rows)
                    pad = self.tok.pad_token_id
                    input_ids = torch.full((len(rows), maxlen), pad, dtype=torch.long)
                    attn = torch.zeros((len(rows), maxlen), dtype=torch.long)
                    for i, x in enumerate(rows):
                        input_ids[i, maxlen - len(x):] = torch.tensor(x)
                        attn[i, maxlen - len(x):] = 1
                    hidden = self.model.model(
                        input_ids=input_ids.to(self.device),
                        attention_mask=attn.to(self.device),
                        use_cache=False).last_hidden_state
                    for i, lab in enumerate(labels):
                        k = len(lab)
                        pos = torch.arange(maxlen - k - 1, maxlen - 1,
                                           device=self.device)
                        logits = self.model.lm_head(hidden[i, pos, :]).float() / temp
                        prefix: List[int] = []
                        pieces = []
                        for j, tok in enumerate(lab):
                            keep = allowed(prefix)
                            if not keep:
                                keep = list(range(len(label_ids)))
                            idx = torch.tensor([label_ids[c] for c in keep],
                                               device=self.device)
                            sub = logits[j, idx]
                            lp = torch.log_softmax(sub, dim=-1)
                            where = idx.tolist().index(int(tok)) if int(tok) in idx.tolist() else None
                            if where is None:
                                raise ValueError(
                                    "plan token outside the grammar mask; the plan and the "
                                    "mask disagree")
                            pieces.append(lp[where])
                            prefix.append(int(reverse[int(tok)]))
                        out.append(torch.stack(pieces) if return_tokens
                                   else torch.stack(pieces).sum())
                    del input_ids, attn, hidden
                    if not requires_grad:
                        torch.cuda.empty_cache()
        finally:
            if prev_mode:
                self.model.train()
        return out


    @torch.no_grad()
    def masked_distributions(self, prompt_ids_list: Sequence[Sequence[int]],
                             label_lists: Sequence[Sequence[int]],
                             allowed, n_trans: int, temperature: float = 0.9,
                             batch_size: int = 8,
                             label_ids: Optional[Sequence[int]] = None):
        """The full masked next-token distribution at every step of every plan.

        The post-step acceptance check needs ``KL(p_old || p_new)`` at each step, which
        cannot be recovered from the log-probability of the sampled token alone: a step can
        keep that token's probability while moving mass elsewhere.  Each entry is
        ``(support, logprobs)`` on CPU in float32, where ``support`` is the list of candidate
        indices the mask allowed and ``logprobs`` the log-softmax over exactly those.

        The tensors are small (plans x steps x |support| floats), so the caller can hold the
        pre-step distributions across the optimiser step and compare afterwards.
        """
        label_ids = list(label_ids or self.schedule_labels(n_trans))
        reverse = {tid: i for i, tid in enumerate(label_ids)}
        temp = max(float(temperature), 1e-3)
        prev_mode = self.model.training
        self.model.eval()
        out = []
        try:
            for s0 in range(0, len(prompt_ids_list), max(1, batch_size)):
                ps = [list(map(int, x)) for x in prompt_ids_list[s0:s0 + batch_size]]
                ls = [list(map(int, x)) for x in label_lists[s0:s0 + batch_size]]
                rows, labels = [], []
                for p, l in zip(ps, ls):
                    rows.append((p + l)[-(self.cfg.max_prompt_tokens + len(l)):])
                    labels.append(l)
                maxlen = max(len(x) for x in rows)
                pad = self.tok.pad_token_id
                input_ids = torch.full((len(rows), maxlen), pad, dtype=torch.long)
                attn = torch.zeros((len(rows), maxlen), dtype=torch.long)
                for i, x in enumerate(rows):
                    input_ids[i, maxlen - len(x):] = torch.tensor(x)
                    attn[i, maxlen - len(x):] = 1
                hidden = self.model.model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=attn.to(self.device),
                    use_cache=False).last_hidden_state
                for i, lab in enumerate(labels):
                    k = len(lab)
                    pos = torch.arange(maxlen - k - 1, maxlen - 1, device=self.device)
                    logits = self.model.lm_head(hidden[i, pos, :]).float() / temp
                    prefix: List[int] = []
                    steps = []
                    for j, tok in enumerate(lab):
                        keep = [int(c) for c in allowed(prefix)]
                        if not keep:
                            keep = list(range(len(label_ids)))
                        idx = torch.tensor([label_ids[c] for c in keep],
                                           device=self.device)
                        lp = torch.log_softmax(logits[j, idx], dim=-1)
                        steps.append((keep, lp.detach().to("cpu", torch.float32)))
                        if int(tok) not in reverse:
                            break
                        prefix.append(int(reverse[int(tok)]))
                    out.append(steps)
                del input_ids, attn, hidden
            torch.cuda.empty_cache()
        finally:
            if prev_mode:
                self.model.train()
        return out


# Bind the proposal protocol onto the policy.  They are written as a mixin body only so
# that the whole-schedule protocol stays in one block of this file instead of being
# interleaved with the action head it must not be confused with.
for _name in ("schedule_labels", "encode_schedule_prompt", "sample_schedule_batch",
              "score_schedule_tokens", "reference_schedule_tokens",
              "choice_distribution", "masked_distributions"):
    setattr(StepLoRAPolicy, _name, getattr(StepScheduleMixin, _name))
del _name
