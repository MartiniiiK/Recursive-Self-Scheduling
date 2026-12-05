"""Batched LLM access for the proposal operators.

The two operators are step-level: at each decision point the Agent is shown the
state, the feasible set and the retrieved library knowledge, and picks one
transition.  Because different episodes are independent, prompts from many
episodes in flight are submitted in a single ``generate`` call, which keeps the
GPU busy instead of paying one round trip per decision.

Nothing here decides anything.  Legality is enforced by the caller testing
membership in the recorded feasible set; this module only turns messages into
text.
"""

from __future__ import annotations

import os
import re
import time
from typing import Dict, List, Optional, Sequence

DEFAULT_MODEL = "/home/kyle/models/Qwen3-4B-Instruct-2507"


def _strip_thinking(text: str) -> str:
    return re.sub(r"<think.*?</think\s*>", "", text, flags=re.S | re.I).strip()


class QwenBatch:
    """Offline vLLM engine with a chat-template helper."""

    def __init__(self, model_path: str = DEFAULT_MODEL, dtype: str = "bfloat16",
                 gpu_memory_utilization: float = 0.85, max_model_len: int = 8192,
                 seed: int = 0):
        # The simulator imports CUDA before this class is constructed, so vLLM's
        # engine core must not be forked: a forked child cannot re-initialise CUDA.
        # Spawn is the only start method that works here, and it has to be set
        # before vLLM reads it.
        os.environ.setdefault("VLLM_USE_V1", "1")
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        import multiprocessing as mp
        if mp.get_start_method(allow_none=True) != "spawn":
            mp.set_start_method("spawn", force=True)
        from vllm import LLM
        self.model_path = model_path
        self.llm = LLM(model=model_path, dtype=dtype,
                       gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=max_model_len,
                       disable_log_stats=True)
        self.tokenizer = self.llm.get_tokenizer()
        self.calls = 0
        self.prompts_seen = 0
        self.tokens_out = 0

    def render(self, messages: Sequence[dict]) -> str:
        kwargs = dict(tokenize=False, add_generation_prompt=True)
        if "enable_thinking" in getattr(self.tokenizer, "chat_template", "") or True:
            try:
                return self.tokenizer.apply_chat_template(
                    list(messages), enable_thinking=False, **kwargs)
            except TypeError:
                pass
        return self.tokenizer.apply_chat_template(list(messages), **kwargs)

    def generate(self, messages: Sequence[Sequence[dict]], temperature: float = 0.8,
                 top_p: float = 0.95, max_tokens: int = 32,
                 stop: Optional[Sequence[str]] = None) -> List[str]:
        from vllm import SamplingParams
        prompts = [self.render(m) for m in messages]
        # ``seed`` must stay unset.  Pinning it on the engine makes every request
        # with the same prompt return the same sample, so the Agent would never
        # explore and every proposal would be a copy of the first one.
        sp = SamplingParams(temperature=temperature, top_p=top_p,
                            max_tokens=max_tokens, stop=list(stop or []))
        t0 = time.time()
        outs = self.llm.generate(prompts, sp)
        self.calls += 1
        self.prompts_seen += len(prompts)
        self.tokens_out += sum(len(o.outputs[0].token_ids) for o in outs)
        self.last_seconds = time.time() - t0
        return [_strip_thinking(o.outputs[0].text) for o in outs]

    def stats(self) -> dict:
        return {"llm_calls": self.calls, "prompts": self.prompts_seen,
                "tokens_out": self.tokens_out}
