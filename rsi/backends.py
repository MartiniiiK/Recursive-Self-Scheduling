"""Chat backends for the proposer.

The old code was hard-wired to a local DeepSeek-R1 build: it assumed a specific
directory layout and a reasoning-model output style.  None of the recent RSI papers do
that -- they use ordinary instruct / flash models (Qwen3-4B, Qwen3.8-27B,
DeepSeek-V4-Flash, GLM-5.2, ...).  So the backend is now pluggable and model-agnostic.

Two implementations:

* ``HFBackend``     -- any local HF causal LM with a chat template (recommended: a Qwen3
                       instruct model; thinking mode is disabled because we want strict
                       JSON, not chain-of-thought).
* ``OpenAICompat``  -- any /chat/completions endpoint.

Selection order in ``from_env``:
    RSI_LLM_PATH  -> HF local
    RSI_LLM_BASE_URL + RSI_LLM_MODEL + RSI_LLM_API_KEY -> OpenAI compatible
    otherwise     -> None (caller falls back to the deterministic proposer)
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from typing import Dict, List, Optional, Protocol


class ChatBackend(Protocol):
    name: str

    def chat(self, messages: List[Dict[str, str]], max_new_tokens: int = 768,
             temperature: float = 0.8, json_only: bool = True) -> str: ...


_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.S | re.I)


def strip_thinking(text: str) -> str:
    """Qwen3 / DeepSeek-R1 style models wrap reasoning in  thinking blocks; we drop it."""
    return _THINK_RE.sub("", text or "").strip()


class HFBackend:
    """Local transformers backend."""

    def __init__(self, model_path: str, device: Optional[str] = None, name: Optional[str] = None):
        self.model_path = model_path
        # "cpu" keeps the model off a GPU that is busy with training jobs; the loop is
        # latency-tolerant (one call per round) so CPU inference is a legitimate choice
        self.device = device or os.environ.get("RSI_LLM_DEVICE") or None
        self.name = name or f"hf:{os.path.basename(model_path.rstrip('/'))}"
        self._tok = None
        self._model = None
        self.calls = 0

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        want_cpu = str(self.device).lower() in ("cpu", "none") and self.device is not None
        use_cuda = torch.cuda.is_available() and not want_cpu
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype=torch.float16 if use_cuda else torch.float32,
            device_map="auto" if use_cuda else "cpu",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        self._model.eval()
        if not use_cuda:
            self.name += ":cpu"

    def _prompt(self, messages: List[Dict[str, str]]) -> str:
        tmpl = getattr(self._tok, "chat_template", None)
        if not tmpl:
            return "\n\n".join(m["content"] for m in messages)
        for kwargs in ({"enable_thinking": False}, {}):
            try:
                return self._tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, **kwargs)
            except TypeError:
                continue
            except Exception:
                continue
        return "\n\n".join(m["content"] for m in messages)

    def chat(self, messages: List[Dict[str, str]], max_new_tokens: int = 768,
             temperature: float = 0.8, json_only: bool = True) -> str:
        import torch

        self.load()
        prompt = self._prompt(messages)
        enc = self._tok(prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 1e-6,
                temperature=max(temperature, 1e-6),
                top_p=0.95,
                pad_token_id=self._tok.pad_token_id or self._tok.eos_token_id,
            )
        text = self._tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        self.calls += 1
        return strip_thinking(text)


class OpenAICompat:
    """Any OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, base_url: str, model: str, api_key: str, timeout: float = 180.0,
                 name: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.name = name or f"http:{model}"
        self.calls = 0
        self.failures = 0

    def chat(self, messages: List[Dict[str, str]], max_new_tokens: int = 768,
             temperature: float = 0.8, json_only: bool = True) -> str:
        payload: Dict[str, object] = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_new_tokens,
            "messages": messages,
        }
        if json_only:
            payload["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
        )
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    body = json.loads(r.read().decode())
                self.calls += 1
                return strip_thinking(body["choices"][0]["message"]["content"])
            except Exception as exc:
                if attempt == 1:
                    self.failures += 1
                    print(f"[{self.name}] call failed: {exc}")
                    return ""
                time.sleep(2.0)
        return ""


def from_env() -> Optional[ChatBackend]:
    path = os.environ.get("RSI_LLM_PATH") or os.environ.get("RSI_MODEL_PATH")
    if path and os.path.isdir(path):
        # RSI_LLM_DEVICE=cpu keeps the model off a GPU that is busy with other runs
        return HFBackend(path, device=os.environ.get("RSI_LLM_DEVICE") or None)
    base = os.environ.get("RSI_LLM_BASE_URL", "")
    model = os.environ.get("RSI_LLM_MODEL", "")
    key = os.environ.get("RSI_LLM_API_KEY", "")
    if base and model and key:
        return OpenAICompat(base, model, key)
    return None
