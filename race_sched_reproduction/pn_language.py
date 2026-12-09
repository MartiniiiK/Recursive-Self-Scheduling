"""Local Qwen inference and PN-native hierarchical reflection."""
from copy import deepcopy
import json
from pathlib import Path
import random
import re

from pn_env import finished, fire, menu, observation, rule_action


class LocalQwen:
    def __init__(self, model_dir, max_tokens=1024):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        directory = Path(model_dir)
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True,
            torch_dtype=(torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported()
                         else torch.float16 if device == "cuda" else torch.float32)).to(device).eval()
        self.calls, self.max_tokens = 0, max_tokens

    def generate(self, prompt, n=1, temperature=0., top_p=1., **kwargs):
        import torch
        self.calls += 1
        chat = self.tokenizer.apply_chat_template([{"role":"user","content":prompt}],
                                                   tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(chat, add_special_tokens=False, return_token_type_ids=False,
                                return_tensors="pt").to(self.net.device)
        opts = dict(max_new_tokens=self.max_tokens, do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.eos_token_id)
        if temperature > 0:
            opts.update(temperature=temperature, top_p=top_p)
        outputs = []
        with torch.inference_mode():
            for _ in range(n):
                seq = self.net.generate(**inputs, **opts)
                reply = self.tokenizer.decode(seq[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
                fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", reply, re.S)
                outputs.append(fenced.group(1) if fenced else reply)
        return outputs


def object_reply(client, prompt, key, valid):
    for _ in range(2):
        raw = client.generate(prompt)[0]
        try:
            value = json.loads(raw)[key]
            if valid(value):
                return value
        except (ValueError, TypeError, KeyError):
            pass
        prompt += "\nYour previous reply was invalid. Return only the requested JSON object."
    raise ValueError(f"Model did not return a valid {key}: {raw[:300]}")


class PNLanguage:
    def __init__(self, client, reflect, seed):
        self.client, self.reflect = client, reflect
        self.rng = random.Random(seed)
        self.signature = None
        self.advice = ""
        self.reflections = 0

    def project(self, task, first, horizon):
        scratch = deepcopy(task)
        start = scratch.clock
        sequence = []
        for _ in range(horizon):
            if finished(scratch):
                break
            rows = menu(scratch)
            row = first or rule_action(self.rng.randrange(12), rows)
            fire(scratch, row)
            sequence.append(row["transition"])
            first = None
        return dict(elapsed=scratch.clock-start, path=sequence, outcome=scratch.outcome or "running")

    def choose(self, task, rows):
        if len(rows) == 1:
            return rows[0]
        signature = tuple(r["transition"] for r in rows)
        if self.reflect and signature != self.signature:
            for horizon, starts in ((12, [None]*4), (3, rows)):
                cases = [self.project(task, first, horizon) for first in starts]
                cases.sort(key=lambda c: (c["outcome"] == "deadlock", c["elapsed"]))
                prompt = ("Distill Strategic Experience for minimizing timed Petri net makespan. "
                          "Return JSON with string advice. " + json.dumps(
                              dict(best=cases[0], worst=cases[-1], prior=self.advice)))
                self.advice = object_reply(self.client, prompt, "advice", lambda x: isinstance(x, str))
            self.signature = signature
            self.reflections += 1
        prompt = ("Select one enabled transition to minimize RSS makespan. delta is clock advance; "
                  "op_t is output processing time; cp is remaining critical path. "
                  "Return JSON {\"action\": <zero-based index into actions>}. " +
                  json.dumps(dict(state=observation(task), advice=self.advice, actions=rows)))
        idx = object_reply(self.client, prompt, "action", lambda x: type(x) is int and 0 <= x < len(rows))
        return rows[idx]
