"""
ai/backends/local_llm.py
------------------------
Local text-LLM backend (spec STEPs 3/4/5/6): a small instruction-tuned model
(default Qwen2.5-3B-Instruct) used for copy evaluation, policy explanations,
audience reasoning and rewrites. Lazy-loaded; raises BackendUnavailable when the
class/weights aren't available so modules fall back to heuristics.

Enable with:  AI_PROVIDER=local  AI_ENABLE=copy,policy,audience
              AI_LLM_MODEL=Qwen/Qwen2.5-3B-Instruct
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..base import BackendUnavailable, Source


class LocalLLMBackend:
    def __init__(self, model_id: str, device: str, max_new_tokens: int = 512):
        self.model_id = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.model_name = Source.LOCAL_LLM if "qwen" not in model_id.lower() else "Qwen2.5-LLM"
        self._model = None
        self._tokenizer = None
        self._load()

    def _load(self) -> None:
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as exc:
            raise BackendUnavailable(f"transformers/torch not available: {exc}")
        import torch
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id, torch_dtype=dtype, trust_remote_code=True,
                low_cpu_mem_usage=True)
            self._model.to(self.device)
            self._model.eval()
        except Exception as exc:
            raise BackendUnavailable(f"could not load LLM {self.model_id}: {exc}")

    def chat(self, system: str, user: str) -> str:
        import torch
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        try:
            text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            text = (system + "\n\n" if system else "") + user
        inputs = self._tokenizer([text], return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                       do_sample=False)
        trimmed = out[:, inputs["input_ids"].shape[1]:]
        return self._tokenizer.batch_decode(trimmed, skip_special_tokens=True)[0]

    def chat_json(self, system: str, user: str) -> Any:
        raw = self.chat(system, user + "\n\nReturn STRICT JSON only, no markdown.")
        return _extract_json(raw)


def _extract_json(text: str) -> Any:
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
    candidate = fence.group(1) if fence else None
    if candidate is None:
        for op, cl in (("{", "}"), ("[", "]")):
            s, e = text.find(op), text.rfind(cl)
            if s != -1 and e > s:
                candidate = text[s:e + 1]
                break
    if candidate is None:
        return None
    try:
        return json.loads(candidate)
    except Exception:
        try:
            return json.loads(candidate.replace("'", '"'))
        except Exception:
            return None
