"""
ai/backends/api_client.py
-------------------------
API-model backend for the env-swappable provider path (the user chose "decide
later" — this makes the choice a one-line env change, no business-logic edits).

    AI_PROVIDER=anthropic  ANTHROPIC_API_KEY=...   [AI_LLM_MODEL=claude-...]
    AI_PROVIDER=openai     OPENAI_API_KEY=...      [AI_LLM_MODEL=gpt-4o]

Serves both text and vision (single client) so the vision/copy/policy/audience
modules can all route here. Raises BackendUnavailable when the SDK or key is
missing, so modules fall back to heuristics — never a crash.
"""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any

from ..base import BackendUnavailable, Source


class APIClientBackend:
    def __init__(self, provider: str, model_id: str = ""):
        self.provider = provider
        self.model_id = model_id or self._default_model(provider)
        self.model_name = self.model_id  # concrete, truthful source label
        self._client = None
        self._load()

    @staticmethod
    def _default_model(provider: str) -> str:
        return "claude-opus-4-8" if provider == "anthropic" else "gpt-4o"

    def _load(self) -> None:
        import os
        if self.provider == "anthropic":
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise BackendUnavailable("ANTHROPIC_API_KEY not set")
            try:
                import anthropic
            except Exception as exc:
                raise BackendUnavailable(f"anthropic SDK not installed: {exc}")
            self._client = anthropic.Anthropic()
        elif self.provider == "openai":
            if not os.environ.get("OPENAI_API_KEY"):
                raise BackendUnavailable("OPENAI_API_KEY not set")
            try:
                import openai
            except Exception as exc:
                raise BackendUnavailable(f"openai SDK not installed: {exc}")
            self._client = openai.OpenAI()
        else:
            raise BackendUnavailable(f"unknown API provider: {self.provider}")

    # ------------------------------------------------------------------ #
    @staticmethod
    def _img_b64(image) -> tuple[str, str]:
        from PIL import Image
        if isinstance(image, (bytes, bytearray)):
            data = bytes(image)
        elif isinstance(image, str):
            with open(image, "rb") as fh:
                data = fh.read()
        elif isinstance(image, Image.Image):
            buf = io.BytesIO()
            image.convert("RGB").save(buf, format="PNG")
            data = buf.getvalue()
        else:
            raise BackendUnavailable("unsupported image type for API vision")
        return base64.b64encode(data).decode("ascii"), "image/png"

    def chat(self, prompt: str, image=None, system: str = "") -> str:
        if self.provider == "anthropic":
            return self._anthropic_chat(prompt, image, system)
        return self._openai_chat(prompt, image, system)

    def chat_json(self, prompt: str, image=None, system: str = "") -> Any:
        return _extract_json(self.chat(prompt + "\n\nReturn STRICT JSON only.",
                                       image, system))

    def analyze_creative(self, image) -> dict[str, Any]:
        from .local_vlm import _CREATIVE_PROMPT
        data = self.chat_json(_CREATIVE_PROMPT, image=image)
        if not isinstance(data, dict):
            raise BackendUnavailable("API VLM did not return parseable JSON")
        data["_source"] = self.model_name
        return data

    # ------------------------------------------------------------------ #
    def _anthropic_chat(self, prompt: str, image, system: str) -> str:
        content: list[dict[str, Any]] = []
        if image is not None:
            b64, media = self._img_b64(image)
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": media, "data": b64}})
        content.append({"type": "text", "text": prompt})
        msg = self._client.messages.create(
            model=self.model_id, max_tokens=1024,
            system=system or "You are a precise marketing analyst.",
            messages=[{"role": "user", "content": content}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

    def _openai_chat(self, prompt: str, image, system: str) -> str:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if image is not None:
            b64, media = self._img_b64(image)
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:{media};base64,{b64}"}})
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        resp = self._client.chat.completions.create(
            model=self.model_id, max_tokens=1024, messages=messages)
        return resp.choices[0].message.content or ""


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
    try:
        return json.loads(candidate) if candidate else None
    except Exception:
        return None
