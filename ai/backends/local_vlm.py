"""
ai/backends/local_vlm.py
------------------------
Local Vision-Language backend (spec STEP 1): Qwen2.5-VL, falling back to
Qwen2-VL if the installed ``transformers`` predates 2.5. Runs on GPU when
available, otherwise CPU (slow — the caller lazy-loads and caches).

The backend returns a *structured* creative analysis (JSON), which the vision
module turns into a Creative Quality score + explanation. If anything is missing
(package too old, weights not downloaded, OOM), the constructor raises so the
ModelManager marks it unavailable and the module falls back to classic CV.

Enable with:
    AI_PROVIDER=local  AI_ENABLE=vision  AI_VISION_MODEL=Qwen/Qwen2.5-VL-3B-Instruct
    (first analyze() downloads the weights; several GB.)
"""

from __future__ import annotations

import io
import json
import re
from typing import Any

from ..base import BackendUnavailable, Source


_CREATIVE_PROMPT = (
    "You are a senior advertising creative director reviewing a single ad "
    "creative for a Meta (Facebook/Instagram) campaign. Analyse ONLY what is "
    "visibly present. Do not invent brands, text, or objects you cannot see. "
    "Return a STRICT JSON object (no markdown) with these keys, each scored "
    "0-100 unless noted:\n"
    "  product_visibility, composition, branding, visual_balance, "
    "visual_hierarchy, clutter (higher = more cluttered/worse), whitespace, "
    "contrast, lighting, logo_visibility, cta_visibility, text_density "
    "(higher = more text/worse), aesthetic_quality,\n"
    "  dominant_colors (array of up to 3 hex strings you actually see),\n"
    "  creative_quality (0-100 overall),\n"
    "  confidence (0-1, your confidence in this assessment),\n"
    "  explanation (2-3 sentences citing concrete visual evidence),\n"
    "  observations (array of short strings: what is actually in the image).\n"
    "If the image is unreadable, set creative_quality to null and explain why."
)


class LocalVLMBackend:
    def __init__(self, model_id: str, device: str, max_new_tokens: int = 512):
        self.model_id = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.model_name = self._friendly_name(model_id)
        self._model = None
        self._processor = None
        self._load()

    # ---------------------------------------------------------------- #
    @staticmethod
    def _friendly_name(model_id: str) -> str:
        mid = model_id.lower()
        if "qwen2.5-vl" in mid or "qwen2_5_vl" in mid:
            return Source.QWEN_VL
        if "qwen2-vl" in mid or "qwen2_vl" in mid:
            return Source.QWEN2_VL
        if "internvl" in mid:
            return Source.INTERNVL
        return model_id

    def _load(self) -> None:
        try:
            import torch  # noqa: F401
            from transformers import AutoProcessor
        except Exception as exc:  # transformers/torch missing
            raise BackendUnavailable(f"transformers/torch not available: {exc}")

        model_cls = self._resolve_model_class()
        if model_cls is None:
            raise BackendUnavailable(
                "installed transformers has no Qwen-VL / InternVL class — "
                "upgrade transformers (>=4.49 for Qwen2.5-VL) or pick another model")

        import torch
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        try:
            self._processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
            self._model = model_cls.from_pretrained(
                self.model_id, torch_dtype=dtype, trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            self._model.to(self.device)
            self._model.eval()
        except Exception as exc:
            raise BackendUnavailable(f"could not load weights for {self.model_id}: {exc}")

    def _resolve_model_class(self):
        import transformers as tf
        for cls_name in ("Qwen2_5_VLForConditionalGeneration",
                         "Qwen2VLForConditionalGeneration",
                         "AutoModelForVision2Seq",
                         "AutoModelForImageTextToText"):
            cls = getattr(tf, cls_name, None)
            if cls is not None:
                return cls
        return None

    # ---------------------------------------------------------------- #
    def analyze_creative(self, image) -> dict[str, Any]:
        """Return the parsed creative-analysis JSON (may raise BackendUnavailable)."""
        raw = self._generate(_CREATIVE_PROMPT, image)
        data = _extract_json(raw)
        if not isinstance(data, dict):
            raise BackendUnavailable("VLM did not return parseable JSON")
        data["_source"] = self.model_name
        data["_raw"] = raw[:2000]
        return data

    def chat(self, prompt: str, image=None) -> str:
        return self._generate(prompt, image)

    # ---------------------------------------------------------------- #
    def _generate(self, prompt: str, image=None) -> str:
        from PIL import Image
        import torch

        pil = None
        if image is not None:
            if isinstance(image, (bytes, bytearray)):
                pil = Image.open(io.BytesIO(image)).convert("RGB")
            elif isinstance(image, str):
                pil = Image.open(image).convert("RGB")
            elif isinstance(image, Image.Image):
                pil = image.convert("RGB")

        content: list[dict[str, Any]] = []
        if pil is not None:
            content.append({"type": "image"})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        images = [pil] if pil is not None else None
        inputs = self._processor(text=[text], images=images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                       do_sample=False)
        trimmed = out[:, inputs["input_ids"].shape[1]:]
        decoded = self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return decoded[0] if decoded else ""


# --------------------------------------------------------------------- #
def _extract_json(text: str) -> Any:
    """Pull the first JSON object out of an LLM response, tolerating fences."""
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fence.group(1) if fence else None
    if candidate is None:
        start = text.find("{")
        end = text.rfind("}")
        candidate = text[start:end + 1] if start != -1 and end > start else None
    if candidate is None:
        return None
    try:
        return json.loads(candidate)
    except Exception:
        try:
            return json.loads(candidate.replace("'", '"'))
        except Exception:
            return None
