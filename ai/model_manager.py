"""
ai/model_manager.py
-------------------
Centralized Model Manager (spec STEP 10).

One object owns *how* AI capability is served. Business logic asks it for a
module (``manager.copy``, ``manager.vision`` ...) and calls ``analyze()`` — it
never touches transformers, PaddleOCR or API clients directly. This is the DI
seam that lets us swap local models ↔ API models ↔ pure heuristics by changing
environment variables only, with zero business-logic edits.

Configuration (all optional; safe defaults keep the app in heuristic mode):

    AI_PROVIDER          local | anthropic | openai | heuristic   (default: heuristic)
    AI_ENABLE            comma list of modules to allow models for, or "all"/"none"
                         e.g. AI_ENABLE=vision,ocr,copy         (default: none)
    AI_VISION_MODEL      HF id for the local VLM (default Qwen/Qwen2.5-VL-3B-Instruct)
    AI_LLM_MODEL         HF id / API model id for the text LLM
    AI_DEVICE            cpu | cuda | auto                       (default: auto)
    ANTHROPIC_API_KEY / OPENAI_API_KEY   for AI_PROVIDER=anthropic|openai

Nothing here downloads a model at import time. Backends are lazy singletons,
built on first use and cached. Any failure is swallowed into heuristic fallback.
"""

from __future__ import annotations

import hashlib
import os
import threading
from typing import Any, Callable


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def _truthy(v: str) -> bool:
    return v.lower() in ("1", "true", "yes", "on")


class ModelManager:
    """Lazy, thread-safe registry of AI backends and modules."""

    _instance: "ModelManager | None" = None
    _lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Construction / singleton
    # ------------------------------------------------------------------ #
    def __init__(self) -> None:
        self.provider = _env("AI_PROVIDER", "heuristic").lower()

        enable = _env("AI_ENABLE", "none").lower()
        if enable in ("all", "*"):
            self._enabled: set[str] | str = "all"
        elif enable in ("none", ""):
            self._enabled = set()
        else:
            self._enabled = {m.strip() for m in enable.split(",") if m.strip()}

        self.device = _env("AI_DEVICE", "auto").lower()
        self.vision_model_id = _env("AI_VISION_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
        self.llm_model_id = _env("AI_LLM_MODEL", "")
        self.max_new_tokens = int(_env("AI_MAX_NEW_TOKENS", "512") or "512")

        self._backends: dict[str, Any] = {}          # lazy backend singletons
        self._modules: dict[str, Any] = {}           # lazy module singletons
        self._cache: dict[str, Any] = {}             # inference result cache
        self._errors: list[dict[str, str]] = []      # last errors for diagnostics
        self._blocked: set[str] = set()              # backends that failed to load
        self._blk_lock = threading.Lock()

    @classmethod
    def instance(cls) -> "ModelManager":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Drop the singleton (tests / config reload)."""
        with cls._lock:
            cls._instance = None

    # ------------------------------------------------------------------ #
    # Policy: is a module allowed to use a model?
    # ------------------------------------------------------------------ #
    def model_enabled(self, module_name: str) -> bool:
        if self.provider == "heuristic":
            return False
        if self._enabled == "all":
            return True
        return module_name in self._enabled  # type: ignore[operator]

    # ------------------------------------------------------------------ #
    # Diagnostics
    # ------------------------------------------------------------------ #
    def log_error(self, where: str, exc: Exception) -> None:
        self._errors.append({"where": where, "error": f"{type(exc).__name__}: {exc}"})
        self._errors[:] = self._errors[-20:]

    @property
    def errors(self) -> list[dict[str, str]]:
        return list(self._errors)

    def status(self) -> dict[str, Any]:
        """Snapshot for a diagnostics panel — never triggers a model load."""
        return {
            "provider": self.provider,
            "enabled": ("all" if self._enabled == "all" else sorted(self._enabled)),
            "device": self.resolve_device(),
            "vision_model": self.vision_model_id,
            "llm_model": self.llm_model_id or "(provider default)",
            "loaded_backends": sorted(self._backends.keys()),
            "blocked_backends": sorted(self._blocked),
            "cache_entries": len(self._cache),
            "errors": self.errors[-5:],
        }

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch  # noqa
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    # ------------------------------------------------------------------ #
    # Inference cache (expensive-call memoization, spec PERFORMANCE)
    # ------------------------------------------------------------------ #
    @staticmethod
    def cache_key(*parts: Any) -> str:
        h = hashlib.sha1()
        for p in parts:
            if isinstance(p, (bytes, bytearray)):
                h.update(bytes(p[:200000]))
            else:
                h.update(repr(p).encode("utf-8", "replace"))
        return h.hexdigest()

    def cached(self, key: str, producer: Callable[[], Any]) -> Any:
        if key in self._cache:
            return self._cache[key]
        val = producer()
        self._cache[key] = val
        return val

    # ------------------------------------------------------------------ #
    # Lazy backend loaders
    # ------------------------------------------------------------------ #
    def _get_backend(self, key: str, factory: Callable[[], Any]) -> Any:
        """Build a backend once; remember failures so we don't retry every call."""
        if key in self._backends:
            return self._backends[key]
        with self._blk_lock:
            if key in self._blocked:
                from .base import BackendUnavailable
                raise BackendUnavailable(f"{key} previously failed to load")
            try:
                backend = factory()
            except Exception as exc:
                self._blocked.add(key)
                self.log_error(f"load:{key}", exc)
                from .base import BackendUnavailable
                raise BackendUnavailable(f"{key} unavailable: {exc}") from exc
            self._backends[key] = backend
            return backend

    def vision_backend(self):
        if self.provider in ("anthropic", "openai"):
            return self._get_backend("api", self._build_api_client)
        from .backends.local_vlm import LocalVLMBackend
        return self._get_backend(
            "vlm", lambda: LocalVLMBackend(self.vision_model_id, self.resolve_device(),
                                           self.max_new_tokens))

    def ocr_backend(self):
        from .backends.local_ocr import LocalOCRBackend
        return self._get_backend("ocr", lambda: LocalOCRBackend(self.resolve_device()))

    def llm_backend(self):
        if self.provider in ("anthropic", "openai"):
            return self._get_backend("api", self._build_api_client)
        from .backends.local_llm import LocalLLMBackend
        model = self.llm_model_id or "Qwen/Qwen2.5-3B-Instruct"
        return self._get_backend(
            "llm", lambda: LocalLLMBackend(model, self.resolve_device(), self.max_new_tokens))

    def _build_api_client(self):
        from .backends.api_client import APIClientBackend
        return APIClientBackend(self.provider, self.llm_model_id)

    # ------------------------------------------------------------------ #
    # Modules (DI: each receives this manager). Lazy singletons.
    # ------------------------------------------------------------------ #
    def _module(self, key: str, factory: Callable[[], Any]) -> Any:
        if key not in self._modules:
            self._modules[key] = factory()
        return self._modules[key]

    @property
    def vision(self):
        from .modules.vision import VisionModule
        return self._module("vision", lambda: VisionModule(self))

    @property
    def ocr(self):
        from .modules.ocr import OCRModule
        return self._module("ocr", lambda: OCRModule(self))

    @property
    def copy(self):
        from .modules.copy import CopyModule
        return self._module("copy", lambda: CopyModule(self))

    @property
    def policy(self):
        from .modules.policy import PolicyModule
        return self._module("policy", lambda: PolicyModule(self))

    @property
    def audience(self):
        from .modules.audience import AudienceModule
        return self._module("audience", lambda: AudienceModule(self))

    @property
    def prediction(self):
        from .modules.prediction import PredictionModule
        return self._module("prediction", lambda: PredictionModule(self))

    @property
    def recommendation(self):
        from .modules.recommendation import RecommendationModule
        return self._module("recommendation", lambda: RecommendationModule(self))


def get_manager() -> ModelManager:
    """Global accessor used across the app."""
    return ModelManager.instance()
