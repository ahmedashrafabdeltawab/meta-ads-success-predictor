"""
ai/base.py
----------
Core contracts for the modular AI pipeline.

Every AI module (vision, ocr, copy, policy, audience, prediction, ...) exposes a
uniform ``analyze()`` that returns an :class:`AnalysisResult`:

    {score, confidence, explanation, source, metadata}

The same shape is used whether the answer came from a real model or from the
existing heuristic fallback, so business logic and reports never need to know
which backend ran — they only read ``source`` / ``confidence`` for display.

Design rules (aligned with the product's "never fabricate" principle):
  * A module may return ``score = None`` and ``available = False`` when it cannot
    determine a value. Callers must render "Unknown / Insufficient Data", never a
    made-up number.
  * ``source`` is always populated and always truthful about what produced the
    number (a concrete model name, or one of the heuristic/rule sources).
  * ``confidence`` is a 0-1 float. Real models report their own; heuristics use a
    conservative default from :data:`SOURCE_CONFIDENCE`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from typing import Any


# ---------------------------------------------------------------------------
# Canonical source labels — every displayed number must trace to one of these.
# ---------------------------------------------------------------------------
class Source:
    # AI models (concrete names filled in by the backend at runtime)
    QWEN_VL = "Qwen2.5-VL"
    QWEN2_VL = "Qwen2-VL"
    INTERNVL = "InternVL3"
    PADDLE_OCR = "PaddleOCR"
    GOT_OCR = "GOT-OCR2"
    LOCAL_LLM = "Local LLM"
    # API models resolve to their concrete id (e.g. "claude-opus-4-8") at runtime
    API_LLM = "API LLM"
    API_VLM = "API VLM"
    # Deterministic / classic sources
    HEURISTIC = "Heuristic analysis"
    RULE_ENGINE = "Rule engine"
    COMPUTER_VISION = "Computer vision"
    ML_MODEL = "ML model (CatBoost)"
    PROVIDED = "Provided data"
    HISTORICAL = "Real historical data"
    UNKNOWN = "Unknown"


# Conservative default confidences per source when a backend doesn't report one.
SOURCE_CONFIDENCE: dict[str, float] = {
    Source.QWEN_VL: 0.90,
    Source.QWEN2_VL: 0.86,
    Source.INTERNVL: 0.88,
    Source.PADDLE_OCR: 0.92,
    Source.GOT_OCR: 0.88,
    Source.LOCAL_LLM: 0.82,
    Source.API_LLM: 0.90,
    Source.API_VLM: 0.90,
    Source.ML_MODEL: 0.80,
    Source.COMPUTER_VISION: 0.55,
    Source.HEURISTIC: 0.55,
    Source.RULE_ENGINE: 0.70,
    Source.PROVIDED: 0.95,
    Source.HISTORICAL: 0.95,
    Source.UNKNOWN: 0.0,
}

# Sources that come from a real AI model (as opposed to a classic heuristic /
# rule). Used by reports to badge "AI-generated" numbers.
AI_SOURCES = {
    Source.QWEN_VL, Source.QWEN2_VL, Source.INTERNVL,
    Source.PADDLE_OCR, Source.GOT_OCR, Source.LOCAL_LLM,
    Source.API_LLM, Source.API_VLM,
}


def is_ai_source(source: str) -> bool:
    """True when ``source`` (or a concrete model id derived from one) is a model."""
    if source in AI_SOURCES:
        return True
    s = (source or "").lower()
    return any(tag in s for tag in ("qwen", "internvl", "paddle", "got-ocr",
                                    "llama", "claude", "gpt", "llm", "-vl"))


@dataclass
class AnalysisResult:
    """Uniform return type for every AI module's ``analyze()``.

    Attributes:
        score: 0-100 quality/score value, or ``None`` when undeterminable.
        confidence: 0-1 confidence in ``score``.
        explanation: human-readable reasoning ("why").
        source: what produced the number (see :class:`Source`).
        metadata: backend-specific extras (sub-scores, raw fields, timings...).
        available: False when the module could not determine a value.
        reason: when unavailable, why (shown to the user instead of a number).
    """

    source: str
    score: float | None = None
    confidence: float = 0.0
    explanation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    available: bool = True
    reason: str = ""

    def __post_init__(self) -> None:
        if self.score is None:
            self.available = False
        if self.confidence <= 0.0 and self.available:
            self.confidence = SOURCE_CONFIDENCE.get(self.source, 0.5)
        # Clamp
        if self.score is not None:
            self.score = float(max(0.0, min(100.0, self.score)))
        self.confidence = float(max(0.0, min(1.0, self.confidence)))

    @property
    def is_ai(self) -> bool:
        return is_ai_source(self.source)

    @property
    def confidence_pct(self) -> int:
        return int(round(self.confidence * 100))

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["is_ai"] = self.is_ai
        d["confidence_pct"] = self.confidence_pct
        return d

    @classmethod
    def unavailable(cls, reason: str, source: str = Source.UNKNOWN) -> "AnalysisResult":
        return cls(source=source, score=None, confidence=0.0,
                   explanation=reason, available=False, reason=reason)


class BackendUnavailable(Exception):
    """Raised by a backend when it cannot serve (not installed, no weights,
    disabled by config, timed out). Modules catch this and fall back."""


class AIModule(ABC):
    """Base class for an independent AI capability.

    Subclasses implement :meth:`_run` (the real-model path) and
    :meth:`_fallback` (the deterministic heuristic path). :meth:`analyze`
    orchestrates: try the model, and on *any* failure degrade to the fallback so
    the app never crashes — exactly as the spec's FALLBACKS section requires.
    """

    name: str = "module"

    def __init__(self, manager: "Any | None" = None):
        self.manager = manager

    @abstractmethod
    def _fallback(self, *args: Any, **kwargs: Any) -> AnalysisResult:
        """Deterministic heuristic/rule implementation. Must not raise."""

    def _run(self, *args: Any, **kwargs: Any) -> AnalysisResult:
        """Real-model implementation. Raise BackendUnavailable to fall back.

        Default returns the fallback (modules opt into a model by overriding)."""
        raise BackendUnavailable("no model backend configured")

    def analyze(self, *args: Any, **kwargs: Any) -> AnalysisResult:
        use_model = bool(self.manager and self.manager.model_enabled(self.name))
        if use_model:
            try:
                res = self._run(*args, **kwargs)
                if res is not None:
                    return res
            except BackendUnavailable:
                pass
            except Exception as exc:  # never crash the app on a model error
                if self.manager:
                    self.manager.log_error(self.name, exc)
        return self._fallback(*args, **kwargs)
