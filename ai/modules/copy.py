"""
ai/modules/copy.py  (spec STEP 3)
---------------------------------
Ad-copy evaluation. Produces the SAME dict shape the app already consumes
(hook_score, emotion_score, urgency_score, readability_score, overall_score,
suggestions, ...) so scoring.py / ad_optimizer.py keep working — only the
intelligence and the ``source`` change.

  * _run     : instruction-tuned LLM scores hook, emotion, readability,
               persuasion, urgency, CTA, benefits, trust + marketing quality,
               and explains why.
  * _fallback: the existing analyze_copy() heuristic, unchanged.

The AnalysisResult.metadata carries the full copy dict; .score == overall_score.
"""

from __future__ import annotations

import json
from typing import Any

from recommendation_engine import analyze_copy
from ..base import AIModule, AnalysisResult, BackendUnavailable, Source


_SYS = ("You are a world-class direct-response copywriter and Meta Ads expert. "
        "Score ad copy honestly and consistently. Never inflate scores.")

_TMPL = (
    "Evaluate this Facebook/Instagram ad copy. Score each dimension 0-100.\n\n"
    "HEADLINE: {headline}\nPRIMARY TEXT: {primary}\nCTA: {cta}\n\n"
    "Return STRICT JSON with keys: hook, emotion, urgency, readability, "
    "persuasion, trust, benefit_clarity, cta_strength, marketing_quality "
    "(all 0-100), overall (0-100 weighted marketing quality), "
    "confidence (0-1), explanation (2-3 sentences on the strongest and weakest "
    "aspects), suggestions (array of 2-4 concrete rewrites/improvements)."
)


class CopyModule(AIModule):
    name = "copy"

    def analyze(self, headline: str, primary_text: str, cta: str) -> AnalysisResult:  # type: ignore[override]
        return super().analyze(headline, primary_text, cta)

    # -------------------------------------------------------------- model --
    def _run(self, headline: str, primary_text: str, cta: str) -> AnalysisResult:
        backend = self.manager.llm_backend()
        prompt = _TMPL.format(headline=headline or "(none)",
                              primary=primary_text or "(none)", cta=cta or "(none)")
        key = self.manager.cache_key("copy", headline, primary_text, cta,
                                     getattr(backend, "model_name", "?"))

        def _call():
            if hasattr(backend, "chat_json") and backend.__class__.__name__ == "APIClientBackend":
                return backend.chat_json(prompt, system=_SYS)
            return backend.chat_json(_SYS, prompt)  # local LLM signature

        data = self.manager.cached(key, _call)
        if not isinstance(data, dict) or data.get("overall") is None:
            raise BackendUnavailable("LLM copy analysis returned no usable score")

        def g(k, d=0.0):
            v = data.get(k, d)
            return float(v) if isinstance(v, (int, float)) else d

        # Compose the app-compatible copy dict.
        base = analyze_copy(headline, primary_text, cta)  # for lengths/word_count
        copy_pack = {
            "hook_score": round(g("hook"), 1),
            "emotion_score": round(g("emotion"), 1),
            "urgency_score": round(g("urgency"), 1),
            "readability_score": round(g("readability"), 1),
            "persuasion_score": round(g("persuasion"), 1),
            "trust_score": round(g("trust"), 1),
            "benefit_score": round(g("benefit_clarity"), 1),
            "cta_strength_score": round(g("cta_strength"), 1),
            "marketing_quality_score": round(g("marketing_quality", g("overall")), 1),
            "overall_score": round(g("overall"), 1),
            "headline_length": base["headline_length"],
            "primary_text_length": base["primary_text_length"],
            "word_count": base["word_count"],
            "suggestions": data.get("suggestions") or base["suggestions"],
        }
        return AnalysisResult(
            source=getattr(backend, "model_name", Source.LOCAL_LLM),
            score=copy_pack["overall_score"],
            confidence=g("confidence"),
            explanation=data.get("explanation", "LLM assessment of the ad copy."),
            metadata=copy_pack,
        )

    # ---------------------------------------------------------- heuristic --
    def _fallback(self, headline: str, primary_text: str, cta: str) -> AnalysisResult:
        pack = analyze_copy(headline, primary_text, cta)
        expl = (f"Heuristic copy scoring — hook {pack['hook_score']}, emotion "
                f"{pack['emotion_score']}, urgency {pack['urgency_score']}, "
                f"readability {pack['readability_score']}.")
        return AnalysisResult(
            source=Source.HEURISTIC, score=pack["overall_score"],
            explanation=expl, metadata=pack)
