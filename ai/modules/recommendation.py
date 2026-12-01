"""
ai/modules/recommendation.py  (spec STEP 6)
-------------------------------------------
AI recommendation list behind the uniform interface. Wraps the existing
priority-sorted recommendation engine and optionally enriches it with LLM
suggestions. The Improve-Ad optimisation *pipeline* itself lives in
ad_optimizer.improve_ad (analyze → detect weaknesses → rewrite → recompute →
before/after); this module supplies the standalone recommendation cards.

  * _fallback: generate_recommendations() (source = Rule engine / Heuristic).
  * _run     : LLM adds 1-3 extra concrete recommendations with a "why".

metadata['recommendations'] is the app-compatible list of
{title, why, impact, severity}. Score = a rule-based "current optimisation
level" proxy (higher = fewer high-priority gaps).
"""

from __future__ import annotations

from typing import Any

from recommendation_engine import generate_recommendations
from ..base import AIModule, AnalysisResult, BackendUnavailable, Source


def _level(recs: list[dict]) -> float:
    penalty = sum({"high": 14, "medium": 7, "low": 3}.get(r.get("severity"), 5) for r in recs)
    return round(max(0.0, 100.0 - min(penalty, 70)), 1)


_SYS = ("You are a Meta Ads optimisation expert. Give concrete, non-generic "
        "recommendations a marketer can act on today. Never cite metrics not given.")


class RecommendationModule(AIModule):
    name = "recommendation"

    def analyze(self, inputs: dict, probability: float,
                provided: set | None = None) -> AnalysisResult:  # type: ignore[override]
        return super().analyze(inputs, probability, provided)

    def _fallback(self, inputs: dict, probability: float,
                  provided: set | None = None) -> AnalysisResult:
        recs = generate_recommendations(inputs, probability, provided)
        return AnalysisResult(
            source=Source.RULE_ENGINE, score=_level(recs), confidence=0.7,
            explanation=f"{len(recs)} prioritised recommendation(s) from the rule engine.",
            metadata={"recommendations": recs})

    def _run(self, inputs: dict, probability: float,
             provided: set | None = None) -> AnalysisResult:
        recs = generate_recommendations(inputs, probability, provided)
        backend = self.manager.llm_backend()
        prompt = (
            f"Campaign: category {inputs.get('product_category')}, objective "
            f"{inputs.get('campaign_objective')}, budget {inputs.get('daily_budget')}/day, "
            f"predicted success {probability:.0%}.\n"
            f"Existing recommendations: {[r['title'] for r in recs]}.\n"
            "Add up to 3 NEW, non-duplicate recommendations. STRICT JSON: "
            '{"recommendations": [{"title": "...", "why": "...", "impact": "...", '
            '"severity": "high|medium|low"}]}')
        try:
            data = (backend.chat_json(prompt, system=_SYS)
                    if backend.__class__.__name__ == "APIClientBackend"
                    else backend.chat_json(_SYS, prompt))
        except Exception as exc:
            raise BackendUnavailable(f"recommendation AI failed: {exc}")
        extra = (data or {}).get("recommendations", []) if isinstance(data, dict) else []
        titles = {r["title"].lower() for r in recs}
        for r in extra:
            if isinstance(r, dict) and r.get("title", "").lower() not in titles:
                r["source"] = getattr(backend, "model_name", Source.LOCAL_LLM)
                recs.append(r)
        return AnalysisResult(
            source=getattr(backend, "model_name", Source.LOCAL_LLM),
            score=_level(recs), confidence=0.8,
            explanation=f"{len(recs)} recommendation(s), AI-augmented.",
            metadata={"recommendations": recs})
