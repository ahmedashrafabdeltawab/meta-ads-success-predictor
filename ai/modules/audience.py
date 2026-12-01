"""
ai/modules/audience.py  (spec STEP 5)
-------------------------------------
Audience recommendations (age, gender, countries, interests, behaviours,
lookalike, retargeting, intent) with a "why".

  * _fallback: existing rule-based suggest_audience() (source = Rule engine).
  * _run     : LLM refines/explains the recommendation, still grounded in the
               rule-based scaffold and the never-fabricate intent rule.

Score = targeting completeness (0-100), a real rule-engine signal; the full
recommendation payload lives in metadata.
"""

from __future__ import annotations

from typing import Any

from audience_engine import suggest_audience
from ..base import AIModule, AnalysisResult, BackendUnavailable, Source


def _completeness(inputs: dict) -> float:
    fields = ["product_category", "country", "campaign_objective",
              "audience_type", "gender", "age_range", "product_price"]
    have = sum(1 for f in fields if str(inputs.get(f, "")).strip() not in ("", "0", "0.0"))
    return round(have / len(fields) * 100, 1)


_SYS = ("You are a Meta Ads audience strategist. Recommend precise targeting and "
        "explain why. Never claim purchase-intent data that wasn't provided.")


class AudienceModule(AIModule):
    name = "audience"

    def analyze(self, inputs: dict, provided: set | None = None) -> AnalysisResult:  # type: ignore[override]
        return super().analyze(inputs, provided)

    def _fallback(self, inputs: dict, provided: set | None = None) -> AnalysisResult:
        rec = suggest_audience(inputs, provided)
        expl = rec.get("audience_type_reason") or rec.get("at_reason") or \
            "Rule-based audience strategy from category, price and objective."
        return AnalysisResult(
            source=Source.RULE_ENGINE, score=_completeness(inputs),
            confidence=0.75, explanation=expl, metadata=rec)

    def _run(self, inputs: dict, provided: set | None = None) -> AnalysisResult:
        rec = suggest_audience(inputs, provided)  # grounding scaffold
        backend = self.manager.llm_backend()
        prompt = (
            f"Category: {inputs.get('product_category')}, price {inputs.get('product_price')}, "
            f"objective {inputs.get('campaign_objective')}, home {inputs.get('country')}.\n"
            f"Rule-based scaffold: age {rec.get('age_ranges')}, gender {rec.get('gender')}, "
            f"interests {rec.get('interests')}, type {rec.get('audience_type')}, "
            f"intent {rec.get('intent')}.\n"
            "Refine into a concrete Meta targeting plan and explain WHY in 2-3 sentences. "
            'STRICT JSON: {"explanation": "...", "confidence": 0.0, '
            '"interests": [...], "behaviors": [...]}')
        try:
            data = (backend.chat_json(prompt, system=_SYS)
                    if backend.__class__.__name__ == "APIClientBackend"
                    else backend.chat_json(_SYS, prompt))
        except Exception as exc:
            raise BackendUnavailable(f"audience AI failed: {exc}")
        if not isinstance(data, dict):
            raise BackendUnavailable("audience AI returned no JSON")
        meta = dict(rec)
        if data.get("interests"):
            meta["ai_interests"] = data["interests"]
        if data.get("behaviors"):
            meta["ai_behaviors"] = data["behaviors"]
        meta["ai_explanation"] = data.get("explanation", "")
        return AnalysisResult(
            source=getattr(backend, "model_name", Source.LOCAL_LLM),
            score=_completeness(inputs),
            confidence=float(data.get("confidence", 0.0)),
            explanation=data.get("explanation") or "AI-refined audience plan.",
            metadata=meta)
