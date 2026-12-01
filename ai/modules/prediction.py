"""
ai/modules/prediction.py  (spec STEPs 7 & 8)
--------------------------------------------
Success prediction behind the uniform interface. Keeps the current CatBoost
predictor AND SHAP explainability fully intact — this module is a thin adapter,
not a replacement, so nothing about the model or its explanations changes.

  predict(predictor, inputs)  -> AnalysisResult(score = success_score,
                                                source = ML model (CatBoost),
                                                metadata = {result, explanation(SHAP)})

The same interface will accept a future FuxiCTR/other model without touching
callers (spec STEP 7). SHAP top-positive / top-negative / feature importance are
carried in metadata (spec STEP 8).
"""

from __future__ import annotations

from typing import Any

from ..base import AIModule, AnalysisResult, Source


class PredictionModule(AIModule):
    name = "prediction"

    def predict(self, predictor, inputs: dict, explain: bool = True) -> AnalysisResult:
        return self._fallback(predictor, inputs, explain=explain)

    def _fallback(self, predictor, inputs: dict, explain: bool = True) -> AnalysisResult:
        result = predictor.predict(inputs)
        meta: dict[str, Any] = {"result": result}
        expl_text = ""
        if explain:
            try:
                explanation = predictor.explain(inputs)
                meta["explanation"] = explanation
                expl_text = predictor.business_explanation(inputs, result, explanation)
                meta["narrative"] = expl_text
            except Exception:
                pass
        # Is this a trained model or a cold/default bundle? Confidence reflects that.
        n_train = 0
        try:
            n_train = int(getattr(predictor, "metrics", {}).get("n_train", 0) or 0)
        except Exception:
            n_train = 0
        auc = 0.0
        try:
            auc = float(getattr(predictor, "metrics", {}).get("roc_auc", 0.0) or 0.0)
        except Exception:
            auc = 0.0
        confidence = min(0.95, max(0.5, auc)) if n_train else 0.5
        return AnalysisResult(
            source=Source.ML_MODEL,
            score=float(result["success_score"]),
            confidence=confidence,
            explanation=expl_text or "CatBoost probability of campaign success.",
            metadata=meta)
