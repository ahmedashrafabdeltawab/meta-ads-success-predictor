"""
ai/modules/policy.py  (spec STEP 4)
-----------------------------------
Meta policy review. The deterministic rule engine (policy_compliance.py) remains
the SINGLE SOURCE OF TRUTH — the score and Pass/Review/Fail status always come
from it. The AI reviewer is strictly additive: it inspects image + text + claims
+ CTA + offer + category and contributes an *explanation* and *confidence* only.
It can NEVER change the verdict.

  * _fallback: rule engine only (source = Rule engine).
  * _run     : rule engine + an AI narrative appended to metadata['ai_review'];
               numbers untouched.
"""

from __future__ import annotations

from typing import Any

from policy_compliance import check_policy_compliance
from ..base import AIModule, AnalysisResult, BackendUnavailable, Source


_SYS = ("You are a Meta Advertising Policy reviewer. You explain compliance risk. "
        "You do NOT decide pass/fail — a deterministic engine already did. Only "
        "explain and cite the specific policy area. Be concise and factual.")


class PolicyModule(AIModule):
    name = "policy"

    def analyze(self, *, headline: str, primary_text: str, cta: str,
                discount_pct: float = 0.0, product_category: str = "",
                image_features: dict | None = None,
                image=None, offer: str = "") -> AnalysisResult:  # type: ignore[override]
        return super().analyze(
            headline=headline, primary_text=primary_text, cta=cta,
            discount_pct=discount_pct, product_category=product_category,
            image_features=image_features, image=image, offer=offer)

    def _rule_report(self, **kw) -> dict[str, Any]:
        return check_policy_compliance(
            kw["headline"], kw["primary_text"], kw["cta"],
            discount_pct=kw.get("discount_pct", 0.0),
            product_category=kw.get("product_category", ""),
            image_features=kw.get("image_features"))

    def _result(self, report: dict[str, Any], source: str,
                ai_review: str = "", ai_conf: float = 0.0) -> AnalysisResult:
        meta = dict(report)
        if ai_review:
            meta["ai_review"] = ai_review
            meta["ai_confidence"] = ai_conf
        expl = (f"Rule engine: {report['status']} "
                f"({report.get('checks_passed', '?')}/{report.get('checks_total', '?')} "
                f"checks passed, {len(report.get('issues', []))} issue(s)).")
        if ai_review:
            expl += " AI review: " + ai_review
        return AnalysisResult(
            source=Source.RULE_ENGINE,  # verdict always credited to the rule engine
            score=float(report.get("score", 0.0)),
            confidence=0.95, explanation=expl, metadata=meta)

    # ---------------------------------------------------------- heuristic --
    def _fallback(self, **kw) -> AnalysisResult:
        return self._result(self._rule_report(**kw), Source.RULE_ENGINE)

    # -------------------------------------------------------------- model --
    def _run(self, **kw) -> AnalysisResult:
        report = self._rule_report(**kw)  # source of truth, computed first
        try:
            backend = self.manager.llm_backend()
        except BackendUnavailable:
            raise
        issues = "; ".join(f"[{i['severity']}] {i['category']}: {i['message']}"
                           for i in report.get("issues", [])) or "no rule violations"
        prompt = (
            f"Deterministic engine verdict: {report['status']} (score {report['score']}).\n"
            f"Detected issues: {issues}.\n"
            f"Ad headline: {kw.get('headline')}\nPrimary text: {kw.get('primary_text')}\n"
            f"CTA: {kw.get('cta')}\nOffer: {kw.get('offer')}\n"
            f"Category: {kw.get('product_category')}\nDiscount: {kw.get('discount_pct')}%\n"
            "In 2-3 sentences, explain the compliance risk for a marketer and how to "
            "reduce it. Also return a confidence 0-1. STRICT JSON: "
            '{"explanation": "...", "confidence": 0.0}')
        image = kw.get("image")
        try:
            if backend.__class__.__name__ == "APIClientBackend":
                data = backend.chat_json(prompt, image=image, system=_SYS)
            else:
                data = backend.chat_json(_SYS, prompt)
        except Exception as exc:
            raise BackendUnavailable(f"policy AI review failed: {exc}")
        review = (data or {}).get("explanation", "") if isinstance(data, dict) else ""
        conf = float((data or {}).get("confidence", 0.0)) if isinstance(data, dict) else 0.0
        return self._result(report, Source.RULE_ENGINE, ai_review=review, ai_conf=conf)
