"""
ai/modules/ocr.py  (spec STEP 2)
--------------------------------
Read the text baked into the creative and compare it to what the advertiser
typed, warning on mismatch (e.g. the image says "40% OFF" but the form says 30%).

  * _run     : PaddleOCR (or GOT-OCR2 / API vision) extracts on-image text.
  * _fallback: none possible with classical CV — returns "Unknown / OCR
               unavailable" (never a fabricated read), honouring the
               never-invent-data principle.
"""

from __future__ import annotations

import re
from typing import Any

from ..base import AIModule, AnalysisResult, BackendUnavailable, Source


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _pct(s: str) -> set[str]:
    return set(re.findall(r"(\d{1,3})\s*%", s or ""))


def _prices(s: str) -> set[str]:
    return set(re.findall(r"[\$€£]\s?\d[\d,]*(?:\.\d+)?", s or ""))


class OCRModule(AIModule):
    name = "ocr"

    def _run(self, image, expected: dict | None = None) -> AnalysisResult:
        if image is None:
            raise BackendUnavailable("no image")
        backend = self.manager.ocr_backend()
        key = self.manager.cache_key("ocr", image if isinstance(image, (bytes, bytearray))
                                     else repr(image))
        data = self.manager.cached(key, lambda: backend.extract_text(image))

        text = data.get("text", "")
        warnings = self._compare(text, expected or {})
        score = round(float(data.get("mean_confidence", 0.0)) * 100, 1)
        expl = (f"Extracted {len(data.get('lines', []))} text region(s) from the creative."
                if text else "No legible text detected on the creative.")
        if warnings:
            expl += " Mismatches vs. your input: " + "; ".join(w["message"] for w in warnings)
        return AnalysisResult(
            source=data.get("source", Source.PADDLE_OCR),
            score=score,
            confidence=float(data.get("mean_confidence", 0.0)),
            explanation=expl,
            metadata={"text": text, "lines": data.get("lines", []),
                      "mismatches": warnings},
        )

    def _fallback(self, image, expected: dict | None = None) -> AnalysisResult:
        return AnalysisResult.unavailable(
            "On-creative text extraction requires the OCR model (PaddleOCR) — "
            "not enabled, so image text is Unknown.",
            source=Source.UNKNOWN)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _compare(ocr_text: str, expected: dict) -> list[dict[str, Any]]:
        warn: list[dict[str, Any]] = []
        ocr_l = _norm(ocr_text)
        if not ocr_l:
            return warn

        # Discount percentage mismatch
        exp_disc = expected.get("discount_pct")
        img_pcts = _pct(ocr_text)
        if exp_disc and img_pcts and str(int(exp_disc)) not in img_pcts:
            warn.append({"field": "discount", "severity": "medium",
                         "message": f"creative shows {sorted(img_pcts)}% but campaign "
                                    f"discount is {int(exp_disc)}%"})

        # CTA present on image?
        cta = _norm(expected.get("cta", ""))
        if cta and cta not in ocr_l and len(cta) > 2:
            warn.append({"field": "cta", "severity": "low",
                         "message": f"CTA '{expected.get('cta')}' not found in creative text"})

        # Headline echo (soft check — at least some key words present)
        head = _norm(expected.get("headline", ""))
        if head:
            words = [w for w in head.split() if len(w) > 3]
            if words and not any(w in ocr_l for w in words):
                warn.append({"field": "headline", "severity": "low",
                             "message": "headline wording does not appear on the creative"})
        return warn
