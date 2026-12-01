"""
ai/modules/vision.py  (spec STEP 1)
-----------------------------------
Creative Quality analysis.

  * _run     : Vision-Language model (Qwen2.5-VL / InternVL / API VLM) — semantic
               reading of product visibility, composition, branding, hierarchy,
               clutter, whitespace, contrast, lighting, logo/CTA visibility,
               text density, dominant colours, aesthetic quality.
  * _fallback: the existing classical-CV extractor (image_features) — kept intact,
               labelled "Computer vision" so the source stays truthful.

Returns AnalysisResult where metadata always contains the full feature dict the
rest of the app already expects (``image_quality_score`` etc.), so nothing
downstream breaks whichever backend runs.
"""

from __future__ import annotations

from typing import Any

from image_features import extract_image_features
from ..base import AIModule, AnalysisResult, BackendUnavailable, Source


# Map the VLM's rich attributes onto the feature keys the app already consumes,
# so metadata is drop-in compatible with the classical extractor.
_VLM_TO_FEATURES = {
    "brightness_score": "lighting",
    "contrast_score": "contrast",
    "sharpness_score": "aesthetic_quality",
    "text_density_score": "text_density",
    "visual_balance_score": "visual_balance",
    "brand_visibility_score": "branding",
}


class VisionModule(AIModule):
    name = "vision"

    # -------------------------------------------------------------- model --
    def _run(self, image) -> AnalysisResult:
        if image is None:
            raise BackendUnavailable("no image")
        backend = self.manager.vision_backend()
        key = self.manager.cache_key("vision", getattr(backend, "model_name", "?"),
                                     image if isinstance(image, (bytes, bytearray)) else repr(image))
        data = self.manager.cached(key, lambda: backend.analyze_creative(image))

        score = data.get("creative_quality")
        if score is None:
            return AnalysisResult.unavailable(
                data.get("explanation", "Model could not read the creative."),
                source=data.get("_source", Source.QWEN_VL))

        # Build a feature dict compatible with the classical extractor + extras.
        feats: dict[str, Any] = {"image_quality_score": float(score)}
        for feat_key, vlm_key in _VLM_TO_FEATURES.items():
            if isinstance(data.get(vlm_key), (int, float)):
                feats[feat_key] = float(data[vlm_key])
        for k in ("product_visibility", "composition", "branding", "visual_hierarchy",
                  "clutter", "whitespace", "logo_visibility", "cta_visibility",
                  "aesthetic_quality"):
            if isinstance(data.get(k), (int, float)):
                feats[k] = float(data[k])
        if isinstance(data.get("dominant_colors"), list) and data["dominant_colors"]:
            feats["dominant_color_hex"] = str(data["dominant_colors"][0])
        feats["observations"] = data.get("observations", [])
        feats["vlm_attributes"] = {k: data.get(k) for k in (
            "product_visibility", "composition", "branding", "visual_balance",
            "visual_hierarchy", "clutter", "whitespace", "contrast", "lighting",
            "logo_visibility", "cta_visibility", "text_density", "aesthetic_quality")}

        conf = float(data.get("confidence") or 0.0)
        return AnalysisResult(
            source=data.get("_source", Source.QWEN_VL),
            score=float(score),
            confidence=conf if conf > 0 else 0.0,
            explanation=data.get("explanation", "Vision-language assessment of the creative."),
            metadata=feats,
        )

    # ---------------------------------------------------------- heuristic --
    def _fallback(self, image) -> AnalysisResult:
        if image is None:
            return AnalysisResult.unavailable(
                "No creative uploaded — creative quality cannot be assessed.",
                source=Source.COMPUTER_VISION)
        try:
            feats = extract_image_features(image)
        except Exception as exc:
            return AnalysisResult.unavailable(
                f"Creative could not be processed ({exc}).", source=Source.COMPUTER_VISION)

        score = float(feats.get("image_quality_score", 0.0))
        expl = (f"Classical image analysis: sharpness {feats.get('sharpness_score')}, "
                f"contrast {feats.get('contrast_score')}, brightness "
                f"{feats.get('brightness_score')}, clutter proxy "
                f"{feats.get('text_density_score')} (lower is cleaner).")
        return AnalysisResult(
            source=Source.COMPUTER_VISION, score=score, explanation=expl, metadata=feats)
