"""
ai/backends/local_ocr.py
------------------------
Local OCR backend (spec STEP 2): PaddleOCR preferred. Extracts on-creative text
so the pipeline can compare what the image *says* against what the user typed,
and warn on mismatch. Lazy-loaded; raises BackendUnavailable when paddleocr is
not installed so the OCR module degrades to "text extraction unavailable".

Enable with:  pip install paddleocr paddlepaddle   (CPU wheels are fine)
              AI_PROVIDER=local  AI_ENABLE=ocr
"""

from __future__ import annotations

import io
from typing import Any

from ..base import BackendUnavailable, Source


class LocalOCRBackend:
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model_name = Source.PADDLE_OCR
        self._ocr = None
        self._load()

    def _load(self) -> None:
        try:
            from paddleocr import PaddleOCR
        except Exception as exc:
            raise BackendUnavailable(f"paddleocr not installed: {exc}")
        try:
            self._ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        except TypeError:
            # newer paddleocr dropped show_log
            self._ocr = PaddleOCR(use_angle_cls=True, lang="en")
        except Exception as exc:
            raise BackendUnavailable(f"could not init PaddleOCR: {exc}")

    def extract_text(self, image) -> dict[str, Any]:
        """Return {text, lines:[{text, confidence}], mean_confidence, source}."""
        import numpy as np
        from PIL import Image

        if isinstance(image, (bytes, bytearray)):
            pil = Image.open(io.BytesIO(image)).convert("RGB")
        elif isinstance(image, str):
            pil = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            pil = image.convert("RGB")
        else:
            raise BackendUnavailable("unsupported image type for OCR")

        arr = np.array(pil)
        try:
            result = self._ocr.ocr(arr, cls=True)
        except Exception as exc:
            raise BackendUnavailable(f"OCR inference failed: {exc}")

        lines: list[dict[str, Any]] = []
        # PaddleOCR returns [[ [box, (text, conf)], ... ]]
        for page in (result or []):
            for entry in (page or []):
                try:
                    txt, conf = entry[1][0], float(entry[1][1])
                except Exception:
                    continue
                if txt and txt.strip():
                    lines.append({"text": txt.strip(), "confidence": conf})

        mean_conf = (sum(l["confidence"] for l in lines) / len(lines)) if lines else 0.0
        return {
            "text": "\n".join(l["text"] for l in lines),
            "lines": lines,
            "mean_confidence": round(mean_conf, 3),
            "source": self.model_name,
        }
