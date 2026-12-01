"""
image_features.py
-----------------
Lightweight, classical (non-deep-learning) creative image analysis using
OpenCV / Pillow / NumPy. Extracts brightness, contrast, sharpness, aspect
ratio, resolution and the dominant colour. A placeholder is included for future
CLIP embeddings so the pipeline is ready to extend.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image


def _to_bgr(image) -> np.ndarray:
    """Accept a PIL image, path, bytes or ndarray and return a BGR uint8 array."""
    if isinstance(image, (bytes, bytearray)):
        image = Image.open(io.BytesIO(image))
    if isinstance(image, str):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        image = image.convert("RGB")
        arr = np.array(image)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        return image
    raise TypeError(f"Unsupported image type: {type(image)}")


def _dominant_color(bgr: np.ndarray, k: int = 4) -> tuple[str, tuple[int, int, int]]:
    """Return the dominant colour as (hex, (r,g,b)) using k-means clustering."""
    small = cv2.resize(bgr, (80, 80), interpolation=cv2.INTER_AREA)
    pixels = small.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    k = int(min(k, max(1, len(np.unique(pixels, axis=0)))))
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=k)
    dominant = centers[np.argmax(counts)]
    b, g, r = [int(round(c)) for c in dominant]
    return f"#{r:02x}{g:02x}{b:02x}", (r, g, b)


def extract_image_features(image) -> dict:
    """
    Extract classical creative-quality features from an image.

    Returns a dict with:
        width, height, aspect_ratio, megapixels,
        brightness (0-255), contrast (std of luminance),
        sharpness (variance of Laplacian),
        colorfulness, dominant_color_hex, dominant_color_rgb,
        brightness_score / contrast_score / sharpness_score (0-100),
        image_quality_score (0-100 heuristic blend).
    """
    bgr = _to_bgr(image)
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Colorfulness (Hasler & Susstrunk metric)
    b, g, r = cv2.split(bgr.astype("float"))
    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)
    colorfulness = float(
        np.sqrt(rg.std() ** 2 + yb.std() ** 2)
        + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    )

    dom_hex, dom_rgb = _dominant_color(bgr)
    aspect_ratio = round(w / h, 3) if h else 0.0
    megapixels = round((w * h) / 1_000_000, 2)

    # Heuristic sub-scores (0-100). Ideal brightness ~ 120-160.
    brightness_score = float(np.clip(100 - abs(brightness - 140) / 140 * 100, 0, 100))
    contrast_score = float(np.clip(contrast / 70 * 100, 0, 100))
    sharpness_score = float(np.clip(np.log1p(sharpness) / np.log1p(1500) * 100, 0, 100))
    resolution_score = float(np.clip(megapixels / 2.0 * 100, 0, 100))

    # --- Text density (proxy via edge density) -------------------------
    # Busy, text-heavy creatives have a high proportion of strong edges.
    edges = cv2.Canny(gray, 100, 200)
    edge_ratio = float(edges.mean() / 255.0)
    text_density_score = float(np.clip(edge_ratio * 320, 0, 100))  # higher = busier (worse)

    # --- Visual balance (how centred the visual mass is) ---------------
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    total = mag.sum()
    if total > 0:
        ys, xs = np.mgrid[0:mag.shape[0], 0:mag.shape[1]]
        cx = (mag * xs).sum() / total / max(mag.shape[1] - 1, 1)
        cy = (mag * ys).sum() / total / max(mag.shape[0] - 1, 1)
        dist = float(np.sqrt((cx - 0.5) ** 2 + (cy - 0.5) ** 2))
    else:
        dist = 0.5
    visual_balance_score = float(np.clip(100 - dist / 0.5 * 100, 0, 100))  # centred = high

    # --- Brand visibility (heuristic proxy) ----------------------------
    color_scaled = float(np.clip(colorfulness / 1.2, 0, 100))
    brand_visibility_score = float(np.clip(0.55 * contrast_score + 0.45 * color_scaled, 0, 100))

    image_quality_score = float(np.clip(
        0.28 * sharpness_score
        + 0.22 * contrast_score
        + 0.22 * brightness_score
        + 0.16 * resolution_score
        + 0.12 * (100 - text_density_score),  # reward clean, low-clutter creatives
        0, 100,
    ))

    return {
        "width": int(w),
        "height": int(h),
        "aspect_ratio": aspect_ratio,
        "megapixels": megapixels,
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "sharpness": round(sharpness, 2),
        "colorfulness": round(colorfulness, 2),
        "dominant_color_hex": dom_hex,
        "dominant_color_rgb": dom_rgb,
        "brightness_score": round(brightness_score, 1),
        "contrast_score": round(contrast_score, 1),
        "sharpness_score": round(sharpness_score, 1),
        "resolution_score": round(resolution_score, 1),
        "text_density_score": round(text_density_score, 1),
        "visual_balance_score": round(visual_balance_score, 1),
        "brand_visibility_score": round(brand_visibility_score, 1),
        "image_quality_score": round(image_quality_score, 1),
    }


def get_clip_embedding(image) -> None:
    """
    Placeholder for future CLIP embedding support.

    When a vision backbone is added, this will return a fixed length semantic
    embedding vector for the creative. It intentionally returns None today so
    callers can feature-detect and degrade gracefully.
    """
    return None
