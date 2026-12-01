"""
predictor.py
------------
Thin, robust wrapper around the trained CatBoost model bundle. Handles loading,
single-row prediction (probability + 0-100 success score + risk level) and
SHAP-based explanations of individual predictions.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from catboost import Pool

from feature_engineering import (
    FEATURE_ORDER,
    CATEGORICAL_COLUMNS,
    align_features,
    build_input_dataframe,
    get_categorical_indices,
    label,
)
from utils import MODEL_PATH, risk_from_probability


class Predictor:
    """Load a trained model bundle and serve predictions / explanations."""

    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.model = bundle["model"]
        self.metrics = bundle.get("metrics", {})
        self.feature_order = bundle.get("feature_order", FEATURE_ORDER)
        self.cat_features = bundle.get("cat_features", CATEGORICAL_COLUMNS)
        self.feature_importance = bundle.get("feature_importance")
        self.roc_curve = bundle.get("roc_curve")
        self.confusion_matrix = bundle.get("confusion_matrix")
        self.trained_at = bundle.get("trained_at")
        self._cat_idx = get_categorical_indices()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: str = MODEL_PATH) -> "Predictor":
        bundle = joblib.load(path)
        return cls(bundle)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def _pool(self, df: pd.DataFrame) -> Pool:
        df = align_features(df)
        return Pool(df, cat_features=self._cat_idx)

    def predict_proba_df(self, df: pd.DataFrame) -> np.ndarray:
        """Return the probability of the positive class for each row."""
        pool = self._pool(df)
        return self.model.predict_proba(pool)[:, 1]

    def predict(self, inputs: dict) -> dict:
        """
        Predict for a single input dict.
        Returns probability (0-1), success_score (0-100), risk level & colour.
        """
        df = build_input_dataframe(inputs)
        proba = float(self.predict_proba_df(df)[0])
        risk, color = risk_from_probability(proba)
        return {
            "probability": proba,
            "success_score": round(proba * 100, 1),
            "prediction": int(proba >= 0.5),
            "risk_level": risk,
            "risk_color": color,
        }

    # ------------------------------------------------------------------
    # Explanation (SHAP)
    # ------------------------------------------------------------------
    def explain(self, inputs: dict, top_n: int = 8) -> dict:
        """
        Compute SHAP values for a single prediction using CatBoost's native
        SHAP implementation. Returns the base value plus ranked positive and
        negative feature contributions.
        """
        df = build_input_dataframe(inputs)
        pool = self._pool(df)

        shap_values = self.model.get_feature_importance(pool, type="ShapValues")
        # Shape: (n_rows, n_features + 1); last column is the base (expected) value.
        row = shap_values[0]
        base_value = float(row[-1])
        contribs = row[:-1]

        records = []
        for feat, val in zip(self.feature_order, contribs):
            records.append({
                "feature": feat,
                "label": label(feat),
                "value": df.iloc[0][feat],
                "shap": float(val),
                "abs": abs(float(val)),
            })
        records.sort(key=lambda r: r["abs"], reverse=True)

        positives = [r for r in records if r["shap"] > 0][:top_n]
        negatives = [r for r in records if r["shap"] < 0][:top_n]

        return {
            "base_value": base_value,
            "records": records,
            "top_positive": positives,
            "top_negative": negatives,
        }

    # ------------------------------------------------------------------
    # Business narrative
    # ------------------------------------------------------------------
    def business_explanation(self, inputs: dict, result: dict, explanation: dict) -> str:
        """Turn the SHAP output into a plain-English business explanation."""
        proba = result["probability"]
        verdict = ("a high chance of success" if proba >= 0.66
                   else "a moderate chance of success" if proba >= 0.40
                   else "a low chance of success")

        pos = explanation["top_positive"][:3]
        neg = explanation["top_negative"][:3]

        def phrase(records):
            return ", ".join(
                f"{r['label'].lower()} ({_fmt_val(r['value'])})" for r in records
            )

        parts = [f"This advertisement has **{verdict}** "
                 f"(success score {result['success_score']:.0f}/100, "
                 f"{result['risk_level'].lower()} risk)."]
        if pos:
            parts.append(f"The strongest positive drivers are {phrase(pos)}.")
        if neg:
            parts.append(f"The main factors holding it back are {phrase(neg)}.")
        return " ".join(parts)


def _fmt_val(v):
    if isinstance(v, float):
        return f"{v:,.1f}"
    return str(v)
