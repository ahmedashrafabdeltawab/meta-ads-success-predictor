"""
learning_engine.py
------------------
Continuous Learning from Real Campaign Results.

The assistant does not stop learning after a prediction. Once a campaign has run
on Meta, the advertiser can submit the actual results. Each completed campaign
becomes a new training sample:

    Original inputs + Creative + Copy + Audience + Budget + Placement
    + Prediction + Actual Meta results   ->   one learning record

Records accumulate in a growing dataset. The model is NOT retrained after every
campaign. Instead the pipeline is:

    Collect campaigns -> Validate data -> Retrain periodically -> Deploy update

This module owns:
  * the actual-results schema (ACTUAL_FIELDS),
  * prediction-vs-reality comparison (build_comparison),
  * the growing dataset store (record_sample / load_samples),
  * learning statistics for the dashboard (learning_stats),
  * retraining orchestration (should_retrain / validate_dataset / retrain).
"""

from __future__ import annotations

import json
import os
from datetime import datetime

import pandas as pd

from feature_engineering import FEATURE_ORDER, TARGET
from utils import MODELS_DIR, SAMPLE_DATA_DIR, DATA_PATH, MODEL_PATH

LEARNING_PATH = os.path.join(SAMPLE_DATA_DIR, "learning_dataset.csv")
STATE_PATH = os.path.join(MODELS_DIR, "learning_state.json")

# Retrain only after this many *new* real campaigns have accumulated.
RETRAIN_THRESHOLD = 25


# ---------------------------------------------------------------------------
# Actual-results schema (the form the user fills after the campaign has run)
# ---------------------------------------------------------------------------
# (key, label, kind, unit)  kind: "int" | "float" | "money" | "pct" | "choice"
ACTUAL_FIELDS: list[dict] = [
    {"key": "impressions", "label": "Impressions", "kind": "int", "unit": ""},
    {"key": "reach", "label": "Reach", "kind": "int", "unit": ""},
    {"key": "clicks", "label": "Clicks", "kind": "int", "unit": ""},
    {"key": "ctr", "label": "CTR", "kind": "pct", "unit": "%"},
    {"key": "cpc", "label": "CPC", "kind": "money", "unit": ""},
    {"key": "cpm", "label": "CPM", "kind": "money", "unit": ""},
    {"key": "purchases", "label": "Purchases", "kind": "int", "unit": ""},
    {"key": "conversion_rate", "label": "Conversion Rate", "kind": "pct", "unit": "%"},
    {"key": "roas", "label": "ROAS", "kind": "float", "unit": "x"},
    {"key": "cost_per_purchase", "label": "Cost per Purchase", "kind": "money", "unit": ""},
    {"key": "spend", "label": "Spend", "kind": "money", "unit": ""},
    {"key": "revenue", "label": "Revenue", "kind": "money", "unit": ""},
    {"key": "campaign_status", "label": "Campaign Status", "kind": "choice",
     "unit": "", "options": ["Completed", "Active", "Paused", "Stopped"]},
    {"key": "meta_approval_status", "label": "Meta Approval Status", "kind": "choice",
     "unit": "", "options": ["Approved", "Approved with limits", "Rejected"]},
]

_NUMERIC_ACTUALS = [f["key"] for f in ACTUAL_FIELDS if f["kind"] != "choice"]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _num(x, default=0.0) -> float:
    try:
        if x in (None, "", "—"):
            return default
        return float(x)
    except (TypeError, ValueError):
        return default


def _accuracy(pred: float, actual: float) -> float:
    """0-100 accuracy of a prediction against reality (100 = exact)."""
    den = max(abs(actual), 1e-6)
    err = abs(pred - actual) / den * 100.0
    return round(max(0.0, 100.0 - err), 1)


def _predicted(a: dict) -> dict:
    """Pull the AI's predicted KPIs from the performance engine (a['performance']).
    Each KPI is only compared if it was actually predicted (available)."""
    perf = a.get("performance", {}) or {}
    km = perf.get("kpi_map", {})
    result = a.get("result", {})

    def val(key):
        k = km.get(key)
        return float(k["value"]) if (k and k.get("available")) else None

    return {
        "success_prob": float(a.get("success", {}).get("score", result.get("success_score", 0.0))),
        "risk": a.get("risk", {}).get("level", "—"),
        "launch": a.get("launch", {}).get("label", "—"),
        "ctr": val("ctr"), "cpc": val("cpc"), "cpm": val("cpm"), "cpa": val("cpa"),
        "cvr": val("cvr"), "roas": val("roas"),
        "purchases": val("purchases"), "revenue": val("revenue"),
    }


def _outcome_success(actuals: dict) -> bool:
    """A campaign counts as a success when it was clearly profitable."""
    roas = _num(actuals.get("roas"))
    spend = _num(actuals.get("spend"))
    revenue = _num(actuals.get("revenue"))
    purchases = _num(actuals.get("purchases"))
    if roas >= 2.0:
        return True
    if spend > 0 and revenue >= spend * 1.8 and purchases > 0:
        return True
    return False


# ---------------------------------------------------------------------------
# Prediction vs Reality
# ---------------------------------------------------------------------------
def build_comparison(a: dict, actuals: dict) -> dict:
    """Compare the AI's prediction against the real Meta results.

    Returns:
        {
          rows: [{metric, predicted, actual, difference, difference_str,
                  accuracy, direction}],   # numeric metrics that were predicted
          actual_only: [{metric, value}],  # real metrics with no prior forecast
          predicted, actuals,              # raw echoes
          outcome_success, predicted_success, outcome_correct, outcome_label,
          overall_accuracy, prediction_error,
        }
    """
    pred = _predicted(a)
    rows: list[dict] = []

    # (label, predicted-key, actual-field, unit, higher_better)
    metric_map = [
        ("CTR", "ctr", "ctr", "%", True),
        ("CPC", "cpc", "cpc", "$", False),
        ("CPM", "cpm", "cpm", "$", False),
        ("CPA", "cpa", "cost_per_purchase", "$", False),
        ("Conversion Rate", "cvr", "conversion_rate", "%", True),
        ("ROAS", "roas", "roas", "x", True),
        ("Purchases", "purchases", "purchases", "", True),
        ("Revenue", "revenue", "revenue", "$", True),
    ]
    for label, pkey, afield, unit, higher in metric_map:
        p = pred.get(pkey)
        act = _num(actuals.get(afield))
        if p is None or act <= 0:
            continue
        abs_err = round(abs(p - act), 2)
        pct_err = round(abs_err / max(abs(act), 1e-6) * 100.0, 1)
        acc = round(max(0.0, 100.0 - pct_err), 1)
        diff = round(act - p, 2)
        direction = "Underestimated" if p < act else ("Overestimated" if p > act else "Exact")
        pfx = "$" if unit == "$" else ""
        sfx = unit if unit in ("%", "x") else ""
        rows.append({
            "metric": label, "predicted": round(p, 2), "actual": round(act, 2),
            "difference": diff, "difference_str": f"{diff:+.2f}{sfx}" if not pfx else f"{diff:+.2f}",
            "absolute_error": abs_err, "percentage_error": pct_err,
            "accuracy": acc, "direction": direction, "unit": unit,
            "pred_str": f"{pfx}{p:,.2f}{sfx}", "actual_str": f"{pfx}{act:,.2f}{sfx}",
        })

    # Outcome & success-score calibration (always available).
    outcome_success = _outcome_success(actuals)
    predicted_success = pred["success_prob"] >= 60.0
    outcome_correct = predicted_success == outcome_success
    prob_accuracy = _accuracy(pred["success_prob"], 100.0 if outcome_success else 0.0)

    accs = [r["accuracy"] for r in rows] + [prob_accuracy]
    overall_accuracy = round(sum(accs) / len(accs), 1) if accs else prob_accuracy
    prediction_error = round(100.0 - overall_accuracy, 1)
    mean_abs_pct_error = round(sum(r["percentage_error"] for r in rows) / len(rows), 1) if rows else None

    # Comparison chart data (predicted vs actual, normalised per-metric to 100).
    chart = [{"metric": r["metric"], "predicted": r["predicted"], "actual": r["actual"],
              "accuracy": r["accuracy"]} for r in rows]

    actual_only = []
    for f in ACTUAL_FIELDS:
        if f["key"] in ("ctr", "roas", "conversion_rate"):
            continue
        v = actuals.get(f["key"])
        if v in (None, "", 0, 0.0) and f["kind"] != "choice":
            continue
        actual_only.append({"metric": f["label"], "value": v, "unit": f.get("unit", "")})

    return {
        "rows": rows, "actual_only": actual_only, "chart": chart,
        "predicted": pred, "actuals": actuals,
        "outcome_success": outcome_success, "predicted_success": predicted_success,
        "outcome_correct": outcome_correct,
        "outcome_label": "Success" if outcome_success else "Underperformed",
        "prob_accuracy": prob_accuracy,
        "overall_accuracy": overall_accuracy, "prediction_error": prediction_error,
        "mean_abs_pct_error": mean_abs_pct_error,
    }


# ---------------------------------------------------------------------------
# Growing dataset store
# ---------------------------------------------------------------------------
def build_sample_row(a: dict, actuals: dict, comparison: dict) -> dict:
    """Build the learning-sample row (raw history + validated dataset share this shape)."""
    inputs = a.get("inputs", {})
    form = a.get("form", {})
    pred = comparison["predicted"]

    row: dict = {"recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                 "campaign_name": a.get("campaign_name", form.get("campaign_name", "Untitled Campaign"))}

    # Original model inputs (so the sample can rejoin training) ------------
    for feat in FEATURE_ORDER:
        row[feat] = inputs.get(feat)

    # Human-readable context ----------------------------------------------
    row.update({
        "headline": form.get("headline", ""),
        "primary_text": (form.get("primary_text", "") or "")[:400],
        "cta": form.get("cta", ""),
        "product_category": form.get("product_category", inputs.get("product_category", "")),
        "country": form.get("country", inputs.get("country", "")),
        "campaign_objective": form.get("campaign_objective", inputs.get("campaign_objective", "")),
        "audience_type": form.get("audience_type", inputs.get("audience_type", "")),
        "placement": form.get("placement", inputs.get("placement", "")),
        "daily_budget": inputs.get("daily_budget"),
        "creative_quality": (a.get("image") or {}).get("image_quality_score"),
        "copy_score": (a.get("copy") or {}).get("overall_score"),
    })

    # Prediction snapshot (all predicted KPIs) -----------------------------
    row.update({
        "pred_success_prob": pred["success_prob"], "pred_risk": pred["risk"],
        "pred_launch": pred["launch"],
        "pred_ctr": pred["ctr"], "pred_cpc": pred["cpc"], "pred_cpm": pred["cpm"],
        "pred_cpa": pred["cpa"], "pred_cvr": pred["cvr"], "pred_roas": pred["roas"],
        "pred_purchases": pred["purchases"], "pred_revenue": pred["revenue"],
    })
    # Signature for duplicate detection during training-data validation.
    try:
        from training_validation import campaign_signature
        row["campaign_signature"] = campaign_signature(
            {"headline": form.get("headline", ""),
             "product_category": row["product_category"], "country": row["country"]}, actuals)
    except Exception:
        row["campaign_signature"] = ""

    # Actual Meta results --------------------------------------------------
    for f in ACTUAL_FIELDS:
        row[f"actual_{f['key']}"] = actuals.get(f["key"])

    # Learning labels ------------------------------------------------------
    row.update({
        "outcome_success": int(comparison["outcome_success"]),
        "overall_accuracy": comparison["overall_accuracy"],
        "prediction_error": comparison["prediction_error"],
        "merged": 0,  # 0 = not yet folded into a trained model
    })
    return row


def record_sample(a: dict, actuals: dict, comparison: dict) -> int:
    """Persist one completed campaign to the RAW history. Returns dataset size."""
    row = build_sample_row(a, actuals, comparison)
    df = pd.DataFrame([row])
    if os.path.exists(LEARNING_PATH):
        df.to_csv(LEARNING_PATH, mode="a", header=False, index=False)
    else:
        df.to_csv(LEARNING_PATH, index=False)

    size = len(load_samples())
    _touch_state(dataset_size=size)
    return size


def load_samples() -> pd.DataFrame:
    if not os.path.exists(LEARNING_PATH):
        return pd.DataFrame()
    try:
        return pd.read_csv(LEARNING_PATH)
    except Exception:
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Learning state (versions, training history)
# ---------------------------------------------------------------------------
def get_state() -> dict:
    if os.path.exists(STATE_PATH):
        try:
            with open(STATE_PATH, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            pass
    return {
        "model_version": "v1.0",
        "last_training_date": None,
        "trained_learning_rows": 0,
        "dataset_size": 0,
        "accuracy_history": [],   # [{date, samples, accuracy}]
    }


def save_state(state: dict) -> None:
    with open(STATE_PATH, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)


def _touch_state(dataset_size: int | None = None) -> None:
    st = get_state()
    if dataset_size is not None:
        st["dataset_size"] = dataset_size
    save_state(st)


def _bump_version(v: str) -> str:
    try:
        major, minor = v.lstrip("v").split(".")
        return f"v{major}.{int(minor) + 1}"
    except Exception:
        return "v1.1"


# ---------------------------------------------------------------------------
# Dashboard statistics
# ---------------------------------------------------------------------------
def learning_stats(predictor=None) -> dict:
    df = load_samples()
    st = get_state()
    total = len(df)

    avg_acc = round(float(df["overall_accuracy"].mean()), 1) if total else None
    avg_err = round(float(df["prediction_error"].mean()), 1) if total else None

    # Accuracy trend: cumulative mean accuracy as samples accrue.
    trend = []
    if total:
        acc = df["overall_accuracy"].tolist()
        running = 0.0
        for i, v in enumerate(acc, 1):
            running += v
            trend.append({"n": i, "accuracy": round(running / i, 1)})

    recent = []
    if total:
        cols = ["recorded_at", "product_category", "pred_success_prob",
                "outcome_success", "overall_accuracy"]
        have = [c for c in cols if c in df.columns]
        recent = df[have].tail(6).iloc[::-1].to_dict("records")

    trained_at = getattr(predictor, "trained_at", None) if predictor else None
    dataset_size = total  # learning corpus size
    base_rows = 0
    try:
        if os.path.exists(DATA_PATH):
            base_rows = sum(1 for _ in open(DATA_PATH, encoding="utf-8")) - 1
    except Exception:
        base_rows = 0

    try:
        from training_validation import validated_size as _vsize
        vsize = _vsize()
    except Exception:
        vsize = 0
    new_validated = max(0, vsize - int(st.get("trained_validated_rows", 0)))

    return {
        "total_learned": total,                 # raw history (every campaign)
        "validated_size": vsize,                # validated training dataset
        "prediction_accuracy": avg_acc,
        "avg_error": avg_err,
        "last_training_date": st.get("last_training_date") or trained_at,
        "model_version": st.get("model_version", "v1.0"),
        "dataset_size": dataset_size,
        "training_corpus": base_rows + vsize,   # base benchmark + validated only
        "recent_samples": recent,
        "accuracy_trend": trend,
        "new_since_training": new_validated,     # new *validated* since last train
        "retrain_threshold": RETRAIN_THRESHOLD,
        "ready_to_retrain": new_validated >= RETRAIN_THRESHOLD,
    }


# ---------------------------------------------------------------------------
# Retraining orchestration:  Collect -> Validate -> Retrain -> Deploy
# ---------------------------------------------------------------------------
def should_retrain(threshold: int = RETRAIN_THRESHOLD) -> bool:
    """Retrain only on NEW *validated* campaigns — never on raw history."""
    from training_validation import validated_size
    st = get_state()
    new = validated_size() - int(st.get("trained_validated_rows", 0))
    return new >= threshold


def validate_dataset() -> dict:
    """Basic data-quality gate before any retraining."""
    df = load_samples()
    issues: list[str] = []
    if df.empty:
        return {"ok": False, "rows": 0, "issues": ["No learning samples collected yet."]}
    # Rows with a usable outcome and at least one real metric.
    usable = df[df.get("actual_spend", pd.Series([0] * len(df))).fillna(0).astype(float) >= 0]
    if "outcome_success" not in df.columns:
        issues.append("Missing outcome labels.")
    n_success = int(df.get("outcome_success", pd.Series(dtype=int)).fillna(0).sum())
    if 0 < len(df) and (n_success == 0 or n_success == len(df)):
        issues.append("Outcomes are single-class — need both winners and underperformers "
                      "for balanced learning.")
    return {"ok": len(issues) == 0, "rows": len(df), "usable": len(usable),
            "successes": n_success, "issues": issues}


def _to_training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Turn learning samples into training rows: reuse the original inputs but
    OVERRIDE the historical signals with the *real* measured results, and label
    with the true outcome. This is where reality replaces assumption."""
    rows = []
    for _, r in df.iterrows():
        row = {feat: r.get(feat) for feat in FEATURE_ORDER}
        # Replace historical priors with what actually happened.
        if pd.notna(r.get("actual_ctr")) and _num(r.get("actual_ctr")) > 0:
            row["historical_ctr"] = _num(r["actual_ctr"])
        if pd.notna(r.get("actual_roas")) and _num(r.get("actual_roas")) > 0:
            row["historical_roas"] = _num(r["actual_roas"])
        if pd.notna(r.get("actual_conversion_rate")) and _num(r.get("actual_conversion_rate")) > 0:
            row["previous_conversion_rate"] = _num(r["actual_conversion_rate"])
        if pd.notna(r.get("actual_purchases")) and _num(r.get("actual_purchases")) > 0:
            row["historical_purchases"] = _num(r["actual_purchases"])
        row[TARGET] = int(_num(r.get("outcome_success")))
        rows.append(row)
    return pd.DataFrame(rows)


def retrain(train_fn=None, min_new: int = RETRAIN_THRESHOLD, force: bool = False) -> dict:
    """Periodic, offline model update.

    Folds any *new* real campaigns into the training corpus, retrains, bumps the
    model version and records the accuracy. Deliberately NOT called per campaign.

    train_fn: callable retraining the model (defaults to train.train). Injected
    so callers/tests can substitute a fast stand-in.
    Uses ONLY the validated training dataset — never raw campaign history.
    Returns a status dict; never raises into the UI.
    """
    from training_validation import load_validated
    val_df = load_validated()
    st = get_state()
    already = int(st.get("trained_validated_rows", 0))
    new = len(val_df) - already
    if not force and new < min_new:
        return {"status": "skipped", "reason": "not_enough_new_validated",
                "new": new, "needed": min_new}
    if val_df.empty and not force:
        return {"status": "blocked", "reason": "no_validated_data"}

    # Fold ONLY the new validated campaigns into the training dataset.
    added = 0
    try:
        new_rows = val_df.iloc[already:] if already < len(val_df) else val_df.iloc[0:0]
        if not new_rows.empty and os.path.exists(DATA_PATH):
            base = pd.read_csv(DATA_PATH)
            train_rows = _to_training_rows(new_rows)
            merged = pd.concat([base, train_rows], ignore_index=True)
            merged.to_csv(DATA_PATH, index=False)
            added = len(train_rows)
    except Exception as exc:
        return {"status": "error", "reason": f"merge_failed: {exc}"}

    # Retrain (deploy the updated model).
    try:
        if train_fn is None:
            from train import train as train_fn  # lazy: heavy import
        bundle = train_fn()
        acc = float(bundle.get("metrics", {}).get("roc_auc", 0.0)) if isinstance(bundle, dict) else 0.0
    except Exception as exc:
        return {"status": "error", "reason": f"training_failed: {exc}"}

    st["model_version"] = _bump_version(st.get("model_version", "v1.0"))
    st["last_training_date"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st["trained_validated_rows"] = len(val_df)
    hist = st.get("accuracy_history", [])
    hist.append({"date": st["last_training_date"], "samples": len(val_df),
                 "accuracy": round(acc * 100, 1)})
    st["accuracy_history"] = hist[-50:]
    save_state(st)

    return {"status": "deployed", "added_to_training": added,
            "model_version": st["model_version"], "roc_auc": round(acc, 4),
            "validated_size": len(val_df)}
