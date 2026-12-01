"""
training_validation.py
----------------------
AI Training Data Validation — a quality gate that decides whether a completed
campaign is trustworthy enough to become training data.

The AI must NOT learn from every campaign automatically. Each completed campaign
flows through:

    Completed Campaign -> Human Review -> AI Data Validation
    -> Quality Assessment -> Approved for Training?  (YES -> Validated Dataset)
                                                      (NO  -> Needs Review / Reject)

Every campaign is scored with a Training Quality Score (0-100) across:
    Data Completeness · Performance Reliability · Policy Status · Tracking Quality
    · Duplicate Detection · Outlier Detection · Human Verification

Two datasets are maintained:
    Dataset 1  Raw Campaign History      — every campaign (learning_dataset.csv)
    Dataset 2  Validated Training Dataset — approved only (validated_training_dataset.csv)

Model retraining must use ONLY the validated dataset.
"""

from __future__ import annotations

import hashlib
import os
from datetime import datetime

import pandas as pd

from utils import SAMPLE_DATA_DIR

VALIDATED_PATH = os.path.join(SAMPLE_DATA_DIR, "validated_training_dataset.csv")

# Realistic KPI bounds for outlier detection.
_BOUNDS = {
    "ctr": (0.05, 25.0, "CTR"),
    "roas": (0.0, 40.0, "ROAS"),
    "conversion_rate": (0.0, 45.0, "Conversion Rate"),
    "cpc": (0.005, 100.0, "CPC"),
    "cpm": (0.2, 300.0, "CPM"),
}
# Fields required for a campaign to be usable for training.
_REQUIRED = [("roas", "ROAS"), ("purchases", "Purchases"), ("conversion_rate", "Conversion Rate"),
             ("ctr", "CTR"), ("spend", "Spend"), ("revenue", "Revenue"),
             ("impressions", "Impressions"), ("clicks", "Clicks")]

_STATUS = {
    "excellent": ("🟢 Excellent Training Sample", "excellent"),
    "good": ("🟢 Good Training Sample", "good"),
    "acceptable": ("🟡 Acceptable", "acceptable"),
    "review": ("🟠 Needs Review", "review"),
    "reject": ("🔴 Reject", "reject"),
}


def _num(x, d=0.0) -> float:
    try:
        if x in (None, "", "—"):
            return d
        return float(x)
    except (TypeError, ValueError):
        return d


def _check(name, ok, weight, detail=""):
    return {"name": name, "ok": bool(ok), "weight": weight, "detail": detail,
            "score": 100.0 if ok else 0.0}


def campaign_signature(context: dict, actuals: dict) -> str:
    """Stable fingerprint for duplicate detection."""
    key = "|".join(str(x) for x in [
        context.get("headline", ""), context.get("product_category", ""),
        context.get("country", ""), round(_num(actuals.get("spend")), 0),
        round(_num(actuals.get("revenue")), 0), round(_num(actuals.get("purchases")), 0)])
    return hashlib.sha1(key.encode("utf-8", "replace")).hexdigest()[:16]


def validate_campaign(actuals: dict, context: dict, *, human_verified: bool = False,
                      raw_df: pd.DataFrame | None = None) -> dict:
    """Assess a completed campaign for training suitability.

    Returns {training_quality_score, training_confidence, status, status_key,
             checks[], reasons[], recommendation, approved, human_verified}.
    """
    reasons: list[str] = []
    partial: list[dict] = []
    hard_reject = False

    # 1. Data Completeness ------------------------------------------------
    present = 0
    for key, label in _REQUIRED:
        if _num(actuals.get(key)) > 0:
            present += 1
        else:
            reasons.append(f"Missing {label}")
    completeness = present / len(_REQUIRED) * 100.0
    partial.append({"name": "Data Completeness", "weight": 0.25, "score": completeness,
                    "ok": completeness >= 75,
                    "detail": f"{present}/{len(_REQUIRED)} required metrics present"})

    # 2. Performance Reliability (internal consistency) -------------------
    impressions = _num(actuals.get("impressions"))
    reach = _num(actuals.get("reach"))
    clicks = _num(actuals.get("clicks"))
    spend = _num(actuals.get("spend"))
    revenue = _num(actuals.get("revenue"))
    purchases = _num(actuals.get("purchases"))
    ctr = _num(actuals.get("ctr"))
    roas = _num(actuals.get("roas"))
    cvr = _num(actuals.get("conversion_rate"))

    consistency = 100.0
    def _inconsistent(cond, msg, penalty, hard=False):
        nonlocal consistency, hard_reject
        if cond:
            consistency -= penalty
            reasons.append(msg)
            if hard:
                hard_reject = True

    _inconsistent(impressions > 0 and clicks > impressions,
                  "More clicks than impressions (measurement error)", 60, hard=True)
    _inconsistent(impressions > 0 and reach > impressions * 1.05,
                  "Reach exceeds impressions (measurement error)", 25)
    if impressions > 0 and clicks > 0 and ctr > 0:
        implied = clicks / impressions * 100.0
        _inconsistent(abs(implied - ctr) > max(0.5, ctr * 0.5),
                      "Reported CTR inconsistent with clicks/impressions", 20)
    if spend > 0 and revenue > 0 and roas > 0:
        implied = revenue / spend
        _inconsistent(abs(implied - roas) > max(0.3, roas * 0.35),
                      "Reported ROAS inconsistent with revenue/spend", 20)
    if clicks > 0 and purchases > 0 and cvr > 0:
        implied = purchases / clicks * 100.0
        _inconsistent(abs(implied - cvr) > max(0.7, cvr * 0.6),
                      "Conversion rate inconsistent with purchases/clicks", 15)
    consistency = max(0.0, consistency)
    partial.append({"name": "Performance Reliability", "weight": 0.22, "score": consistency,
                    "ok": consistency >= 70, "detail": "Metrics internally consistent"
                    if consistency >= 70 else "Possible measurement error"})

    # 3. Policy Status ----------------------------------------------------
    approval = str(actuals.get("meta_approval_status", context.get("policy_status", ""))).lower()
    policy_ok = "reject" not in approval
    if not policy_ok:
        reasons.append("Campaign was rejected by Meta")
        hard_reject = True
    partial.append({"name": "Policy Status", "weight": 0.10,
                    "score": 100.0 if policy_ok else 0.0, "ok": policy_ok,
                    "detail": actuals.get("meta_approval_status", "Unknown")})

    # 4. Tracking Quality -------------------------------------------------
    tracking = 100.0
    if spend > 0 and purchases <= 0 and revenue <= 0:
        tracking = 30.0
        reasons.append("Tracking data incomplete (spend recorded but no conversions)")
    elif purchases > 0 and clicks > 0 and purchases > clicks:
        tracking = 40.0
        reasons.append("More purchases than clicks (tracking error)")
    partial.append({"name": "Tracking Quality", "weight": 0.15, "score": tracking,
                    "ok": tracking >= 70, "detail": "Conversion events look reliable"
                    if tracking >= 70 else "Conversion tracking looks unreliable"})

    # 5. Duplicate Detection ---------------------------------------------
    sig = campaign_signature(context, actuals)
    is_dup = False
    if raw_df is not None and not raw_df.empty and "campaign_signature" in raw_df.columns:
        is_dup = sig in set(raw_df["campaign_signature"].astype(str))
    if is_dup:
        reasons.append("Duplicate campaign (already stored)")
        hard_reject = True
    partial.append({"name": "Duplicate Detection", "weight": 0.10,
                    "score": 0.0 if is_dup else 100.0, "ok": not is_dup,
                    "detail": "Duplicate found" if is_dup else "Unique campaign"})

    # 6. Outlier Detection -----------------------------------------------
    outlier_ok = True
    for key, (lo, hi, label) in _BOUNDS.items():
        v = _num(actuals.get(key))
        if v <= 0:
            continue
        if v < lo or v > hi:
            outlier_ok = False
            reasons.append(f"{label} outside expected range ({v:g})")
    partial.append({"name": "Outlier Detection", "weight": 0.10,
                    "score": 100.0 if outlier_ok else 0.0, "ok": outlier_ok,
                    "detail": "KPI values realistic" if outlier_ok else "Unrealistic KPI value(s)"})

    # 7. Human Verification (gate) ---------------------------------------
    partial.append({"name": "Human Verification", "weight": 0.08,
                    "score": 100.0 if human_verified else 0.0, "ok": human_verified,
                    "detail": "Reviewer verified" if human_verified else "Awaiting human review"})

    # ---- Aggregate weighted Training Quality Score ----------------------
    wsum = sum(c["weight"] for c in partial) or 1.0
    score = sum(c["score"] * c["weight"] for c in partial) / wsum

    # Confidence in the *assessment* itself scales with data completeness.
    training_confidence = round(min(0.95, 0.4 + completeness / 100.0 * 0.55), 2)

    # ---- Status decision -----------------------------------------------
    if hard_reject or score < 40:
        status_key = "reject"
    elif not human_verified or score < 65:
        status_key = "review"
    elif score < 75:
        status_key = "acceptable"
    elif score < 90:
        status_key = "good"
    else:
        status_key = "excellent"

    approved = status_key in ("excellent", "good", "acceptable") and human_verified and not hard_reject
    label = _STATUS[status_key][0]

    if status_key == "reject":
        recommendation = "Do NOT use this campaign for training."
    elif status_key == "review":
        recommendation = ("Needs human review before it can be used for training."
                          if not human_verified else "Improve data quality before using for training.")
    else:
        recommendation = "Approved — safe to add to the validated training dataset."

    if not reasons:
        reasons = ["All quality checks passed."]

    return {
        "training_quality_score": round(score, 1),
        "training_confidence": training_confidence,
        "training_confidence_pct": int(round(training_confidence * 100)),
        "status": label, "status_key": status_key,
        "checks": partial, "reasons": reasons, "recommendation": recommendation,
        "approved": approved, "human_verified": human_verified,
        "signature": sig,
    }


# ---------------------------------------------------------------------------
# Validated Training Dataset (Dataset 2)
# ---------------------------------------------------------------------------
def append_validated(row: dict) -> int:
    """Append an approved campaign row to the validated dataset. Returns its size."""
    df = pd.DataFrame([{**row, "validated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}])
    if os.path.exists(VALIDATED_PATH):
        df.to_csv(VALIDATED_PATH, mode="a", header=False, index=False)
    else:
        df.to_csv(VALIDATED_PATH, index=False)
    return validated_size()


def load_validated() -> pd.DataFrame:
    if not os.path.exists(VALIDATED_PATH):
        return pd.DataFrame()
    try:
        return pd.read_csv(VALIDATED_PATH)
    except Exception:
        return pd.DataFrame()


def validated_size() -> int:
    return len(load_validated())
