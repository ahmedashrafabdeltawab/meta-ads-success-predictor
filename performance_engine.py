"""
performance_engine.py
---------------------
Predicts real advertising KPIs BEFORE launch, so the platform behaves like an AI
media-buying assistant rather than a generic scorer.

Predicted KPIs (each with value, confidence, source, an explanation of WHY, and a
list of drivers):
    Expected CTR, CPC, CPM, CPA, Conversion Rate, ROAS, Purchases, Revenue

The Success Score is then DERIVED from these business metrics (not an independent
heuristic):
    CTR 20% · ROAS 30% · CPA 20% · Conversion Rate 15%
    · Creative 5% · Copy 5% · Policy 5%
Every metric is normalised to 0-100 before combining. A metric that cannot be
estimated (missing price/budget, etc.) is marked Not Available, excluded from the
weighting, and its weight is redistributed across the metrics that remain. Nothing
is fabricated.

Sources are always explicit:
    "Historical data"  — anchored to a baseline the advertiser supplied
    "ML model"         — informed by the trained success model
    "Heuristic analysis" — transparent estimate from pre-launch signals
"""

from __future__ import annotations

from typing import Any

import numpy as np

SRC_HIST = "Historical data"
SRC_ML = "ML model"
SRC_HEUR = "Heuristic analysis"

# Country cost tiers (relative CPM multiplier). Transparent benchmark, not a claim
# about a specific auction — clearly sourced as a heuristic assumption.
_TIER1 = {"United States", "Canada", "United Kingdom", "Australia", "Germany",
          "Switzerland", "Norway", "Denmark", "Sweden", "Netherlands"}
_TIER2 = {"France", "Italy", "Spain", "Japan", "United Arab Emirates", "Saudi Arabia",
          "Singapore", "Ireland", "Belgium", "Austria", "New Zealand"}
_BASE_CPM = 11.0  # USD, tier-1 baseline before modifiers


def _level(conf: float) -> str:
    return "High" if conf >= 0.75 else ("Medium" if conf >= 0.55 else "Low")


def _kpi(key, label, unit, value, *, available, confidence, source, explanation,
         drivers, higher_better, reason="", fmt=None):
    if value is not None and available:
        if fmt == "money":
            display = f"${value:,.2f}"
        elif fmt == "money0":
            display = f"${value:,.0f}"
        elif fmt == "pct":
            display = f"{value:.2f}%"
        elif fmt == "x":
            display = f"{value:.2f}x"
        elif fmt == "int":
            display = f"{value:,.0f}"
        else:
            display = f"{value:,.2f}"
    else:
        display = "Not Available"
    return {
        "key": key, "label": label, "unit": unit,
        "value": (float(value) if (value is not None and available) else None),
        "display": display, "available": bool(available),
        "reason": reason,
        "confidence": round(float(confidence), 2) if available else 0.0,
        "confidence_pct": int(round(confidence * 100)) if available else 0,
        "confidence_level": _level(confidence) if available else "—",
        "source": source if available else "Not Available",
        "explanation": explanation, "drivers": drivers,
        "higher_better": higher_better,
    }


def _driver(factor: str, direction: str, detail: str = "") -> dict:
    return {"factor": factor, "direction": direction, "detail": detail}


def predict_performance(parts: dict) -> dict:
    """Predict all KPIs. `parts` provides:
        inputs, provided(set), form, copy(dict), creative_score(float|None),
        creative_feats(dict|None), audience_score, offer_score, policy_score,
        landing(dict from scoring), catboost_prob(float 0-1).
    """
    inputs = parts["inputs"]
    provided: set = parts.get("provided", set()) or set()
    form = parts.get("form", {})
    copy = parts.get("copy", {})
    creative_score = parts.get("creative_score")           # None if no creative
    feats = parts.get("creative_feats") or {}
    audience_q = float(parts.get("audience_score", 55.0))
    offer_q = float(parts.get("offer_score", inputs.get("offer_score", 50.0)))
    policy_q = float(parts.get("policy_score", 70.0))
    landing = parts.get("landing", {}) or {}
    cb_prob = float(parts.get("catboost_prob", 0.5))

    copy_overall = float(copy.get("overall_score", 55.0))
    emotion = float(copy.get("emotion_score", 50.0))
    urgency = float(copy.get("urgency_score", 50.0))
    cta = str(form.get("cta", "")).strip()
    cta_strong = cta in {"Shop Now", "Buy Now", "Get Offer", "Sign Up", "Book Now",
                         "Download", "Subscribe", "Order Now"}
    text_density = float(feats.get("text_density_score", 40.0))  # higher = busier = worse

    price = float(inputs.get("product_price", 0) or 0)
    discount = float(inputs.get("discount_pct", 0) or 0)
    price_net = price * (1 - discount / 100.0)
    budget = float(inputs.get("daily_budget", 0) or 0)
    duration = float(inputs.get("campaign_duration", 0) or 0)
    total_spend = budget * duration
    audience_type = str(inputs.get("audience_type", "Broad"))
    country = str(inputs.get("country", ""))
    placement = str(inputs.get("placement", "Feed"))

    kpis: dict[str, dict] = {}

    # ---------------------------------------------------------------- CTR --
    # Relevance/creative/copy raise clicks; heavy on-image text lowers them.
    creative_for_ctr = creative_score if creative_score is not None else copy_overall
    ctr_quality = (0.34 * creative_for_ctr + 0.24 * copy_overall +
                   0.24 * audience_q + 0.18 * (100 - text_density))
    est_ctr = 0.6 + ctr_quality / 100.0 * 2.6            # ~0.6%–3.2%
    if cta_strong:
        est_ctr *= 1.06
    ctr_conf = 0.55 + (0.08 if creative_score is not None else 0.0)
    ctr_src = SRC_HEUR
    if "historical_ctr" in provided:
        hist = float(inputs["historical_ctr"])
        est_ctr = 0.5 * est_ctr + 0.5 * hist
        ctr_conf = min(0.9, ctr_conf + 0.22)
        ctr_src = SRC_HIST
    ctr_drivers = []
    if creative_score is not None:
        ctr_drivers.append(_driver("Creative quality", "up" if creative_for_ctr >= 60 else "down",
                                   f"creative scored {creative_for_ctr:.0f}/100"))
    ctr_drivers.append(_driver("Call-to-action", "up" if cta_strong else "down",
                               "action-led CTA" if cta_strong else "passive/weak CTA"))
    ctr_drivers.append(_driver("Emotional pull", "up" if emotion >= 55 else "down",
                               f"emotion {emotion:.0f}/100"))
    ctr_drivers.append(_driver("Audience match", "up" if audience_q >= 60 else "down",
                               f"audience quality {audience_q:.0f}/100"))
    ctr_drivers.append(_driver("Text density", "down" if text_density >= 55 else "up",
                               "busy creative reduces clicks" if text_density >= 55 else "clean creative"))
    ctr_reason = _compose_reason("click-through rate", ctr_drivers)
    kpis["ctr"] = _kpi("ctr", "Expected CTR", "%", round(est_ctr, 2), available=True,
                       confidence=ctr_conf, source=ctr_src, explanation=ctr_reason,
                       drivers=ctr_drivers, higher_better=True, fmt="pct")

    # ---------------------------------------------------------------- CPM --
    # Market benchmark modulated by audience breadth, placement and country tier.
    tier_mult = 1.0 if country in _TIER1 else (0.7 if country in _TIER2 else 0.5)
    breadth_mult = {"Broad": 0.85, "Interest": 1.0, "Lookalike": 1.1,
                    "Custom": 1.2, "Retargeting": 1.35}.get(audience_type, 1.0)
    place_mult = {"Feed": 1.0, "Stories": 0.85, "Reels": 0.9, "Explore": 0.8,
                  "Marketplace": 0.8, "Search": 1.15}.get(placement, 1.0)
    est_cpm = _BASE_CPM * tier_mult * breadth_mult * place_mult
    cpm_conf = 0.5
    cpm_src = SRC_HEUR
    if "historical_cpm" in provided and float(inputs.get("historical_cpm", 0)) > 0:
        est_cpm = 0.4 * est_cpm + 0.6 * float(inputs["historical_cpm"])
        cpm_conf = 0.82
        cpm_src = SRC_HIST
    cpm_drivers = [
        _driver("Audience type", "up" if breadth_mult > 1 else "down",
                f"{audience_type} audiences cost {'more' if breadth_mult>1 else 'less'} per 1,000"),
        _driver("Market", "up" if tier_mult >= 1 else "down", f"{country or 'market'} cost tier"),
        _driver("Placement", "neutral", f"{placement} placement"),
    ]
    cpm_reason = ("Estimated from typical Meta CPM benchmarks for this audience, placement and "
                 "market. Provide your historical CPM for a data-driven figure."
                 if cpm_src == SRC_HEUR else
                 "Anchored to your historical CPM and adjusted for this setup.")
    kpis["cpm"] = _kpi("cpm", "Expected CPM", "$", round(est_cpm, 2), available=True,
                       confidence=cpm_conf, source=cpm_src, explanation=cpm_reason,
                       drivers=cpm_drivers, higher_better=False, fmt="money")

    # ---------------------------------------------------------------- CPC --
    # CPC = CPM / (clicks per 1,000 impressions) = CPM / (CTR% * 10)
    if est_ctr > 0:
        est_cpc = est_cpm / (est_ctr * 10.0)
        cpc_conf = min(ctr_conf, cpm_conf) + 0.03
        cpc_src = SRC_HIST if (ctr_src == SRC_HIST or cpm_src == SRC_HIST) else SRC_HEUR
        cpc_drivers = [
            _driver("Predicted CTR", "up" if est_ctr >= 2.0 else "down",
                    "higher CTR lowers CPC — Meta rewards engaging ads" if est_ctr >= 2.0
                    else "lower CTR raises CPC"),
            _driver("Predicted CPM", "neutral", f"${est_cpm:.2f} per 1,000 impressions"),
        ]
        cpc_reason = ("A higher predicted CTR usually lowers CPC because Meta rewards engaging ads."
                     if est_ctr >= 2.0 else
                     "A modest predicted CTR keeps CPC higher — improving the creative and CTA would help.")
        kpis["cpc"] = _kpi("cpc", "Expected CPC", "$", round(est_cpc, 2), available=True,
                           confidence=cpc_conf, source=cpc_src, explanation=cpc_reason,
                           drivers=cpc_drivers, higher_better=False, fmt="money")
    else:
        est_cpc = None
        kpis["cpc"] = _kpi("cpc", "Expected CPC", "$", None, available=False, confidence=0,
                           source=SRC_HEUR, explanation="", drivers=[], higher_better=False,
                           reason="Cannot estimate CPC without a click-through rate.")

    # ------------------------------------------------------- Conversion Rate --
    landing_q = float(landing["score"]) if landing.get("available") else 62.0
    cvr_quality = (0.30 * landing_q + 0.28 * offer_q + 0.24 * audience_q +
                   0.18 * min(copy_overall + urgency * 0.2, 100))
    est_cvr = 0.8 + cvr_quality / 100.0 * 5.0            # ~0.8%–5.8%
    if price_net > 200:
        est_cvr *= 0.8                                    # high-ticket converts slower
    cvr_conf = 0.5 + (0.06 if landing.get("available") else 0.0)
    cvr_src = SRC_HEUR
    if "previous_conversion_rate" in provided:
        est_cvr = 0.5 * est_cvr + 0.5 * float(inputs["previous_conversion_rate"])
        cvr_conf = min(0.88, cvr_conf + 0.24)
        cvr_src = SRC_HIST
    cvr_drivers = [
        _driver("Landing experience", "up" if landing_q >= 65 else "down",
                (f"page score {landing_q:.0f}/100" if landing.get("available")
                 else "no landing data — neutral assumption")),
        _driver("Offer strength", "up" if offer_q >= 60 else "down", f"offer {offer_q:.0f}/100"),
        _driver("Audience intent", "up" if audience_q >= 60 else "down", f"audience {audience_q:.0f}/100"),
    ]
    if price_net > 200:
        cvr_drivers.append(_driver("Price point", "down", f"high ticket (${price_net:,.0f}) converts slower"))
    cvr_reason = _compose_reason("conversion rate", cvr_drivers)
    kpis["cvr"] = _kpi("cvr", "Expected Conversion Rate", "%", round(est_cvr, 2), available=True,
                       confidence=cvr_conf, source=cvr_src, explanation=cvr_reason,
                       drivers=cvr_drivers, higher_better=True, fmt="pct")

    # ---------------------------------------------------------------- CPA --
    # CPA = CPC / (CVR/100) = cost per acquisition
    if est_cpc is not None and est_cvr > 0:
        est_cpa = est_cpc / (est_cvr / 100.0)
        cpa_conf = min(cpc_conf, cvr_conf)
        cpa_src = SRC_HIST if (cpc_src == SRC_HIST or cvr_src == SRC_HIST) else SRC_HEUR
        cpa_drivers = [
            _driver("Predicted CPC", "neutral", f"${est_cpc:.2f} per click"),
            _driver("Conversion rate", "up" if est_cvr >= 3.0 else "down",
                    "higher conversion rate lowers CPA" if est_cvr >= 3.0 else "low conversion rate raises CPA"),
        ]
        margin = ("comfortably below" if (price_net > 0 and est_cpa < price_net * 0.5)
                  else "near or above" if (price_net > 0 and est_cpa >= price_net) else "within")
        cpa_reason = (f"Driven by the predicted cost per click and conversion rate; "
                     f"the estimate sits {margin} your revenue per sale.")
        kpis["cpa"] = _kpi("cpa", "Expected CPA", "$", round(est_cpa, 2), available=True,
                           confidence=cpa_conf, source=cpa_src, explanation=cpa_reason,
                           drivers=cpa_drivers, higher_better=False, fmt="money")
    else:
        est_cpa = None
        kpis["cpa"] = _kpi("cpa", "Expected CPA", "$", None, available=False, confidence=0,
                           source=SRC_HEUR, explanation="", drivers=[], higher_better=False,
                           reason="Cannot estimate CPA without CPC and conversion rate.")

    # ----------------------------------------------------------- Purchases --
    if total_spend > 0 and est_cpa and est_cpa > 0:
        est_purch = total_spend / est_cpa
        pur_conf = (cpa_conf if est_cpa else 0.5) - 0.03
        pur_src = kpis["cpa"]["source"]
        pur_drivers = [
            _driver("Total budget", "up", f"${total_spend:,.0f} over {duration:.0f} days"),
            _driver("Cost per acquisition", "down" if est_cpa <= (price_net or 1e9) else "up",
                    f"${est_cpa:.2f} each"),
        ]
        pur_reason = (f"About {est_purch:,.0f} purchases from a ${total_spend:,.0f} budget at a "
                     f"${est_cpa:.2f} cost per acquisition.")
        kpis["purchases"] = _kpi("purchases", "Expected Purchases", "", round(est_purch, 0),
                                 available=True, confidence=max(0.4, pur_conf), source=pur_src,
                                 explanation=pur_reason, drivers=pur_drivers, higher_better=True, fmt="int")
    else:
        est_purch = None
        why = ("Cannot estimate purchases without a budget and duration."
               if total_spend <= 0 else "Cannot estimate purchases without a cost per acquisition.")
        kpis["purchases"] = _kpi("purchases", "Expected Purchases", "", None, available=False,
                                 confidence=0, source=SRC_HEUR, explanation="", drivers=[],
                                 higher_better=True, reason=why)

    # ------------------------------------------------------------- Revenue --
    if est_purch is not None and price_net > 0:
        est_rev = est_purch * price_net
        rev_conf = max(0.4, kpis["purchases"]["confidence"] - 0.02)
        rev_src = kpis["purchases"]["source"]
        rev_drivers = [
            _driver("Expected purchases", "up", f"{est_purch:,.0f} sales"),
            _driver("Net price", "up", f"${price_net:,.2f} after discount"),
        ]
        rev_reason = f"Projected from {est_purch:,.0f} purchases at a ${price_net:,.2f} net price."
        kpis["revenue"] = _kpi("revenue", "Expected Revenue", "$", round(est_rev, 0),
                               available=True, confidence=rev_conf, source=rev_src,
                               explanation=rev_reason, drivers=rev_drivers, higher_better=True, fmt="money0")
    else:
        est_rev = None
        why = ("Cannot estimate revenue without a product price."
               if price_net <= 0 else "Cannot estimate revenue without expected purchases.")
        kpis["revenue"] = _kpi("revenue", "Expected Revenue", "$", None, available=False,
                               confidence=0, source=SRC_HEUR, explanation="", drivers=[],
                               higher_better=True, reason=why)

    # ---------------------------------------------------------------- ROAS --
    if est_rev is not None and total_spend > 0:
        est_roas = est_rev / total_spend
        roas_conf = max(0.4, min(kpis["revenue"]["confidence"], 0.85))
        roas_src = kpis["revenue"]["source"]
        if "historical_roas" in provided and float(inputs.get("historical_roas", 0)) > 0:
            est_roas = 0.5 * est_roas + 0.5 * float(inputs["historical_roas"])
            roas_conf = min(0.9, roas_conf + 0.2)
            roas_src = SRC_HIST
        roas_drivers = [
            _driver("Offer strength", "up" if offer_q >= 60 else "down", f"offer {offer_q:.0f}/100"),
            _driver("Conversion rate", "up" if est_cvr >= 3.0 else "down", f"{est_cvr:.1f}% predicted"),
            _driver("Audience quality", "up" if audience_q >= 60 else "down", f"{audience_q:.0f}/100"),
            _driver("Product price", "down" if price_net > 200 else "up",
                    f"${price_net:,.0f} net price"),
        ]
        roas_reason = _compose_reason("return on ad spend", roas_drivers)
        kpis["roas"] = _kpi("roas", "Expected ROAS", "x", round(est_roas, 2), available=True,
                            confidence=roas_conf, source=roas_src, explanation=roas_reason,
                            drivers=roas_drivers, higher_better=True, fmt="x")
    else:
        est_roas = None
        kpis["roas"] = _kpi("roas", "Expected ROAS", "x", None, available=False, confidence=0,
                            source=SRC_HEUR, explanation="", drivers=[], higher_better=True,
                            reason="Cannot estimate ROAS without revenue and spend.")

    order = ["ctr", "cpc", "cpm", "cpa", "cvr", "roas", "purchases", "revenue"]
    return {"kpis": [kpis[k] for k in order], "kpi_map": kpis,
            "price_net": price_net, "total_spend": total_spend}


def _compose_reason(metric_name: str, drivers: list[dict]) -> str:
    ups = [d for d in drivers if d["direction"] == "up"]
    downs = [d for d in drivers if d["direction"] == "down"]
    parts = []
    if ups:
        parts.append("higher " + metric_name + " is driven by " +
                     ", ".join(d["factor"].lower() for d in ups[:3]))
    if downs:
        parts.append(("but held back by " if ups else "held back by ") +
                     ", ".join(d["factor"].lower() for d in downs[:2]))
    s = "; ".join(parts) if parts else f"Estimated {metric_name} from the campaign setup."
    return s[0].upper() + s[1:] + "."


# ---------------------------------------------------------------------------
# Success Score DERIVED from the predicted KPIs
# ---------------------------------------------------------------------------
_SUCCESS_WEIGHTS = [
    ("ctr", "Predicted CTR", 0.20),
    ("roas", "Predicted ROAS", 0.30),
    ("cpa", "Predicted CPA", 0.20),
    ("cvr", "Predicted Conversion Rate", 0.15),
    ("creative_quality", "Creative Quality", 0.05),
    ("copy_quality", "Copy Quality", 0.05),
    ("meta_policy", "Policy Compliance", 0.05),
]


def _normalize(key: str, kpis: dict, quality: dict) -> tuple[float | None, str, float]:
    """Return (normalized 0-100 | None, source, raw_confidence) for a success component."""
    if key == "ctr":
        k = kpis.get("ctr")
        if not k or not k["available"]:
            return None, "Not Available", 0
        return float(np.clip(k["value"] / 3.0 * 100, 0, 100)), k["source"], k["confidence"]
    if key == "roas":
        k = kpis.get("roas")
        if not k or not k["available"]:
            return None, "Not Available", 0
        return float(np.clip(k["value"] / 5.0 * 100, 0, 100)), k["source"], k["confidence"]
    if key == "cvr":
        k = kpis.get("cvr")
        if not k or not k["available"]:
            return None, "Not Available", 0
        return float(np.clip(k["value"] / 5.0 * 100, 0, 100)), k["source"], k["confidence"]
    if key == "cpa":
        k = kpis.get("cpa")
        pn = quality.get("price_net", 0)
        if not k or not k["available"] or pn <= 0:
            return None, "Not Available", 0
        ratio = pn / max(k["value"], 1e-6)          # revenue-per-sale ÷ cost-per-sale
        return float(np.clip(ratio / 3.0 * 100, 0, 100)), k["source"], k["confidence"]
    # Quality components (already 0-100)
    if key == "creative_quality":
        v = quality.get("creative_score")
        return (float(v), "Computer vision", 0.6) if v is not None else (None, "Not Available", 0)
    if key == "copy_quality":
        return float(quality.get("copy_score", 55.0)), "Heuristic analysis", 0.55
    if key == "meta_policy":
        return float(quality.get("policy_score", 70.0)), "Rule engine", 0.9
    return None, "Not Available", 0


def derive_success_score(performance: dict, quality: dict) -> dict:
    """Weighted, normalised Success Score from predicted KPIs + quality signals.
    NA components are excluded and their weight redistributed proportionally."""
    kpis = performance["kpi_map"]
    quality = {**quality, "price_net": performance.get("price_net", 0)}

    prepared = []
    for key, name, weight in _SUCCESS_WEIGHTS:
        norm, source, conf = _normalize(key, kpis, quality)
        prepared.append({"key": key, "name": name, "weight": weight,
                         "normalized": norm, "available": norm is not None,
                         "source": source, "confidence": conf})

    avail_weight = sum(c["weight"] for c in prepared if c["available"]) or 1.0
    score = 0.0
    conf_acc, conf_w = 0.0, 0.0
    for c in prepared:
        if c["available"]:
            c["norm_weight"] = c["weight"] / avail_weight
            c["contribution"] = c["normalized"] * c["norm_weight"]
            score += c["contribution"]
            conf_acc += c["confidence"] * c["norm_weight"]
            conf_w += c["norm_weight"]
        else:
            c["norm_weight"] = 0.0
            c["contribution"] = 0.0
    overall_conf = (conf_acc / conf_w) if conf_w else 0.0
    return {
        "score": float(np.clip(score, 0, 100)),
        "components": prepared,
        "available_weight": avail_weight,
        "confidence": round(overall_conf, 2),
        "confidence_pct": int(round(overall_conf * 100)),
        "source": "Derived from predicted KPIs",
    }
