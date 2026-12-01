"""
scoring.py
----------
Transparent, explainable scoring for the AI Ad Analyzer.

The Overall Ad Score is a *weighted composite* of named quality components, each
with a clear source (heuristic analysis, computer vision, rule engine, provided
data). Every component reports its own 0-100 score, its weight, and the exact
number of points it contributes — so the final score can always be defended.

Key rules:
    - A component with no data is NOT fabricated. It is marked unavailable, its
      reason is recorded, and its weight is redistributed across the components
      that DO have data (so the composite stays honest and still sums to itself).
    - Audience Quality and Campaign Setup are computed from the marketer's real
      configuration (a rule engine), never invented.
    - Landing Experience and Creative Quality only exist when the underlying data
      (page/site signals, an uploaded creative) is actually present.

Nothing here calls an LLM; every number is a deterministic function of inputs.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Component registry: key -> (display name, weight, source label)
# Weights sum to 1.0. They are renormalised over the available components.
# ---------------------------------------------------------------------------
OVERALL_COMPONENTS = [
    ("copy_quality",       "Copy Quality",       0.20, "Heuristic analysis"),
    ("creative_quality",   "Creative Quality",   0.20, "Computer vision"),
    ("audience_quality",   "Audience Quality",   0.15, "Rule engine"),
    ("campaign_setup",     "Campaign Setup",     0.15, "Rule engine"),
    ("offer_quality",      "Offer Quality",      0.10, "Heuristic analysis"),
    ("landing_experience", "Landing Experience", 0.10, "Provided data"),
    ("meta_policy",        "Meta Policy",        0.10, "Rule engine"),
]
_COMPONENT_META = {k: (name, w, src) for k, name, w, src in OVERALL_COMPONENTS}


# ---------------------------------------------------------------------------
# Rule-engine sub-scores (computed from the marketer's real configuration)
# ---------------------------------------------------------------------------
_WARM_AUDIENCE = {"Retargeting": 26, "Custom": 22, "Lookalike": 18, "Interest": 8, "Broad": -4}
_SALES_OBJECTIVES = {"Sales", "Conversions", "Lead Generation"}
_ACTION_CTAS = {"Shop Now", "Buy Now", "Get Offer", "Sign Up", "Book Now", "Download", "Subscribe"}


def assess_audience_quality(form: dict, provided: set | None = None) -> dict:
    """Score the audience configuration 0-100 with human-readable factors."""
    provided = provided or set()
    setup = form.get("meta_setup", {})
    audience_type = str(form.get("audience_type", "Broad"))
    factors: list[str] = []

    score = 55.0
    bonus = _WARM_AUDIENCE.get(audience_type, 0)
    score += bonus
    if bonus >= 18:
        factors.append(f"Warm audience strategy ({audience_type}) concentrates spend on intent.")
    elif bonus <= -4:
        factors.append("Broad targeting is cold — expect lower early efficiency.")

    interests = str(setup.get("interests", "")).strip()
    if interests and interests.lower() not in ("", "online shopping, ecommerce"):
        score += 8
        factors.append("Specific interest targeting defined.")
    if str(setup.get("exclude", "")).strip():
        score += 5
        factors.append("Exclusion audience set (reduces wasted spend).")
    if str(setup.get("detailed", "")).strip():
        score += 4
        factors.append("Detailed targeting added.")

    min_age = int(setup.get("min_age", 18))
    max_age = int(setup.get("max_age", 65))
    span = max_age - min_age
    if span <= 0:
        span = 1
    if span > 40:
        score -= 6
        factors.append("Age range is very wide (18-65 style) — consider narrowing.")
    elif span <= 22:
        score += 5
        factors.append("Focused age range.")

    # A purchase-history-backed lookalike/retargeting is stronger than a cold one.
    if audience_type in ("Retargeting", "Custom") and not (
            "historical_purchases" in provided or "previous_conversion_rate" in provided):
        score -= 6
        factors.append("Retargeting/Custom selected but no audience-source data provided yet.")

    score = float(np.clip(score, 0, 100))
    if not factors:
        factors.append("Standard audience configuration.")
    return {"score": score, "factors": factors}


def assess_campaign_setup(form: dict) -> dict:
    """Score campaign soundness 0-100 and report completeness + missing items."""
    setup = form.get("meta_setup", {})
    factors: list[str] = []
    missing: list[str] = []

    budget = float(form.get("daily_budget", 0))
    duration = float(form.get("campaign_duration", 0))
    objective = str(form.get("campaign_objective", ""))
    cta = str(form.get("cta", ""))
    placements = setup.get("placements", []) or ([form.get("placement")] if form.get("placement") else [])
    platforms = setup.get("platforms", [])
    dest = str(setup.get("destination_url", "")).strip()

    score = 50.0
    # Budget adequacy
    if budget >= 20:
        score += 12
        factors.append("Budget is sufficient to exit the learning phase.")
    elif budget >= 10:
        score += 6
    else:
        score -= 8
        factors.append("Daily budget may be too low to learn efficiently.")

    # Duration
    if duration >= 7:
        score += 10
        factors.append("Duration allows the algorithm time to optimise.")
    elif duration < 3:
        score -= 8
        factors.append("Very short duration limits optimisation.")

    # Objective <-> CTA alignment
    if objective in _SALES_OBJECTIVES and cta in ("Shop Now", "Buy Now", "Get Offer", "Sign Up"):
        score += 10
        factors.append("CTA is well aligned with the sales/leads objective.")
    elif objective in _SALES_OBJECTIVES and cta == "Learn More":
        score -= 6
        factors.append("A passive CTA ('Learn More') is weak for a sales objective.")

    # Structural completeness
    if placements:
        score += 6
    else:
        missing.append("at least one placement")
    if platforms:
        score += 6
    else:
        missing.append("at least one platform")
    if dest:
        score += 6
    else:
        missing.append("a destination URL")
    if not str(form.get("headline", "")).strip():
        missing.append("a headline")
    if not str(form.get("primary_text", "")).strip():
        missing.append("primary text")
    if not cta.strip():
        missing.append("a call-to-action")
    if budget <= 0:
        missing.append("a budget")
    if duration <= 0:
        missing.append("a duration")

    score = float(np.clip(score, 0, 100))
    complete = len(missing) == 0
    if complete:
        factors.append("All required campaign fields are set.")
    return {"score": score, "complete": complete, "missing": missing, "factors": factors}


def assess_landing_experience(inputs: dict, provided: set | None = None) -> dict:
    """
    Landing experience from page trust + page speed. Only available if the user
    provided at least one of those signals — otherwise Not Available (not faked).
    """
    provided = provided or set()
    has_trust = "page_trust_score" in provided
    has_speed = "landing_page_speed" in provided
    if not (has_trust or has_speed):
        return {"score": None, "available": False,
                "reason": "No landing page data provided (page trust / load speed)."}

    parts, weights = [], []
    if has_trust:
        parts.append(float(inputs.get("page_trust_score", 0)))
        weights.append(0.6)
    if has_speed:
        speed = float(inputs.get("landing_page_speed", 3.0))
        speed_score = float(np.clip(100 - max(speed - 1.0, 0) * 16, 0, 100))
        parts.append(speed_score)
        weights.append(0.4)
    w = np.array(weights) / sum(weights)
    score = float(np.dot(np.array(parts), w))
    return {"score": score, "available": True, "reason": ""}


# ---------------------------------------------------------------------------
# Composite Overall Score
# ---------------------------------------------------------------------------
def build_overall(*, copy_overall: float, creative_score, offer_score: float,
                  policy_score: float, audience_score: float, campaign_score: float,
                  landing_score) -> dict:
    """
    Combine the seven components into an explainable Overall Score.

    creative_score / landing_score may be None (Not Available) — their weight is
    redistributed across the available components.

    Returns:
        { overall, components: [ {key, name, weight, norm_weight, score,
          contribution, available, source, reason} ] }
    """
    raw = {
        "copy_quality": copy_overall,
        "creative_quality": creative_score,
        "audience_quality": audience_score,
        "campaign_setup": campaign_score,
        "offer_quality": offer_score,
        "landing_experience": landing_score,
        "meta_policy": policy_score,
    }
    na_reason = {
        "creative_quality": "No creative uploaded — add an image or video to evaluate creative quality.",
        "landing_experience": "No landing page data provided (page trust / load speed).",
    }

    avail_weight = sum(_COMPONENT_META[k][1] for k, v in raw.items() if v is not None)
    if avail_weight <= 0:
        avail_weight = 1.0

    components = []
    overall = 0.0
    for key, name, weight, source in OVERALL_COMPONENTS:
        val = raw[key]
        available = val is not None
        norm_w = (weight / avail_weight) if available else 0.0
        contribution = (float(val) * norm_w) if available else 0.0
        overall += contribution
        components.append({
            "key": key, "name": name, "weight": weight, "norm_weight": norm_w,
            "score": (float(val) if available else None),
            "contribution": contribution, "available": available,
            "source": source, "reason": ("" if available else na_reason.get(key, "Not available.")),
        })
    return {"overall": float(np.clip(overall, 0, 100)), "components": components}


def compute_scoring(analysis_parts: dict) -> dict:
    """
    High-level entry: given the pieces of an analysis, compute the audience/
    campaign/landing sub-scores and the composite Overall Score in one call.

    analysis_parts requires: form, inputs, provided, copy(overall_score),
    offer_score, policy_score, image(has creative or None).
    """
    form = analysis_parts["form"]
    inputs = analysis_parts["inputs"]
    provided = analysis_parts.get("provided", set())

    audience = assess_audience_quality(form, provided)
    campaign = assess_campaign_setup(form)
    landing = assess_landing_experience(inputs, provided)

    creative_score = (float(analysis_parts["image"]["image_quality_score"])
                      if analysis_parts.get("image") else None)

    overall = build_overall(
        copy_overall=float(analysis_parts["copy"]["overall_score"]),
        creative_score=creative_score,
        offer_score=float(inputs.get("offer_score", 50)),
        policy_score=float(analysis_parts["policy"]["score"]),
        audience_score=audience["score"],
        campaign_score=campaign["score"],
        landing_score=(landing["score"] if landing["available"] else None),
    )
    # Convenience accessors for the launch logic.
    def _cscore(key):
        for c in overall["components"]:
            if c["key"] == key:
                return c["score"]
        return None

    return {
        "overall": overall["overall"],
        "components": overall["components"],
        "audience_quality": audience,
        "campaign_setup": campaign,
        "landing_experience": landing,
        "creative_available": creative_score is not None,
        "creative_score": creative_score,
        "copy_score": float(analysis_parts["copy"]["overall_score"]),
    }
