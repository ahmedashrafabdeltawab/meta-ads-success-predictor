"""
ad_optimizer.py
---------------
The "Improve Ad" engine. Instead of only recommending changes, it generates an
*optimized version* of the advertisement — rewritten headline and primary text,
a stronger CTA, actionable image directions and a sharper target audience — then
re-runs the model to produce a Before vs After comparison and AI business-impact
estimates.

All rewrites are deterministic and template-driven (no external LLM calls) and
are checked against the Meta policy engine so the optimized copy stays compliant.
"""

from __future__ import annotations

import numpy as np

from recommendation_engine import analyze_copy
from policy_compliance import check_policy_compliance
from audience_engine import suggest_audience
from utils import compute_risk, evaluate_launch
from scoring import compute_scoring


# ---------------------------------------------------------------------------
# Copy building blocks per product category
# ---------------------------------------------------------------------------
_DEFAULT_COPY = {
    "benefit": "Everyday Essentials You'll Love",
    "pain": "settling for less",
    "noun": "favourites",
    "proof": "thousands of happy customers",
}
_CATEGORY_COPY = {
    "Apparel": {"benefit": "Look Great Every Single Day", "pain": "boring, ill-fitting outfits",
                "noun": "wardrobe", "proof": "50,000+ happy customers"},
    "Electronics": {"benefit": "Smarter Tech, Less Hassle", "pain": "clunky, outdated gear",
                    "noun": "setup", "proof": "30,000+ verified buyers"},
    "Beauty": {"benefit": "Glow With Confidence", "pain": "dull, tired skin",
               "noun": "routine", "proof": "100,000+ glowing reviews"},
    "Home & Garden": {"benefit": "A Home You Love Coming Back To", "pain": "cluttered, dull spaces",
                      "noun": "space", "proof": "40,000+ happy homes"},
    "Fitness": {"benefit": "Feel Stronger Every Week", "pain": "workouts that go nowhere",
                "noun": "training", "proof": "60,000+ active members"},
    "Toys": {"benefit": "Hours of Happy Play", "pain": "toys that get ignored",
             "noun": "playtime", "proof": "35,000+ delighted families"},
    "Jewelry": {"benefit": "Shine on Every Occasion", "pain": "jewellery that fades fast",
                "noun": "look", "proof": "25,000+ five-star reviews"},
    "Food & Beverage": {"benefit": "Flavour You'll Crave", "pain": "bland everyday meals",
                        "noun": "table", "proof": "45,000+ foodies"},
    "Pet Supplies": {"benefit": "Happier, Healthier Pets", "pain": "products pets ignore",
                     "noun": "best friend", "proof": "38,000+ pet parents"},
    "Health": {"benefit": "Feel Your Best, Naturally", "pain": "low-energy days",
               "noun": "day", "proof": "55,000+ members"},
}

_STRONG_CTA = {
    "Shop Now": 95, "Buy Now": 92, "Get Offer": 94, "Sign Up": 82,
    "Download": 82, "Book Now": 86, "Subscribe": 78, "Learn More": 55,
}


def cta_score(cta: str) -> float:
    """Score a call-to-action 0-100 by action strength."""
    return float(_STRONG_CTA.get(cta, 60))


def _copy_pack(category: str) -> dict:
    return _CATEGORY_COPY.get(category, _DEFAULT_COPY)


# ---------------------------------------------------------------------------
# Individual optimizers
# ---------------------------------------------------------------------------
def optimize_headline(form: dict) -> str:
    c = _copy_pack(form["product_category"])
    disc = int(round(float(form.get("discount_pct", 0))))
    if disc >= 5:
        return f"Finally, {c['benefit']} — Save {disc}% Today"
    return f"Finally, {c['benefit']} — Shop the New Range Today"


def optimize_primary_text(form: dict) -> str:
    c = _copy_pack(form["product_category"])
    disc = int(round(float(form.get("discount_pct", 0))))
    lines = [
        f"Tired of {c['pain']}? {c['benefit'].lower().capitalize()} is finally within reach.",
        f"Loved by {c['proof']}, our {c['noun']} upgrade simply works.",
        "Premium quality. Fast, free shipping. 30-day easy returns.",
    ]
    if disc >= 5:
        lines.append(f"For a limited time, save {disc}% — this week only.")
    else:
        lines.append("New arrivals are selling fast — don't miss out this week.")
    lines.append("Tap below and grab yours today.")
    return " ".join(lines)


def optimize_cta(cta: str, objective: str, discount: float) -> str:
    if objective == "Lead Generation":
        return "Sign Up"
    if objective == "App Installs":
        return "Download"
    if float(discount) >= 15:
        return "Get Offer"
    return "Shop Now"


def optimize_image(image_feats: dict | None, discount: float) -> dict:
    """Return actionable image directions and, when strong, why it already works."""
    disc = int(round(float(discount)))
    if image_feats is None:
        return {
            "has_image": False,
            "items": [
                "Add a product-focused hero image in 1:1 or 4:5 — visuals dramatically "
                "outperform text-only ads.",
                "Shoot on a clean, uncluttered background so the product is the hero.",
                (f'Add a bold offer badge: "{disc}% OFF — This Week".' if disc > 0
                 else "Add a clear benefit callout on the creative."),
                "Keep any on-image text under 20% of the area for best delivery.",
                "Centre the product and leave generous whitespace around it.",
            ],
            "strengths": [],
        }

    f = image_feats
    items: list[str] = []
    strengths: list[str] = []

    if f["brightness_score"] < 55:
        items.append("Increase brightness ~15–20% so the product looks bright and premium.")
    else:
        strengths.append("Lighting is well balanced and inviting.")
    if f["contrast_score"] < 50:
        items.append("Increase contrast so the product separates cleanly from the background.")
    else:
        strengths.append("Strong contrast makes the subject pop.")
    if f["sharpness_score"] < 50:
        items.append("Use a sharper, higher-resolution shot — avoid soft focus.")
    else:
        strengths.append("The image is crisp and in focus.")
    if f.get("text_density_score", 0) > 55:
        items.append("Reduce text overlay to under 20% of the image.")
        items.append("Reduce visual clutter and simplify the layout.")
    else:
        strengths.append("Low text density keeps the creative clean.")
    if f.get("visual_balance_score", 100) < 55:
        items.append("Centre the product as the clear focal point.")
        items.append("Increase whitespace around the product to draw the eye.")
    else:
        strengths.append("The composition is well balanced.")
    ar = f.get("aspect_ratio", 1.0)
    if ar and not (0.75 <= ar <= 1.35):
        items.append("Crop to 4:5 for Feed and export a 9:16 version for Reels/Stories.")
    if f["resolution_score"] < 45:
        items.append("Upgrade to at least 1080×1080 resolution.")
    if f.get("brand_visibility_score", 100) < 45:
        items.append("Keep the logo subtle but visible (a top corner, ~8% width).")
    if disc > 0:
        items.append(f'Highlight the offer with a badge: "{disc}% OFF — This Week".')
    items.append("Crop a little closer to the product so it fills more of the frame.")

    # De-duplicate, preserve order
    seen, deduped = set(), []
    for it in items:
        if it not in seen:
            seen.add(it)
            deduped.append(it)

    if not deduped:
        strengths.append("This creative already follows best practices — test 2–3 variations "
                         "to stay ahead of fatigue.")

    return {"has_image": True, "items": deduped[:8], "strengths": strengths}


# ---------------------------------------------------------------------------
# Business impact estimates (clearly labelled as AI estimates)
# ---------------------------------------------------------------------------
def _range(point: float, low: float = 0.8, high: float = 1.2) -> str:
    lo, hi = max(0.0, point * low), point * high
    return f"{lo:.0f}–{hi:.0f}%"


_NA = "Insufficient Historical Data"


def _business_impact(before: dict, after: dict, provided: set | None = None) -> dict:
    """
    Estimate the uplift from the optimisation. Expected ROAS / CPA / CTR are only
    reported when the relevant historical baseline was provided — otherwise they
    are marked 'Insufficient Historical Data' rather than fabricated. Meta approval
    probability is a real compliance number and is always available.
    """
    provided = provided or set()
    d_success = after["success"] - before["success"]
    d_hook = after["hook"] - before["hook"]
    d_emotion = after["emotion"] - before["emotion"]
    d_read = after["readability"] - before["readability"]
    d_cta = after["cta"] - before["cta"]
    d_offer = after["offer"] - before["offer"]

    ctr = float(np.clip((d_hook + d_emotion) / 2 * 0.55 + d_cta * 0.2, 4, 60))
    roas = float(np.clip(d_success * 0.85, 3, 55))
    conv = float(np.clip((d_cta + d_read + d_offer) / 3 * 0.7, 3, 50))
    cpa = float(np.clip((ctr + conv) / 2 * 0.55, 3, 45))

    has_ctr = "historical_ctr" in provided
    has_roas = "historical_roas" in provided
    has_cvr = "previous_conversion_rate" in provided
    has_cpa_base = has_ctr or has_cvr

    return {
        # Uplift estimates require a historical baseline; otherwise Not Available.
        "ctr_increase": (f"+{_range(ctr)}" if has_ctr else _NA),
        "roas_improvement": (f"+{_range(roas)}" if has_roas else _NA),
        "conversion_improvement": (f"+{_range(conv)}" if has_cvr else _NA),
        "cpa_reduction": (f"-{_range(cpa)}" if has_cpa_base else _NA),
        # Compliance probability is a real rule-engine number, always available.
        "meta_approval": f"{after['compliance']:.0f}%",
        "available": {"ctr": has_ctr, "roas": has_roas, "conversion": has_cvr, "cpa": has_cpa_base},
        "source": "Heuristic estimate (requires historical baseline)",
    }


def _improvement_reasons(before_copy: dict, after_copy: dict, cta_before: str, cta_after: str,
                         headline_changed: bool, policy_before: dict, policy_after: dict) -> list[str]:
    """Explain WHY the scores improved — concrete, per-lever reasons."""
    reasons: list[str] = []
    if headline_changed:
        reasons.append("Rewrote the headline with a stronger opening hook.")
    if after_copy["hook_score"] > before_copy["hook_score"] + 1:
        reasons.append(f"Higher hook score ({before_copy['hook_score']:.0f} -> {after_copy['hook_score']:.0f}).")
    if after_copy["emotion_score"] > before_copy["emotion_score"] + 1:
        reasons.append(f"Stronger emotional pull ({before_copy['emotion_score']:.0f} -> {after_copy['emotion_score']:.0f}).")
    if after_copy["readability_score"] > before_copy["readability_score"] + 1:
        reasons.append(f"Improved readability ({before_copy['readability_score']:.0f} -> {after_copy['readability_score']:.0f}).")
    if after_copy["urgency_score"] > before_copy["urgency_score"] + 1:
        reasons.append(f"Added urgency ({before_copy['urgency_score']:.0f} -> {after_copy['urgency_score']:.0f}).")
    if cta_after != cta_before:
        reasons.append(f"Upgraded the CTA to a stronger action ('{cta_after}').")
    if policy_after["score"] > policy_before["score"]:
        reasons.append(f"Improved policy wording (compliance {policy_before['score']} -> {policy_after['score']}).")
    if not reasons:
        reasons.append("Refined wording while preserving the original intent.")
    return reasons


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def improve_ad(predictor, analysis: dict) -> dict:
    """
    Generate an optimized version of the analysed ad and compare Before vs After.
    Returns a dict consumed by the UI and the PDF report.
    """
    form = analysis["form"]
    image_feats = analysis["image"]
    disc = float(form.get("discount_pct", 0))

    # ---- Detect weaknesses (for narrative) ----------------------------
    before_copy = analysis["copy"]
    before_policy = analysis["policy"]
    before_result = analysis["result"]
    weaknesses: list[str] = []
    if before_copy["hook_score"] < 65:
        weaknesses.append("weak opening hook")
    if before_copy["emotion_score"] < 55:
        weaknesses.append("low emotional pull")
    if before_copy["urgency_score"] < 50:
        weaknesses.append("little urgency")
    if before_copy["readability_score"] < 65:
        weaknesses.append("dense, hard-to-scan copy")
    if cta_score(form["cta"]) < 80:
        weaknesses.append("a passive call-to-action")
    if before_policy["status"] != "Pass":
        weaknesses.append("Meta policy risks")
    if not weaknesses:
        weaknesses.append("only minor polish opportunities")

    # ---- Rewrite copy & CTA -------------------------------------------
    new_headline = optimize_headline(form)
    new_text = optimize_primary_text(form)
    new_cta = optimize_cta(form["cta"], form["campaign_objective"], disc)

    # ---- Image directions ---------------------------------------------
    image_plan = optimize_image(image_feats, disc)

    # ---- Re-analyse the optimized copy --------------------------------
    copy_after = analyze_copy(new_headline, new_text, new_cta)
    policy_after = check_policy_compliance(
        new_headline, new_text, new_cta,
        discount_pct=disc, product_category=form["product_category"],
        image_features=image_feats,
    )

    # ---- Build the "after" model inputs & re-run prediction -----------
    after_inputs = dict(analysis["inputs"])
    after_inputs["headline_length"] = float(len(new_headline))
    after_inputs["primary_text_length"] = float(len(new_text))
    after_inputs["hook_score"] = copy_after["hook_score"]
    after_inputs["emotion_score"] = copy_after["emotion_score"]
    after_inputs["urgency_score"] = copy_after["urgency_score"]
    after_inputs["readability_score"] = copy_after["readability_score"]
    after_inputs["cta"] = new_cta
    after_inputs["offer_score"] = float(np.clip(
        30 + disc * 0.9 + copy_after["urgency_score"] * 0.2, 0, 100))

    # ---- Optimised audience (history-aware) ---------------------------
    provided = analysis.get("provided", set())
    audience = suggest_audience(after_inputs, provided)
    # Nudge the targeting strategy the model rewards
    after_inputs["audience_type"] = "Retargeting" if audience["intent"] == "High Purchase Intent" else "Lookalike"

    result_after = predictor.predict(after_inputs)
    risk_after_level, risk_after_color, risk_after_reason = compute_risk(
        result_after["probability"], policy_after["status"])
    risk_before_level = analysis["risk"]["level"]

    # ---- Re-score the optimised ad with the same transparent breakdown ----
    after_form = {**form, "audience_type": after_inputs["audience_type"]}
    scoring_after = compute_scoring({
        "form": after_form, "inputs": after_inputs, "provided": provided,
        "copy": copy_after, "policy": policy_after, "image": image_feats,
    })
    launch_after = evaluate_launch(
        policy_after, risk_after_level,
        overall_score=scoring_after["overall"],
        copy_score=scoring_after["copy_score"],
        creative_score=scoring_after["creative_score"],
        creative_available=scoring_after["creative_available"],
        campaign_complete=scoring_after["campaign_setup"]["complete"],
        campaign_missing=scoring_after["campaign_setup"]["missing"],
    )

    # ---- Before vs After comparison -----------------------------------
    before_metrics = {
        "success": before_result["success_score"], "compliance": before_policy["score"],
        "hook": before_copy["hook_score"], "cta": cta_score(form["cta"]),
        "emotion": before_copy["emotion_score"], "readability": before_copy["readability_score"],
        "urgency": before_copy["urgency_score"],
        "offer": float(analysis["inputs"].get("offer_score", 50)),
    }
    after_metrics = {
        "success": result_after["success_score"], "compliance": policy_after["score"],
        "hook": copy_after["hook_score"], "cta": cta_score(new_cta),
        "emotion": copy_after["emotion_score"], "readability": copy_after["readability_score"],
        "urgency": copy_after["urgency_score"], "offer": after_inputs["offer_score"],
    }

    overall_before = analysis["overall_score"]
    overall_after = scoring_after["overall"]
    before_copy_overall = float(before_copy["overall_score"])
    after_copy_overall = float(copy_after["overall_score"])
    creative_score = scoring_after["creative_score"]

    _RISK_RANK = {"Low": 3, "Medium": 2, "High": 1}
    comparison = [
        {"metric": "Overall Score", "before": round(overall_before),
         "after": round(overall_after), "unit": "", "higher_better": True},
        {"metric": "Copy Score", "before": round(before_copy_overall),
         "after": round(after_copy_overall), "unit": "", "higher_better": True},
    ]
    if creative_score is not None:
        comparison.append({"metric": "Creative Score", "before": round(creative_score),
                           "after": round(creative_score), "unit": "", "higher_better": True})
    comparison += [
        {"metric": "Success Probability", "before": round(before_metrics["success"]),
         "after": round(after_metrics["success"]), "unit": "", "higher_better": True},
        {"metric": "Policy", "before": round(before_metrics["compliance"]),
         "after": round(after_metrics["compliance"]), "unit": "", "higher_better": True},
        {"metric": "Risk", "before": risk_before_level, "after": risk_after_level,
         "unit": "", "higher_better": True, "is_risk": True,
         "before_val": _RISK_RANK[risk_before_level], "after_val": _RISK_RANK[risk_after_level]},
        {"metric": "Hook Score", "before": round(before_metrics["hook"]),
         "after": round(after_metrics["hook"]), "unit": "", "higher_better": True},
        {"metric": "CTA Score", "before": round(before_metrics["cta"]),
         "after": round(after_metrics["cta"]), "unit": "", "higher_better": True},
        {"metric": "Emotion Score", "before": round(before_metrics["emotion"]),
         "after": round(after_metrics["emotion"]), "unit": "", "higher_better": True},
        {"metric": "Readability", "before": round(before_metrics["readability"]),
         "after": round(after_metrics["readability"]), "unit": "", "higher_better": True},
    ]

    business_impact = _business_impact(before_metrics, after_metrics, provided)
    reasons = _improvement_reasons(before_copy, copy_after, form["cta"], new_cta,
                                   new_headline != (analysis["headline"] or ""),
                                   before_policy, policy_after)

    return {
        "weaknesses": weaknesses,
        "reasons": reasons,
        "headline_before": analysis["headline"], "headline_after": new_headline,
        "text_before": analysis["primary_text"], "text_after": new_text,
        "cta_before": form["cta"], "cta_after": new_cta,
        "image_plan": image_plan,
        "audience": audience,
        "copy_after": copy_after, "policy_after": policy_after,
        "result_after": result_after,
        "copy_before_overall": before_copy_overall, "copy_after_overall": after_copy_overall,
        "creative_score": creative_score,
        "risk_after": {"level": risk_after_level, "color": risk_after_color, "reason": risk_after_reason},
        "launch_after": launch_after,
        "overall_before": overall_before, "overall_after": overall_after,
        "scoring_after": scoring_after,
        "comparison": comparison,
        "business_impact": business_impact,
    }
