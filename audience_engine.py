"""
audience_engine.py
------------------
Rule-based target-audience recommender. Given the campaign inputs (product
category, price, objective, budget and historical signals) it suggests the
best-fit Meta targeting: age range(s), gender, audience type, interest stack
and expansion countries — each with a short rationale.
"""

from __future__ import annotations

# Interest stacks by product category (Meta detailed-targeting style).
_INTERESTS = {
    "Apparel": ["Fashion", "Online shopping", "Streetwear", "Clothing", "Shopify stores"],
    "Electronics": ["Consumer electronics", "Gadgets", "Technology early adopters",
                    "Online shopping", "Smart devices"],
    "Beauty": ["Beauty", "Skincare", "Cosmetics", "Makeup", "Self-care"],
    "Home & Garden": ["Home improvement", "Interior design", "Home decor", "Gardening", "DIY"],
    "Fitness": ["Physical fitness", "Gym", "Running", "Nutrition", "Wellness"],
    "Toys": ["Parenting", "Toys", "Family activities", "Early childhood", "Educational toys"],
    "Jewelry": ["Jewelry", "Luxury goods", "Fashion accessories", "Weddings", "Gifting"],
    "Food & Beverage": ["Cooking", "Foodies", "Healthy eating", "Organic food", "Recipes"],
    "Pet Supplies": ["Pet lovers", "Dogs", "Cats", "Pet care", "Animal welfare"],
    "Health": ["Health & wellness", "Nutrition", "Supplements", "Self-care", "Fitness"],
}

# Expansion market pools (high average-order-value English + EU markets).
_MARKET_POOL = [
    "United States", "United Kingdom", "Canada", "Australia",
    "Germany", "Netherlands", "France", "United Arab Emirates",
]

_GENDER_SKEW = {
    "Beauty": "Primarily Women (broadly All)",
    "Jewelry": "Primarily Women (broadly All)",
    "Apparel": "All",
    "Fitness": "All",
    "Toys": "Primarily Women 25-44 (parents)",
    "Health": "All",
}


def _age_bands(category: str, price: float) -> list[str]:
    price = float(price)
    if category in ("Jewelry",) or price >= 400:
        return ["35-44", "45-54", "25-34"]
    if category in ("Beauty",):
        return ["18-24", "25-34", "35-44"]
    if category in ("Fitness",):
        return ["18-24", "25-34", "35-44"]
    if category in ("Toys",):
        return ["25-34", "35-44"]
    if category in ("Electronics",):
        return ["18-24", "25-34", "35-44"]
    return ["25-34", "35-44", "18-24"]


def suggest_audience(inputs: dict, provided: set | None = None) -> dict:
    """
    Return a structured audience recommendation with rationale.

    `provided` is the set of historical signals the user actually supplied. When
    purchase/conversion/brand history is absent, the recommender must not claim a
    data-driven purchase intent — it degrades to a pre-launch strategy and reports
    intent as "Insufficient Data" rather than fabricating a level.
    """
    provided = provided or set()
    has_purchases = "historical_purchases" in provided
    has_cvr = "previous_conversion_rate" in provided
    has_brand = "brand_popularity" in provided
    has_intent_data = has_purchases or has_cvr or has_brand

    category = str(inputs.get("product_category", ""))
    price = float(inputs.get("product_price", 50))
    objective = str(inputs.get("campaign_objective", "Conversions"))
    home_country = str(inputs.get("country", "United States"))
    brand = float(inputs.get("brand_popularity", 50))
    prev_cvr = float(inputs.get("previous_conversion_rate", 2.5))
    purchases = float(inputs.get("historical_purchases", 0))

    ages = _age_bands(category, price)
    gender = _GENDER_SKEW.get(category, "All")
    interests = _INTERESTS.get(category, ["Online shopping", "Ecommerce"])

    # Audience type strategy. Only lean on historical purchase/conversion data
    # when it was actually supplied.
    if (has_purchases and purchases >= 300) or (has_cvr and prev_cvr >= 3.5):
        audience_type = "Retargeting + 1-3% Lookalike"
        at_reason = ("You have strong historical purchase/conversion data — retarget warm "
                     "visitors and scale with a purchase-based Lookalike.")
    elif has_brand and brand >= 65:
        audience_type = "Broad + 1-5% Lookalike"
        at_reason = ("High brand awareness lets Meta's algorithm work efficiently on a broad "
                     "audience, boosted by a Lookalike seed.")
    else:
        audience_type = "Interest stack + 1-3% Lookalike"
        at_reason = ("No historical performance data was provided, so this starts cold: a "
                     "focused interest stack plus a broad-signal Lookalike to find buyers, "
                     "then broaden as first-party data grows.")

    # Countries: home market first + 2 expansion markets
    countries = [home_country] + [c for c in _MARKET_POOL if c != home_country][:3]

    # Objective note
    obj_note = {
        "Sales": "Optimise for Purchase conversions with a 7-day click attribution window.",
        "Conversions": "Optimise for Purchase or Add-to-Cart depending on pixel volume.",
        "Traffic": "Consider switching to a Conversions objective once you have pixel data.",
        "Awareness": "Use broad targeting and Reach optimisation for efficient impressions.",
        "Lead Generation": "Pair with an Instant Form and Lookalike of prior leads.",
    }.get(objective, "Align optimisation event with your primary business goal.")

    est_size = "2M – 8M" if audience_type.startswith("Interest") else \
               "5M – 20M" if audience_type.startswith("Broad") else "0.5M – 3M"

    # Purchase intent signal — only computed from data the user actually provided.
    # Without history we do not invent an intent level.
    if not has_intent_data:
        intent = "Insufficient Data"
        intent_available = False
    else:
        intent_score = (min(purchases / 500, 1) * 0.4 + min(prev_cvr / 5, 1) * 0.35
                        + min(brand / 100, 1) * 0.25)
        if intent_score >= 0.6:
            intent = "High Purchase Intent"
        elif intent_score >= 0.35:
            intent = "Medium Purchase Intent"
        else:
            intent = "Cold / Awareness Stage"
        intent_available = True

    # Explicit Lookalike & Retargeting recommendations
    if has_purchases and purchases >= 100:
        lookalike = "1% Lookalike of Purchasers (last 180 days)"
    elif has_cvr and prev_cvr >= 2:
        lookalike = "1–2% Lookalike of Add-to-Cart & Leads (last 90 days)"
    else:
        lookalike = "1–3% Lookalike of Page Engagers & Video Viewers (broad seed)"
    retargeting = ("Website visitors (30d) + Add-to-Cart (14d) + Product viewers, "
                   "excluding recent purchasers")
    age_range_str = f"{ages[0].split('-')[0]}–{ages[-1].split('-')[-1]}"

    return {
        "age_ranges": ages,
        "primary_age": ages[0],
        "age_range_str": age_range_str,
        "gender": gender,
        "audience_type": audience_type,
        "audience_type_reason": at_reason,
        "interests": interests,
        "countries": countries,
        "estimated_reach": est_size,
        "intent": intent,
        "intent_available": intent_available,
        "lookalike": lookalike,
        "retargeting": retargeting,
        "objective_note": obj_note,
        "rationale": (
            f"For {category or 'this product'} at a ${price:,.0f} price point, the strongest "
            f"starting audience is {gender.lower()} aged {ages[0]} in {home_country}, "
            f"using a {audience_type} strategy around interests like "
            f"{', '.join(interests[:3])}."
        ),
    }
