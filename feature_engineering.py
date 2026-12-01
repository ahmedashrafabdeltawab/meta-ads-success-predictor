"""
feature_engineering.py
----------------------
Single source of truth for the feature schema used across the whole project
(synthetic data generation, training, prediction and the Streamlit UI).

Keeping the schema centralised guarantees that the columns produced by the
synthetic data generator, the columns the model is trained on and the columns
the prediction form collects are always perfectly aligned.
"""

from __future__ import annotations

import pandas as pd


# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
TARGET = "success"


# ---------------------------------------------------------------------------
# Categorical features: name -> list of allowed values
# ---------------------------------------------------------------------------
CATEGORICAL_FEATURES: dict[str, list[str]] = {
    "campaign_objective": [
        "Conversions", "Sales", "Traffic", "Awareness",
        "Engagement", "Lead Generation", "App Installs",
    ],
    "audience_type": ["Broad", "Lookalike", "Interest", "Retargeting", "Custom"],
    "country": [
        "United States", "United Kingdom", "Canada", "Australia", "Germany",
        "France", "Netherlands", "United Arab Emirates", "Saudi Arabia", "India",
    ],
    "age_range": ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
    "gender": ["All", "Male", "Female"],
    "placement": [
        "Feed", "Stories", "Reels", "Marketplace",
        "Audience Network", "Explore", "Search",
    ],
    "creative_type": ["Image", "Video", "Carousel", "Collection"],
    "cta": [
        "Shop Now", "Learn More", "Sign Up", "Get Offer",
        "Buy Now", "Subscribe", "Download", "Book Now",
    ],
    "product_category": [
        "Apparel", "Electronics", "Beauty", "Home & Garden", "Fitness",
        "Toys", "Jewelry", "Food & Beverage", "Pet Supplies", "Health",
    ],
    "seasonality": ["Peak", "High", "Normal", "Low"],
}


# ---------------------------------------------------------------------------
# Numeric features: name -> dict(min, max, default, step, unit, help)
# ---------------------------------------------------------------------------
NUMERIC_FEATURES: dict[str, dict] = {
    "daily_budget": dict(min=5.0, max=1000.0, default=50.0, step=5.0, unit="$",
                         help="Daily ad spend in USD."),
    "campaign_duration": dict(min=1.0, max=90.0, default=14.0, step=1.0, unit="days",
                              help="Planned campaign length in days."),
    "video_length": dict(min=0.0, max=120.0, default=15.0, step=1.0, unit="s",
                         help="Video length in seconds (0 for static creatives)."),
    "headline_length": dict(min=10.0, max=120.0, default=40.0, step=1.0, unit="chars",
                            help="Number of characters in the headline."),
    "primary_text_length": dict(min=20.0, max=600.0, default=125.0, step=5.0, unit="chars",
                                help="Number of characters in the primary text."),
    "discount_pct": dict(min=0.0, max=80.0, default=20.0, step=1.0, unit="%",
                         help="Discount offered in the ad."),
    "product_price": dict(min=5.0, max=2000.0, default=60.0, step=1.0, unit="$",
                          help="Product price in USD."),
    "brand_popularity": dict(min=0.0, max=100.0, default=50.0, step=1.0, unit="/100",
                             help="Brand awareness / popularity index."),
    "historical_ctr": dict(min=0.1, max=10.0, default=1.5, step=0.1, unit="%",
                           help="Historical click-through rate."),
    "historical_cpc": dict(min=0.1, max=10.0, default=1.2, step=0.1, unit="$",
                           help="Historical cost per click."),
    "historical_cpm": dict(min=1.0, max=50.0, default=12.0, step=0.5, unit="$",
                           help="Historical cost per 1,000 impressions."),
    "historical_roas": dict(min=0.0, max=10.0, default=2.5, step=0.1, unit="x",
                            help="Historical return on ad spend."),
    "historical_purchases": dict(min=0.0, max=10000.0, default=200.0, step=10.0, unit="",
                                 help="Historical purchases from similar campaigns."),
    "engagement_rate": dict(min=0.0, max=20.0, default=4.0, step=0.1, unit="%",
                            help="Historical engagement rate."),
    "image_quality_score": dict(min=0.0, max=100.0, default=70.0, step=1.0, unit="/100",
                                help="Visual quality score of the creative."),
    "readability_score": dict(min=0.0, max=100.0, default=65.0, step=1.0, unit="/100",
                              help="How easy the ad copy is to read."),
    "hook_score": dict(min=0.0, max=100.0, default=60.0, step=1.0, unit="/100",
                       help="Strength of the opening hook."),
    "offer_score": dict(min=0.0, max=100.0, default=60.0, step=1.0, unit="/100",
                        help="Attractiveness of the offer."),
    "emotion_score": dict(min=0.0, max=100.0, default=55.0, step=1.0, unit="/100",
                          help="Emotional pull of the copy."),
    "urgency_score": dict(min=0.0, max=100.0, default=50.0, step=1.0, unit="/100",
                          help="Sense of urgency in the copy."),
    "competitor_density": dict(min=0.0, max=100.0, default=50.0, step=1.0, unit="/100",
                               help="How crowded the auction is."),
    "ad_frequency": dict(min=1.0, max=10.0, default=2.5, step=0.1, unit="x",
                         help="Average times a user sees the ad."),
    "creative_fatigue_score": dict(min=0.0, max=100.0, default=30.0, step=1.0, unit="/100",
                                   help="How worn-out the creative is (higher = worse)."),
    "landing_page_speed": dict(min=0.5, max=10.0, default=2.5, step=0.1, unit="s",
                               help="Landing page load time (lower is better)."),
    "page_trust_score": dict(min=0.0, max=100.0, default=75.0, step=1.0, unit="/100",
                             help="Trustworthiness of the landing page."),
    "previous_conversion_rate": dict(min=0.0, max=15.0, default=2.5, step=0.1, unit="%",
                                     help="Historical landing page conversion rate."),
}


# ---------------------------------------------------------------------------
# Convenience collections
# ---------------------------------------------------------------------------
CATEGORICAL_COLUMNS: list[str] = list(CATEGORICAL_FEATURES.keys())
NUMERIC_COLUMNS: list[str] = list(NUMERIC_FEATURES.keys())

# Deterministic feature order used everywhere (categoricals first, then numerics).
FEATURE_ORDER: list[str] = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS

# Human friendly labels for the UI / explanations.
FEATURE_LABELS: dict[str, str] = {
    "campaign_objective": "Campaign Objective",
    "audience_type": "Audience Type",
    "country": "Country",
    "age_range": "Age Range",
    "gender": "Gender",
    "placement": "Placement",
    "creative_type": "Creative Type",
    "cta": "Call To Action",
    "product_category": "Product Category",
    "seasonality": "Seasonality",
    "daily_budget": "Daily Budget",
    "campaign_duration": "Campaign Duration",
    "video_length": "Video Length",
    "headline_length": "Headline Length",
    "primary_text_length": "Primary Text Length",
    "discount_pct": "Discount %",
    "product_price": "Product Price",
    "brand_popularity": "Brand Popularity",
    "historical_ctr": "Historical CTR",
    "historical_cpc": "Historical CPC",
    "historical_cpm": "Historical CPM",
    "historical_roas": "Historical ROAS",
    "historical_purchases": "Historical Purchases",
    "engagement_rate": "Engagement Rate",
    "image_quality_score": "Image Quality Score",
    "readability_score": "Readability Score",
    "hook_score": "Hook Score",
    "offer_score": "Offer Score",
    "emotion_score": "Emotion Score",
    "urgency_score": "Urgency Score",
    "competitor_density": "Competitor Density",
    "ad_frequency": "Ad Frequency",
    "creative_fatigue_score": "Creative Fatigue Score",
    "landing_page_speed": "Landing Page Speed",
    "page_trust_score": "Page Trust Score",
    "previous_conversion_rate": "Previous Conversion Rate",
}


# ---------------------------------------------------------------------------
# Tooltips for advanced metrics. Each explains: what it means, why it matters,
# and whether higher or lower is better.
# ---------------------------------------------------------------------------
TOOLTIPS: dict[str, str] = {
    "historical_ctr": "Average click-through rate from previous similar campaigns. "
                      "Signals how compelling your creative is. Higher is better.",
    "historical_cpc": "Average cost per click from past campaigns. Reflects auction "
                      "efficiency. Lower is better.",
    "historical_cpm": "Cost per 1,000 impressions historically. Reflects how expensive it is "
                      "to reach your audience. Lower is better.",
    "historical_roas": "Return on Ad Spend from historical campaigns (revenue ÷ spend). "
                       "The core profitability signal. Higher is better.",
    "historical_purchases": "Purchases generated by similar past campaigns. More purchase "
                            "history helps the model and unlocks retargeting. Higher is better.",
    "engagement_rate": "Share of people who liked, commented, shared or saved the ad. "
                       "Signals creative resonance. Higher is better.",
    "previous_conversion_rate": "Historical share of landing-page visitors who converted. "
                                "Measures funnel strength. Higher is better.",
    "brand_popularity": "How well-known your brand is (0–100). Strong brands convert cold "
                        "traffic more easily. Higher is better.",
    "landing_page_speed": "Average page load time in seconds. Slow pages lose mobile buyers. "
                          "Lower is better.",
    "page_trust_score": "Estimated trustworthiness of the landing page (reviews, guarantees, "
                        "secure checkout). Higher is better.",
    "competitor_density": "Estimated market competition in the auction (0–100). Crowded "
                          "auctions raise costs. Lower is better.",
    "creative_fatigue_score": "Measures whether similar creatives have likely been overused "
                              "(0–100). Fatigue kills performance. Lower is better.",
    "ad_frequency": "Average number of times a user sees the ad. High frequency signals a "
                    "narrow audience and fatigue. Lower is better.",
    "offer_score": "Quality and attractiveness of the offer (0–100). A strong offer lifts "
                   "conversion rate. Higher is better.",
    "hook_score": "Strength of the first sentence / opening of the ad (0–100). A strong hook "
                  "stops the scroll. Higher is better.",
    "emotion_score": "How emotionally persuasive the copy is (0–100). Emotion drives action. "
                     "Higher is better.",
    "urgency_score": "How much the copy motivates immediate action (0–100). Well-judged "
                     "urgency lifts conversions. Higher is better.",
    "readability_score": "How easy the copy is to read (0–100). Clear copy converts better. "
                         "Higher is better.",
    "image_quality_score": "Overall creative quality from computer-vision analysis (0–100). "
                           "Higher is better.",
    "discount_pct": "Discount offered in the ad. A meaningful discount improves the offer, but "
                    "extreme discounts can hurt margin and need substantiation.",
    "audience_type": "The targeting strategy used (Broad, Lookalike, Interest, Retargeting, "
                     "Custom). Warmer audiences (Retargeting/Lookalike) usually convert better.",
    "daily_budget": "Daily ad spend. Too low starves learning; too high before proof burns "
                    "cash. Match budget to proven ROAS.",
    # --- Composite / derived scores (explain how each is calculated) ---------
    "overall_score": "What: a 0-100 composite of ad quality. How: a weighted blend of Copy (20%), "
                     "Creative (20%), Audience (15%), Campaign Setup (15%), Offer (10%), Landing "
                     "Experience (10%) and Meta Policy (10%); components with no data are excluded "
                     "and their weight is redistributed. Why: a single defensible quality number. "
                     "Higher is better.",
    "copy_quality": "What: persuasiveness and clarity of your copy (0-100). How: a heuristic blend "
                    "of Hook, Emotion, Urgency and Readability. Why: copy drives CTR. Higher is better.",
    "creative_quality": "What: visual quality of the creative (0-100). How: computer-vision analysis "
                        "of brightness, contrast, sharpness, resolution, text density and balance. "
                        "Why: creative is the biggest CTR lever. Higher is better. Not Available "
                        "without an uploaded image.",
    "audience_quality": "What: how well-targeted the audience is (0-100). How: a rule engine scoring "
                        "audience type (warm vs cold), interest specificity, exclusions and age focus. "
                        "Why: sharper targeting lifts ROAS. Higher is better.",
    "campaign_setup": "What: soundness and completeness of the campaign (0-100). How: a rule engine "
                      "scoring budget adequacy, duration, objective-CTA alignment and required fields. "
                      "Why: a complete, well-structured campaign learns faster. Higher is better.",
    "landing_experience": "What: quality of the post-click experience (0-100). How: a blend of page "
                          "trust and load speed. Why: slow, low-trust pages lose conversions. Higher "
                          "is better. Not Available unless you provide page trust or load speed.",
    "policy_compliance": "This score only measures compliance with Meta Advertising Policies and does "
                         "not indicate campaign performance. How: 13 automated policy checks. Higher "
                         "is better; a Fail is likely to be rejected.",
}


# ---------------------------------------------------------------------------
# Historical / performance signals.
#
# These are only knowable from an account's real delivery history. They are
# OPTIONAL in the UI. When the user does not supply them, the application must
# show them as "Not Available" with a reason — it must NEVER fabricate a value.
#
# The CatBoost model still needs a number for every feature, so a NEUTRAL prior
# (the feature's default) is imputed internally purely to run the forecast — but
# that imputed value is never displayed as though it were a real, measured metric.
# ---------------------------------------------------------------------------
HISTORICAL_SIGNALS: dict[str, str] = {
    "historical_ctr": "No previous campaign history has been provided.",
    "historical_cpc": "No previous campaign history has been provided.",
    "historical_cpm": "No previous campaign history has been provided.",
    "historical_roas": "No previous campaign history has been provided.",
    "historical_purchases": "No previous campaign history has been provided.",
    "previous_conversion_rate": "No landing-page conversion history has been provided.",
    "engagement_rate": "No previous engagement history has been provided.",
    "brand_popularity": "Brand popularity has not been supplied and cannot be measured before launch.",
    "creative_fatigue_score": "The ad has not been delivered yet, so creative fatigue cannot be measured.",
    "competitor_density": "Auction / competitive-density data has not been provided.",
    "ad_frequency": "Frequency is only known after the ad starts delivering.",
    "landing_page_speed": "Landing-page speed has not been measured.",
    "page_trust_score": "Page trust has not been supplied.",
}

# The subset surfaced most prominently in the report (matches the user's list).
KEY_HISTORICAL_SIGNALS: list[str] = [
    "historical_ctr", "historical_roas", "previous_conversion_rate",
    "historical_purchases", "brand_popularity", "creative_fatigue_score",
    "page_trust_score", "competitor_density",
]

# Whether a higher value is better (for display arrows / colouring).
HIGHER_IS_BETTER: dict[str, bool] = {
    "historical_ctr": True, "historical_cpc": False, "historical_cpm": False,
    "historical_roas": True, "historical_purchases": True,
    "previous_conversion_rate": True, "engagement_rate": True,
    "brand_popularity": True, "creative_fatigue_score": False,
    "competitor_density": False, "ad_frequency": False,
    "landing_page_speed": False, "page_trust_score": True,
}

_AGE_BANDS = [(0, 24, "18-24"), (25, 34, "25-34"), (35, 44, "35-44"),
              (45, 54, "45-54"), (55, 64, "55-64"), (65, 200, "65+")]


def historical_reason(feature: str) -> str:
    """Explain why a historical signal is Not Available when it wasn't supplied."""
    return HISTORICAL_SIGNALS.get(feature, "Not provided for this campaign.")


def age_band_for(min_age: float, max_age: float) -> str:
    """Map a Meta-style min/max age range onto the model's age-range band."""
    mid = (float(min_age) + float(max_age)) / 2.0
    for lo, hi, name in _AGE_BANDS:
        if mid <= hi:
            return name
    return "65+"


def tooltip(feature: str) -> str:
    """Return the tooltip text for a feature, or a sensible fallback."""
    meta = NUMERIC_FEATURES.get(feature, {})
    return TOOLTIPS.get(feature) or meta.get("help", "")


def label(feature: str) -> str:
    """Return a human friendly label for a feature/column name."""
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").title())


def get_feature_defaults() -> dict:
    """Return a dict of sensible default values for every input feature."""
    defaults: dict = {}
    for col, values in CATEGORICAL_FEATURES.items():
        defaults[col] = values[0]
    for col, meta in NUMERIC_FEATURES.items():
        defaults[col] = meta["default"]
    return defaults


def build_input_dataframe(input_dict: dict) -> pd.DataFrame:
    """
    Turn a single dictionary of feature values into a one-row DataFrame with
    the exact column order the model expects and the correct dtypes.
    """
    row = {}
    for col in FEATURE_ORDER:
        row[col] = input_dict.get(col, get_feature_defaults()[col])
    df = pd.DataFrame([row], columns=FEATURE_ORDER)
    return align_features(df)


def align_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure a DataFrame has exactly the model feature columns, in order, with
    categoricals as strings and numerics as floats. Missing columns are filled
    with defaults so partial CSV uploads still work.
    """
    defaults = get_feature_defaults()
    df = df.copy()

    for col in FEATURE_ORDER:
        if col not in df.columns:
            df[col] = defaults[col]

    df = df[FEATURE_ORDER]

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype(str)

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(defaults[col]).astype(float)

    return df


def get_categorical_indices() -> list[int]:
    """Return the positional indices of categorical features (for CatBoost Pool)."""
    return [FEATURE_ORDER.index(col) for col in CATEGORICAL_COLUMNS]
