"""
synthetic_data.py
-----------------
Generate a realistic synthetic Meta (Facebook/Instagram) Ads ecommerce dataset.

The generator does NOT assign random labels. Instead it builds a handful of
latent quality factors (brand strength, creative quality, audience quality,
offer strength and funnel health), derives correlated marketing metrics from
them, and finally computes a latent "success" score from a weighted, business
sensible combination of features. The binary target is a noisy threshold of
that latent score, so the relationships are genuinely learnable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from feature_engineering import (
    CATEGORICAL_FEATURES,
    FEATURE_ORDER,
    TARGET,
)


def _clip(a, lo, hi):
    return np.clip(a, lo, hi)


def _minmax(a):
    a = np.asarray(a, dtype=float)
    rng = a.max() - a.min()
    if rng == 0:
        return np.zeros_like(a)
    return (a - a.min()) / rng


def generate_synthetic_data(n_rows: int = 10000, seed: int = 42) -> pd.DataFrame:
    """
    Return a DataFrame with `n_rows` synthetic ad campaigns and a binary
    `success` target driven by realistic feature relationships.
    """
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Latent quality factors (the hidden drivers of performance)
    # ------------------------------------------------------------------
    brand_q = rng.normal(0, 1, n_rows)        # brand strength
    creative_q = rng.normal(0, 1, n_rows)     # creative quality
    audience_q = rng.normal(0, 1, n_rows)     # audience/targeting quality
    offer_q = rng.normal(0, 1, n_rows)        # offer attractiveness
    funnel_q = rng.normal(0, 1, n_rows)       # landing page / funnel health

    # ------------------------------------------------------------------
    # Categorical features
    # ------------------------------------------------------------------
    def pick(name, p=None):
        return rng.choice(CATEGORICAL_FEATURES[name], size=n_rows, p=p)

    campaign_objective = pick("campaign_objective",
                              p=[0.24, 0.20, 0.16, 0.10, 0.12, 0.12, 0.06])
    audience_type = pick("audience_type", p=[0.24, 0.22, 0.24, 0.20, 0.10])
    country = pick("country",
                   p=[0.30, 0.14, 0.10, 0.08, 0.08, 0.07, 0.05, 0.06, 0.05, 0.07])
    age_range = pick("age_range", p=[0.16, 0.30, 0.24, 0.15, 0.10, 0.05])
    gender = pick("gender", p=[0.60, 0.20, 0.20])
    placement = pick("placement", p=[0.30, 0.18, 0.18, 0.08, 0.08, 0.10, 0.08])
    creative_type = pick("creative_type", p=[0.42, 0.30, 0.20, 0.08])
    cta = pick("cta", p=[0.22, 0.16, 0.12, 0.14, 0.12, 0.08, 0.08, 0.08])
    product_category = pick("product_category")
    seasonality = pick("seasonality", p=[0.15, 0.25, 0.40, 0.20])

    # ------------------------------------------------------------------
    # Numeric features derived from latent factors (correlated & realistic)
    # ------------------------------------------------------------------
    daily_budget = _clip(rng.lognormal(mean=3.7, sigma=0.7, size=n_rows), 5, 1000)
    campaign_duration = _clip(rng.gamma(3.0, 5.0, n_rows), 1, 90).round()

    # Video length depends on creative type
    video_length = np.where(
        creative_type == "Video",
        _clip(rng.normal(20, 10, n_rows), 3, 120),
        np.where(creative_type == "Collection",
                 _clip(rng.normal(8, 5, n_rows), 0, 30),
                 0.0),
    )

    headline_length = _clip(rng.normal(42, 16, n_rows), 10, 120).round()
    primary_text_length = _clip(rng.normal(140, 70, n_rows), 20, 600).round()

    discount_pct = _clip(20 + 14 * offer_q + rng.normal(0, 6, n_rows), 0, 80).round()
    product_price = _clip(rng.lognormal(mean=3.9, sigma=0.8, size=n_rows), 5, 2000).round(2)

    brand_popularity = _clip(50 + 18 * brand_q + rng.normal(0, 6, n_rows), 0, 100).round()

    historical_ctr = _clip(
        1.5 + 0.9 * creative_q + 0.5 * audience_q + 0.3 * brand_q + rng.normal(0, 0.4, n_rows),
        0.1, 10,
    ).round(2)
    historical_cpc = _clip(
        1.6 - 0.35 * (brand_q + audience_q) + rng.normal(0, 0.3, n_rows),
        0.1, 10,
    ).round(2)
    historical_cpm = _clip(
        12 - 2.0 * brand_q + rng.normal(0, 2.5, n_rows),
        1, 50,
    ).round(2)
    historical_roas = _clip(
        2.6 + 1.1 * brand_q + 0.9 * audience_q + 0.7 * offer_q + 0.5 * funnel_q
        + rng.normal(0, 0.6, n_rows),
        0, 10,
    ).round(2)
    historical_purchases = _clip(
        rng.lognormal(mean=4.6, sigma=1.0, size=n_rows) * (1 + 0.25 * brand_q),
        0, 10000,
    ).round()
    engagement_rate = _clip(
        4 + 1.6 * creative_q + 0.8 * brand_q + rng.normal(0, 1.2, n_rows),
        0, 20,
    ).round(2)

    image_quality_score = _clip(70 + 16 * creative_q + rng.normal(0, 6, n_rows), 0, 100).round()
    readability_score = _clip(65 + 14 * creative_q + rng.normal(0, 8, n_rows), 0, 100).round()
    hook_score = _clip(60 + 18 * creative_q + rng.normal(0, 8, n_rows), 0, 100).round()
    offer_score = _clip(58 + 20 * offer_q + rng.normal(0, 8, n_rows), 0, 100).round()
    emotion_score = _clip(55 + 16 * creative_q + rng.normal(0, 9, n_rows), 0, 100).round()
    urgency_score = _clip(50 + 15 * offer_q + rng.normal(0, 10, n_rows), 0, 100).round()

    competitor_density = _clip(50 + rng.normal(0, 18, n_rows), 0, 100).round()
    ad_frequency = _clip(rng.gamma(2.2, 1.1, n_rows), 1, 10).round(2)
    creative_fatigue_score = _clip(
        30 + 8 * ad_frequency - 20 * creative_q * 0.3 + rng.normal(0, 10, n_rows),
        0, 100,
    ).round()
    landing_page_speed = _clip(3.0 - 0.9 * funnel_q + rng.normal(0, 0.7, n_rows), 0.5, 10).round(2)
    page_trust_score = _clip(75 + 12 * funnel_q + 6 * brand_q + rng.normal(0, 6, n_rows), 0, 100).round()
    previous_conversion_rate = _clip(
        2.6 + 1.1 * funnel_q + 0.6 * offer_q + rng.normal(0, 0.6, n_rows),
        0, 15,
    ).round(2)

    df = pd.DataFrame({
        "campaign_objective": campaign_objective,
        "audience_type": audience_type,
        "country": country,
        "age_range": age_range,
        "gender": gender,
        "placement": placement,
        "creative_type": creative_type,
        "cta": cta,
        "product_category": product_category,
        "seasonality": seasonality,
        "daily_budget": daily_budget.round(2),
        "campaign_duration": campaign_duration,
        "video_length": video_length.round(1),
        "headline_length": headline_length,
        "primary_text_length": primary_text_length,
        "discount_pct": discount_pct,
        "product_price": product_price,
        "brand_popularity": brand_popularity,
        "historical_ctr": historical_ctr,
        "historical_cpc": historical_cpc,
        "historical_cpm": historical_cpm,
        "historical_roas": historical_roas,
        "historical_purchases": historical_purchases,
        "engagement_rate": engagement_rate,
        "image_quality_score": image_quality_score,
        "readability_score": readability_score,
        "hook_score": hook_score,
        "offer_score": offer_score,
        "emotion_score": emotion_score,
        "urgency_score": urgency_score,
        "competitor_density": competitor_density,
        "ad_frequency": ad_frequency,
        "creative_fatigue_score": creative_fatigue_score,
        "landing_page_speed": landing_page_speed,
        "page_trust_score": page_trust_score,
        "previous_conversion_rate": previous_conversion_rate,
    })

    # ------------------------------------------------------------------
    # Categorical effect encodings (business intuition)
    # ------------------------------------------------------------------
    audience_bonus = df["audience_type"].map(
        {"Retargeting": 0.9, "Lookalike": 0.6, "Custom": 0.4, "Interest": 0.1, "Broad": -0.4}
    ).astype(float)

    creative_bonus = df["creative_type"].map(
        {"Video": 0.5, "Carousel": 0.35, "Collection": 0.25, "Image": 0.0}
    ).astype(float)

    objective_bonus = df["campaign_objective"].map(
        {"Sales": 0.5, "Conversions": 0.45, "Lead Generation": 0.2, "App Installs": 0.1,
         "Traffic": -0.1, "Engagement": -0.15, "Awareness": -0.3}
    ).astype(float)

    placement_bonus = df["placement"].map(
        {"Reels": 0.3, "Feed": 0.25, "Stories": 0.2, "Explore": 0.05,
         "Marketplace": 0.0, "Search": 0.1, "Audience Network": -0.25}
    ).astype(float)

    season_bonus = df["seasonality"].map(
        {"Peak": 0.6, "High": 0.3, "Normal": 0.0, "Low": -0.35}
    ).astype(float)

    cta_bonus = df["cta"].map(
        {"Shop Now": 0.3, "Buy Now": 0.3, "Get Offer": 0.25, "Sign Up": 0.1,
         "Book Now": 0.15, "Subscribe": 0.05, "Download": 0.05, "Learn More": -0.1}
    ).astype(float)

    # ------------------------------------------------------------------
    # Latent success score (weighted, business sensible)
    # ------------------------------------------------------------------
    z = (
        1.35 * _minmax(df["historical_roas"])
        + 0.90 * _minmax(df["historical_ctr"])
        + 0.70 * _minmax(df["previous_conversion_rate"])
        + 0.60 * _minmax(df["engagement_rate"])
        + 0.55 * _minmax(df["hook_score"])
        + 0.55 * _minmax(df["offer_score"])
        + 0.45 * _minmax(df["image_quality_score"])
        + 0.40 * _minmax(df["emotion_score"])
        + 0.35 * _minmax(df["readability_score"])
        + 0.35 * _minmax(df["urgency_score"])
        + 0.45 * _minmax(df["brand_popularity"])
        + 0.45 * _minmax(df["page_trust_score"])
        + 0.35 * _minmax(df["discount_pct"])
        + 0.30 * _minmax(np.log1p(df["historical_purchases"]))
        + 0.20 * _minmax(np.log1p(df["daily_budget"]))
        # Negative drivers
        - 0.60 * _minmax(df["competitor_density"])
        - 0.55 * _minmax(df["creative_fatigue_score"])
        - 0.50 * _minmax(df["landing_page_speed"])
        - 0.40 * _minmax(df["historical_cpc"])
        - 0.30 * _minmax(df["historical_cpm"])
        - 0.30 * _minmax(df["ad_frequency"])
        # Categorical bonuses
        + 0.5 * audience_bonus
        + 0.5 * creative_bonus
        + 0.5 * objective_bonus
        + 0.4 * placement_bonus
        + 0.5 * season_bonus
        + 0.4 * cta_bonus
    )

    # Mild non-linear interaction: a great offer only converts on a fast page.
    z += 0.4 * (_minmax(df["offer_score"]) * (df["landing_page_speed"] < 3.0).astype(float))

    # Standardise and add irreducible noise, then threshold near the median
    z = (z - z.mean()) / z.std()
    noise = rng.normal(0, 0.85, n_rows)
    latent = z + noise
    threshold = np.quantile(latent, 0.52)  # ~48% positive class
    df[TARGET] = (latent > threshold).astype(int)

    # Keep column order deterministic (features first, target last)
    df = df[FEATURE_ORDER + [TARGET]]
    return df


if __name__ == "__main__":
    data = generate_synthetic_data(10000)
    print(data.shape)
    print(data[TARGET].value_counts(normalize=True).round(3).to_dict())
    print(data.head())
