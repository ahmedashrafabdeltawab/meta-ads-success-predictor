"""
policy_compliance.py
--------------------
Rule-based Meta (Facebook/Instagram) Ads policy compliance checker.

This does NOT call any external Meta API. It applies a curated set of heuristics
that mirror Meta's public advertising policies (prohibited/restricted content,
sensational or unsubstantiated claims, personal-attribute assertions, low-quality
formatting, and creative best-practices) to the ad's copy and image features.

Returns a structured, UI-friendly compliance report.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Vocabularies
# ---------------------------------------------------------------------------
_PROHIBITED_PRODUCTS = [
    "tobacco", "cigarette", "vape", "vaping", "e-cigarette", "nicotine",
    "weapon", "firearm", "gun", "ammo", "ammunition", "silencer",
    "cocaine", "heroin", "cannabis", "marijuana", "weed", "cbd", "thc",
    "casino", "gambling", "betting", "poker",
    "counterfeit", "replica watch", "fake id",
]
_RESTRICTED = ["alcohol", "beer", "wine", "whiskey", "vodka", "supplement", "cbd"]

_SENSATIONAL = [
    "miracle", "cure", "guaranteed", "100% guaranteed", "no risk", "risk-free",
    "once in a lifetime", "overnight results", "instant results", "magic",
    "unbelievable results", "secret formula", "doctors hate",
]
_HEALTH_CLAIMS = [
    "lose weight fast", "burn fat", "melt fat", "cure", "treat", "reverse aging",
    "anti-aging", "clinically proven", "detox", "boost immunity", "cures",
]
_FINANCIAL_CLAIMS = [
    "get rich", "make money fast", "double your income", "guaranteed returns",
    "guaranteed income", "passive income guaranteed", "financial freedom overnight",
    "quick cash", "easy money",
]
_CLICKBAIT = [
    "you won't believe", "shocking", "this one weird trick", "one weird trick",
    "click here", "doctors don't want", "banned", "they don't want you to know",
    "what happens next", "number 7 will", "jaw-dropping",
]
_PERSONAL_ATTR_TRIGGERS = [
    "depressed", "depression", "anxiety", "overweight", "obese", "bankrupt",
    "diabetic", "diabetes", "divorced", "single", "unemployed", "std", "hiv",
    "pregnant", "addicted", "addiction", "lonely", "insecure",
]
_SUPERLATIVES = ["best", "#1", "number one", "world's best", "cheapest", "greatest ever"]

_EMOJI_RE = re.compile(
    "[" "\U0001F300-\U0001FAFF" "\U00002600-\U000027BF" "\U0001F1E6-\U0001F1FF" "]",
    flags=re.UNICODE,
)

# Severity weights for scoring
_WEIGHT = {"high": 26, "medium": 12, "low": 5}

# Categories that block a Meta submission outright, regardless of severity score.
# These mirror Meta's non-negotiable rejection reasons (prohibited goods, financial
# get-rich-quick claims, personal-attribute assertions).
_CRITICAL_CATEGORIES = {
    "Prohibited content", "Financial claims", "Personal attributes",
}


def _find(text: str, vocab: list[str]) -> list[str]:
    t = f" {text.lower()} "
    return [w for w in vocab if w in t]


def _caps_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if c.isupper()) / len(letters)


def check_policy_compliance(headline: str, primary_text: str, cta: str,
                            discount_pct: float = 0.0,
                            product_category: str = "",
                            image_features: dict | None = None) -> dict:
    """
    Run all policy checks and return a compliance report:
        {
          score: 0-100, status: Pass|Review|Fail, status_color,
          issues: [{severity, category, message, fix}],
          checks_total, checks_passed, summary
        }
    """
    headline = headline or ""
    primary_text = primary_text or ""
    cta = cta or ""
    full = f"{headline}. {primary_text}"
    issues: list[dict] = []

    def add(sev, category, message, fix):
        issues.append(dict(severity=sev, category=category, message=message, fix=fix))

    checks_total = 0

    # 1. Prohibited products -------------------------------------------------
    checks_total += 1
    hits = _find(full, _PROHIBITED_PRODUCTS)
    if hits:
        add("high", "Prohibited content",
            f"References potentially prohibited products ({', '.join(hits[:3])}).",
            "Remove prohibited product references — these ads are rejected by Meta.")

    # 2. Restricted categories ----------------------------------------------
    checks_total += 1
    rhits = _find(full, _RESTRICTED)
    if rhits:
        add("medium", "Restricted content",
            f"Mentions restricted categories ({', '.join(rhits[:3])}) that require "
            "age-gating and written permission.",
            "Ensure age/targeting restrictions and Meta authorisation are in place.")

    # 3. Sensational / unsubstantiated claims -------------------------------
    checks_total += 1
    shits = _find(full, _SENSATIONAL)
    if shits:
        add("high", "Exaggerated claims",
            f"Contains sensational or absolute claims ({', '.join(shits[:3])}).",
            "Replace absolute guarantees with realistic, substantiated language.")

    # 4. Health claims -------------------------------------------------------
    checks_total += 1
    hhits = _find(full, _HEALTH_CLAIMS)
    if hhits:
        add("medium", "Health claims",
            f"Uses health/efficacy claims ({', '.join(hhits[:3])}) that Meta requires to "
            "be substantiated and non-misleading.",
            "Soften efficacy claims and avoid promising specific medical outcomes.")

    # 5. Financial claims ----------------------------------------------------
    checks_total += 1
    fhits = _find(full, _FINANCIAL_CLAIMS)
    if fhits:
        add("high", "Financial claims",
            f"Promises unrealistic financial outcomes ({', '.join(fhits[:2])}).",
            "Remove get-rich-quick language — this is a common rejection reason.")

    # 6. Personal attributes -------------------------------------------------
    checks_total += 1
    lower = full.lower()
    attr_hits = [w for w in _PERSONAL_ATTR_TRIGGERS if w in f" {lower} "]
    implies = attr_hits and (re.search(r"\b(are|do)\s+you\b", lower)
                             or re.search(r"\byour\b", lower))
    if implies:
        add("high", "Personal attributes",
            f"May imply knowledge of a personal attribute ({', '.join(attr_hits[:2])}). "
            "Meta prohibits ads that assert or imply personal characteristics.",
            "Reframe to describe the product/benefit, not the reader's personal condition "
            "(e.g. 'A calmer routine' instead of 'Are you anxious?').")

    # 7. Clickbait -----------------------------------------------------------
    checks_total += 1
    chits = _find(full, _CLICKBAIT)
    if chits:
        add("medium", "Clickbait / engagement bait",
            f"Contains clickbait phrasing ({', '.join(chits[:2])}).",
            "Remove clickbait; describe the real value proposition instead.")

    # 8. Excessive capitalisation -------------------------------------------
    checks_total += 1
    if len(headline) >= 10 and _caps_ratio(headline) > 0.6:
        add("medium", "Formatting",
            "Headline uses excessive capitalisation (SHOUTING).",
            "Use sentence case — Meta flags all-caps text as low quality.")

    # 9. Excessive punctuation / emojis -------------------------------------
    checks_total += 1
    punct = full.count("!") + full.count("?")
    emojis = len(_EMOJI_RE.findall(full))
    if punct > 3 or "!!!" in full or emojis > 6:
        add("low", "Formatting",
            f"Excessive punctuation/emojis (! or ?: {punct}, emojis: {emojis}).",
            "Limit exclamation marks and emojis for a cleaner, higher-quality look.")

    # 10. Unsubstantiated superlatives --------------------------------------
    checks_total += 1
    suphits = _find(full, _SUPERLATIVES)
    if suphits:
        add("low", "Superlatives",
            f"Uses superlatives ({', '.join(suphits[:2])}) that may require proof.",
            "Back superlatives with evidence (ratings, awards) or soften them.")

    # 11. Extreme discount ---------------------------------------------------
    checks_total += 1
    if float(discount_pct) >= 80:
        add("low", "Offer substantiation",
            f"A {float(discount_pct):.0f}% discount is very high and may need substantiation.",
            "Ensure the original price and offer terms are genuine and clearly stated.")

    # 12. Weak / missing CTA -------------------------------------------------
    checks_total += 1
    if not cta.strip() or cta.strip().lower() == "learn more":
        add("low", "Call to action",
            "CTA is missing or passive ('Learn More').",
            "Use an action-oriented CTA aligned to the objective (e.g. 'Shop Now').")

    # 13. Image text density (advisory) -------------------------------------
    checks_total += 1
    if image_features is not None:
        # Very bright, low-contrast, low-sharpness images often carry heavy text overlays
        if image_features.get("sharpness_score", 100) < 25:
            add("low", "Creative quality",
                "Creative looks soft/low-detail; heavy text overlays can also reduce "
                "delivery. Keep on-image text minimal.",
                "Use a crisp visual with limited text; let the copy carry the message.")

    # ------------------------------------------------------------------ score
    penalty = sum(_WEIGHT[i["severity"]] for i in issues)
    score = max(0, 100 - penalty)
    highs = sum(1 for i in issues if i["severity"] == "high")

    # Critical, submission-blocking issues: any hard category, or any high-severity
    # violation. Meta policy overrides everything downstream from here.
    critical_issues = [
        i for i in issues
        if i["category"] in _CRITICAL_CATEGORIES or i["severity"] == "high"
    ]
    critical = len(critical_issues) > 0
    blocking_reasons = [f"{i['category']}: {i['message']}" for i in critical_issues]

    if highs > 0 or critical or score < 55:
        status, color = "Fail", "#f26d6d"
    elif score < 82:
        status, color = "Review", "#f6b23c"
    else:
        status, color = "Pass", "#31c48d"

    checks_passed = checks_total - len(issues)
    if status == "Pass":
        summary = "No policy issues detected — this ad aligns with Meta's advertising standards."
    elif status == "Review":
        summary = "Minor policy risks detected. Address the flagged items to reduce the chance of rejection."
    else:
        summary = "High-risk policy violations detected. This ad is likely to be rejected until fixed."

    # sort issues by severity
    order = {"high": 0, "medium": 1, "low": 2}
    issues.sort(key=lambda i: order[i["severity"]])

    return {
        "score": int(score),
        "status": status,
        "status_color": color,
        "issues": issues,
        "checks_total": checks_total,
        "checks_passed": max(checks_passed, 0),
        "summary": summary,
        "high_count": highs,
        "critical": critical,
        "blocking_reasons": blocking_reasons,
    }
