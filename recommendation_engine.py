"""
recommendation_engine.py
------------------------
Rule based, explainable recommendation engine. Given a campaign's inputs and
its predicted success probability, it produces prioritised, human readable
recommendations that each explain WHY they matter and their expected impact.

It also powers the AI Copy Analyzer heuristics (hook / emotion / urgency /
readability scoring) so the same business logic is reused across the app.
"""

from __future__ import annotations

import re

from feature_engineering import get_feature_defaults


# ---------------------------------------------------------------------------
# Campaign recommendations
# ---------------------------------------------------------------------------
def generate_recommendations(inputs: dict, probability: float,
                             provided: set | None = None) -> list[dict]:
    """
    Return a list of recommendation dicts sorted by priority:
        { title, why, impact, severity }  where severity in {high, medium, low}.

    `provided` is the set of historical signals the user actually supplied.
    Recommendations that would quote a historical metric are only produced when
    that metric was provided — the engine never cites a fabricated number.
    """
    d = get_feature_defaults()
    provided = provided if provided is not None else set()
    g = lambda k: inputs.get(k, d[k])  # noqa: E731
    has = lambda k: k in provided  # noqa: E731
    recos: list[dict] = []

    def add(title, why, impact, severity):
        recos.append(dict(title=title, why=why, impact=impact, severity=severity))

    # --- Budget (only quotes ROAS when it was actually provided) -----------
    budget = float(g("daily_budget"))
    roas = float(g("historical_roas"))
    if has("historical_roas") and budget < 25 and roas >= 2.5:
        add("Increase daily budget",
            f"Your budget is only ${budget:,.0f}/day but historical ROAS is {roas:.1f}x. "
            "You are leaving profitable scale on the table.",
            "Scale a proven winner", "high")
    elif has("historical_roas") and budget > 400 and roas < 1.5:
        add("Lower daily budget",
            f"Spending ${budget:,.0f}/day against a weak {roas:.1f}x ROAS burns cash before "
            "the creative proves itself. Start smaller and scale on results.",
            "Protect margin", "high")
    elif budget < 15:
        add("Give the campaign enough budget to learn",
            f"A ${budget:,.0f}/day budget may be too low to exit Meta's learning phase "
            "(~50 optimisation events/week). Consolidate spend to learn faster.",
            "Faster learning", "medium")

    # --- Offer / discount -------------------------------------------------
    discount = float(g("discount_pct"))
    price = float(g("product_price"))
    if discount < 10 and price > 40:
        add("Increase the discount / strengthen the offer",
            f"A {discount:.0f}% discount on a ${price:,.0f} product is a weak incentive for a "
            "cold audience. A stronger, time-boxed offer lifts conversion rate.",
            "Higher CVR & CTR", "high" if probability < 0.5 else "medium")

    # --- Copy: headline & primary text -----------------------------------
    headline = float(g("headline_length"))
    text = float(g("primary_text_length"))
    if headline > 60:
        add("Use a shorter headline",
            f"Your headline is {headline:.0f} characters. Meta truncates long headlines on "
            "mobile; punchy 30-40 character headlines read better and hook faster.",
            "Better hook & CTR", "medium")
    if text > 220:
        add("Reduce primary text length",
            f"Primary text is {text:.0f} characters. Long copy hides the offer below the "
            "'See more' fold. Lead with the benefit and trim filler.",
            "Higher engagement", "medium")

    # --- CTA --------------------------------------------------------------
    cta = str(g("cta"))
    obj = str(g("campaign_objective"))
    if cta == "Learn More" and obj in ("Sales", "Conversions"):
        add("Improve the CTA",
            "A 'Learn More' CTA is passive for a sales objective. Switch to 'Shop Now' or "
            "'Get Offer' to set purchase intent from the first tap.",
            "Higher CVR", "medium")

    # --- Creative type ----------------------------------------------------
    creative = str(g("creative_type"))
    if creative == "Image" and (not has("engagement_rate") or float(g("engagement_rate")) < 4):
        add("Test Video alongside your Image",
            "Static images often under-perform on Reels/Stories placements. Short (6-15s) "
            "video with an early hook typically lifts CTR and lowers CPM.",
            "Lower CPM & higher CTR", "medium")

    # --- Audience ---------------------------------------------------------
    audience = str(g("audience_type"))
    if audience == "Broad":
        add("Try a Lookalike audience",
            "Broad targeting is efficient at scale but cold. A 1-3% Lookalike of purchasers "
            "concentrates spend on high-intent users.",
            "Higher ROAS", "medium" if probability < 0.55 else "low")
    if has("ad_frequency"):
        freq = float(g("ad_frequency"))
        if freq > 3.5:
            add("Avoid audience overlap / refresh creative",
                f"Ad frequency is {freq:.1f}. High frequency signals a small or overlapping "
                "audience and drives fatigue. Broaden the audience or rotate creative.",
                "Lower fatigue & CPM", "high" if freq > 5 else "medium")

    # --- Landing page (only when the metric was actually provided) --------
    if has("landing_page_speed"):
        speed = float(g("landing_page_speed"))
        if speed > 3.5:
            add("Improve landing page speed",
                f"The landing page loads in {speed:.1f}s. Every extra second of load time drops "
                "mobile conversions sharply. Compress images and defer scripts.",
                "Higher CVR", "high" if speed > 5 else "medium")
    if has("page_trust_score") and float(g("page_trust_score")) < 55:
        add("Improve landing page trust",
            "A low trust score hurts conversions. Add reviews, guarantees, secure-checkout "
            "badges and clear returns/shipping info.",
            "Higher CVR", "medium")

    # --- Creative quality -------------------------------------------------
    # image_quality_score is measured from the uploaded creative (not history),
    # so it is only present as a real signal when an image was analysed.
    if "image_quality_score" in provided and float(g("image_quality_score")) < 55:
        add("Improve creative quality",
            "The creative quality score is low. Use sharp, well-lit, high-contrast visuals "
            "with a clear focal point and minimal on-image text.",
            "Higher CTR", "medium")
    if has("creative_fatigue_score") and float(g("creative_fatigue_score")) > 60:
        add("Refresh the creative",
            "Creative fatigue is high — the audience has seen this ad too often. Launch a "
            "fresh concept to reset performance.",
            "Lower CPM", "high")

    # --- Hook / urgency ---------------------------------------------------
    if float(g("hook_score")) < 50:
        add("Strengthen the opening hook",
            "A weak hook loses viewers in the first 3 seconds. Open with the core benefit, a "
            "bold claim or a pattern interrupt.",
            "Higher CTR & watch-time", "medium")
    if float(g("urgency_score")) < 40 and discount > 0:
        add("Add urgency to the offer",
            "There is a discount but little urgency. A deadline or limited-stock message "
            "('Ends Sunday', 'While stocks last') pushes action.",
            "Higher CVR", "low")

    # --- Positive reinforcement ------------------------------------------
    if not recos:
        add("Launch as configured",
            "No material weaknesses detected. Metrics and creative signals are healthy — "
            "launch, then scale budget 20% every 2-3 days while ROAS holds.",
            "Scale confidently", "low")

    order = {"high": 0, "medium": 1, "low": 2}
    recos.sort(key=lambda r: order[r["severity"]])
    return recos


# ---------------------------------------------------------------------------
# Smart warnings — dynamic, explainable, generated from the actual analysis
# ---------------------------------------------------------------------------
def generate_warnings(a: dict) -> list[dict]:
    """
    Produce dynamic warnings from the analysis. Each warning states the issue,
    why it matters, and its source. Returns [{message, detail, severity, source}].
    """
    warnings: list[dict] = []
    copy = a.get("copy", {})
    policy = a.get("policy", {})
    form = a.get("form", {})
    provided = a.get("provided", set())
    image = a.get("image")
    audience_type = str(form.get("audience_type", "Broad"))
    setup = form.get("meta_setup", {})

    def add(message, detail, severity, source):
        warnings.append(dict(message=message, detail=detail, severity=severity, source=source))

    # Copy quality
    cscore = float(copy.get("overall_score", 100))
    if cscore < 60:
        add("Weak marketing copy may reduce CTR.",
            f"Copy Score is {cscore:.0f}/100. Strengthen the hook, emotion and clarity.",
            "high", "Heuristic analysis")
    elif cscore < 70:
        add("Ad copy is below the recommended quality bar.",
            f"Copy Score is {cscore:.0f}/100 (recommended 70+). Improving it is advised before publishing.",
            "medium", "Heuristic analysis")

    # CTA
    cta = str(form.get("cta", "")).strip()
    if not cta or cta.lower() == "learn more":
        add("Call-to-action is missing or passive.",
            "Strong action-oriented CTAs (e.g. 'Shop Now', 'Get Offer') generally improve conversions.",
            "medium", "Rule engine")

    # Audience breadth
    span = int(setup.get("max_age", 65)) - int(setup.get("min_age", 18))
    if audience_type == "Broad" or span > 40:
        add("Audience may be too broad.",
            "Broad audiences can reduce ROAS by spending on low-intent users. Consider a Lookalike "
            "or interest stack.", "medium", "Rule engine")

    # Landing page evaluability
    if not ("page_trust_score" in provided or "landing_page_speed" in provided):
        add("Landing page quality cannot be evaluated.",
            "No page trust or load-speed data was provided, so Landing Experience is Not Available.",
            "low", "Provided data")

    # Creative evaluability
    if image is None:
        add("No creative uploaded.",
            "Creative quality cannot be evaluated and creative is the biggest driver of CTR. "
            "Add an image or video.", "high", "Computer vision")

    # Policy
    if policy.get("status") == "Fail":
        add("Meta policy compliance failed.",
            "The ad is likely to be rejected until the flagged policy issues are fixed.",
            "high", "Rule engine")
    elif policy.get("status") == "Review":
        add("Meta policy items need review.",
            "Address the flagged items to reduce the chance of rejection.",
            "medium", "Rule engine")

    # Historical data availability
    if not provided or provided == {"image_quality_score"}:
        add("No historical performance data provided.",
            "The success estimate is based on pre-launch structural signals only. Add account "
            "history to sharpen it.", "low", "Provided data")

    # High discount substantiation
    if float(form.get("discount_pct", 0)) >= 70:
        add("Very high discount may need substantiation.",
            "Extreme discounts can trigger Meta review and hurt margin. Ensure the original price is genuine.",
            "low", "Rule engine")

    order = {"high": 0, "medium": 1, "low": 2}
    warnings.sort(key=lambda w: order[w["severity"]])
    return warnings


# ---------------------------------------------------------------------------
# Copy analysis heuristics (also used by the AI Copy Analyzer page)
# ---------------------------------------------------------------------------
_POWER_WORDS = {
    "free", "new", "now", "instantly", "proven", "guaranteed", "exclusive",
    "save", "results", "best", "easy", "fast", "secret", "you", "your",
    "discover", "unlock", "boost", "transform", "limited", "today",
}
_EMOTION_WORDS = {
    "love", "amazing", "incredible", "stunning", "beautiful", "happy", "confident",
    "fear", "worry", "struggle", "frustrated", "dream", "wow", "obsessed",
    "hate", "tired", "finally", "imagine", "feel", "joy", "excited",
}
_URGENCY_WORDS = {
    "now", "today", "hurry", "limited", "ends", "last", "only", "instant",
    "fast", "quick", "deadline", "expires", "final", "don't miss", "act",
    "before", "while", "left", "soon",
}
_HOOK_STARTERS = {
    "how", "why", "what", "stop", "imagine", "did", "the", "meet", "introducing",
    "warning", "attention", "finally", "here's", "new", "tired",
}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z']+", (text or "").lower())


def _count_hits(words: list[str], vocab: set[str]) -> int:
    return sum(1 for w in words if w in vocab)


def analyze_copy(headline: str, primary_text: str, cta: str) -> dict:
    """
    Score ad copy on a 0-100 scale across hook, emotion, urgency and
    readability, return an overall score and concrete suggestions.
    """
    headline = headline or ""
    primary_text = primary_text or ""
    cta = cta or ""

    h_words = _words(headline)
    p_words = _words(primary_text)
    all_words = h_words + p_words
    n = max(len(all_words), 1)

    # Hook: driven by headline strength, question/number presence, brevity.
    hook = 40.0
    if h_words and h_words[0] in _HOOK_STARTERS:
        hook += 18
    if "?" in headline:
        hook += 12
    if re.search(r"\d", headline):
        hook += 12
    hook += min(_count_hits(h_words, _POWER_WORDS) * 8, 24)
    if 4 <= len(h_words) <= 9:
        hook += 10
    hook = float(min(hook, 100))

    # Emotion & urgency densities.
    emotion = float(min(35 + _count_hits(all_words, _EMOTION_WORDS) / n * 400, 100))
    urgency = float(min(30 + _count_hits(all_words, _URGENCY_WORDS) / n * 450, 100))

    # Readability: shorter sentences & words score higher.
    sentences = max(len(re.split(r"[.!?]+", primary_text.strip())), 1)
    avg_sentence_len = len(p_words) / sentences if p_words else 0
    avg_word_len = (sum(len(w) for w in p_words) / len(p_words)) if p_words else 0
    readability = 100.0
    readability -= max(avg_sentence_len - 12, 0) * 2.5
    readability -= max(avg_word_len - 4.5, 0) * 6
    readability = float(max(min(readability, 100), 0))

    overall = float(round(0.32 * hook + 0.24 * emotion + 0.20 * urgency + 0.24 * readability, 1))

    suggestions: list[str] = []
    if hook < 60:
        suggestions.append("Use a stronger opening — start with a question, a number or a bold benefit.")
    if len(primary_text) > 220:
        suggestions.append("Reduce text length — lead with the offer and cut filler.")
    if urgency < 45:
        suggestions.append("Increase urgency — add a deadline or scarcity cue ('Ends Sunday').")
    if emotion < 45:
        suggestions.append("Add emotional language that speaks to the customer's desire or pain.")
    if not re.search(r"\d|%|\$", primary_text + " " + headline):
        suggestions.append("Mention the discount / a concrete number earlier for credibility.")
    if cta.strip().lower() in ("", "learn more"):
        suggestions.append("Improve the CTA — use an action-led phrase like 'Shop Now' or 'Get Offer'.")
    if not suggestions:
        suggestions.append("Strong copy across the board — A/B test this against a bolder hook variant.")

    return {
        "hook_score": round(hook, 1),
        "emotion_score": round(emotion, 1),
        "urgency_score": round(urgency, 1),
        "readability_score": round(readability, 1),
        "overall_score": overall,
        "headline_length": len(headline),
        "primary_text_length": len(primary_text),
        "word_count": len(all_words),
        "suggestions": suggestions,
    }
