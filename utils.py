"""
utils.py
--------
Shared helpers: filesystem paths, colour palette, number formatting, risk-level
logic and the custom CSS / metric-card components that give the Streamlit app
its premium dashboard look.
"""

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
SAMPLE_DATA_DIR = os.path.join(BASE_DIR, "sample_data")

MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")
DATA_PATH = os.path.join(SAMPLE_DATA_DIR, "synthetic_ads.csv")
HISTORY_PATH = os.path.join(SAMPLE_DATA_DIR, "prediction_history.csv")

for _d in (MODELS_DIR, ASSETS_DIR, SAMPLE_DATA_DIR):
    os.makedirs(_d, exist_ok=True)


# ---------------------------------------------------------------------------
# Brand palette
# ---------------------------------------------------------------------------
COLORS = {
    "bg": "#0b0f1a",
    "surface": "#131a2b",
    "surface_2": "#1b2438",
    "border": "#26304a",
    "text": "#e8ecf6",
    "muted": "#8b97b3",
    "primary": "#6c8cff",
    "primary_2": "#8f6cff",
    "success": "#31c48d",
    "warning": "#f6b23c",
    "danger": "#f26d6d",
    "accent": "#39d0d8",
}

# Sequential / categorical plotly palette (works well on dark backgrounds).
PLOTLY_SEQUENCE = ["#6c8cff", "#39d0d8", "#8f6cff", "#31c48d",
                   "#f6b23c", "#f26d6d", "#c084fc", "#4ade80"]


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def hex_to_rgba(hex_color: str, alpha: float = 1.0) -> str:
    """Convert '#rrggbb' to an 'rgba(r,g,b,a)' string (Plotly-safe)."""
    h = hex_color.lstrip("#")
    if len(h) >= 6:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    else:
        r, g, b = 108, 140, 255
    return f"rgba({r},{g},{b},{alpha})"


def fmt_number(value: float, decimals: int = 0) -> str:
    """Format a number with thousands separators."""
    try:
        return f"{value:,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def fmt_pct(value: float, decimals: int = 1) -> str:
    try:
        return f"{value:.{decimals}f}%"
    except (TypeError, ValueError):
        return str(value)


def fmt_money(value: float, decimals: int = 2) -> str:
    try:
        return f"${value:,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


# ---------------------------------------------------------------------------
# Risk logic
# ---------------------------------------------------------------------------
def risk_from_probability(probability: float) -> tuple[str, str]:
    """
    Map a success probability (0-1) to a risk level and colour.
    High probability -> Low risk.
    """
    if probability >= 0.66:
        return "Low", COLORS["success"]
    if probability >= 0.40:
        return "Medium", COLORS["warning"]
    return "High", COLORS["danger"]


def score_color(score: float) -> str:
    """Colour for a 0-100 score."""
    if score >= 66:
        return COLORS["success"]
    if score >= 40:
        return COLORS["warning"]
    return COLORS["danger"]


def success_probability_meta(predictor) -> dict:
    """
    Label the success probability honestly by its source. If a trained model is
    available it is a real ML prediction; otherwise it is a heuristic estimate.
    """
    trained = bool(predictor is not None and getattr(predictor, "metrics", {}).get("n_train"))
    if trained:
        return {
            "label": "Success Probability", "source": "ML model (CatBoost)", "is_ml": True,
            "tooltip": ("What: the trained CatBoost model's probability that this ad hits its "
                        "performance target. How: learned from thousands of historical campaigns "
                        "using your creative, copy, offer, audience and campaign structure. "
                        "Why: the core forecast of likely success. Higher is better."),
        }
    return {
        "label": "Estimated Success Probability", "source": "Heuristic analysis", "is_ml": False,
        "tooltip": ("This estimate is based on heuristic analysis and not on a model trained using "
                    "your historical campaign data."),
    }


# Source labels for the four evidence types the app uses.
SOURCE_COLORS = {
    "ML model (CatBoost)": COLORS["primary_2"],
    "Computer vision": COLORS["accent"],
    "Heuristic analysis": COLORS["primary"],
    "Rule engine": COLORS["warning"],
    "Provided data": COLORS["success"],
    "Not Available": COLORS["muted"],
}


def source_chip(source: str) -> str:
    """Small chip stating where a number came from (ML / CV / heuristic / rules / data)."""
    color = SOURCE_COLORS.get(source, COLORS["muted"])
    return (f'<span style="display:inline-block;padding:2px 8px;border-radius:999px;'
            f'font-size:0.66rem;font-weight:700;letter-spacing:0.03em;background:{color}1e;'
            f'color:{color};border:1px solid {color}44;">{source}</span>')


RISK_COLORS = {"Low": COLORS["success"], "Medium": COLORS["warning"], "High": COLORS["danger"]}


# ---------------------------------------------------------------------------
# Launch readiness — Meta policy overrides everything.
#
# Three states, decided in priority order:
#   NOT_READY  — policy Fail, OR any high-severity / critical violation, OR High risk.
#                An ad in this state must NEVER be described as ready to launch.
#   WARNINGS   — no blocking issues, but policy needs review OR risk is Medium.
#   READY      — policy Pass, no high/critical issues, and Low risk.
# ---------------------------------------------------------------------------
LAUNCH_META = {
    "READY": {
        "label": "READY TO LAUNCH",
        "badge": "✅ READY TO LAUNCH",
        "color": COLORS["success"],
    },
    "RECOMMENDATIONS": {
        "label": "READY WITH RECOMMENDATIONS",
        "badge": "⚠️ READY WITH RECOMMENDATIONS",
        "color": COLORS["warning"],
    },
    "NOT_READY": {
        "label": "NOT READY FOR META SUBMISSION",
        "badge": "🚫 NOT READY FOR META SUBMISSION",
        "color": COLORS["danger"],
    },
}

# Launch quality thresholds (documented so the bar is defensible).
LAUNCH_MIN_OVERALL = 80
LAUNCH_MIN_COPY = 70
LAUNCH_MIN_CREATIVE = 70


def evaluate_launch(policy: dict, risk_level: str, *,
                    overall_score: float = 0.0,
                    copy_score: float = 0.0,
                    creative_score=None,
                    creative_available: bool = False,
                    campaign_complete: bool = True,
                    campaign_missing: list | None = None) -> dict:
    """
    Decide the launch state. Meta policy has the highest priority: a policy Fail,
    any high-severity/critical violation, or High risk forces NOT_READY even when
    the predicted success probability is high.

    READY TO LAUNCH requires ALL of: policy Pass, no high violations, Low risk,
    Overall Score >= 80, Copy Score >= 70, Creative Score >= 70 (creative present),
    and a complete campaign setup. Anything short of that (but still compliant and
    not high-risk) is READY WITH RECOMMENDATIONS.

    Returns: state, label, badge, color, summary, requirements (checklist),
    blocking_reasons, recommendations.
    """
    status = policy.get("status", "Review")
    high_count = int(policy.get("high_count", 0))
    critical = bool(policy.get("critical", False))
    blocking = list(policy.get("blocking_reasons", []))
    campaign_missing = campaign_missing or []

    policy_ok = (status == "Pass") and (high_count == 0) and (not critical)
    not_ready = (not policy_ok) or (status == "Fail") or (risk_level == "High")

    # Requirements that gate READY TO LAUNCH.
    creative_ok = bool(creative_available) and creative_score is not None and creative_score >= LAUNCH_MIN_CREATIVE
    reqs_pass = {
        "policy": status == "Pass",
        "no_high": high_count == 0,
        "no_critical": not critical,
        "risk_low": risk_level == "Low",
        "overall": overall_score >= LAUNCH_MIN_OVERALL,
        "copy": copy_score >= LAUNCH_MIN_COPY,
        "creative": creative_ok,
        "setup": bool(campaign_complete),
    }

    recommendations: list[str] = []
    if not_ready:
        state = "NOT_READY"
    elif all(reqs_pass.values()):
        state = "READY"
    else:
        state = "RECOMMENDATIONS"

    # Build recommendations for the middle state (why it isn't READY).
    if state == "RECOMMENDATIONS":
        if status == "Review":
            recommendations.append("Resolve the Meta policy items flagged for review.")
        if risk_level == "Medium":
            recommendations.append("Predicted delivery risk is Medium — strengthen the flagged levers.")
        if not reqs_pass["copy"]:
            recommendations.append(f"Improve the ad copy (Copy Score {copy_score:.0f} is below the "
                                   f"recommended {LAUNCH_MIN_COPY}).")
        if not creative_available:
            recommendations.append("Add a creative — creative quality cannot be verified without one.")
        elif not reqs_pass["creative"]:
            recommendations.append(f"Improve the creative (Creative Score {creative_score:.0f} is below "
                                   f"{LAUNCH_MIN_CREATIVE}).")
        if not reqs_pass["overall"]:
            recommendations.append(f"Lift the Overall Score to at least {LAUNCH_MIN_OVERALL} "
                                   f"(currently {overall_score:.0f}).")
        if not reqs_pass["setup"] and campaign_missing:
            recommendations.append("Complete the campaign setup: " + ", ".join(campaign_missing) + ".")
        if not recommendations:
            recommendations.append("Minor refinements are recommended before publishing.")

    # Summaries.
    if state == "READY":
        summary = ("This advertisement passes Meta's policy checks, meets the quality bar "
                   "(Overall >= 80, Copy >= 70, Creative >= 70) and carries low delivery risk. "
                   "It is ready to submit for review.")
    elif state == "RECOMMENDATIONS":
        if not reqs_pass["copy"] and reqs_pass["policy"]:
            summary = ("This advertisement complies with Meta policies but improving the copy is "
                       "recommended before publishing.")
        else:
            summary = ("This advertisement complies with Meta policies but the recommendations "
                       "below should be addressed before publishing.")
    else:
        summary = ("This advertisement is likely to be rejected by Meta until the issues below "
                   "are fixed." if not policy_ok else
                   "This advertisement is not ready to launch: predicted delivery risk is too high.")

    meta = LAUNCH_META[state]
    requirements = [
        {"label": "Meta policy compliance", "passed": reqs_pass["policy"], "detail": f"Status: {status}"},
        {"label": "No high-severity violations", "passed": reqs_pass["no_high"],
         "detail": "None" if high_count == 0 else f"{high_count} found"},
        {"label": "Delivery risk = Low", "passed": reqs_pass["risk_low"], "detail": f"{risk_level} risk"},
        {"label": f"Overall Score >= {LAUNCH_MIN_OVERALL}", "passed": reqs_pass["overall"],
         "detail": f"{overall_score:.0f}/100"},
        {"label": f"Copy Score >= {LAUNCH_MIN_COPY}", "passed": reqs_pass["copy"],
         "detail": f"{copy_score:.0f}/100"},
        {"label": f"Creative Score >= {LAUNCH_MIN_CREATIVE}", "passed": reqs_pass["creative"],
         "detail": (f"{creative_score:.0f}/100" if creative_available and creative_score is not None
                    else "No creative")},
        {"label": "Campaign setup complete", "passed": reqs_pass["setup"],
         "detail": "Complete" if campaign_complete else ", ".join(campaign_missing[:3]) or "Incomplete"},
    ]
    if state == "NOT_READY" and not blocking and risk_level == "High":
        blocking = ["High delivery risk: predicted performance is too low to launch as configured."]

    return {
        "state": state,
        "label": meta["label"],
        "badge": meta["badge"],
        "color": meta["color"],
        "summary": summary,
        "requirements": requirements,
        "blocking_reasons": blocking,
        "recommendations": recommendations,
    }


def compute_risk(probability: float, policy_status: str) -> tuple[str, str, str]:
    """
    Blend model confidence with Meta policy status into a final risk level.
    Returns (level, colour, reason).
    """
    base, _ = risk_from_probability(probability)
    if policy_status == "Fail":
        level = "High"
        reason = "A policy check failed — the ad is at risk of rejection regardless of predicted performance."
    elif policy_status == "Review" and base == "Low":
        level = "Medium"
        reason = "Predicted performance is strong, but policy items need review before launch."
    else:
        level = base
        reason = {
            "Low": "High predicted success and clean compliance — safe to launch and scale.",
            "Medium": "Moderate predicted success — improve the flagged levers before scaling spend.",
            "High": "Low predicted success — iterate on creative, copy and offer before launching.",
        }[base]
    return level, RISK_COLORS[level], reason


# ---------------------------------------------------------------------------
# Streamlit theming / components
# ---------------------------------------------------------------------------
def inject_css() -> None:
    """Inject global CSS to hide default chrome and add premium styling."""
    import streamlit as st

    st.markdown(
        f"""
        <style>
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        header {{visibility: hidden;}}
        .stDeployButton {{display: none;}}

        .stApp {{
            background:
                radial-gradient(1200px 600px at 15% -10%, rgba(108,140,255,0.10), transparent 60%),
                radial-gradient(1000px 500px at 100% 0%, rgba(143,108,255,0.10), transparent 55%),
                {COLORS['bg']};
            color: {COLORS['text']};
        }}

        section[data-testid="stSidebar"] {{
            background: {COLORS['surface']};
            border-right: 1px solid {COLORS['border']};
        }}

        .block-container {{padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1440px;}}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
            -webkit-font-smoothing: antialiased;
        }}
        h1, h2, h3, h4 {{ color: {COLORS['text']}; letter-spacing: -0.015em; font-weight: 750; }}
        h5 {{ color: {COLORS['text']}; letter-spacing: -0.01em; margin-bottom: 0.4rem; }}
        p, li, span, label {{ letter-spacing: -0.005em; }}

        @keyframes fadeInUp {{
            from {{ opacity: 0; transform: translateY(8px); }}
            to   {{ opacity: 1; transform: translateY(0); }}
        }}

        /* Metric cards */
        .metric-card {{
            background: linear-gradient(180deg, {COLORS['surface_2']}, {COLORS['surface']});
            border: 1px solid {COLORS['border']};
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.25);
            height: 100%;
            animation: fadeInUp 0.4s ease both;
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
        }}
        .metric-card:hover {{
            transform: translateY(-3px);
            border-color: {COLORS['primary']}66;
            box-shadow: 0 16px 40px rgba(0,0,0,0.35);
        }}
        .metric-card .m-label {{
            color: {COLORS['muted']};
            font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em;
            font-weight: 600;
        }}
        .metric-card .m-value {{
            font-size: 1.9rem; font-weight: 750; margin-top: 6px; color: {COLORS['text']};
        }}
        .metric-card .m-sub {{ color: {COLORS['muted']}; font-size: 0.82rem; margin-top: 2px; }}
        .metric-card .m-icon {{ font-size: 1.25rem; }}

        .app-title {{
            font-size: 2.0rem; font-weight: 800; margin-bottom: 0.1rem;
            background: linear-gradient(90deg, {COLORS['primary']}, {COLORS['accent']});
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }}
        .app-sub {{ color: {COLORS['muted']}; font-size: 0.95rem; margin-bottom: 1.2rem; }}

        .pill {{
            display: inline-block; padding: 4px 12px; border-radius: 999px;
            font-size: 0.78rem; font-weight: 700; letter-spacing: 0.03em;
        }}

        .result-hero {{
            border-radius: 20px; padding: 26px 30px; border: 1px solid {COLORS['border']};
            background: linear-gradient(180deg, {COLORS['surface_2']}, {COLORS['surface']});
            box-shadow: 0 16px 40px rgba(0,0,0,0.30);
        }}

        .reco-card {{
            background: {COLORS['surface_2']};
            border: 1px solid {COLORS['border']};
            border-left: 4px solid {COLORS['primary']};
            border-radius: 12px; padding: 14px 16px; margin-bottom: 12px;
            animation: fadeInUp 0.4s ease both;
            transition: transform 0.15s ease, border-color 0.15s ease;
        }}
        .reco-card:hover {{ transform: translateX(2px); }}
        .result-hero {{ animation: fadeInUp 0.45s ease both; }}
        .reco-card .r-title {{ font-weight: 700; font-size: 1.0rem; }}
        .reco-card .r-why {{ color: {COLORS['muted']}; font-size: 0.88rem; margin-top: 4px; }}

        .stButton > button, .stDownloadButton > button {{
            background: linear-gradient(90deg, {COLORS['primary']}, {COLORS['primary_2']});
            color: white; border: 0; border-radius: 12px; padding: 0.55rem 1.1rem;
            font-weight: 700; box-shadow: 0 8px 20px rgba(108,140,255,0.25);
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{ filter: brightness(1.08); }}

        div[data-testid="stDataFrame"] {{ border-radius: 12px; overflow: hidden; }}
        .stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
        .stTabs [data-baseweb="tab"] {{
            background: {COLORS['surface']}; border-radius: 10px 10px 0 0;
            padding: 8px 16px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, sub: str = "", icon: str = "📊",
                accent: str | None = None, tooltip: str = "") -> str:
    """Return HTML for a custom metric card, with an optional info tooltip."""
    accent = accent or COLORS["primary"]
    info = ""
    if tooltip:
        safe = tooltip.replace('"', "&quot;")
        info = (f'<span title="{safe}" style="cursor:help;color:{COLORS["muted"]};'
                f'border:1px solid {COLORS["border"]};border-radius:50%;width:16px;height:16px;'
                f'display:inline-flex;align-items:center;justify-content:center;font-size:0.68rem;'
                f'margin-left:6px;">i</span>')
    return f"""
    <div class="metric-card">
        <div style="display:flex;justify-content:space-between;align-items:center;">
            <div class="m-label">{label}{info}</div>
            <div class="m-icon">{icon}</div>
        </div>
        <div class="m-value" style="color:{accent};">{value}</div>
        <div class="m-sub">{sub}</div>
    </div>
    """


def before_after_row(metric: str, before, after, improved: bool, tooltip: str = "") -> str:
    """Return HTML for a Before → After comparison row."""
    up = COLORS["success"] if improved else COLORS["muted"]
    info = ""
    if tooltip:
        safe = tooltip.replace('"', "&quot;")
        info = f'<span title="{safe}" style="cursor:help;color:{COLORS["muted"]};margin-left:5px;">ⓘ</span>'
    arrow = "→"
    return f"""
    <div style="display:grid;grid-template-columns:1.3fr 0.8fr 0.4fr 0.8fr;align-items:center;
                gap:10px;padding:11px 14px;margin-bottom:8px;border-radius:12px;
                background:{COLORS['surface_2']};border:1px solid {COLORS['border']};">
        <div style="font-weight:600;color:{COLORS['text']};">{metric}{info}</div>
        <div style="color:{COLORS['muted']};font-weight:700;font-size:1.05rem;">{before}</div>
        <div style="color:{up};font-weight:800;text-align:center;">{arrow}</div>
        <div style="color:{up};font-weight:800;font-size:1.15rem;">{after}</div>
    </div>
    """


def pill(text: str, color: str) -> str:
    """Return HTML for a coloured status pill."""
    return (f'<span class="pill" style="background:{color}22;color:{color};'
            f'border:1px solid {color}55;">{text}</span>')


def chip(text: str, color: str | None = None) -> str:
    """Return HTML for a small rounded chip (e.g. an interest tag)."""
    color = color or COLORS["primary"]
    return (f'<span style="display:inline-block;margin:3px 5px 3px 0;padding:5px 12px;'
            f'border-radius:999px;font-size:0.8rem;font-weight:600;background:{color}1e;'
            f'color:{color};border:1px solid {color}44;">{text}</span>')


def score_bar(label: str, value: float, color: str | None = None,
              max_value: float = 100.0, suffix: str = "/100") -> str:
    """Return HTML for a labelled progress bar with a value on the right."""
    color = color or score_color(value)
    pct = max(0.0, min(100.0, value / max_value * 100))
    return f"""
    <div style="margin:8px 0;">
        <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="color:{COLORS['muted']};font-size:0.85rem;font-weight:600;">{label}</span>
            <span style="color:{color};font-size:0.85rem;font-weight:700;">{value:.0f}{suffix}</span>
        </div>
        <div style="height:9px;border-radius:6px;background:{COLORS['surface']};
                    border:1px solid {COLORS['border']};overflow:hidden;">
            <div style="height:100%;width:{pct:.1f}%;border-radius:6px;
                        background:linear-gradient(90deg,{color}bb,{color});"></div>
        </div>
    </div>
    """


def launch_banner(launch: dict) -> str:
    """Return HTML for the prominent launch-status banner."""
    color = launch["color"]
    reasons_html = ""
    if launch["state"] == "NOT_READY":
        reasons, heading = launch.get("blocking_reasons", []), "Blocking issues"
    elif launch["state"] == "RECOMMENDATIONS":
        reasons, heading = launch.get("recommendations", []), "Recommended before publishing"
    else:
        reasons, heading = [], ""
    if reasons:
        items = "".join(
            f'<li style="margin:4px 0;color:{COLORS["text"]};font-size:0.9rem;">{r}</li>'
            for r in reasons[:5]
        )
        reasons_html = (
            f'<div style="margin-top:12px;"><div style="font-weight:700;color:{color};'
            f'font-size:0.82rem;text-transform:uppercase;letter-spacing:0.06em;">{heading}</div>'
            f'<ul style="margin:6px 0 0 0;padding-left:18px;">{items}</ul></div>'
        )
    return f"""
    <div style="border-radius:20px;padding:22px 26px;margin:6px 0 4px 0;
                background:linear-gradient(135deg,{color}22,{color}0d);
                border:1px solid {color}66;border-left:6px solid {color};
                box-shadow:0 16px 40px rgba(0,0,0,0.28);animation:fadeInUp 0.45s ease both;">
        <div style="font-size:1.5rem;font-weight:850;color:{color};letter-spacing:-0.01em;">
            {launch['badge']}</div>
        <div style="color:{COLORS['text']};font-size:0.98rem;line-height:1.55;margin-top:8px;">
            {launch['summary']}</div>
        {reasons_html}
    </div>
    """


def requirements_checklist(requirements: list[dict]) -> str:
    """Return HTML for the launch requirements checklist row."""
    cells = []
    for r in requirements:
        ok = r["passed"]
        color = COLORS["success"] if ok else COLORS["danger"]
        icon = "✓" if ok else "✗"
        cells.append(
            f"""<div style="flex:1;min-width:170px;background:{COLORS['surface_2']};
                border:1px solid {COLORS['border']};border-radius:12px;padding:12px 14px;">
                <div style="display:flex;align-items:center;gap:8px;">
                    <span style="width:20px;height:20px;border-radius:50%;background:{color}22;
                        color:{color};display:inline-flex;align-items:center;justify-content:center;
                        font-weight:800;font-size:0.8rem;">{icon}</span>
                    <span style="font-weight:650;font-size:0.86rem;color:{COLORS['text']};">{r['label']}</span>
                </div>
                <div style="color:{COLORS['muted']};font-size:0.78rem;margin-top:6px;
                    padding-left:28px;">{r['detail']}</div>
            </div>"""
        )
    return (f'<div style="display:flex;gap:12px;flex-wrap:wrap;margin:10px 0 4px 0;">'
            f'{"".join(cells)}</div>')


def signal_card(label: str, available: bool, value: str = "", reason: str = "",
                unit: str = "", tooltip_text: str = "") -> str:
    """
    Render a historical-signal card. When a value was supplied it shows the value;
    otherwise it shows a 'Not Available' status and the reason — never a fabricated
    number.
    """
    info = ""
    if tooltip_text:
        safe = tooltip_text.replace('"', "&quot;")
        info = (f'<span title="{safe}" style="cursor:help;color:{COLORS["muted"]};'
                f'border:1px solid {COLORS["border"]};border-radius:50%;width:15px;height:15px;'
                f'display:inline-flex;align-items:center;justify-content:center;font-size:0.62rem;'
                f'margin-left:6px;">i</span>')
    if available:
        return f"""
        <div class="metric-card" style="padding:14px 16px;">
            <div class="m-label">{label}{info}</div>
            <div class="m-value" style="font-size:1.5rem;color:{COLORS['text']};">{value}{unit}</div>
            <div class="m-sub" style="color:{COLORS['success']};">Provided</div>
        </div>
        """
    return f"""
    <div class="metric-card" style="padding:14px 16px;border-style:dashed;">
        <div class="m-label">{label}{info}</div>
        <div class="m-value" style="font-size:1.15rem;color:{COLORS['muted']};">Not Available</div>
        <div class="m-sub" style="color:{COLORS['muted']};line-height:1.4;margin-top:4px;">{reason}</div>
    </div>
    """


def section_title(text: str, icon: str = "", sub: str = "") -> str:
    """Return HTML for a styled section heading."""
    sub_html = f'<div class="app-sub" style="margin:2px 0 0 0;">{sub}</div>' if sub else ""
    return (f'<div style="margin:8px 0 6px 0;"><span style="font-size:1.25rem;font-weight:750;">'
            f'{icon} {text}</span>{sub_html}</div>')


def card_open(accent: str | None = None) -> str:
    """Open a styled surface card (remember to close with </div>)."""
    accent = accent or COLORS["border"]
    return (f'<div style="background:linear-gradient(180deg,{COLORS["surface_2"]},'
            f'{COLORS["surface"]});border:1px solid {COLORS["border"]};border-top:3px solid '
            f'{accent};border-radius:16px;padding:18px 20px;height:100%;">')


def plotly_dark_layout(fig, height: int | None = None):
    """Apply the dashboard dark theme to a plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["text"], family="Inter, system-ui, sans-serif"),
        margin=dict(l=10, r=10, t=48, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        colorway=PLOTLY_SEQUENCE,
    )
    fig.update_xaxes(gridcolor=COLORS["border"], zerolinecolor=COLORS["border"])
    fig.update_yaxes(gridcolor=COLORS["border"], zerolinecolor=COLORS["border"])
    if height:
        fig.update_layout(height=height)
    return fig
