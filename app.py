"""
app.py
------
Meta Ads AI Success Predictor — an AI marketing assistant.

Three focused surfaces:
    1. Dashboard   — portfolio KPIs and performance overview
    2. Predict Ad  — the AI workspace: upload a creative + copy, click Analyze Ad,
                     and get a full one-page report (image, copy, policy, prediction,
                     score, risk, recommendations, audience and an executive summary)
    3. Analytics   — model performance and success drivers

Run:  streamlit run app.py   (or:  python -m streamlit run app.py)
"""

from __future__ import annotations

import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from feature_engineering import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    FEATURE_ORDER,
    HISTORICAL_SIGNALS,
    KEY_HISTORICAL_SIGNALS,
    HIGHER_IS_BETTER,
    TARGET,
    age_band_for,
    get_feature_defaults,
    historical_reason,
    label,
    tooltip,
)
from predictor import Predictor
from recommendation_engine import generate_recommendations, analyze_copy, generate_warnings
from image_features import extract_image_features, get_clip_embedding
from policy_compliance import check_policy_compliance
from audience_engine import suggest_audience
from ad_optimizer import improve_ad
from pdf_report import build_report
from scoring import compute_scoring
from ai import get_manager, is_ai_source
from learning_engine import (
    ACTUAL_FIELDS, build_comparison, record_sample, build_sample_row, load_samples,
    learning_stats, should_retrain, retrain, validate_dataset,
)
from performance_engine import predict_performance, derive_success_score
from training_validation import validate_campaign, append_validated, validated_size
from utils import (
    COLORS,
    DATA_PATH,
    HISTORY_PATH,
    MODEL_PATH,
    RISK_COLORS,
    before_after_row,
    card_open,
    chip,
    compute_risk,
    evaluate_launch,
    fmt_money,
    fmt_number,
    fmt_pct,
    hex_to_rgba,
    inject_css,
    launch_banner,
    metric_card,
    pill,
    plotly_dark_layout,
    requirements_checklist,
    risk_from_probability,
    score_bar,
    score_color,
    section_title,
    signal_card,
    source_chip,
    success_probability_meta,
)

try:
    import catboost as _cb
    MODEL_VERSION = f"CatBoost {_cb.__version__}"
except Exception:
    MODEL_VERSION = "CatBoost"

st.set_page_config(
    page_title="Meta Ads AI Success Predictor",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
def _mtime(path: str) -> float:
    return os.path.getmtime(path) if os.path.exists(path) else 0.0


@st.cache_resource(show_spinner=False)
def load_predictor(_key: float) -> Predictor:
    return Predictor.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_dataset(_key: float) -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner=False)
def scored_dataset(_km: float, _kd: float, sample: int = 2500) -> pd.DataFrame:
    df = load_dataset(_kd)
    if len(df) > sample:
        df = df.sample(sample, random_state=7).reset_index(drop=True)
    predictor = load_predictor(_km)
    df = df.copy()
    df["predicted_proba"] = predictor.predict_proba_df(df[FEATURE_ORDER])
    return df


def model_available() -> bool:
    return os.path.exists(MODEL_PATH)


def data_available() -> bool:
    return os.path.exists(DATA_PATH)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
def init_state():
    ss = st.session_state
    ss.setdefault("analysis", None)
    if "history" not in ss:
        try:
            ss.history = pd.read_csv(HISTORY_PATH).to_dict("records") if os.path.exists(HISTORY_PATH) else []
        except Exception:
            ss.history = []


init_state()


def save_history():
    if st.session_state.history:
        pd.DataFrame(st.session_state.history).to_csv(HISTORY_PATH, index=False)


# ---------------------------------------------------------------------------
# Small UI helpers
# ---------------------------------------------------------------------------
def header(title: str, subtitle: str):
    st.markdown(f'<div class="app-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="app-sub">{subtitle}</div>', unsafe_allow_html=True)


def cards_row(cards: list[str]):
    cols = st.columns(len(cards))
    for col, html in zip(cols, cards):
        with col:
            st.markdown(html, unsafe_allow_html=True)


def gauge(value: float, title: str, color: str | None = None) -> go.Figure:
    color = color or score_color(value)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"font": {"size": 52, "color": color}},
        title={"text": title, "font": {"size": 15, "color": COLORS["muted"]}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": COLORS["muted"]},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "rgba(242,109,109,0.18)"},
                {"range": [40, 66], "color": "rgba(246,178,60,0.18)"},
                {"range": [66, 100], "color": "rgba(49,196,141,0.18)"},
            ],
        },
    ))
    fig.update_layout(height=280, paper_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=24, r=24, t=54, b=8), font=dict(color=COLORS["text"]))
    return fig


def radar(categories: list[str], values: list[float], color: str, title: str) -> go.Figure:
    fig = go.Figure(go.Scatterpolar(
        r=values + [values[0]], theta=categories + [categories[0]],
        fill="toself", line=dict(color=color), fillcolor=hex_to_rgba(color, 0.22)))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], color=COLORS["muted"]),
                                 bgcolor="rgba(0,0,0,0)"),
                      title=title)
    return plotly_dark_layout(fig, 320)


def require_model():
    if not model_available():
        st.warning("⚠️ No trained model yet. Open **⚙️ Model** in the sidebar and click "
                   "*Train model* (about a minute), or run `python train.py`.")
        return None
    return load_predictor(_mtime(MODEL_PATH))


# ===========================================================================
# PIPELINE
# ===========================================================================
def _build_creative_recos(image_feats: dict | None) -> list[dict]:
    r: list[dict] = []
    def add(t, w, s): r.append(dict(title=t, why=w, severity=s))
    if image_feats is None:
        add("Add a strong creative",
            "No image was uploaded. Ads with a compelling visual dramatically outperform "
            "text-only ads — add a 1:1 or 4:5 image or a short video.", "high")
        return r
    if image_feats["brightness_score"] < 45:
        add("Fix the lighting",
            "The creative is poorly lit (too dark or blown out). Well-lit visuals stop the "
            "scroll and feel more premium.", "medium")
    if image_feats["contrast_score"] < 40:
        add("Increase contrast",
            "Low contrast makes the ad blend into the feed. Boost contrast so the product "
            "and text pop.", "medium")
    if image_feats["sharpness_score"] < 40:
        add("Use a sharper image",
            "The creative looks soft or blurry. Use a high-resolution, in-focus shot.", "medium")
    ar = image_feats.get("aspect_ratio", 1.0)
    if ar and not (0.7 <= ar <= 1.4):
        add("Adapt the aspect ratio",
            "For Feed use 1:1 or 4:5, and 9:16 for Stories/Reels, to fill more screen space.", "low")
    if image_feats["resolution_score"] < 40:
        add("Upload higher resolution",
            "Low resolution looks unprofessional and can limit delivery. Use at least 1080px.", "low")
    if not r:
        add("Creative looks strong",
            "Lighting, contrast and sharpness are all healthy. Test 2–3 variations to stay "
            "ahead of creative fatigue.", "low")
    return r


def _assemble_inputs(form: dict, copy_scores: dict, image_feats: dict | None) -> tuple[dict, set]:
    """
    Build the model input row and return (inputs, provided).

    `provided` is the set of signals that are backed by a real value the user
    supplied (or that we genuinely measured, e.g. image quality from the uploaded
    creative). Historical signals the user did not supply keep a NEUTRAL prior so
    the model can still score — but they are recorded as NOT provided so the UI
    shows them as "Not Available" rather than displaying the imputed number.
    """
    inp = get_feature_defaults()
    inp.update({
        "campaign_objective": form["campaign_objective"],
        "product_category": form["product_category"],
        "country": form["country"],
        "placement": form["placement"],
        "creative_type": form["creative_type"],
        "cta": form["cta"],
        "gender": form.get("gender", "All"),
        "age_range": form.get("age_range", "25-34"),
        "audience_type": form.get("audience_type", "Broad"),
        "daily_budget": form["daily_budget"],
        "campaign_duration": form["campaign_duration"],
        "product_price": form["product_price"],
        "discount_pct": form["discount_pct"],
    })

    provided: set = set()

    # Historical signals the user explicitly supplied.
    for feat, val in form.get("provided_signals", {}).items():
        inp[feat] = float(val)
        provided.add(feat)

    # Copy-derived signals (genuinely computed from the ad copy).
    inp["headline_length"] = float(len(form["headline"]))
    inp["primary_text_length"] = float(len(form["primary_text"]))
    inp["hook_score"] = copy_scores["hook_score"]
    inp["emotion_score"] = copy_scores["emotion_score"]
    inp["urgency_score"] = copy_scores["urgency_score"]
    inp["readability_score"] = copy_scores["readability_score"]
    inp["offer_score"] = float(np.clip(30 + form["discount_pct"] * 0.9
                                       + copy_scores["urgency_score"] * 0.2, 0, 100))
    inp["video_length"] = float(form.get("video_length", 15.0)) if form["creative_type"] == "Video" else 0.0

    # Image quality is measured only if a creative was uploaded and analysed.
    if image_feats is not None:
        inp["image_quality_score"] = float(image_feats["image_quality_score"])
        provided.add("image_quality_score")

    return inp, provided


def _src(res) -> dict | None:
    """Compact source/confidence descriptor for a module's AnalysisResult."""
    if res is None:
        return None
    return {
        "source": res.source, "confidence": res.confidence,
        "confidence_pct": res.confidence_pct, "is_ai": res.is_ai,
        "available": res.available, "explanation": res.explanation,
    }


def run_full_analysis(predictor: Predictor, form: dict, image_bytes: bytes | None) -> dict:
    mgr = get_manager()

    # 1. Creative — Vision-Language model, classical-CV fallback, or Not Available.
    #    (metadata is drop-in compatible with the old feature dict.)
    creative_res = mgr.vision.analyze(image_bytes)
    image_feats = creative_res.metadata if creative_res.available else None

    # 2. Copy — LLM primary, analyze_copy() heuristic fallback (same dict shape).
    copy_res = mgr.copy.analyze(form["headline"], form["primary_text"], form["cta"])
    copy_scores = copy_res.metadata

    # 3. Policy compliance — deterministic rule engine is the source of truth;
    #    the AI reviewer (when enabled) only adds an explanation, never the verdict.
    policy_res = mgr.policy.analyze(
        headline=form["headline"], primary_text=form["primary_text"], cta=form["cta"],
        discount_pct=form["discount_pct"], product_category=form["product_category"],
        image_features=image_feats, image=image_bytes,
        offer=str(form.get("offer_type", "")),
    )
    policy = policy_res.metadata

    # 3b. OCR — read on-creative text and warn on mismatch (model-gated; Unknown
    #     rather than fabricated when the OCR model isn't enabled).
    ocr_res = mgr.ocr.analyze(image_bytes, expected={
        "headline": form["headline"], "cta": form["cta"],
        "discount_pct": form.get("discount_pct", 0)}) if image_bytes else None

    # 4. Prediction + SHAP explanation (CatBoost, unchanged) via the module adapter.
    inputs, provided = _assemble_inputs(form, copy_scores, image_feats)
    pred_res = mgr.prediction.predict(predictor, inputs)
    result = pred_res.metadata["result"]
    explanation = pred_res.metadata.get("explanation") or predictor.explain(inputs)

    # Signals not supplied → recorded as Not Available (never fabricated).
    unavailable = {f: historical_reason(f) for f in HISTORICAL_SIGNALS if f not in provided}

    # 5. Overall Ad Score — transparent weighted composite (see scoring.py).
    scoring = compute_scoring({
        "form": form, "inputs": inputs, "provided": provided,
        "copy": copy_scores, "policy": policy, "image": image_feats,
    })
    overall = scoring["overall"]
    campaign_setup = scoring["campaign_setup"]

    # 5b. Predicted Campaign Performance — real KPIs estimated pre-launch, and a
    #     Success Score DERIVED from them (not an independent heuristic).
    performance = predict_performance({
        "inputs": inputs, "provided": provided, "form": form, "copy": copy_scores,
        "creative_score": scoring["creative_score"], "creative_feats": image_feats,
        "audience_score": scoring["audience_quality"]["score"],
        "offer_score": float(inputs.get("offer_score", 50)),
        "policy_score": policy["score"], "landing": scoring["landing_experience"],
        "catboost_prob": result["probability"],
    })
    success = derive_success_score(performance, {
        "creative_score": scoring["creative_score"], "copy_score": scoring["copy_score"],
        "policy_score": policy["score"],
    })
    # Headline success now reads from the KPI-derived score (kept in `result` too
    # so existing risk/SHAP wiring is untouched; risk still uses the model prob).
    success_meta = {
        "label": "Success Score", "score": success["score"],
        "source": success["source"], "confidence_pct": success["confidence_pct"],
        "tooltip": ("Derived from the predicted business KPIs — CTR, ROAS, CPA and conversion "
                    "rate — plus creative, copy and policy quality. Unavailable metrics are "
                    "excluded and their weight redistributed. Higher is better."),
    }
    # Per-KPI explanations (SHAP-style driver bullets for each predicted metric).
    kpi_explanations = []
    for k in performance["kpis"]:
        if not k["available"] or not k["drivers"]:
            continue
        ups = [d for d in k["drivers"] if d["direction"] == "up"]
        downs = [d for d in k["drivers"] if d["direction"] == "down"]
        kpi_explanations.append({"label": k["label"], "display": k["display"],
                                 "up": ups, "down": downs})

    # 6. Risk level (blend prediction confidence + Meta policy rules)
    risk_level, _risk_color, risk_reason = compute_risk(result["probability"], policy["status"])

    # 6b. Launch readiness — Meta policy overrides everything, plus a quality bar.
    launch = evaluate_launch(
        policy, risk_level,
        overall_score=overall,
        copy_score=scoring["copy_score"],
        creative_score=scoring["creative_score"],
        creative_available=scoring["creative_available"],
        campaign_complete=campaign_setup["complete"],
        campaign_missing=campaign_setup["missing"],
    )

    # 6c. Success-probability source (ML vs heuristic) + dynamic smart warnings.
    prob_meta = success_probability_meta(predictor)

    # 7. Recommendations (history-aware: never quote a fabricated metric;
    #    AI-augmented when a text model is enabled).
    creative_recos = _build_creative_recos(image_feats)
    reco_res = mgr.recommendation.analyze(inputs, result["probability"], provided)
    campaign_recos = reco_res.metadata["recommendations"]

    # 8. Audience (rule engine → AI-refined; never fabricates purchase intent)
    audience_res = mgr.audience.analyze(inputs, provided)
    audience = audience_res.metadata

    # 9. Executive summary pieces
    strengths = [r["label"] for r in explanation["top_positive"][:4]]
    weaknesses = [r["label"] for r in explanation["top_negative"][:4]]
    risks = [i["message"] for i in policy["issues"] if i["severity"] in ("high", "medium")][:4]
    if "landing_page_speed" in provided and float(inputs["landing_page_speed"]) > 3.5:
        risks.append("Landing page load time may reduce conversions.")
    if not risks:
        risks = ["No material policy or delivery risks detected."]

    exec_summary = _build_exec_summary(launch, overall, result, risk_level, policy,
                                        strengths, campaign_recos, provided,
                                        success_score=success["score"],
                                        campaign_name=form.get("campaign_name"))

    # Dynamic, explainable warnings.
    a_for_warn = {"copy": copy_scores, "policy": policy, "form": form,
                  "provided": provided, "image": image_feats}
    warnings = generate_warnings(a_for_warn)

    # OCR-detected mismatches become smart warnings too (only when OCR actually ran).
    if ocr_res is not None and ocr_res.available:
        for mm in ocr_res.metadata.get("mismatches", []):
            warnings.append({
                "message": f"Creative text mismatch: {mm['message']}",
                "detail": "On-image text extracted by OCR differs from your campaign input.",
                "severity": mm.get("severity", "medium"), "source": ocr_res.source})

    # Per-module source + confidence + model-used, for the reports (spec REPORTS).
    ai_sources = {
        "creative": _src(creative_res), "copy": _src(copy_res),
        "policy": _src(policy_res), "prediction": _src(pred_res),
        "audience": _src(audience_res), "recommendation": _src(reco_res),
        "ocr": _src(ocr_res),
    }

    return {
        "campaign_name": form.get("campaign_name", "Untitled Campaign"),
        "form": form, "inputs": inputs,
        "provided": provided, "unavailable": unavailable,
        "headline": form["headline"], "primary_text": form["primary_text"], "cta": form["cta"],
        "image": image_feats, "copy": copy_scores, "policy": policy,
        "result": result, "explanation": explanation,
        "overall_score": overall,
        "scoring": scoring, "score_breakdown": scoring["components"],
        "performance": performance, "success": success, "success_meta": success_meta,
        "kpi_explanations": kpi_explanations,
        "prob_meta": prob_meta, "warnings": warnings,
        "ai_sources": ai_sources, "ai_status": mgr.status(),
        "ocr": (ocr_res.metadata if ocr_res is not None and ocr_res.available else None),
        "risk": {"level": risk_level, "color": RISK_COLORS[risk_level], "reason": risk_reason},
        "launch": launch,
        "creative_recos": creative_recos, "campaign_recos": campaign_recos,
        "audience": audience,
        "strengths": strengths, "weaknesses": weaknesses, "risks": risks,
        "exec_summary": exec_summary,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def _build_exec_summary(launch: dict, overall: float, result: dict, risk_level: str,
                        policy: dict, strengths: list, campaign_recos: list,
                        provided: set, success_score: float | None = None,
                        campaign_name: str | None = None) -> str:
    """
    Build a launch-state-aware executive summary. It NEVER says the ad is ready to
    launch unless every launch requirement passes.
    """
    state = launch["state"]
    name_prefix = f"**{campaign_name.strip()}** — " if (campaign_name or "").strip() else ""
    succ = success_score if success_score is not None else result["success_score"]
    score_txt = (f"an overall Ad Score of **{overall:.0f}/100** with a "
                 f"**{succ:.0f}/100** Success Score derived from its predicted "
                 f"performance ({risk_level.lower()} risk)")
    policy_txt = f"Meta policy compliance is **{policy['status']}** ({policy['score']}/100)"
    basis = ("" if provided else
             " This forecast is based on the creative, copy, offer and campaign structure — "
             "no historical performance data was provided.")

    if state == "READY":
        verdict = "This advertisement is ready to submit to Meta"
        focus = (f" Its strongest drivers are "
                 f"{', '.join(s.lower() for s in strengths[:3]) or 'a balanced setup'}. "
                 f"After launch, focus on "
                 f"{(campaign_recos[0]['title'].lower() if campaign_recos else 'monitoring early performance')}.")
        return f"{name_prefix}{verdict}. It earns {score_txt}. {policy_txt}.{focus}{basis}"

    if state == "RECOMMENDATIONS":
        verdict = "This advertisement complies with Meta policies but is not yet at the launch bar"
        rec = (launch["recommendations"][0] if launch.get("recommendations") else
               (campaign_recos[0]["title"].lower() if campaign_recos else "the flagged items"))
        return (f"{name_prefix}{verdict}. It earns {score_txt}. {policy_txt}. "
                f"Recommended before publishing: {rec}{basis}")

    # NOT READY — never describe it as ready.
    reason = (launch["blocking_reasons"][0] if launch["blocking_reasons"]
              else "critical policy or risk checks did not pass")
    return (f"{name_prefix}This advertisement is **not ready for Meta submission**. It is likely to be "
            f"rejected by Meta until the issues below are fixed. {policy_txt}, and the main "
            f"blocker is: {reason}. Resolve the blocking issues, then re-analyse before "
            f"spending any budget.{basis}")


# ===========================================================================
# PIPELINE OUTPUT RENDERING
# ===========================================================================
def _reco_card(r: dict):
    sev_color = {"high": COLORS["danger"], "medium": COLORS["warning"], "low": COLORS["success"]}[r["severity"]]
    impact = r.get("impact", {"high": "High impact", "medium": "Worth doing", "low": "Polish"}[r["severity"]])
    st.markdown(
        f"""<div class="reco-card" style="border-left-color:{sev_color};">
        <div class="r-title">{r['title']} {pill(impact, sev_color)}</div>
        <div class="r-why">{r['why']}</div></div>""",
        unsafe_allow_html=True,
    )


_KPI_TIPS = {
    "ctr": "Click-through rate = clicks ÷ impressions. Shows how compelling the ad is. Higher is better.",
    "cpc": "Cost per click = spend ÷ clicks. What each click costs you. Lower is better.",
    "cpm": "Cost per 1,000 impressions. Reflects audience and market cost. Lower is better.",
    "cpa": "Cost per acquisition = spend ÷ purchases. What each sale costs you. Lower is better.",
    "cvr": "Conversion rate = purchases ÷ clicks. How well traffic turns into sales. Higher is better.",
    "roas": "Return on ad spend = revenue ÷ spend. Profitability of the campaign. Higher is better.",
    "purchases": "Expected number of purchases over the campaign. Higher is better.",
    "revenue": "Expected total revenue over the campaign. Higher is better.",
}


def _render_predicted_performance(a: dict):
    perf = a.get("performance")
    if not perf:
        return
    st.write("")
    st.markdown(section_title(
        "Predicted Campaign Performance", "📈",
        "Expected advertising KPIs estimated before you launch — each with its source, "
        "confidence and reasoning"), unsafe_allow_html=True)

    kpis = perf["kpis"]
    for start in (0, 4):
        cards = []
        for k in kpis[start:start + 4]:
            tip = _KPI_TIPS.get(k["key"], "")
            if k["available"]:
                sub = f"{k['source']} · {k['confidence_pct']}% conf ({k['confidence_level']})"
                col = COLORS["primary"]
                cards.append(metric_card(k["label"], k["display"], sub, "📊", col, tooltip=tip))
            else:
                cards.append(metric_card(k["label"], "Not Available",
                                         k.get("reason", "Insufficient data"), "🚫",
                                         COLORS["muted"], tooltip=tip))
        cards_row(cards)

    # Per-KPI reasoning ("explain WHY").
    st.markdown("<div style='margin-top:8px;'></div>", unsafe_allow_html=True)
    rows = ""
    for k in kpis:
        if k["available"] and k["explanation"]:
            rows += (
                f"<div style='display:flex;gap:10px;padding:8px 12px;"
                f"border-top:1px solid rgba(255,255,255,0.06);'>"
                f"<div style='min-width:150px;font-weight:600;color:{COLORS['text']};'>"
                f"{k['label']} <span style='color:{COLORS['primary']};'>{k['display']}</span></div>"
                f"<div style='color:{COLORS['muted']};font-size:0.85rem;flex:1;'>{k['explanation']} "
                f"{source_chip(k['source'])}</div></div>")
    if rows:
        st.markdown(
            f"<div style='background:{COLORS['surface_2']};border:1px solid rgba(255,255,255,0.08);"
            f"border-radius:14px;overflow:hidden;'>"
            f"<div style='padding:8px 12px;font-size:0.72rem;color:#8a94a7;text-transform:uppercase;"
            f"letter-spacing:0.4px;'>Why these predictions</div>{rows}</div>",
            unsafe_allow_html=True)

    # SHAP-style per-KPI driver bullets.
    expl = a.get("kpi_explanations") or []
    if expl:
        with st.expander("🔎 Why each KPI moved — key drivers", expanded=False):
            for e in expl:
                st.markdown(f"**{e['label']}** ({e['display']})")
                for d in e["up"]:
                    st.markdown(f"<span style='color:{COLORS['success']};'>▲</span> "
                                f"{d['factor']} — {d['detail']}", unsafe_allow_html=True)
                for d in e["down"]:
                    st.markdown(f"<span style='color:{COLORS['danger']};'>▼</span> "
                                f"{d['factor']} — {d['detail']}", unsafe_allow_html=True)


def _src_label(a: dict, key: str, fallback: str) -> str:
    """Compact 'Source · NN% conf' subtitle for a metric card, from ai_sources."""
    info = (a.get("ai_sources") or {}).get(key)
    if not info or not info.get("available"):
        return fallback
    conf = info.get("confidence_pct")
    label = info.get("source") or fallback
    return f"{label} · {conf}% conf" if conf else label


def _render_ai_engine(a: dict):
    """Additive transparency panel: per-module Source / Confidence / Model / Reasoning
    plus live ModelManager status. Satisfies the REPORTS + confidence requirements
    without altering the existing layout."""
    srcs = a.get("ai_sources") or {}
    status = a.get("ai_status") or {}
    label_map = {"creative": "Creative (Vision)", "copy": "Copy", "policy": "Policy",
                 "prediction": "Success Prediction", "audience": "Audience",
                 "recommendation": "Recommendations", "ocr": "Creative OCR"}
    with st.expander("🧠 AI Engine & Sources — how every score was produced", expanded=False):
        prov = status.get("provider", "heuristic")
        enabled = status.get("enabled", [])
        enabled_txt = "all" if enabled == "all" else (", ".join(enabled) if enabled else "none (heuristic mode)")
        st.markdown(
            f"<div style='font-size:0.8rem;color:{COLORS['muted']};margin-bottom:8px;'>"
            f"Provider <b style='color:{COLORS['text']}'>{prov}</b> · "
            f"AI-enabled modules <b style='color:{COLORS['text']}'>{enabled_txt}</b> · "
            f"device <b style='color:{COLORS['text']}'>{status.get('device','cpu')}</b> · "
            f"loaded backends <b style='color:{COLORS['text']}'>{status.get('loaded_backends') or '—'}</b>"
            "</div>", unsafe_allow_html=True)
        rows = []
        for key, label in label_map.items():
            info = srcs.get(key)
            if not info:
                continue
            if not info.get("available"):
                src, conf, kind = "Not Available", "—", "—"
            else:
                src = info.get("source", "—")
                conf = f"{info.get('confidence_pct', 0)}%"
                kind = "AI model" if info.get("is_ai") else "Deterministic"
            reason = (info.get("explanation") or "").replace("<", "&lt;")[:160]
            rows.append(
                f"<tr><td style='padding:4px 10px 4px 0;color:{COLORS['text']};'>{label}</td>"
                f"<td style='padding:4px 10px;'>{source_chip(src) if src!='Not Available' else '<span style=\"color:#888\">Not Available</span>'}</td>"
                f"<td style='padding:4px 10px;color:{COLORS['muted']};'>{conf}</td>"
                f"<td style='padding:4px 10px;color:{COLORS['muted']};'>{kind}</td>"
                f"<td style='padding:4px 0;color:{COLORS['muted']};font-size:0.76rem;'>{reason}</td></tr>")
        st.markdown(
            "<table style='width:100%;border-collapse:collapse;font-size:0.82rem;'>"
            "<tr style='text-align:left;color:#888;font-size:0.72rem;'>"
            "<th>Module</th><th>Source</th><th>Confidence</th><th>Type</th><th>Reasoning</th></tr>"
            + "".join(rows) + "</table>", unsafe_allow_html=True)
        if prov == "heuristic":
            st.caption("Running in heuristic mode — every number is deterministic and traceable. "
                       "Set AI_PROVIDER=local (or anthropic/openai) and AI_ENABLE=vision,copy,… "
                       "to route these modules through real models; sources update automatically.")


def _render_score_breakdown(a: dict):
    """
    Transparent Overall Score breakdown: every component's current score, weight,
    and exact point contribution — so the final number can be defended. Components
    with no data are shown as Not Available (weight redistributed), never faked.
    """
    comps = a.get("score_breakdown", [])
    overall = a["overall_score"]
    st.write("")
    st.markdown(section_title("Score Breakdown", "🧮",
                              f"Overall Score {overall:.0f} — exactly how it was calculated"),
                unsafe_allow_html=True)
    st.caption("Each component is scored 0–100, weighted, and its contribution (score × weight) is "
               "summed to the Overall Score. Unavailable components are excluded and their weight is "
               "redistributed across the rest — no value is fabricated.")

    # Header row
    st.markdown(
        f"""<div style="display:grid;grid-template-columns:2.2fr 1fr 1fr 1.1fr;gap:10px;
             padding:6px 14px;color:{COLORS['muted']};font-size:0.72rem;font-weight:700;
             text-transform:uppercase;letter-spacing:0.05em;">
             <div>Component</div><div>Score</div><div>Weight</div><div>Contribution</div></div>""",
        unsafe_allow_html=True)

    _TT_KEY = {"copy_quality": "copy_quality", "creative_quality": "creative_quality",
               "audience_quality": "audience_quality", "campaign_setup": "campaign_setup",
               "offer_quality": "offer_score", "landing_experience": "landing_experience",
               "meta_policy": "policy_compliance"}

    def _info(key):
        tip = tooltip(_TT_KEY.get(key, key))
        if not tip:
            return ""
        safe = tip.replace('"', "&quot;")
        return (f'<span title="{safe}" style="cursor:help;color:{COLORS["muted"]};'
                f'border:1px solid {COLORS["border"]};border-radius:50%;width:14px;height:14px;'
                f'display:inline-flex;align-items:center;justify-content:center;font-size:0.6rem;'
                f'margin-left:5px;">i</span>')

    for c in comps:
        avail = c["available"]
        if avail:
            sc = c["score"]
            col = score_color(sc)
            score_txt = f"{sc:.0f}/100"
            contrib_txt = f"{c['contribution']:.1f} pts"
            weight_txt = f"{c['weight']*100:.0f}%" + (
                f" → {c['norm_weight']*100:.0f}%" if abs(c['norm_weight'] - c['weight']) > 0.005 else "")
            bar = (f"<div style='height:6px;border-radius:4px;background:{COLORS['surface']};"
                   f"border:1px solid {COLORS['border']};overflow:hidden;margin-top:6px;'>"
                   f"<div style='height:100%;width:{max(0,min(100,sc)):.0f}%;border-radius:4px;"
                   f"background:linear-gradient(90deg,{col}bb,{col});'></div></div>")
            row_bg = COLORS["surface_2"]
            name_col = COLORS["text"]
        else:
            col = COLORS["muted"]
            score_txt = "Not Available"
            contrib_txt = "0.0 pts"
            weight_txt = f"{c['weight']*100:.0f}% → 0%"
            bar = (f"<div style='color:{COLORS['muted']};font-size:0.76rem;margin-top:5px;'>"
                   f"{c['reason']}</div>")
            row_bg = COLORS["surface"]
            name_col = COLORS["muted"]
        st.markdown(
            f"""<div style="background:{row_bg};border:1px solid {COLORS['border']};
                 border-radius:12px;padding:11px 14px;margin-bottom:8px;">
                 <div style="display:grid;grid-template-columns:2.2fr 1fr 1fr 1.1fr;gap:10px;
                      align-items:center;">
                    <div style="font-weight:650;color:{name_col};">{c['name']}{_info(c['key'])}
                        <span style="margin-left:6px;">{source_chip(c['source'])}</span></div>
                    <div style="font-weight:750;color:{col};">{score_txt}</div>
                    <div style="color:{COLORS['muted']};font-weight:600;font-size:0.88rem;">{weight_txt}</div>
                    <div style="font-weight:800;color:{col};">{contrib_txt}</div>
                 </div>{bar}</div>""",
            unsafe_allow_html=True)

    total_contrib = sum(c["contribution"] for c in comps)
    st.markdown(
        f"""<div style="display:grid;grid-template-columns:2.2fr 1fr 1fr 1.1fr;gap:10px;
             padding:10px 14px;margin-top:2px;border-top:2px solid {COLORS['border']};
             align-items:center;">
             <div style="font-weight:800;color:{COLORS['text']};">Overall Ad Score</div>
             <div></div><div style="color:{COLORS['muted']};font-weight:700;">100%</div>
             <div style="font-weight:850;color:{score_color(overall)};font-size:1.05rem;">
                 {total_contrib:.0f} / 100</div></div>""",
        unsafe_allow_html=True)


def _render_warnings(a: dict):
    """Dynamic, explainable smart warnings generated from the analysis."""
    warnings = a.get("warnings", [])
    if not warnings:
        return
    st.write("")
    st.markdown(section_title("Smart Warnings", "⚠️",
                              "Issues detected in this campaign, with why they matter and their source"),
                unsafe_allow_html=True)
    sev_color = {"high": COLORS["danger"], "medium": COLORS["warning"], "low": COLORS["accent"]}
    cols = st.columns(2)
    for idx, w in enumerate(warnings):
        color = sev_color[w["severity"]]
        with cols[idx % 2]:
            st.markdown(
                f"""<div class="reco-card" style="border-left-color:{color};">
                    <div class="r-title">{w['message']}
                        <span style="margin-left:6px;">{source_chip(w['source'])}</span></div>
                    <div class="r-why">{w['detail']}</div></div>""",
                unsafe_allow_html=True)


def _render_historical_signals(a: dict):
    """
    Show the historical / performance signals with real values where supplied and
    an explicit 'Not Available' + reason where not. Never fabricates a number.
    """
    provided = a["provided"]
    inputs = a["inputs"]
    n_provided = sum(1 for f in KEY_HISTORICAL_SIGNALS if f in provided)

    st.write("")
    st.markdown(section_title("Historical Performance Signals", "📊",
                              "Only shown when supplied — the model never fabricates account history"),
                unsafe_allow_html=True)

    if n_provided == 0:
        st.info("ℹ️ **No historical performance data is connected yet.** The prediction above is "
                "based on the creative, copy, offer and campaign structure — the pre-launch "
                "signals available before any spend. Once your Meta account history is connected, "
                "these forecasts become fully data-driven automatically.")
    else:
        st.caption(f"{n_provided} of {len(KEY_HISTORICAL_SIGNALS)} signals supplied. "
                   "Unsupplied signals stay **Not Available** and are not used as real metrics.")

    def _fmt(feat: str) -> str:
        meta = NUMERIC_FEATURES.get(feat, {})
        unit = meta.get("unit", "")
        val = float(inputs.get(feat, 0))
        if unit == "$":
            return fmt_money(val)
        if unit == "%":
            return f"{val:.1f}%"
        if unit == "x":
            return f"{val:.1f}x"
        if unit in ("", "/100"):
            return f"{val:.0f}{unit}"
        return f"{val:.1f}"

    cols = st.columns(4)
    for idx, feat in enumerate(KEY_HISTORICAL_SIGNALS):
        with cols[idx % 4]:
            avail = feat in provided
            st.markdown(
                signal_card(
                    label(feat),
                    available=avail,
                    value=_fmt(feat) if avail else "",
                    reason=historical_reason(feat),
                    tooltip_text=tooltip(feat),
                ),
                unsafe_allow_html=True)
    st.write("")


def render_analysis(a: dict, predictor: Predictor):
    result = a["result"]
    overall = a["overall_score"]
    risk = a["risk"]
    policy = a["policy"]
    copy_scores = a["copy"]
    launch = a["launch"]

    # ---- LAUNCH STATUS (Meta policy overrides everything) --------------
    st.markdown("---")
    st.markdown(launch_banner(launch), unsafe_allow_html=True)
    st.markdown(requirements_checklist(launch["requirements"]), unsafe_allow_html=True)

    # ---- HERO ----------------------------------------------------------
    st.write("")
    left, right = st.columns([1, 1.25])
    with left:
        st.plotly_chart(gauge(overall, "Overall Ad Score"), use_container_width=True,
                        config={"displayModeBar": False})
    with right:
        st.markdown(
            f"""<div class="result-hero">
            <div class="m-label">Launch Status</div>
            <div style="font-size:1.7rem;font-weight:800;margin:6px 0;color:{launch['color']};">{launch['badge']}</div>
            <div style="margin:10px 0 14px 0;">
                {pill(f"{risk['level']} Risk", risk['color'])}
                {pill(f"Success Score {a.get('success', {}).get('score', result['success_score']):.0f}/100", COLORS['primary'])}
                {pill(f"Policy: {policy['status']}", policy['status_color'])}
            </div>
            <div class="m-sub">{launch['summary']}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    st.write("")
    sm = a.get("success_meta", {"label": "Success Score", "score": result["success_score"],
                                "source": "Derived from predicted KPIs", "confidence_pct": 0,
                                "tooltip": "Derived from predicted business KPIs."})
    cards_row([
        metric_card("Overall Ad Score", f"{overall:.0f}", "Composite 0-100", "🏅", score_color(overall),
                    tooltip=tooltip("overall_score")),
        metric_card("Success Score", f"{sm['score']:.0f}",
                    f"{sm['source']} · {sm['confidence_pct']}% conf", "🎯",
                    score_color(sm["score"]), tooltip=sm["tooltip"]),
        metric_card("Copy Score", f"{copy_scores['overall_score']:.0f}",
                    _src_label(a, "copy", "Heuristic analysis"), "📝",
                    score_color(copy_scores["overall_score"]), tooltip=tooltip("copy_quality")),
        metric_card("Policy Compliance", f"{policy['score']}", f"{policy['status']} · compliance only", "🛡️",
                    policy["status_color"], tooltip=tooltip("policy_compliance")),
    ])
    st.markdown(
        "<div style='margin:6px 2px 0 2px;display:flex;gap:8px;flex-wrap:wrap;align-items:center;'>"
        f"<span style='color:{COLORS['muted']};font-size:0.72rem;'>Sources:</span>"
        f"{source_chip('ML model (CatBoost)')}{source_chip('Computer vision')}"
        f"{source_chip('Heuristic analysis')}{source_chip('Rule engine')}{source_chip('Provided data')}"
        "</div>", unsafe_allow_html=True)

    # ---- PREDICTED CAMPAIGN PERFORMANCE (real KPIs, pre-launch) --------
    _render_predicted_performance(a)

    # ---- AI ENGINE & SOURCES (per-module source / confidence / model) --
    _render_ai_engine(a)

    # ---- TRANSPARENT SCORE BREAKDOWN ----------------------------------
    _render_score_breakdown(a)

    # ---- SMART WARNINGS -----------------------------------------------
    _render_warnings(a)

    # ---- HISTORICAL PERFORMANCE SIGNALS -------------------------------
    _render_historical_signals(a)

    # ---- CREATIVE ANALYSIS --------------------------------------------
    st.write("")
    st.markdown(section_title("Creative Analysis", "🖼️", "Computer-vision diagnostics of your image"),
                unsafe_allow_html=True)
    if a["image"] is None:
        st.info("No image was uploaded. Add a creative to unlock visual diagnostics — ads with a "
                "strong visual consistently outperform text-only ads.")
    else:
        f = a["image"]
        ic1, ic2 = st.columns([1, 1.4])
        with ic1:
            if a["form"].get("image_bytes"):
                st.image(a["form"]["image_bytes"], use_container_width=True)
            st.markdown(
                f"""<div class="metric-card" style="margin-top:10px;"><div class="m-label">Dominant Colour</div>
                <div style="display:flex;align-items:center;gap:10px;margin-top:8px;">
                <div style="width:32px;height:32px;border-radius:8px;border:1px solid {COLORS['border']};
                background:{f['dominant_color_hex']};"></div>
                <div class="m-value" style="font-size:1.1rem;">{f['dominant_color_hex']}</div></div></div>""",
                unsafe_allow_html=True)
        with ic2:
            cards_row([
                metric_card("Quality", f"{f['image_quality_score']:.0f}", "0-100", "⭐", score_color(f["image_quality_score"])),
                metric_card("Resolution", f"{f['width']}×{f['height']}", f"{f['megapixels']} MP", "🖥️", COLORS["primary"]),
                metric_card("Aspect", f"{f['aspect_ratio']:.2f}", "W:H", "📐", COLORS["accent"]),
            ])
            st.write("")
            st.plotly_chart(
                radar(["Brightness", "Contrast", "Sharpness", "Resolution"],
                      [f["brightness_score"], f["contrast_score"], f["sharpness_score"], f["resolution_score"]],
                      COLORS["primary"], "Creative Quality Profile"),
                use_container_width=True, config={"displayModeBar": False})

    # ---- COPY ANALYSIS ------------------------------------------------
    st.write("")
    st.markdown(section_title("Copy Analysis", "✍️", "How persuasive and readable your messaging is"),
                unsafe_allow_html=True)
    cc1, cc2 = st.columns([1.2, 1])
    with cc1:
        st.plotly_chart(
            radar(["Hook", "Emotion", "Urgency", "Readability"],
                  [copy_scores["hook_score"], copy_scores["emotion_score"],
                   copy_scores["urgency_score"], copy_scores["readability_score"]],
                  COLORS["accent"], "Copy Profile"),
            use_container_width=True, config={"displayModeBar": False})
    with cc2:
        st.markdown(f'<div class="m-label">Your Ad Copy</div>', unsafe_allow_html=True)
        st.markdown(
            f"""<div class="metric-card" style="margin-top:6px;">
            <div style="font-weight:750;font-size:1.05rem;margin-bottom:6px;">{a['headline'] or '<i>No headline</i>'}</div>
            <div class="m-sub" style="color:{COLORS['text']};">{a['primary_text'] or '<i>No primary text</i>'}</div>
            <div style="margin-top:10px;">{pill(a['cta'] or 'No CTA', COLORS['primary'])}</div>
            </div>""",
            unsafe_allow_html=True)
        st.caption(f"Headline {copy_scores['headline_length']} chars · "
                   f"Primary text {copy_scores['primary_text_length']} chars · "
                   f"{copy_scores['word_count']} words")

    # ---- POLICY COMPLIANCE --------------------------------------------
    st.write("")
    st.markdown(section_title("Meta Ads Policy Compliance", "🛡️",
                              "Automated pre-flight check against Meta's advertising standards"),
                unsafe_allow_html=True)
    pc1, pc2 = st.columns([1, 1.6])
    with pc1:
        st.markdown(
            f"""<div class="metric-card" style="border-top:3px solid {policy['status_color']};">
            <div class="m-label">Compliance Status</div>
            <div class="m-value" style="color:{policy['status_color']};">{policy['status']}</div>
            <div class="m-sub">{policy['summary']}</div></div>""",
            unsafe_allow_html=True)
        st.write("")
        st.markdown(score_bar("Checks passed", policy["checks_passed"], policy["status_color"],
                              max_value=policy["checks_total"], suffix=f"/{policy['checks_total']}"),
                    unsafe_allow_html=True)
        st.markdown(score_bar("Compliance score", policy["score"], policy["status_color"]),
                    unsafe_allow_html=True)
    with pc2:
        if not policy["issues"]:
            st.success("✅ All policy checks passed — no issues detected.")
        else:
            for i in policy["issues"]:
                sev_color = {"high": COLORS["danger"], "medium": COLORS["warning"], "low": COLORS["success"]}[i["severity"]]
                st.markdown(
                    f"""<div class="reco-card" style="border-left-color:{sev_color};">
                    <div class="r-title">{i['category']} {pill(i['severity'].upper(), sev_color)}</div>
                    <div class="r-why">{i['message']}<br><b>Fix:</b> {i['fix']}</div></div>""",
                    unsafe_allow_html=True)

    # ---- SUCCESS PREDICTION DRIVERS -----------------------------------
    st.write("")
    st.markdown(section_title("What's Driving This Prediction", "🧠",
                              "The factors the AI weighed most, powered by SHAP"),
                unsafe_allow_html=True)
    dc1, dc2 = st.columns(2)
    with dc1:
        st.markdown("##### ✅ Working in your favour")
        pos = a["explanation"]["top_positive"]
        if pos:
            dfp = pd.DataFrame(pos)[::-1]
            fig = px.bar(dfp, x="shap", y="label", orientation="h",
                         color_discrete_sequence=[COLORS["success"]])
            fig.update_layout(xaxis_title="", yaxis_title="")
            st.plotly_chart(plotly_dark_layout(fig, 320), use_container_width=True, config={"displayModeBar": False})
        else:
            st.caption("No strong positive drivers.")
    with dc2:
        st.markdown("##### ⚠️ Holding you back")
        neg = a["explanation"]["top_negative"]
        if neg:
            dfn = pd.DataFrame(neg)[::-1]
            fig = px.bar(dfn, x="shap", y="label", orientation="h",
                         color_discrete_sequence=[COLORS["danger"]])
            fig.update_layout(xaxis_title="", yaxis_title="")
            st.plotly_chart(plotly_dark_layout(fig, 320), use_container_width=True, config={"displayModeBar": False})
        else:
            st.caption("No strong negative drivers.")

    # ---- RECOMMENDATIONS ----------------------------------------------
    st.write("")
    st.markdown(section_title("AI Recommendations", "💡",
                              "Prioritised, explainable actions to lift performance"),
                unsafe_allow_html=True)
    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown("##### 🖼️ Creative")
        for r in a["creative_recos"][:5]:
            _reco_card(r)
    with rc2:
        st.markdown("##### ✍️ Copy")
        for s in copy_scores["suggestions"][:5]:
            _reco_card({"title": s, "why": "", "severity": "medium", "impact": "Copy tip"})
    st.markdown("##### 🎯 Campaign & Targeting")
    camp = a["campaign_recos"]
    ccols = st.columns(2)
    for idx, r in enumerate(camp[:6]):
        with ccols[idx % 2]:
            _reco_card(r)

    # ---- AUDIENCE -----------------------------------------------------
    st.write("")
    aud = a["audience"]
    st.markdown(section_title("Recommended Target Audience", "👥",
                              "The best-fit Meta targeting for this ad"),
                unsafe_allow_html=True)
    cards_row([
        metric_card("Primary Age", aud["primary_age"], "Core band", "🎂", COLORS["primary"]),
        metric_card("Gender", aud["gender"].split(" (")[0], "Recommended", "⚧", COLORS["accent"]),
        metric_card("Audience Type", aud["audience_type"].split(" +")[0], "Strategy", "🎯", COLORS["primary_2"]),
        metric_card("Est. Reach", aud["estimated_reach"], "Potential", "📡", COLORS["warning"]),
    ])
    st.write("")
    ac1, ac2 = st.columns([1.3, 1])
    with ac1:
        st.markdown("**Suggested interests**")
        st.markdown(" ".join(chip(i, COLORS["primary"]) for i in aud["interests"]), unsafe_allow_html=True)
        st.markdown("**Age bands to test**")
        st.markdown(" ".join(chip(a_, COLORS["accent"]) for a_ in aud["age_ranges"]), unsafe_allow_html=True)
        st.markdown("**Target markets**")
        st.markdown(" ".join(chip(c, COLORS["primary_2"]) for c in aud["countries"]), unsafe_allow_html=True)
    with ac2:
        st.markdown(
            f"""<div class="metric-card"><div class="m-label">Why this audience</div>
            <div class="m-sub" style="color:{COLORS['text']};margin-top:8px;">{aud['audience_type_reason']}</div>
            <div class="m-sub" style="margin-top:10px;">💡 {aud['objective_note']}</div></div>""",
            unsafe_allow_html=True)

    # ---- EXECUTIVE SUMMARY --------------------------------------------
    st.write("")
    st.markdown(section_title("Executive Summary", "📋", "The one-paragraph brief for your team"),
                unsafe_allow_html=True)
    st.markdown(
        f"""<div class="result-hero"><div style="font-size:1.02rem;line-height:1.6;">{a['exec_summary']}</div></div>""",
        unsafe_allow_html=True)
    st.write("")
    es1, es2 = st.columns(2)
    with es1:
        st.markdown("##### ✅ Strengths")
        for s in a["strengths"]:
            st.markdown(f"- {s}")
    with es2:
        st.markdown("##### ⚠️ Risks & Focus Areas")
        for r in a["risks"]:
            st.markdown(f"- {r}")

    st.write("")
    ec1, ec2 = st.columns(2)
    with ec1:
        try:
            pdf_bytes = get_report_pdf(a)
            st.download_button("📄 Export Report", data=pdf_bytes,
                               file_name=f"AI_Ad_Report_{datetime.now():%Y%m%d_%H%M}.pdf",
                               mime="application/pdf", use_container_width=True)
        except Exception as e:
            st.button("📄 Export Report", use_container_width=True, disabled=True)
            st.caption(f"PDF unavailable: {e}")
    with ec2:
        improve_clicked = st.button("✨ Improve Ad", type="primary", use_container_width=True)

    if improve_clicked:
        steps = ["Detecting weaknesses…", "Rewriting the headline & copy…", "Improving the CTA…",
                 "Planning image improvements…", "Optimising the audience…",
                 "Re-running the prediction…", "Comparing Before vs After…"]
        with st.status("✨ Optimising your ad…", expanded=True) as status:
            for s in steps:
                st.write(f"• {s}")
            a["improvement"] = improve_ad(predictor, a)
            a["_version"] = st.session_state.get("analysis_counter", 0) + 1
            st.session_state.analysis_counter = a["_version"]
            st.session_state.analysis = a
            status.update(label="✨ Optimised ad ready", state="complete", expanded=False)
        st.rerun()

    if a.get("improvement"):
        render_improvement(a["improvement"])

    # ---- CONTINUOUS LEARNING — real campaign results ------------------
    _render_campaign_results(a, predictor)


# ===========================================================================
# CONTINUOUS LEARNING — submit real Meta results, compare vs prediction
# ===========================================================================
def _render_campaign_results(a: dict, predictor: Predictor):
    st.write("")
    st.markdown(section_title(
        "Continuous Learning — Real Campaign Results", "🔄",
        "After your campaign runs on Meta, enter the actual results. The AI compares its "
        "prediction to reality, then validates the data before learning from it."),
        unsafe_allow_html=True)

    learning = a.get("learning")

    if learning is None:
        st.caption("Launch this campaign on Meta, let it run, then return and enter the real "
                   "numbers below. The AI will compare predicted vs actual and run a data-quality "
                   "check before the campaign can join the validated training dataset.")
        with st.form("campaign_results_form"):
            actuals: dict = {}
            grid = st.columns(4)
            for i, f in enumerate(ACTUAL_FIELDS):
                with grid[i % 4]:
                    if f["kind"] == "choice":
                        actuals[f["key"]] = st.selectbox(f["label"], f["options"], key=f"act_{f['key']}")
                    elif f["kind"] == "int":
                        actuals[f["key"]] = st.number_input(
                            f["label"], min_value=0, step=1, value=0, key=f"act_{f['key']}")
                    else:
                        step = 0.1 if f["kind"] in ("pct", "float") else 0.01
                        actuals[f["key"]] = st.number_input(
                            f"{f['label']}{(' (' + f['unit'] + ')') if f['unit'] else ''}",
                            min_value=0.0, step=step, value=0.0, format="%.2f", key=f"act_{f['key']}")
            st.markdown("")
            human_verified = st.checkbox(
                "✅ I have reviewed these results and verify they are accurate (human review).",
                key="human_verified")
            submitted = st.form_submit_button(
                "🔄 Submit Real Results & Validate", type="primary", use_container_width=True)
        if submitted:
            cmp = build_comparison(a, actuals)
            context = {"headline": a["form"].get("headline", ""),
                       "product_category": a["form"].get("product_category", ""),
                       "country": a["form"].get("country", ""),
                       "policy_status": a["policy"].get("status", "")}
            try:
                raw_df = load_samples()
                size = record_sample(a, actuals, cmp)          # Dataset 1: raw history
                cmp["dataset_size"] = size
                validation = validate_campaign(actuals, context,
                                               human_verified=bool(human_verified), raw_df=raw_df)
                if validation["approved"]:
                    row = build_sample_row(a, actuals, cmp)
                    validation["validated_size"] = append_validated(row)  # Dataset 2: validated
                else:
                    validation["validated_size"] = validated_size()
            except Exception as e:
                st.error(f"Could not store the learning sample: {e}")
                return
            a["learning"] = cmp
            a["validation"] = validation
            a["_version"] = st.session_state.get("analysis_counter", 0) + 1
            st.session_state.analysis_counter = a["_version"]
            st.session_state.analysis = a
            st.rerun()
        return

    # ---- Results submitted → Prediction vs Reality --------------------
    acc = learning["overall_accuracy"]
    acc_color = (COLORS["success"] if acc >= 80 else
                 COLORS["warning"] if acc >= 60 else COLORS["danger"])
    mape = learning.get("mean_abs_pct_error")
    cards_row([
        metric_card("Overall Accuracy", f"{acc:.0f}%", "Prediction vs reality", "🎯", acc_color,
                    tooltip="How closely the AI's KPI forecasts matched the real Meta results "
                            "(100% = exact). Higher is better."),
        metric_card("Mean Abs. % Error", f"{mape:.0f}%" if mape is not None else "—",
                    "Average KPI miss", "📉", COLORS["muted"],
                    tooltip="Average absolute percentage error across the predicted KPIs. Lower is better."),
        metric_card("Campaign Outcome", learning["outcome_label"],
                    "Correct call" if learning["outcome_correct"] else "Missed call",
                    "🏁", COLORS["success"] if learning["outcome_success"] else COLORS["danger"],
                    tooltip="Whether the campaign was profitable, and whether the AI predicted it correctly."),
        metric_card("Raw History", f"{learning.get('dataset_size', '—')}", "Every campaign", "🗃️",
                    COLORS["primary"], tooltip="Total campaigns recorded in the raw history (Dataset 1)."),
    ])

    # KPI-by-KPI comparison table.
    if learning["rows"]:
        head = ("<div style='display:grid;grid-template-columns:1.3fr 1fr 1fr 0.9fr 0.9fr 1.1fr;"
                "gap:8px;padding:8px 12px;font-size:0.72rem;color:#8a94a7;"
                "text-transform:uppercase;letter-spacing:0.4px;'>"
                "<div>KPI</div><div>Predicted</div><div>Actual</div><div>Abs Error</div>"
                "<div>% Error</div><div>Accuracy</div></div>")
        body = ""
        for r in learning["rows"]:
            racol = (COLORS["success"] if r["accuracy"] >= 80 else
                     COLORS["warning"] if r["accuracy"] >= 60 else COLORS["danger"])
            body += (
                f"<div style='display:grid;grid-template-columns:1.3fr 1fr 1fr 0.9fr 0.9fr 1.1fr;gap:8px;"
                f"padding:10px 12px;border-top:1px solid rgba(255,255,255,0.06);align-items:center;'>"
                f"<div style='font-weight:600;'>{r['metric']}</div>"
                f"<div>{r['pred_str']}</div>"
                f"<div style='font-weight:600;'>{r['actual_str']}</div>"
                f"<div style='color:#8a94a7;'>{r['absolute_error']}</div>"
                f"<div style='color:#8a94a7;'>{r['percentage_error']:.0f}%</div>"
                f"<div><span style='color:{racol};font-weight:700;'>{r['accuracy']:.0f}%</span>"
                f"<span style='color:#8a94a7;font-size:0.75rem;margin-left:6px;'>{r['direction']}</span></div>"
                "</div>")
        st.markdown(
            f"<div style='background:{COLORS['surface_2']};border:1px solid rgba(255,255,255,0.08);"
            f"border-radius:14px;overflow:hidden;margin-top:6px;'>{head}{body}</div>",
            unsafe_allow_html=True)

        # Comparison chart — per-KPI prediction accuracy.
        cdf = pd.DataFrame(learning["chart"])
        if not cdf.empty:
            fig = px.bar(cdf, x="metric", y="accuracy", title="Prediction Accuracy by KPI",
                         color="accuracy", color_continuous_scale="Tealgrn", range_y=[0, 100])
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(plotly_dark_layout(fig, 300), use_container_width=True,
                            config={"displayModeBar": False})
    else:
        st.info("No KPIs were forecast for this campaign (missing price/budget), so only the "
                "overall outcome was scored. Add a price and budget for a full KPI comparison.")

    if learning["actual_only"]:
        chips = "".join(
            f"<span style='display:inline-block;margin:3px 6px 3px 0;padding:4px 10px;"
            f"background:{COLORS['surface_2']};border:1px solid rgba(255,255,255,0.08);border-radius:8px;"
            f"font-size:0.8rem;'><span style='color:#8a94a7;'>{m['metric']}:</span> "
            f"<b>{m['value']}{m['unit']}</b></span>"
            for m in learning["actual_only"])
        st.markdown("<div style='margin-top:10px;'>" + chips + "</div>", unsafe_allow_html=True)

    # ---- TRAINING DATA VALIDATION ------------------------------------
    _render_validation(a.get("validation"))

    if st.button("↩️ Re-enter results", key="reenter_results"):
        a["learning"] = None
        a["validation"] = None
        st.session_state.analysis = a
        st.rerun()


_VSTATUS_COLOR = {"excellent": "success", "good": "success", "acceptable": "warning",
                  "review": "warning", "reject": "danger"}


def _render_validation(v: dict | None):
    if not v:
        return
    st.write("")
    st.markdown(section_title(
        "AI Training Data Validation", "🧪",
        "Before a campaign can teach the AI, it must pass a data-quality check"),
        unsafe_allow_html=True)
    col = COLORS[_VSTATUS_COLOR.get(v["status_key"], "muted")]
    score = v["training_quality_score"]
    cards_row([
        metric_card("Training Quality Score", f"{score:.0f}", "0-100 suitability", "🧪", col,
                    tooltip="How suitable this campaign is as training data — completeness, "
                            "consistency, tracking, outliers, duplicates and human review. Higher is better."),
        metric_card("Training Confidence", f"{v['training_confidence_pct']}%", "In this assessment", "📶",
                    COLORS["primary"], tooltip="Confidence in the validation itself, driven by how complete the data is."),
        metric_card("Validation Status", v["status"].split(" ", 1)[-1], v["status"].split(" ", 1)[0], "✔️", col,
                    tooltip="Excellent / Good / Acceptable can join the validated dataset; Needs Review / Reject cannot."),
        metric_card("Validated Dataset", f"{v.get('validated_size', '—')}", "Approved for training", "✅",
                    COLORS["accent"], tooltip="Campaigns approved into the validated training dataset (Dataset 2). "
                                              "Only this dataset is ever used for retraining."),
    ])

    # Checks grid.
    cols = st.columns(2)
    for i, c in enumerate(v["checks"]):
        icon = "🟢" if c["ok"] else ("🟡" if c["score"] >= 40 else "🔴")
        with cols[i % 2]:
            st.markdown(
                f"<div style='padding:7px 10px;margin:3px 0;background:{COLORS['surface_2']};"
                f"border:1px solid rgba(255,255,255,0.06);border-radius:9px;font-size:0.85rem;'>"
                f"{icon} <b>{c['name']}</b> — <span style='color:#8a94a7;'>{c['detail']}</span></div>",
                unsafe_allow_html=True)

    if v["status_key"] in ("reject", "review"):
        reasons = "".join(f"<li>{r}</li>" for r in v["reasons"])
        st.markdown(
            f"<div style='margin-top:8px;padding:10px 14px;border-radius:12px;"
            f"background:rgba(242,109,109,0.10);border:1px solid rgba(242,109,109,0.35);'>"
            f"<b style='color:{col};'>{v['status']}</b>"
            f"<ul style='margin:6px 0 6px 18px;color:{COLORS['text']};font-size:0.86rem;'>{reasons}</ul>"
            f"<div style='color:{COLORS['text']};font-size:0.88rem;'>👉 {v['recommendation']}</div></div>",
            unsafe_allow_html=True)
    else:
        st.success(f"{v['status']} — {v['recommendation']} "
                   f"Added to the validated training dataset (now {v.get('validated_size','—')} campaigns). "
                   "Retraining runs periodically on validated data only — never after every campaign.")


# ===========================================================================
# PDF (cached per analysis version to keep reruns snappy)
# ===========================================================================
def get_report_pdf(a: dict) -> bytes:
    key = a.get("_version", 0)
    cache = st.session_state.get("pdf_cache")
    if cache and cache[0] == key:
        return cache[1]
    predictor = load_predictor(_mtime(MODEL_PATH))
    model_info = {
        "version": MODEL_VERSION,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "trained_at": predictor.trained_at,
    }
    pdf_bytes = build_report(a, model_info)
    st.session_state.pdf_cache = (key, pdf_bytes)
    return pdf_bytes


# ===========================================================================
# IMPROVE AD — Before vs After rendering
# ===========================================================================
def render_improvement(imp: dict):
    st.markdown("---")
    st.markdown(section_title("✨ Improved Ad — Before vs After", "",
                              "An optimised version of your ad, generated and re-scored by AI"),
                unsafe_allow_html=True)

    la = imp.get("launch_after")
    if la:
        st.markdown(launch_banner(la), unsafe_allow_html=True)

    ob, oa = imp["overall_before"], imp["overall_after"]
    delta = oa - ob
    cards_row([
        metric_card("Optimised Ad Score", f"{oa:.0f}", f"was {ob:.0f}  (▲ {delta:+.0f})", "🏅", score_color(oa)),
        metric_card("New Success Prob.", f"{imp['result_after']['success_score']:.0f}%", "Re-predicted", "🎯", COLORS["primary"]),
        metric_card("New Risk", imp["risk_after"]["level"], "Re-assessed", "🛡️", imp["risk_after"]["color"]),
        metric_card("New Compliance", f"{imp['policy_after']['score']}", imp["policy_after"]["status"], "✅", imp["policy_after"]["status_color"]),
    ])

    st.write("")
    st.markdown("##### 🔍 Weaknesses detected")
    st.markdown(" ".join(chip(w.title(), COLORS["warning"]) for w in imp["weaknesses"]), unsafe_allow_html=True)

    # Why the scores improved
    if imp.get("reasons"):
        st.write("")
        cb0 = imp.get("copy_before_overall")
        ca0 = imp.get("copy_after_overall")
        head = "##### ✅ Why these changes lift the scores"
        if cb0 is not None and ca0 is not None:
            head += f"  ·  Copy Score {cb0:.0f} → {ca0:.0f}"
        st.markdown(head)
        wc1, wc2 = st.columns(2)
        for i, r in enumerate(imp["reasons"]):
            (wc1 if i % 2 == 0 else wc2).markdown(f"- {r}")

    # Copy before/after
    st.write("")
    st.markdown("##### ✍️ Rewritten Copy")
    cb, ca = st.columns(2)
    with cb:
        st.markdown(
            f"""<div class="metric-card" style="border-top:3px solid {COLORS['muted']};">
            <div class="m-label">Before</div>
            <div style="font-weight:700;margin:8px 0 6px 0;">{imp['headline_before'] or '<i>—</i>'}</div>
            <div class="m-sub" style="color:{COLORS['text']};">{imp['text_before'] or '<i>—</i>'}</div>
            <div style="margin-top:10px;">{pill(imp['cta_before'] or '—', COLORS['muted'])}</div></div>""",
            unsafe_allow_html=True)
    with ca:
        st.markdown(
            f"""<div class="metric-card" style="border-top:3px solid {COLORS['success']};">
            <div class="m-label" style="color:{COLORS['success']};">After ✨</div>
            <div style="font-weight:750;margin:8px 0 6px 0;">{imp['headline_after']}</div>
            <div class="m-sub" style="color:{COLORS['text']};">{imp['text_after']}</div>
            <div style="margin-top:10px;">{pill(imp['cta_after'], COLORS['success'])}</div></div>""",
            unsafe_allow_html=True)

    # Image improvements
    st.write("")
    st.markdown("##### 🖼️ Image Improvements")
    plan = imp["image_plan"]
    ic1, ic2 = st.columns([1.4, 1])
    with ic1:
        if plan["items"]:
            for it in plan["items"]:
                _reco_card({"title": it, "why": "", "severity": "medium", "impact": "Creative"})
        else:
            st.success("Your creative already follows best practices.")
    with ic2:
        if plan["strengths"]:
            st.markdown("**What already works**")
            for s in plan["strengths"]:
                st.markdown(f"- ✅ {s}")

    # Optimised audience
    st.write("")
    st.markdown("##### 👥 Optimised Audience")
    aud = imp["audience"]
    cards_row([
        metric_card("Age", aud.get("age_range_str", aud["primary_age"]), "Recommended", "🎂", COLORS["primary"]),
        metric_card("Gender", aud["gender"].split(" (")[0], "", "⚧", COLORS["accent"]),
        metric_card("Audience Type", aud["audience_type"].split(" +")[0], "Strategy", "🎯", COLORS["primary_2"]),
        metric_card("Intent",
                    aud["intent"] if aud.get("intent_available", True) else "Insufficient Data",
                    "" if aud.get("intent_available", True) else "No history provided",
                    "🔥", COLORS["warning"] if aud.get("intent_available", True) else COLORS["muted"]),
    ])
    st.write("")
    aa1, aa2 = st.columns([1.3, 1])
    with aa1:
        st.markdown("**Interests**")
        st.markdown(" ".join(chip(i, COLORS["primary"]) for i in aud["interests"]), unsafe_allow_html=True)
        st.markdown("**Countries**")
        st.markdown(" ".join(chip(c, COLORS["primary_2"]) for c in aud["countries"]), unsafe_allow_html=True)
    with aa2:
        st.markdown(
            f"""<div class="metric-card"><div class="m-label">Lookalike</div>
            <div class="m-sub" style="color:{COLORS['text']};margin:6px 0;">{aud['lookalike']}</div>
            <div class="m-label" style="margin-top:8px;">Retargeting</div>
            <div class="m-sub" style="color:{COLORS['text']};margin-top:6px;">{aud['retargeting']}</div></div>""",
            unsafe_allow_html=True)

    # Before vs After comparison table
    st.write("")
    st.markdown("##### 📊 Before → After")
    comp = imp["comparison"]
    half = (len(comp) + 1) // 2
    cc1, cc2 = st.columns(2)
    for col, group in [(cc1, comp[:half]), (cc2, comp[half:])]:
        with col:
            for c in group:
                improved = (c["after_val"] > c["before_val"]) if c.get("is_risk") else (c["after"] >= c["before"])
                col.markdown(before_after_row(c["metric"], c["before"], c["after"], improved), unsafe_allow_html=True)

    # Business impact
    st.write("")
    st.markdown(section_title("Business Impact", "📈", "AI estimates of the expected uplift — directional, not guaranteed"),
                unsafe_allow_html=True)
    bi = imp["business_impact"]
    NA = "Insufficient Historical Data"

    def _bi_card(title, value, icon, good_color):
        na = value == NA
        return metric_card(title, "Not Available" if na else value,
                           "Needs historical baseline" if na else "Heuristic estimate",
                           icon, COLORS["muted"] if na else good_color,
                           tooltip=("This uplift needs a historical baseline (e.g. current CTR/ROAS/"
                                    "conversion rate) to estimate — available automatically once your "
                                    "Meta account history is connected."
                                    if na else "Directional heuristic estimate from the modelled "
                                    "improvement in copy, offer and targeting — not a guarantee."))
    cards_row([
        _bi_card("Estimated CTR", bi["ctr_increase"], "🖱️", COLORS["success"]),
        _bi_card("Expected ROAS", bi["roas_improvement"], "💰", COLORS["success"]),
        _bi_card("Conversion Uplift", bi["conversion_improvement"], "🛒", COLORS["success"]),
        _bi_card("Expected CPA", bi["cpa_reduction"], "📉", COLORS["accent"]),
        metric_card("Meta Approval", bi["meta_approval"], "Rule engine (compliance)", "🛡️",
                    score_color(imp["policy_after"]["score"]),
                    tooltip="Probability the ad passes Meta's automated policy review, from the "
                            "compliance score. Higher is better."),
    ])
    st.caption("Uplift figures are directional heuristic estimates and only shown when a historical "
               "baseline is available — otherwise they read *Insufficient Historical Data*. They are "
               "guidance, not guarantees.")


# ===========================================================================
# PAGES — Predict Ad (Meta Ads Manager-style pre-launch setup)
# ===========================================================================
_OBJECTIVE_OPTIONS = ["Sales", "Leads", "Traffic", "Engagement", "App Promotion", "Awareness"]
_OBJECTIVE_MAP = {"Sales": "Sales", "Leads": "Lead Generation", "Traffic": "Traffic",
                  "Engagement": "Engagement", "App Promotion": "App Installs", "Awareness": "Awareness"}
_AUDIENCE_OPTIONS = ["Broad", "Lookalike", "Custom Audience", "Retargeting"]
_AUDIENCE_MAP = {"Broad": "Broad", "Lookalike": "Lookalike",
                 "Custom Audience": "Custom", "Retargeting": "Retargeting"}
_PLACEMENT_OPTIONS = ["Feed", "Stories", "Reels", "Explore", "Marketplace", "Search"]
_LANGUAGES = ["English", "Spanish", "French", "German", "Arabic", "Portuguese", "Dutch", "Italian"]
_CURRENCIES = {"USD ($)": "$", "EUR (€)": "€", "GBP (£)": "£",
               "AED (AED)": "AED ", "SAR (SAR)": "SAR ", "CAD (C$)": "C$", "AUD (A$)": "A$"}
# Historical signals surfaced in the setup form (label + numeric bounds pulled from schema).
_HIST_TAB_SIGNALS = list(HISTORICAL_SIGNALS.keys())

# Historical performance signals are hidden from the UI: end users don't know these
# numbers and must never type them by hand. The backend (provided_signals, the model,
# scoring, learning) stays fully intact — when the Meta Marketing API / historical
# import is connected, these values are populated automatically. Flip to True to
# restore the manual entry tab.
HISTORICAL_SIGNALS_UI_ENABLED = False


def _campaign_setup_form() -> dict:
    """Render the full Meta-Ads-Manager-style setup and return the form dict."""
    defaults = get_feature_defaults()
    tab_labels = ["📣 Campaign", "🎯 Audience", "📍 Placement", "🎨 Creative", "📦 Product"]
    if HISTORICAL_SIGNALS_UI_ENABLED:
        tab_labels.append("📊 Historical Signals")
    tabs = st.tabs(tab_labels)
    provided_signals: dict = {}  # populated automatically in production (Meta API import)

    # ---------------------------------------------------------------- Campaign
    with tabs[0]:
        st.caption("Set up the campaign exactly as you would in Meta Ads Manager.")
        campaign_name = st.text_input(
            "Campaign Name *", value="", placeholder="e.g. Summer Sale 2026", key="f_campaign_name",
            help="A name for this campaign — shown in reports and saved with every record.")
        c1, c2 = st.columns(2)
        with c1:
            objective_disp = st.selectbox("Campaign Objective", _OBJECTIVE_OPTIONS, key="f_obj",
                                          help="Your primary business goal, mapped to a Meta objective.")
            buying_type = st.radio("Buying Type", ["Auction", "Reservation"], horizontal=True, key="f_buy")
            cbo = st.radio("Campaign Budget Optimization (CBO)", ["Off", "On"], horizontal=True, key="f_cbo",
                           help="Let Meta distribute budget across ad sets automatically.")
        with c2:
            budget_mode = st.radio("Budget type", ["Daily Budget", "Lifetime Budget"],
                                   horizontal=True, key="f_budmode")
            duration = st.number_input("Campaign Duration (days)", 1.0, 365.0, 14.0, 1.0, key="f_dur",
                                       help="Planned campaign length in days.")
            if budget_mode == "Daily Budget":
                daily_budget = st.number_input("Daily Budget", 1.0, 5000.0, 50.0, 5.0, key="f_daily",
                                               help=tooltip("daily_budget"))
                lifetime_budget = round(daily_budget * duration, 2)
                st.caption(f"≈ {fmt_money(lifetime_budget)} lifetime over {duration:.0f} days")
            else:
                lifetime_budget = st.number_input("Lifetime Budget", 10.0, 500000.0, 700.0, 10.0, key="f_life")
                daily_budget = round(lifetime_budget / max(duration, 1), 2)
                st.caption(f"≈ {fmt_money(daily_budget)}/day over {duration:.0f} days")

    # ---------------------------------------------------------------- Audience
    with tabs[1]:
        st.caption("Define who should see this ad.")
        a1, a2, a3 = st.columns(3)
        with a1:
            st.markdown("**Location**")
            country = st.selectbox("Country", CATEGORICAL_FEATURES["country"], key="f_country")
            state_region = st.text_input("State / Region (optional)", key="f_state")
            city = st.text_input("City (optional)", key="f_city")
            language = st.selectbox("Language", _LANGUAGES, key="f_lang")
        with a2:
            st.markdown("**Demographics**")
            gender = st.radio("Gender", ["All", "Male", "Female"], horizontal=True, key="f_gender")
            min_age = st.number_input("Minimum Age", 13, 65, 18, 1, key="f_minage")
            max_age = st.number_input("Maximum Age", 13, 65, 45, 1, key="f_maxage")
            if max_age < min_age:
                max_age = min_age
            household_income = st.selectbox(
                "Household Income (optional)",
                ["Any", "Top 10%", "Top 10-25%", "Top 25-50%", "Lower 50%"], key="f_income")
        with a3:
            st.markdown("**Targeting**")
            audience_disp = st.selectbox("Audience Type", _AUDIENCE_OPTIONS, key="f_aud")
            lookalike_pct = None
            if audience_disp == "Lookalike":
                lookalike_pct = st.selectbox("Lookalike size", ["1%", "2%", "5%", "10%"], key="f_lap")
            interests = st.text_input("Interests", "Online shopping, Ecommerce", key="f_int",
                                      help="Comma-separated interests for detailed targeting.")
            behaviors = st.text_input("Behaviors (optional)", "Engaged shoppers", key="f_beh")
            detailed = st.text_input("Detailed Targeting (optional)", key="f_det")
            exclude = st.text_input("Exclude Audience (optional)", "Recent purchasers", key="f_exc")

    # ---------------------------------------------------------------- Placement
    with tabs[2]:
        st.caption("Where the ad is delivered across Meta's platforms.")
        placement_mode = st.radio("Placement", ["Automatic Placements", "Manual Placements"],
                                  horizontal=True, key="f_plmode")
        p1, p2 = st.columns(2)
        with p1:
            st.markdown("**Platforms**")
            plat_fb = st.checkbox("Facebook", True, key="f_pfb")
            plat_ig = st.checkbox("Instagram", True, key="f_pig")
            plat_msg = st.checkbox("Messenger", False, key="f_pmsg")
            plat_an = st.checkbox("Audience Network", False, key="f_pan")
        with p2:
            st.markdown("**Placements**")
            if placement_mode == "Automatic Placements":
                selected_placements = ["Feed", "Stories", "Reels"]
                st.info("Meta will automatically place your ad where it is likely to perform best "
                        "(Feed, Stories, Reels, and more).")
            else:
                selected_placements = st.multiselect(
                    "Select placements", _PLACEMENT_OPTIONS,
                    default=["Feed", "Stories", "Reels"], key="f_places")
        platforms = [p for p, on in [("Facebook", plat_fb), ("Instagram", plat_ig),
                                     ("Messenger", plat_msg), ("Audience Network", plat_an)] if on]
        primary_placement = (selected_placements[0] if selected_placements else "Feed")

    # ---------------------------------------------------------------- Creative
    with tabs[3]:
        st.caption("Upload your creative and write the ad.")
        cr1, cr2 = st.columns([1, 1.25])
        with cr1:
            st.markdown("**Media**")
            up_image = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg", "webp", "bmp"],
                                        key="f_img")
            up_video = st.file_uploader("Upload Video (optional)", type=["mp4", "mov", "webm"],
                                        key="f_vid")
            is_carousel = st.checkbox("Carousel (multiple cards)", key="f_car")
            video_length = 15.0
            if up_video is not None:
                video_length = st.number_input("Video length (s)", 1.0, 120.0, 15.0, 1.0, key="f_vlen")
            brand_name = st.text_input("Brand Name", "Your Brand", key="f_brand")
            up_logo = st.file_uploader("Logo (optional)", type=["png", "jpg", "jpeg", "webp"], key="f_logo")
        with cr2:
            st.markdown("**Ad copy**")
            headline = st.text_input("Headline", "Upgrade Your Everyday — 30% Off This Week", key="f_head")
            primary_text = st.text_area(
                "Primary Text",
                "Meet the essentials thousands already love. Premium quality, free shipping, "
                "and a 30-day guarantee. Discover the collection today — this offer ends Sunday.",
                height=120, key="f_ptext")
            description = st.text_input("Description (optional)", "Free shipping · 30-day returns", key="f_desc")
            d1, d2 = st.columns(2)
            with d1:
                display_link = st.text_input("Display Link", "yourbrand.com", key="f_dlink")
                cta = st.selectbox("Call To Action", CATEGORICAL_FEATURES["cta"], key="f_cta")
            with d2:
                destination_url = st.text_input("Destination URL", "https://yourbrand.com/shop", key="f_url")

    # ---------------------------------------------------------------- Product
    with tabs[4]:
        st.caption("Offer details for the product being advertised.")
        pr1, pr2, pr3 = st.columns(3)
        with pr1:
            category = st.selectbox("Category", CATEGORICAL_FEATURES["product_category"], key="f_cat")
            currency_disp = st.selectbox("Currency", list(_CURRENCIES.keys()), key="f_cur")
            price = st.number_input("Price", 1.0, 20000.0, 60.0, 1.0, key="f_price")
        with pr2:
            discount = st.number_input("Discount (%)", 0.0, 90.0, 30.0, 1.0, key="f_disc",
                                       help=tooltip("discount_pct"))
            offer_type = st.selectbox("Offer Type",
                                      ["Percentage Off", "Fixed Amount Off", "BOGO", "Bundle", "Free Gift", "None"],
                                      key="f_offer")
            stock = st.selectbox("Stock Availability", ["In Stock", "Low Stock", "Pre-order", "Out of Stock"],
                                 key="f_stock")
        with pr3:
            shipping = st.selectbox("Shipping", ["Free Shipping", "Express Shipping", "Standard", "Paid"],
                                    key="f_ship")
            return_policy = st.selectbox("Return Policy", ["30-day returns", "14-day returns",
                                                           "60-day returns", "No returns"], key="f_ret")
            warranty = st.selectbox("Warranty", ["None", "6 months", "1 year", "2 years", "Lifetime"], key="f_war")

    # ---------------------------------------------------------- Historical Signals
    # Hidden in production — populated automatically from imported account data once
    # the Meta Marketing API / historical import is connected (see flag above).
    if HISTORICAL_SIGNALS_UI_ENABLED:
        with tabs[5]:
            st.markdown("**Historical performance signals — optional.**")
            st.caption("These come from your account's real delivery history. Tick a signal only if you "
                       "have the real number. Anything you leave unticked stays **Not Available** — the "
                       "app never fabricates account history, and the model predicts from your creative, "
                       "copy, offer and campaign structure instead.")
            cols = st.columns(3)
            for idx, feat in enumerate(_HIST_TAB_SIGNALS):
                meta = NUMERIC_FEATURES[feat]
                unit = meta.get("unit", "")
                lbl = label(feat) + (f" ({unit})" if unit and unit != "/100" else "")
                with cols[idx % 3]:
                    on = st.checkbox(f"I have {label(feat)}", key=f"has_{feat}", help=tooltip(feat))
                    val = st.number_input(lbl, float(meta["min"]), float(meta["max"]),
                                          float(meta["default"]), float(meta["step"]),
                                          key=f"val_{feat}", disabled=not on,
                                          label_visibility="collapsed")
                    if on:
                        provided_signals[feat] = float(val)
            if provided_signals:
                st.success(f"✅ {len(provided_signals)} historical signal(s) provided — these will be used "
                           "as real metrics.")
            else:
                st.info("ℹ️ No historical data provided. Every historical metric will display as "
                        "**Not Available**, with the reason shown.")

    # ------------------------------------------------------------ assemble form
    campaign_name = (campaign_name or "").strip() or "Untitled Campaign"
    creative_type = "Video" if up_video is not None else \
                    ("Carousel" if is_carousel else "Image")
    image_bytes = up_image.getvalue() if up_image is not None else None

    return {
        # Campaign identity
        "campaign_name": campaign_name,
        # Copy & creative
        "headline": headline, "primary_text": primary_text, "cta": cta,
        "creative_type": creative_type, "image_bytes": image_bytes,
        "video_length": video_length,
        # Model-relevant campaign fields
        "campaign_objective": _OBJECTIVE_MAP[objective_disp],
        "product_category": category, "country": country, "placement": primary_placement,
        "gender": gender, "age_range": age_band_for(min_age, max_age),
        "audience_type": _AUDIENCE_MAP[audience_disp],
        "daily_budget": float(daily_budget), "campaign_duration": float(duration),
        "product_price": float(price), "discount_pct": float(discount),
        "provided_signals": provided_signals,
        # Display-only Meta Ads Manager context (used in summary / PDF, never fabricated)
        "meta_setup": {
            "objective_display": objective_disp, "buying_type": buying_type, "cbo": cbo,
            "budget_mode": budget_mode, "lifetime_budget": lifetime_budget,
            "state_region": state_region, "city": city, "language": language,
            "min_age": int(min_age), "max_age": int(max_age),
            "audience_display": audience_disp, "lookalike_pct": lookalike_pct,
            "interests": interests, "behaviors": behaviors, "detailed": detailed, "exclude": exclude,
            "household_income": household_income,
            "placement_mode": placement_mode, "platforms": platforms,
            "placements": selected_placements,
            "description": description, "display_link": display_link,
            "destination_url": destination_url, "brand_name": brand_name,
            "has_logo": up_logo is not None,
            "currency": currency_disp, "currency_symbol": _CURRENCIES[currency_disp],
            "offer_type": offer_type, "stock": stock, "shipping": shipping,
            "return_policy": return_policy, "warranty": warranty,
            "has_video": up_video is not None, "is_carousel": is_carousel,
        },
    }


def page_predict():
    header("Campaign Pre-Launch Analyzer",
           "Set up your campaign like Meta Ads Manager, then predict, de-risk and optimise it before you spend.")
    predictor = require_model()
    if predictor is None:
        return

    st.markdown(section_title("1 · Campaign Setup", "🧩",
                              "Configure the campaign, audience, placements, creative and offer"),
                unsafe_allow_html=True)
    form = _campaign_setup_form()

    st.write("")
    analyze = st.button("🚀 Analyze Campaign", type="primary", use_container_width=True)

    if analyze:
        steps = [
            "Analyzing creative image…", "Analyzing ad copy…",
            "Checking Meta policy compliance…", "Predicting success probability…",
            "Assessing launch readiness & risk…", "Generating recommendations…",
            "Selecting best audience…", "Writing executive summary…",
        ]
        with st.status("Running AI analysis…", expanded=True) as status:
            for s in steps:
                st.write(f"• {s}")
            analysis = run_full_analysis(predictor, form, form["image_bytes"])
            status.update(label="✅ Analysis complete", state="complete", expanded=False)

        analysis["_version"] = st.session_state.get("analysis_counter", 0) + 1
        st.session_state.analysis_counter = analysis["_version"]
        st.session_state.analysis = analysis
        # Log to history
        st.session_state.history.insert(0, {
            "timestamp": analysis["timestamp"],
            "campaign_name": analysis.get("campaign_name", "Untitled Campaign"),
            "overall_score": round(analysis["overall_score"], 1),
            "success_score": analysis["result"]["success_score"],
            "risk_level": analysis["risk"]["level"],
            "policy_status": analysis["policy"]["status"],
            "launch_state": analysis["launch"]["label"],
            "objective": form["campaign_objective"], "category": form["product_category"],
            "country": form["country"], "creative_type": form["creative_type"],
        })
        save_history()

    if st.session_state.analysis is not None:
        render_analysis(st.session_state.analysis, predictor)
    else:
        st.info("Configure your campaign above and click **Analyze Campaign** to get a full "
                "pre-launch AI report.")


def page_dashboard():
    header("Dashboard", "Your ad portfolio at a glance — model health and performance benchmarks.")
    predictor = require_model()
    if predictor is None or not data_available():
        if not data_available():
            st.info("Dataset not found — train the model to generate it (⚙️ Model in the sidebar).")
        return

    df = load_dataset(_mtime(DATA_PATH))
    m = predictor.metrics

    cards_row([
        metric_card("Campaigns", fmt_number(len(df)), "Benchmark set", "📦", COLORS["primary"]),
        metric_card("Success Rate", fmt_pct(df[TARGET].mean() * 100, 1), "Historical winners", "🏆", COLORS["success"]),
        metric_card("Avg ROAS", f"{df['historical_roas'].mean():.2f}x", "Return on ad spend", "💰", COLORS["accent"]),
        metric_card("Avg CTR", fmt_pct(df['historical_ctr'].mean(), 2), "Click-through", "🖱️", COLORS["warning"]),
        metric_card("Model Accuracy", fmt_pct(m['accuracy'] * 100, 1), f"AUC {m['roc_auc']:.2f}", "🤖", COLORS["primary_2"]),
    ])

    st.write("")
    st.markdown(section_title("Performance Overview", "📊"), unsafe_allow_html=True)
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        counts = df[TARGET].map({1: "Success", 0: "Underperform"}).value_counts()
        fig = px.pie(values=counts.values, names=counts.index, hole=0.62, color=counts.index,
                     color_discrete_map={"Success": COLORS["success"], "Underperform": COLORS["danger"]},
                     title="Success vs Underperformance")
        st.plotly_chart(plotly_dark_layout(fig, 330), use_container_width=True, config={"displayModeBar": False})
    with r1c2:
        fig = px.histogram(df, x="historical_roas", nbins=40, title="ROAS Distribution",
                           color_discrete_sequence=[COLORS["primary"]])
        st.plotly_chart(plotly_dark_layout(fig, 330), use_container_width=True, config={"displayModeBar": False})
    with r1c3:
        fig = px.histogram(df, x="historical_ctr", nbins=40, title="CTR Distribution",
                           color_discrete_sequence=[COLORS["accent"]])
        st.plotly_chart(plotly_dark_layout(fig, 330), use_container_width=True, config={"displayModeBar": False})

    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        cat_perf = (df.groupby("product_category")[TARGET].mean().mul(100)
                    .sort_values().reset_index())
        fig = px.bar(cat_perf, x=TARGET, y="product_category", orientation="h",
                     title="Success % by Category", color=TARGET, color_continuous_scale="Teal")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(plotly_dark_layout(fig, 350), use_container_width=True, config={"displayModeBar": False})
    with r2c2:
        fig = px.histogram(df, x="daily_budget", nbins=40, title="Budget Distribution",
                           color_discrete_sequence=[COLORS["primary_2"]])
        st.plotly_chart(plotly_dark_layout(fig, 350), use_container_width=True, config={"displayModeBar": False})
    with r2c3:
        country = df["country"].value_counts().reset_index()
        country.columns = ["country", "count"]
        fig = px.bar(country, x="count", y="country", orientation="h", title="Campaigns by Country",
                     color="count", color_continuous_scale="Blues")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(plotly_dark_layout(fig, 350), use_container_width=True, config={"displayModeBar": False})

    # ---- LEARNING PROGRESS (continuous learning from real campaigns) ----
    _render_learning_progress(predictor)

    if st.session_state.history:
        st.write("")
        st.markdown(section_title("Recent Analyses", "🗂️"), unsafe_allow_html=True)
        hdf = pd.DataFrame(st.session_state.history).head(8)
        st.dataframe(hdf, use_container_width=True, hide_index=True)


def _render_learning_progress(predictor: Predictor):
    stats = learning_stats(predictor)
    st.write("")
    st.markdown(section_title(
        "Learning Progress", "🔄",
        "How the AI is improving as it learns from real campaign results"),
        unsafe_allow_html=True)

    acc = stats["prediction_accuracy"]
    acc_txt = f"{acc:.0f}%" if acc is not None else "—"
    acc_color = (COLORS["success"] if (acc or 0) >= 80 else
                 COLORS["warning"] if (acc or 0) >= 60 else COLORS["danger"]) if acc is not None else COLORS["muted"]
    err_txt = f"{stats['avg_error']:.0f}%" if stats["avg_error"] is not None else "—"
    last_train = stats["last_training_date"] or "Not retrained yet"

    cards_row([
        metric_card("Campaigns Learned", fmt_number(stats["total_learned"]),
                    "Real results submitted", "🧠", COLORS["primary"],
                    tooltip="Total real campaigns the AI has learned from."),
        metric_card("Prediction Accuracy", acc_txt, "Prediction vs reality", "🎯", acc_color,
                    tooltip="Average accuracy of past predictions against actual results. Higher is better."),
        metric_card("Avg Prediction Error", err_txt, "Average miss", "📉", COLORS["muted"],
                    tooltip="Average gap between prediction and reality. Lower is better."),
        metric_card("Model Version", stats["model_version"], f"{last_train}", "🏷️", COLORS["primary_2"],
                    tooltip="Current model version and when it was last retrained."),
        metric_card("Dataset Size", fmt_number(stats["training_corpus"]),
                    f"{fmt_number(stats['total_learned'])} real + benchmark", "📚", COLORS["accent"],
                    tooltip="Total training corpus: real learned campaigns plus the benchmark dataset."),
    ])

    if stats["total_learned"] == 0:
        st.info("No real campaign results yet. Launch a campaign on Meta, then open **Predict Ad → "
                "Continuous Learning — Real Campaign Results** and enter the actual numbers. "
                "Each completed campaign teaches the AI and will appear here.")
        return

    lc1, lc2 = st.columns([1.4, 1])
    with lc1:
        st.markdown("###### 📈 Prediction Accuracy Trend")
        trend = stats["accuracy_trend"]
        if len(trend) >= 2:
            tdf = pd.DataFrame(trend)
            fig = px.line(tdf, x="n", y="accuracy", markers=True,
                          labels={"n": "Campaigns learned", "accuracy": "Accuracy %"})
            fig.update_traces(line_color=COLORS["accent"])
            fig.update_yaxes(range=[0, 100])
            st.plotly_chart(plotly_dark_layout(fig, 300), use_container_width=True,
                            config={"displayModeBar": False})
        else:
            st.caption("The accuracy trend appears once at least two campaigns have been learned.")
    with lc2:
        st.markdown("###### 🗒️ Recent Learning Samples")
        if stats["recent_samples"]:
            rdf = pd.DataFrame(stats["recent_samples"])
            rename = {"recorded_at": "When", "product_category": "Category",
                      "pred_success_prob": "Predicted %", "outcome_success": "Success",
                      "overall_accuracy": "Accuracy %"}
            rdf = rdf.rename(columns={k: v for k, v in rename.items() if k in rdf.columns})
            if "Success" in rdf.columns:
                rdf["Success"] = rdf["Success"].map({1: "✓", 0: "✗", 1.0: "✓", 0.0: "✗"})
            st.dataframe(rdf, use_container_width=True, hide_index=True, height=280)

    # Retrain readiness / control (periodic, not per-campaign).
    new = stats["new_since_training"]
    thr = stats["retrain_threshold"]
    if stats["ready_to_retrain"]:
        st.markdown(
            f"<div style='margin-top:8px;padding:10px 14px;border-radius:12px;"
            f"background:rgba(49,196,141,0.10);border:1px solid rgba(49,196,141,0.35);"
            f"color:{COLORS['text']};font-size:0.88rem;'>✅ <b>{new}</b> new campaigns collected "
            f"(threshold {thr}). The model is ready for its next scheduled retraining.</div>",
            unsafe_allow_html=True)
    else:
        pct = min(100, int(new / max(thr, 1) * 100))
        st.markdown(
            f"<div style='margin-top:8px;padding:10px 14px;border-radius:12px;"
            f"background:{COLORS['surface_2']};border:1px solid {COLORS['border']};"
            f"color:{COLORS['muted']};font-size:0.86rem;'>📥 Collecting campaigns for the next "
            f"retraining cycle — <b style='color:{COLORS['text']}'>{new}/{thr}</b> ({pct}%). "
            f"The AI retrains periodically once enough new real campaigns are gathered.</div>",
            unsafe_allow_html=True)


def page_analytics():
    header("Analytics", "How the prediction engine performs and what drives ad success.")
    predictor = require_model()
    if predictor is None or not data_available():
        return
    m = predictor.metrics
    sdf = scored_dataset(_mtime(MODEL_PATH), _mtime(DATA_PATH))

    cards_row([
        metric_card("Accuracy", fmt_pct(m['accuracy'] * 100, 1), "Test set", "🎯", COLORS["primary"]),
        metric_card("Precision", fmt_pct(m['precision'] * 100, 1), "Prediction purity", "✅", COLORS["accent"]),
        metric_card("Recall", fmt_pct(m['recall'] * 100, 1), "Winners caught", "🔍", COLORS["success"]),
        metric_card("F1 Score", f"{m['f1']:.3f}", "Balanced quality", "⚖️", COLORS["primary_2"]),
        metric_card("ROC AUC", f"{m['roc_auc']:.3f}", f"CV {m['cv_auc_mean']:.2f}", "📈", COLORS["warning"]),
    ])

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(section_title("What Drives Ad Success", "🔑"), unsafe_allow_html=True)
        fi = predictor.feature_importance.head(14)[::-1]
        fig = px.bar(fi, x="importance", y="label", orientation="h",
                     color="importance", color_continuous_scale="Blues")
        fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="")
        st.plotly_chart(plotly_dark_layout(fig, 460), use_container_width=True, config={"displayModeBar": False})
    with c2:
        st.markdown(section_title("Model Reliability", "📈"), unsafe_allow_html=True)
        roc = predictor.roc_curve
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines",
                                 name=f"AUC = {m['roc_auc']:.3f}", line=dict(color=COLORS["primary"], width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                 line=dict(color=COLORS["muted"], dash="dash"), showlegend=False))
        fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(plotly_dark_layout(fig, 460), use_container_width=True, config={"displayModeBar": False})

    c3, c4 = st.columns(2)
    with c3:
        st.markdown(section_title("Prediction Accuracy Map", "🎛️"), unsafe_allow_html=True)
        cm = np.array(predictor.confusion_matrix)
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                        x=["Pred: Underperform", "Pred: Success"],
                        y=["True: Underperform", "True: Success"])
        fig.update_layout(coloraxis_showscale=False, title="Confusion Matrix")
        st.plotly_chart(plotly_dark_layout(fig, 420), use_container_width=True, config={"displayModeBar": False})
    with c4:
        st.markdown(section_title("Confidence Distribution", "📊"), unsafe_allow_html=True)
        fig = px.histogram(sdf, x="predicted_proba", nbins=40,
                           color=sdf[TARGET].map({1: "Success", 0: "Underperform"}), barmode="overlay",
                           color_discrete_map={"Success": COLORS["success"], "Underperform": COLORS["danger"]})
        fig.update_layout(legend_title_text="", title="Predicted probabilities", xaxis_title="Success probability")
        st.plotly_chart(plotly_dark_layout(fig, 420), use_container_width=True, config={"displayModeBar": False})

    st.markdown(section_title("Success Drivers in the Data", "🔬"), unsafe_allow_html=True)
    outcome = sdf[TARGET].map({1: "Success", 0: "Underperform"})
    cmap = {"Success": COLORS["success"], "Underperform": COLORS["danger"]}
    d1, d2, d3 = st.columns(3)
    for col, metric, title in [(d1, "daily_budget", "Budget vs Success"),
                               (d2, "historical_ctr", "CTR vs Success"),
                               (d3, "historical_roas", "ROAS vs Success")]:
        with col:
            fig = px.box(sdf, x=outcome, y=metric, color=outcome, title=title, color_discrete_map=cmap)
            fig.update_layout(showlegend=False, xaxis_title="")
            st.plotly_chart(plotly_dark_layout(fig, 320), use_container_width=True, config={"displayModeBar": False})

    st.caption(f"Model trained {predictor.trained_at} · {m.get('n_train', 0):,} training campaigns.")


# ===========================================================================
# SIDEBAR + ROUTER
# ===========================================================================
PAGES = {
    "🚀 Predict Ad": page_predict,
    "🏠 Dashboard": page_dashboard,
    "📈 Analytics": page_analytics,
}


def sidebar_model_controls():
    with st.sidebar.expander("⚙️ Model", expanded=not model_available()):
        if model_available():
            m = load_predictor(_mtime(MODEL_PATH)).metrics
            st.caption(f"🟢 Ready · AUC {m['roc_auc']:.3f} · trained {load_predictor(_mtime(MODEL_PATH)).trained_at}")
        else:
            st.caption("🔴 No model trained yet.")
        n_rows = st.number_input("Training rows", 2000, 50000, 10000, 1000, key="train_rows")
        if st.button("Train / retrain model", use_container_width=True):
            import train as train_module
            with st.spinner("Training model — this takes about a minute…"):
                train_module.train(n_rows=int(n_rows))
            load_predictor.clear()
            load_dataset.clear()
            scored_dataset.clear()
            st.success("✅ Model trained.")
            st.rerun()


def sidebar():
    with st.sidebar:
        st.markdown(
            f"""<div style="padding:6px 4px 14px 4px;">
            <div style="font-size:1.35rem;font-weight:800;
                background:linear-gradient(90deg,{COLORS['primary']},{COLORS['accent']});
                -webkit-background-clip:text;-webkit-text-fill-color:transparent;">🚀 Meta Ads AI</div>
            <div style="color:{COLORS['muted']};font-size:0.8rem;">AI Marketing Assistant</div>
            </div>""",
            unsafe_allow_html=True)
        choice = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
        st.markdown("---")
    sidebar_model_controls()
    with st.sidebar:
        st.markdown("---")
        st.caption("Predict • De-risk • Optimise\nYour ads, before you spend.")
    return choice


def main():
    choice = sidebar()
    PAGES[choice]()


if __name__ == "__main__":
    main()
