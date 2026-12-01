"""
pdf_report.py
-------------
Enterprise-grade PDF export for the AI Ad Analyzer.

Design: a professionally designed *light* business report (white pages, dark
high-contrast text) with the dashboard's card language translated into
PDF-safe colours. Charts are rendered light-themed to match. All text colours
are chosen for strong contrast against their background — never light text on a
light page, never transparency.

Palette rules:
    - White page background      -> dark ink text (#111827 / #374151)
    - Coloured brand band / dark  -> white text (#F9FAFB)
    - Light cards (#F9FAFB)       -> dark labels/values, coloured accents
    - Coloured value text uses dark, high-contrast shades (e.g. emerald-700)

Built on fpdf2 (layout) + matplotlib (charts).
"""

from __future__ import annotations

import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fpdf import FPDF

from feature_engineering import (
    KEY_HISTORICAL_SIGNALS,
    NUMERIC_FEATURES,
    historical_reason,
    label as feat_label,
)


# ---------------------------------------------------------------------------
# PDF-safe light business palette (RGB tuples)
# ---------------------------------------------------------------------------
PAGE_BG = (255, 255, 255)        # white page
INK = (17, 24, 39)               # #111827 near-black (primary headings)
INK2 = (31, 41, 55)              # #1F2937
BODY = (55, 65, 81)              # #374151 body text
SECOND = (107, 114, 128)         # #6B7280 secondary text
LABELC = (75, 85, 99)            # #4B5563 card labels (stronger than secondary)
CARD = (249, 250, 251)           # #F9FAFB card background
BORDERC = (229, 231, 235)        # #E5E7EB borders
BAND = (30, 41, 82)              # deep navy brand band
WHITE = (249, 250, 251)          # #F9FAFB text on dark

HEADING = (30, 58, 138)          # #1E3A8A dark blue headings
BRAND = (37, 99, 235)            # #2563EB blue accent

# Dark, high-contrast text colours (for coloured values on light cards)
GREEN_T = (4, 120, 87)           # #047857 emerald-700
AMBER_T = (180, 83, 9)           # #B45309 amber-700
RED_T = (185, 28, 28)            # #B91C1C red-700
BLUE_T = (37, 99, 235)           # #2563EB
TEAL_T = (14, 116, 144)          # #0E7490

# Brighter fills for thin accent bars / badges (not used as small text on light)
GREEN_F = (16, 185, 129)
AMBER_F = (245, 158, 11)
RED_F = (239, 68, 68)
BLUE_F = (79, 107, 246)
TEAL_F = (8, 145, 178)

_SEV_T = {"high": RED_T, "medium": AMBER_T, "low": GREEN_T}
_STATUS_T = {"Pass": GREEN_T, "Review": AMBER_T, "Fail": RED_T}
_RISK_T = {"Low": GREEN_T, "Medium": AMBER_T, "High": RED_T}
_LAUNCH_T = {"READY": GREEN_T, "RECOMMENDATIONS": AMBER_T, "NOT_READY": RED_T}
_LAUNCH_F = {"READY": GREEN_F, "RECOMMENDATIONS": AMBER_F, "NOT_READY": RED_F}
_LAUNCH_SHORT = {"READY": "Ready to launch", "RECOMMENDATIONS": "Ready with recommendations",
                 "NOT_READY": "Not ready for submission"}


def _score_t(v: float):
    return GREEN_T if v >= 66 else AMBER_T if v >= 40 else RED_T


def _hx(rgb) -> str:
    return "#%02x%02x%02x" % tuple(rgb)


_TRANSLITERATE = {
    "—": "-", "–": "-", "‒": "-", "−": "-",
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "…": "...", "•": "-", " ": " ", "€": "EUR",
    "→": "->", "▲": "^", "▼": "v",
}


def _latin(text) -> str:
    s = str(text if text is not None else "")
    for k, v in _TRANSLITERATE.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


# ---------------------------------------------------------------------------
# Matplotlib charts -> PNG bytes (LIGHT theme to match the report)
# ---------------------------------------------------------------------------
def _fig_bytes(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def shap_chart(explanation: dict) -> io.BytesIO:
    pos = explanation["top_positive"][:5]
    neg = explanation["top_negative"][:5]
    recs = list(reversed(neg)) + list(reversed(pos))
    labels = [r["label"] for r in recs]
    vals = [r["shap"] for r in recs]
    colors = [_hx(GREEN_F) if v >= 0 else _hx(RED_F) for v in vals]

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.barh(range(len(vals)), vals, color=colors)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, color=_hx(BODY), fontsize=9)
    ax.axvline(0, color=_hx(SECOND), lw=0.8)
    ax.set_xlabel("SHAP contribution (impact on success)", color=_hx(SECOND), fontsize=9)
    ax.tick_params(colors=_hx(SECOND))
    for s in ax.spines.values():
        s.set_color(_hx(BORDERC))
    ax.set_title("What's Driving This Prediction", color=_hx(INK), fontsize=12,
                 fontweight="bold", loc="left")
    return _fig_bytes(fig)


def before_after_chart(comparison: list[dict]) -> io.BytesIO:
    rows = [c for c in comparison if not c.get("is_risk")]
    labels = [c["metric"] for c in rows]
    before = [c["before"] for c in rows]
    after = [c["after"] for c in rows]
    y = range(len(labels))

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    h = 0.38
    ax.barh([i + h / 2 for i in y], before, height=h, color=_hx((156, 163, 175)), label="Before")
    ax.barh([i - h / 2 for i in y], after, height=h, color=_hx(GREEN_F), label="After")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, color=_hx(BODY), fontsize=9)
    ax.set_xlim(0, 100)
    ax.tick_params(colors=_hx(SECOND))
    for s in ax.spines.values():
        s.set_color(_hx(BORDERC))
    ax.legend(facecolor="white", edgecolor=_hx(BORDERC), labelcolor=_hx(BODY), fontsize=9)
    ax.set_title("Before vs After", color=_hx(INK), fontsize=12, fontweight="bold", loc="left")
    return _fig_bytes(fig)


# ---------------------------------------------------------------------------
# PDF document
# ---------------------------------------------------------------------------
class Report(FPDF):
    def __init__(self, model_info: dict):
        super().__init__()
        self.model_info = model_info
        self.set_auto_page_break(auto=True, margin=20)
        self.set_margins(16, 16, 16)

    def footer(self):
        if self.page_no() == 1:
            return
        self.set_y(-14)
        # thin separator line
        self.set_draw_color(*BORDERC)
        self.set_line_width(0.2)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(1.5)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*SECOND)
        mi = self.model_info
        left = _latin(f"Generated by AI Ad Analyzer  |  Model {mi.get('version','')}  |  {mi.get('timestamp','')}")
        self.cell(0, 6, left, align="L")
        self.cell(0, 6, _latin(f"Page {self.page_no()}"), align="R")

    # -- primitives --------------------------------------------------------
    def _rrect(self, x, y, w, h, r=3.0, style="F"):
        try:
            self.rect(x, y, w, h, style=style, round_corners=True, corner_radius=r)
        except TypeError:
            self.rect(x, y, w, h, style=style)

    def fill(self, rgb):
        self.set_fill_color(*rgb)

    def txt(self, rgb):
        self.set_text_color(*rgb)

    def _card_box(self, x, y, w, h):
        """Draw a light card with a subtle border."""
        self.set_draw_color(*BORDERC)
        self.set_line_width(0.2)
        self.fill(CARD)
        self._rrect(x, y, w, h, style="DF")

    def line_x(self, text, h=6, size=10, style="", color=BODY):
        self.set_font("Helvetica", style, size)
        self.txt(color)
        self.set_x(self.l_margin)
        self.multi_cell(self.epw, h, _latin(text))

    def section(self, title):
        if self.get_y() > self.h - 40:
            self.add_page()
        self.ln(3)
        y = self.get_y()
        self.fill(BRAND)
        self._rrect(self.l_margin, y + 1.5, 3, 7, r=1)
        self.set_xy(self.l_margin + 6, y)
        self.set_font("Helvetica", "B", 14)
        self.txt(HEADING)
        self.cell(0, 9, _latin(title), ln=1)
        # underline rule
        self.set_draw_color(*BORDERC)
        self.set_line_width(0.3)
        self.line(self.l_margin, self.get_y() + 0.5, self.w - self.r_margin, self.get_y() + 0.5)
        self.ln(3)

    def cards(self, items, per_row=4, ch=25):
        """items: list of (label, value, value_rgb, sub)."""
        gap = 4
        cw = (self.epw - gap * (per_row - 1)) / per_row
        x0 = self.l_margin
        i = 0
        while i < len(items):
            row = items[i:i + per_row]
            if self.get_y() > self.h - (ch + 20):
                self.add_page()
            y = self.get_y()
            for j, (labelt, value, accent, sub) in enumerate(row):
                x = x0 + j * (cw + gap)
                self._card_box(x, y, cw, ch)
                # accent bar
                self.fill(accent)
                self._rrect(x, y, cw, 2.2, r=1)
                # label
                self.set_xy(x + 4, y + 5)
                self.set_font("Helvetica", "B", 7.5)
                self.txt(LABELC)
                self.cell(cw - 8, 4, _latin(labelt.upper()))
                # value
                self.set_xy(x + 4, y + 10.5)
                self.set_font("Helvetica", "B", 15)
                self.txt(accent)
                self.cell(cw - 8, 7, _latin(value))
                # sub
                if sub:
                    self.set_xy(x + 4, y + 18.5)
                    self.set_font("Helvetica", "", 7)
                    self.txt(SECOND)
                    self.cell(cw - 8, 4, _latin(sub))
            self.set_y(y + ch + gap)
            i += per_row

    def kv(self, pairs, label_w=52):
        for k, v in pairs:
            if self.get_y() > self.h - 24:
                self.add_page()
            self.set_font("Helvetica", "B", 9.5)
            self.txt(INK2)
            self.set_x(self.l_margin)
            self.cell(label_w, 6, _latin(k))
            self.set_font("Helvetica", "", 9.5)
            self.txt(BODY)
            self.multi_cell(self.epw - label_w, 6, _latin(v))
            self.ln(0.5)

    def bullets(self, items, color=BODY):
        self.set_font("Helvetica", "", 9.5)
        for it in items:
            if self.get_y() > self.h - 22:
                self.add_page()
            self.txt(BRAND)
            self.set_font("Helvetica", "B", 9.5)
            self.set_x(self.l_margin)
            self.cell(5, 5.6, _latin("-"))
            self.set_font("Helvetica", "", 9.5)
            self.txt(color)
            self.multi_cell(self.epw - 5, 5.6, _latin(it))
        self.ln(1)

    def issue_block(self, category, severity, message, fix, fix_label="Fix"):
        if self.get_y() > self.h - 42:
            self.add_page()
        col = _SEV_T.get(severity, SECOND)
        y = self.get_y()
        self.set_font("Helvetica", "", 8.8)
        lines = 2 + (len(message) + len(fix)) // 88
        bh = 9 + lines * 5
        self._card_box(self.l_margin, y, self.epw, bh)
        self.fill(col)
        self._rrect(self.l_margin, y, 2.2, bh, r=1)
        self.set_xy(self.l_margin + 6, y + 3)
        self.set_font("Helvetica", "B", 10)
        self.txt(INK)
        self.cell(self.epw - 40, 5, _latin(category))
        # severity tag (coloured text, right aligned)
        self.set_font("Helvetica", "B", 8)
        self.txt(col)
        self.cell(0, 5, _latin(severity.upper()), align="R", ln=1)
        self.set_x(self.l_margin + 6)
        self.set_font("Helvetica", "", 8.8)
        self.txt(BODY)
        self.multi_cell(self.epw - 10, 4.7, _latin(message))
        self.set_x(self.l_margin + 6)
        self.set_font("Helvetica", "B", 8.8)
        self.txt(INK2)
        self.multi_cell(self.epw - 10, 4.7, _latin(f"{fix_label}: {fix}"))
        self.set_y(y + bh + 3)

    def chart(self, buf, w=None):
        w = w or self.epw
        if self.get_y() > self.h - 70:
            self.add_page()
        x = self.l_margin + (self.epw - w) / 2
        self.image(buf, x=x, y=self.get_y(), w=w)
        self.set_y(self.get_y() + w * 0.58 + 4)


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------
def build_report(a: dict, model_info: dict) -> bytes:
    pdf = Report(model_info)

    result = a["result"]
    policy = a["policy"]
    copy = a["copy"]
    aud = a["audience"]
    form = a["form"]
    img = a["image"]
    inp = a["inputs"]
    overall = a["overall_score"]
    risk = a["risk"]
    launch = a["launch"]
    provided = a.get("provided", set())
    prob_meta = a.get("prob_meta", {"label": "Success Probability", "source": "ML model (CatBoost)"})

    # ============================= COVER ==================================
    pdf.add_page()
    # brand band
    pdf.fill(BAND)
    pdf.rect(0, 0, 210, 52, "F")
    pdf.set_xy(16, 15)
    pdf.set_font("Helvetica", "B", 28)
    pdf.txt(WHITE)
    pdf.cell(0, 13, _latin("AI Ad Analysis Report"), ln=1)
    pdf.set_x(16)
    pdf.set_font("Helvetica", "", 12)
    pdf.txt((200, 210, 230))
    pdf.cell(0, 8, _latin("A pre-launch audit of your Meta advertisement"), ln=1)

    campaign_name = str(a.get("campaign_name", "") or "").strip()

    pdf.set_xy(16, 60)
    if campaign_name:
        pdf.set_font("Helvetica", "B", 13)
        pdf.txt(INK)
        pdf.cell(0, 8, _latin(f"Campaign:  {campaign_name}"), ln=1)
        pdf.set_x(16)
    pdf.set_font("Helvetica", "", 10)
    pdf.txt(SECOND)
    pdf.cell(0, 7, _latin(f"Date:  {model_info.get('timestamp','')}"), ln=1)
    pdf.set_x(16)
    pdf.cell(0, 7, _latin("Generated by AI Ad Analyzer"), ln=1)

    # Big score card (accent bar reflects launch readiness, not just the score)
    y0 = 84
    pdf._card_box(16, y0, 178, 74)
    pdf.fill(_LAUNCH_F[launch["state"]])
    pdf._rrect(16, y0, 178, 3, r=1)
    pdf.set_xy(26, y0 + 14)
    pdf.set_font("Helvetica", "B", 52)
    pdf.txt(_score_t(overall))
    pdf.cell(72, 24, _latin(f"{overall:.0f}"))
    pdf.set_xy(26, y0 + 44)
    pdf.set_font("Helvetica", "B", 10)
    pdf.txt(LABELC)
    pdf.cell(72, 6, _latin("OVERALL AD SCORE / 100"))
    pdf.set_xy(26, y0 + 52)
    pdf.set_font("Helvetica", "B", 12)
    pdf.txt(_LAUNCH_T[launch["state"]])
    pdf.cell(72, 7, _latin(_LAUNCH_SHORT[launch["state"]]))

    pdf.set_xy(112, y0 + 12)
    for lbl, val, col in [("Launch Status", _LAUNCH_SHORT[launch["state"]], _LAUNCH_T[launch["state"]]),
                          ("Success Probability", f"{result['success_score']:.0f}%", BLUE_T),
                          ("Risk Level", risk["level"], _RISK_T[risk["level"]]),
                          ("Meta Compliance", f"{policy['score']}/100 ({policy['status']})", _STATUS_T[policy['status']]),
                          ("Copy Score", f"{copy['overall_score']:.0f}/100", _score_t(copy['overall_score']))]:
        pdf.set_x(112)
        pdf.set_font("Helvetica", "", 9.5)
        pdf.txt(SECOND)
        pdf.cell(46, 8, _latin(lbl))
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.txt(col)
        pdf.cell(0, 8, _latin(val), ln=1)

    # ======================= EXECUTIVE SUMMARY ============================
    pdf.add_page()

    # Launch-status banner (Meta policy overrides everything)
    lt = _LAUNCH_T[launch["state"]]
    yb = pdf.get_y()
    if launch["state"] == "NOT_READY":
        reasons = launch.get("blocking_reasons", [])
    elif launch["state"] == "RECOMMENDATIONS":
        reasons = launch.get("recommendations", [])
    else:
        reasons = []
    bh = 20 + (min(len(reasons), 4) * 5 if reasons else 0)
    pdf._card_box(pdf.l_margin, yb, pdf.epw, bh)
    pdf.fill(lt)
    pdf._rrect(pdf.l_margin, yb, 3, bh, r=1)
    pdf.set_xy(pdf.l_margin + 7, yb + 4)
    pdf.set_font("Helvetica", "B", 14)
    pdf.txt(lt)
    prefix = "" if launch["state"] == "READY" else "! "
    pdf.cell(0, 7, _latin(prefix + launch["label"]), ln=1)
    pdf.set_x(pdf.l_margin + 7)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.txt(BODY)
    pdf.multi_cell(pdf.epw - 12, 5, _latin(launch["summary"]))
    if reasons:
        pdf.set_x(pdf.l_margin + 7)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.txt(lt)
        pdf.cell(0, 5, _latin("Blocking issues" if launch["state"] == "NOT_READY"
                              else "Recommended before publishing"), ln=1)
        pdf.set_font("Helvetica", "", 8.8)
        pdf.txt(BODY)
        for r in reasons[:4]:
            pdf.set_x(pdf.l_margin + 9)
            pdf.multi_cell(pdf.epw - 14, 4.6, _latin("- " + r))
    pdf.set_y(yb + bh + 4)

    pdf.section("Executive Summary")
    pdf.cards([
        ("Overall Score", f"{overall:.0f}/100", _score_t(overall), "Composite"),
        ("Success Probability", f"{result['success_score']:.0f}%", BLUE_T, "Model forecast"),
        ("Risk", risk["level"], _RISK_T[risk["level"]], "Blended"),
        ("Compliance", f"{policy['score']}", _STATUS_T[policy["status"]], policy["status"]),
    ])
    pdf.ln(1)
    pdf.set_font("Helvetica", "B", 10)
    pdf.txt(INK2)
    pdf.set_x(pdf.l_margin)
    pdf.cell(0, 6, _latin("Target Audience"), ln=1)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.txt(BODY)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, 5.6, _latin(
        f"{aud['gender'].split(' (')[0]}, age {aud.get('age_range_str', aud['primary_age'])}, "
        f"{aud['audience_type']} - {aud['intent']}"))
    pdf.ln(2)
    pdf.line_x(a["exec_summary"].replace("**", ""), h=5.8, size=10, color=BODY)

    # ========================= SCORE BREAKDOWN ===========================
    breakdown = a.get("score_breakdown")
    if breakdown:
        pdf.section("Score Breakdown")
        pdf.line_x(f"Overall Ad Score {overall:.0f}/100 = the sum of each component's contribution "
                   f"(score x weight). Unavailable components are excluded and their weight is "
                   f"redistributed - no value is fabricated.", h=5.2, size=9, color=SECOND)
        pdf.ln(1)
        # header
        pdf.set_font("Helvetica", "B", 8)
        pdf.txt(LABELC)
        pdf.set_x(pdf.l_margin)
        pdf.cell(66, 6, _latin("COMPONENT"))
        pdf.cell(30, 6, _latin("SCORE"))
        pdf.cell(34, 6, _latin("WEIGHT"))
        pdf.cell(30, 6, _latin("CONTRIBUTION"))
        pdf.cell(0, 6, _latin("SOURCE"), ln=1)
        for c in breakdown:
            if pdf.get_y() > pdf.h - 24:
                pdf.add_page()
            avail = c["available"]
            col = _score_t(c["score"]) if avail else SECOND
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 9)
            pdf.txt(INK2)
            pdf.cell(66, 6, _latin(c["name"]))
            pdf.set_font("Helvetica", "B", 9)
            pdf.txt(col)
            pdf.cell(30, 6, _latin(f"{c['score']:.0f}/100" if avail else "Not Available"))
            pdf.set_font("Helvetica", "", 9)
            pdf.txt(BODY)
            wtxt = f"{c['weight']*100:.0f}%" + (f" -> {c['norm_weight']*100:.0f}%"
                                                if avail and abs(c['norm_weight'] - c['weight']) > 0.005 else "")
            pdf.cell(34, 6, _latin(wtxt if avail else f"{c['weight']*100:.0f}% -> 0%"))
            pdf.set_font("Helvetica", "B", 9)
            pdf.txt(col)
            pdf.cell(30, 6, _latin(f"{c['contribution']:.1f} pts"))
            pdf.set_font("Helvetica", "", 8)
            pdf.txt(SECOND)
            pdf.cell(0, 6, _latin(c["source"]), ln=1)
        # total
        pdf.set_draw_color(*BORDERC)
        pdf.line(pdf.l_margin, pdf.get_y() + 0.5, pdf.w - pdf.r_margin, pdf.get_y() + 0.5)
        pdf.ln(1.5)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.txt(INK)
        pdf.cell(66, 6, _latin("Overall Ad Score"))
        pdf.txt(_score_t(overall))
        pdf.cell(30, 6, _latin(f"{overall:.0f}/100"))
        pdf.txt(SECOND)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(34, 6, _latin("100%"))
        pdf.txt(_score_t(overall))
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(30, 6, _latin(f"{sum(c['contribution'] for c in breakdown):.0f} pts"), ln=1)

    # ========================= AI ENGINE & SOURCES ======================
    ai_sources = a.get("ai_sources") or {}
    ai_status = a.get("ai_status") or {}
    if ai_sources:
        pdf.section("AI Engine & Sources")
        prov = ai_status.get("provider", "heuristic")
        enabled = ai_status.get("enabled", [])
        enabled_txt = "all" if enabled == "all" else (", ".join(enabled) if enabled else "none (heuristic mode)")
        pdf.line_x(f"Provider: {prov}  |  AI-enabled modules: {enabled_txt}  |  device: "
                   f"{ai_status.get('device','cpu')}. Every score below is traceable to the "
                   f"stated source; deterministic sources are used whenever a model is not enabled.",
                   h=5.2, size=9, color=SECOND)
        pdf.ln(1)
        pdf.set_font("Helvetica", "B", 8)
        pdf.txt(LABELC)
        pdf.set_x(pdf.l_margin)
        pdf.cell(52, 6, _latin("MODULE"))
        pdf.cell(56, 6, _latin("SOURCE / MODEL"))
        pdf.cell(28, 6, _latin("CONFIDENCE"))
        pdf.cell(0, 6, _latin("TYPE"), ln=1)
        _labels = {"creative": "Creative (Vision)", "copy": "Copy", "policy": "Policy",
                   "prediction": "Success Prediction", "audience": "Audience",
                   "recommendation": "Recommendations", "ocr": "Creative OCR"}
        for key, lab in _labels.items():
            info = ai_sources.get(key)
            if not info:
                continue
            if pdf.get_y() > pdf.h - 22:
                pdf.add_page()
            avail = info.get("available")
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 9)
            pdf.txt(INK2)
            pdf.cell(52, 6, _latin(lab))
            pdf.set_font("Helvetica", "", 9)
            pdf.txt(BODY)
            pdf.cell(56, 6, _latin(info.get("source") if avail else "Not Available"))
            pdf.txt(SECOND)
            pdf.cell(28, 6, _latin(f"{info.get('confidence_pct', 0)}%" if avail else "-"))
            pdf.cell(0, 6, _latin(("AI model" if info.get("is_ai") else "Deterministic") if avail else "-"), ln=1)

    # ============================ PREDICTION =============================
    _succ = a.get("success", {})
    _succ_score = float(_succ.get("score", result["success_score"]))
    pdf.section("Prediction")
    pdf.cards([
        ("Overall Ad Score", f"{overall:.0f}", _score_t(overall), "0-100 composite"),
        ("Success Score", f"{_succ_score:.0f}", _score_t(_succ_score),
         _succ.get("source", "Derived from predicted KPIs")),
        ("Copy Score", f"{copy['overall_score']:.0f}", _score_t(copy['overall_score']),
         (a.get("ai_sources", {}).get("copy") or {}).get("source", "Heuristic analysis")),
        ("Policy Compliance", f"{policy['score']}", _STATUS_T[policy['status']], "Compliance only"),
    ])

    # ================= PREDICTED CAMPAIGN PERFORMANCE ====================
    performance = a.get("performance")
    if performance:
        pdf.section("Predicted Campaign Performance")
        pdf.line_x("Expected advertising KPIs estimated before launch. Every figure states its "
                   "source and confidence; metrics that cannot be estimated are shown as Not "
                   "Available rather than invented.", h=5.2, size=9, color=SECOND)
        pdf.ln(1)
        pdf.set_font("Helvetica", "B", 8)
        pdf.txt(LABELC)
        pdf.set_x(pdf.l_margin)
        pdf.cell(47, 6, _latin("METRIC"))
        pdf.cell(22, 6, _latin("PREDICTION"))
        pdf.cell(23, 6, _latin("CONFIDENCE"))
        pdf.cell(30, 6, _latin("SOURCE"))
        pdf.cell(0, 6, _latin("WHY"), ln=1)
        for k in performance["kpis"]:
            if pdf.get_y() > pdf.h - 26:
                pdf.add_page()
            avail = k["available"]
            col = BLUE_T if avail else SECOND
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 8.5)
            pdf.txt(INK2)
            pdf.cell(47, 6, _latin(k["label"]))
            pdf.set_font("Helvetica", "B", 9)
            pdf.txt(col)
            pdf.cell(22, 6, _latin(k["display"]))
            pdf.set_font("Helvetica", "", 8.2)
            pdf.txt(SECOND)
            pdf.cell(23, 6, _latin(f"{k['confidence_pct']}% ({k['confidence_level']})" if avail else "-"))
            pdf.cell(30, 6, _latin(k["source"] if avail else "Not Available"))
            # WHY (wrapped in remaining width)
            why = k["explanation"] if avail else k.get("reason", "")
            x_why = pdf.get_x()
            w_why = pdf.w - pdf.r_margin - x_why
            y0 = pdf.get_y()
            pdf.set_font("Helvetica", "", 8)
            pdf.txt(BODY)
            pdf.multi_cell(w_why, 4.2, _latin(why))
            pdf.set_y(max(pdf.get_y(), y0 + 6))
        pdf.ln(1)
        pdf.line_x(f"Success Score {_succ_score:.0f}/100 is derived from these predicted KPIs "
                   f"(CTR, ROAS, CPA, conversion rate) plus creative, copy and policy quality.",
                   h=5.2, size=9, color=GREEN_T)

    # =================== WHAT'S DRIVING THIS PREDICTION ==================
    pdf.section("What's Driving This Prediction")
    try:
        pdf.chart(shap_chart(a["explanation"]))
    except Exception:
        pass
    pos = ", ".join(r["label"] for r in a["explanation"]["top_positive"][:3])
    neg = ", ".join(r["label"] for r in a["explanation"]["top_negative"][:3])
    pdf.line_x(f"Strongest positive drivers: {pos or 'a balanced setup'}.", h=5.6, size=9.5, color=GREEN_T)
    pdf.line_x(f"Main factors holding it back: {neg or 'none significant'}.", h=5.6, size=9.5, color=RED_T)

    # ==================== META POLICY COMPLIANCE =========================
    pdf.section("Meta Ads Policy Compliance")
    pdf.cards([
        ("Compliance Score", f"{policy['score']}/100", _STATUS_T[policy['status']], policy["status"]),
        ("Checks Passed", f"{policy['checks_passed']}/{policy['checks_total']}", BLUE_T, "Automated"),
        ("Violations", f"{len(policy['issues'])}", RED_T if policy['issues'] else GREEN_T, "Flagged"),
    ], per_row=3)
    if not policy["issues"]:
        pdf.line_x("No policy issues detected - this ad aligns with Meta's advertising standards.",
                   h=5.8, size=9.5, color=GREEN_T)
    else:
        for i in policy["issues"]:
            pdf.issue_block(i["category"], i["severity"], i["message"], i["fix"])

    # ========================= IMAGE ANALYSIS ============================
    pdf.section("Image Analysis")
    if img is None:
        pdf.line_x("No image was uploaded. Adding a strong visual is the single biggest "
                   "opportunity to improve this ad.", h=5.8, size=9.5, color=AMBER_T)
    else:
        pdf.cards([
            ("Brightness", f"{img['brightness_score']:.0f}", _score_t(img['brightness_score']), ""),
            ("Contrast", f"{img['contrast_score']:.0f}", _score_t(img['contrast_score']), ""),
            ("Sharpness", f"{img['sharpness_score']:.0f}", _score_t(img['sharpness_score']), ""),
            ("Text Density", f"{img['text_density_score']:.0f}", _score_t(100 - img['text_density_score']), "lower=better"),
        ])
        pdf.cards([
            ("Visual Balance", f"{img['visual_balance_score']:.0f}", _score_t(img['visual_balance_score']), ""),
            ("Brand Visibility", f"{img['brand_visibility_score']:.0f}", _score_t(img['brand_visibility_score']), ""),
            ("Creative Quality", f"{img['image_quality_score']:.0f}", _score_t(img['image_quality_score']), "0-100"),
            ("Resolution", f"{img['width']}x{img['height']}", BLUE_T, f"{img['megapixels']} MP"),
        ])
    if a.get("creative_recos"):
        pdf.ln(1)
        pdf.set_font("Helvetica", "B", 10)
        pdf.txt(INK2)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 6, _latin("Image Recommendations"), ln=1)
        pdf.bullets([f"{r['title']}" + (f" - {r['why']}" if r.get("why") else "")
                     for r in a["creative_recos"][:5]])

    # ========================== COPY ANALYSIS ============================
    pdf.section("Copy Analysis")
    pdf.kv([
        ("Headline", a["headline"] or "-"),
        ("Primary Text", a["primary_text"] or "-"),
        ("CTA", a["cta"] or "-"),
    ])
    pdf.ln(1)
    pdf.cards([
        ("Hook", f"{copy['hook_score']:.0f}", _score_t(copy['hook_score']), ""),
        ("Emotion", f"{copy['emotion_score']:.0f}", _score_t(copy['emotion_score']), ""),
        ("Readability", f"{copy['readability_score']:.0f}", _score_t(copy['readability_score']), ""),
        ("Urgency", f"{copy['urgency_score']:.0f}", _score_t(copy['urgency_score']), ""),
    ])
    pdf.cards([
        ("Offer Score", f"{inp['offer_score']:.0f}", _score_t(inp['offer_score']), "Attractiveness"),
        ("Copy Score", f"{copy['overall_score']:.0f}", _score_t(copy['overall_score']), "Overall"),
    ], per_row=2)

    # ======================== CAMPAIGN ANALYSIS ==========================
    setup = form.get("meta_setup", {})
    sym = setup.get("currency_symbol", "$")
    pdf.section("Campaign Analysis")
    camp_rows = [
        ("Objective", f"{setup.get('objective_display', form['campaign_objective'])} "
                      f"({setup.get('buying_type','Auction')}, CBO {setup.get('cbo','Off')})"),
        ("Budget", f"{sym}{form['daily_budget']:,.0f}/day  /  {form['campaign_duration']:.0f} days"
                   f"  ({setup.get('budget_mode','Daily Budget')})"),
        ("Placements", f"{setup.get('placement_mode','Automatic Placements')}: "
                       f"{', '.join(setup.get('placements', [form['placement']]))}"),
        ("Platforms", ", ".join(setup.get("platforms", ["Facebook", "Instagram"])) or "-"),
        ("Product", f"{form['product_category']} @ {sym}{form['product_price']:,.0f}, "
                    f"{form['discount_pct']:.0f}% off ({setup.get('stock','In Stock')})"),
        ("Fulfilment", f"{setup.get('shipping','Standard')} - {setup.get('return_policy','30-day returns')} - "
                       f"Warranty: {setup.get('warranty','None')}"),
    ]
    pdf.kv(camp_rows)

    # ================= HISTORICAL PERFORMANCE SIGNALS ====================
    pdf.section("Historical Performance Signals")
    if not any(f in provided for f in KEY_HISTORICAL_SIGNALS):
        pdf.line_x("No historical performance data was provided. The prediction is based on the "
                   "creative, copy, offer and campaign structure - the pre-launch signals available "
                   "before any spend. Values below are Not Available (never fabricated).",
                   h=5.4, size=9.5, color=AMBER_T)
        pdf.ln(1)
    hist_rows = []
    for feat in KEY_HISTORICAL_SIGNALS:
        meta = NUMERIC_FEATURES.get(feat, {})
        unit = meta.get("unit", "")
        if feat in provided:
            val = float(inp.get(feat, 0))
            if unit == "$":
                vtxt = f"{sym}{val:,.2f}"
            elif unit == "%":
                vtxt = f"{val:.1f}%"
            elif unit == "x":
                vtxt = f"{val:.1f}x"
            else:
                vtxt = f"{val:.0f}{unit}"
            hist_rows.append((feat_label(feat), f"{vtxt}   (provided)"))
        else:
            hist_rows.append((feat_label(feat), f"Not Available - {historical_reason(feat)}"))
    pdf.kv(hist_rows, label_w=46)

    # ======================= RECOMMENDED AUDIENCE ========================
    pdf.section("Recommended Audience")
    pdf.kv([
        ("Age", aud.get("age_range_str", aud["primary_age"]) + f"  (test: {', '.join(aud['age_ranges'])})"),
        ("Gender", aud["gender"]),
        ("Countries", ", ".join(aud["countries"])),
        ("Interests", ", ".join(aud["interests"])),
        ("Audience Type", aud["audience_type"]),
        ("Lookalike", aud["lookalike"]),
        ("Retargeting", aud["retargeting"]),
        ("Expected Intent", aud["intent"]),
    ])

    # =========================== SMART WARNINGS ==========================
    warnings = a.get("warnings", [])
    if warnings:
        pdf.section("Smart Warnings")
        for w in warnings[:8]:
            pdf.issue_block(w["message"], w["severity"], w["detail"], w["source"], fix_label="Source")

    # ======================== AI RECOMMENDATIONS =========================
    pdf.section("AI Recommendations")
    for r in a["campaign_recos"][:6]:
        pdf.issue_block(r["title"], r["severity"], r["why"], r.get("impact", "Improvement"))

    # ============================ IMPROVE AD =============================
    imp = a.get("improvement")
    if imp:
        pdf.add_page()
        pdf.section("Improve Ad - Optimized Version")
        pdf.kv([
            ("Original Headline", imp["headline_before"] or "-"),
            ("Optimized Headline", imp["headline_after"]),
            ("Original Copy", imp["text_before"] or "-"),
            ("Optimized Copy", imp["text_after"]),
            ("Original CTA", imp["cta_before"]),
            ("Optimized CTA", imp["cta_after"]),
        ])
        pdf.ln(1)
        try:
            pdf.chart(before_after_chart(imp["comparison"]))
        except Exception:
            pass
        # Why the scores improved
        if imp.get("reasons"):
            pdf.set_font("Helvetica", "B", 10)
            pdf.txt(INK2)
            pdf.set_x(pdf.l_margin)
            cb0, ca0 = imp.get("copy_before_overall"), imp.get("copy_after_overall")
            head = "Why these changes lift the scores"
            if cb0 is not None and ca0 is not None:
                head += f"  (Copy Score {cb0:.0f} -> {ca0:.0f})"
            pdf.cell(0, 6, _latin(head), ln=1)
            pdf.bullets(imp["reasons"][:7], color=BODY)

        pdf.set_font("Helvetica", "B", 11)
        pdf.txt(INK)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 7, _latin("Before vs After"), ln=1)
        for c in imp["comparison"]:
            improved = (c["after_val"] > c["before_val"]) if c.get("is_risk") else (c["after"] >= c["before"])
            col = GREEN_T if improved else SECOND
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.txt(INK2)
            pdf.set_x(pdf.l_margin)
            pdf.cell(55, 6, _latin(c["metric"]))
            pdf.set_font("Helvetica", "", 9.5)
            pdf.txt(SECOND)
            pdf.cell(28, 6, _latin(str(c["before"])))
            pdf.txt(col)
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.cell(10, 6, _latin("->"))
            pdf.set_font("Helvetica", "B", 10.5)
            pdf.cell(0, 6, _latin(str(c["after"])), ln=1)
        pdf.ln(3)

        # Business impact — Not Available unless a historical baseline exists.
        pdf.section("Business Impact (Heuristic Estimates)")
        bi = imp["business_impact"]
        _NA = "Insufficient Historical Data"

        def _bi(title, val, col):
            na = val == _NA
            return (title, ("Not Available" if na else val),
                    (SECOND if na else col), ("needs baseline" if na else "estimate"))
        pdf.cards([
            _bi("Estimated CTR", bi["ctr_increase"], GREEN_T),
            _bi("Expected ROAS", bi["roas_improvement"], GREEN_T),
            _bi("Conversion Uplift", bi["conversion_improvement"], GREEN_T),
            _bi("Expected CPA", bi["cpa_reduction"], TEAL_T),
        ])
        pdf.cards([
            ("Meta Approval Probability", bi["meta_approval"], _score_t(imp["policy_after"]["score"]),
             "compliance"),
            ("Optimized Ad Score", f"{imp['overall_after']:.0f}/100", _score_t(imp["overall_after"]),
             f"was {imp['overall_before']:.0f}"),
        ], per_row=2)
        pdf.set_font("Helvetica", "I", 8)
        pdf.txt(SECOND)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 4.6, _latin(
            "Uplift figures are directional heuristic estimates, shown only when a historical baseline "
            "(current CTR / ROAS / conversion rate) is available - otherwise they read 'Insufficient "
            "Historical Data'. They are guidance, not guarantees of actual performance."))

    return bytes(pdf.output())
