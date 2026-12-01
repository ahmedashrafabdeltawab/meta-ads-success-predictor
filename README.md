# 🚀 Meta Ads AI Success Predictor

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-classifier-FFCC00)
![SHAP](https://img.shields.io/badge/SHAP-explainability-8A2BE2)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/data-synthetic%20(prototype)-orange)

Predict whether a Meta (Facebook / Instagram) advertisement will **perform well before you launch it** — a premium, dark-themed analytics SaaS prototype for ecommerce marketing teams.

Enter a campaign's configuration (budget, audience, creative, offer, historical metrics) and the app forecasts a **success probability**, a **0–100 success score**, a **risk level**, an **explainable SHAP breakdown**, and a prioritised, plain-English **recommendation plan** — plus creative/copy analyzers, a what-if simulator, batch CSV scoring and exportable executive reports.

---

## ✨ Overview

A focused, three-surface AI marketing assistant:

| Page | What it does |
|---|---|
| **🚀 Predict Ad** | A **Meta Ads Manager-style pre-launch setup** (Campaign · Audience · Placement · Creative · Product · Historical Signals). Configure the campaign like the real thing, click **Analyze Campaign**, and get a full one-page report |
| **🏠 Dashboard** | Portfolio KPIs, success/ROAS/CTR distributions, category & country benchmarks, recent analyses |
| **📈 Analytics** | Model performance (Accuracy, Precision, Recall, F1, ROC AUC), success drivers, ROC curve, confusion matrix |

### Campaign setup that mirrors Meta Ads Manager

The Predict page is organised into the same sections a marketer configures before publishing: **Campaign** (objective, buying type, CBO, daily/lifetime budget, duration), **Audience** (location, language, gender, age range, audience type + lookalike %, interests/behaviors/detailed targeting, exclusions, household income), **Placement** (automatic/manual, platforms, placements), **Creative** (image/video/carousel, headline, primary text, description, links, CTA, brand, logo), **Product** (category, price, discount, currency, stock, offer type, shipping, returns, warranty) and **Historical Signals**.

### Never fabricates data

Historical performance signals (Historical CTR, ROAS, Conversion Rate, Brand Popularity, Creative Fatigue, Page Trust, Competitor Density, Purchases…) are **opt-in**. If you don't supply them, they are shown as **Not Available** with a plain-English reason (e.g. *"No previous campaign history has been provided"*) — the app never invents a number. Purchase intent and any history-dependent recommendation degrade to **Insufficient Data** rather than guessing, and the forecast is transparently based on the pre-launch creative/copy/offer/structure signals.

### Launch readiness — Meta policy overrides everything

Every analysis resolves to one of three launch states, decided in priority order (a policy **Fail**, any high-severity/critical violation, or **High** risk forces **NOT READY** even at 95% predicted success):

- **✅ READY TO LAUNCH** — policy Pass, no high/critical violations, Low risk
- **⚠️ READY WITH WARNINGS** — no blocking issues, but policy needs review or risk is Medium
- **🚫 NOT READY FOR META SUBMISSION** — *"This advertisement is likely to be rejected by Meta until the issues below are fixed."* with the blocking issues listed

The executive summary is generated from the launch state and **never** says an ad is ready to launch unless every launch requirement passes.

### The one-click **Analyze Campaign** pipeline

Pressing **Analyze Campaign** runs the whole assistant automatically and renders it as one page:

1. **Creative analysis** — brightness, contrast, sharpness, resolution, text density, visual balance, brand visibility, dominant colour, quality score (classical CV, no deep learning)
2. **Copy analysis** — Hook / Emotion / Urgency / Readability scoring
3. **Meta Ads policy compliance** — 13 automated checks (prohibited/restricted content, sensational & health/financial claims, personal-attribute assertions, clickbait, formatting…) with a Pass/Review/Fail status and fixes
4. **Success prediction** — CatBoost probability + SHAP drivers
5. **Overall Ad Score (0–100)** — a composite of success, copy, creative and compliance
6. **Risk level** — blends prediction confidence with Meta policy rules
7. **AI recommendations** — separately for creative, copy and campaign/targeting
8. **Best-fit target audience** — age, gender, audience type, interest stack, expansion markets, purchase intent, lookalike & retargeting recommendations
9. **Executive summary** — a boardroom paragraph + strengths/risks

### ✨ Improve Ad (one click)

Next to **Export Report**, the **Improve Ad** button doesn't just advise — it *generates an optimized version*: it detects weaknesses, rewrites the **headline** and **primary text** (stronger hook, emotion, urgency, readability, benefits and Meta compliance), upgrades the **CTA**, produces **actionable image directions**, optimizes the **audience** (age, gender, countries, interests, lookalike, retargeting, expected intent), then **re-runs the model** and shows a full **Before vs After** comparison (Success, Risk, Compliance, Hook, CTA, Emotion, Readability) plus AI **business-impact estimates** (CTR, ROAS, conversion, CPA, Meta-approval probability).

### 📄 Export Report (enterprise PDF)

A designed, dashboard-matching PDF audit — not plain text. Dark cover with the overall score, executive summary, prediction cards, an **embedded SHAP chart**, policy compliance with fixes, image analysis, copy analysis, campaign analysis, recommended audience, AI recommendations, the **Improve Ad before/after** (when run), business-impact estimates and a footer with model version + timestamp.

Every advanced metric across the app carries an **info tooltip** explaining what it means, why it matters, and whether higher or lower is better.

---

## 🏗️ Architecture

```
meta_ads_ai/
├── app.py                    # Streamlit UI — 3 pages + the Analyze Ad pipeline
├── train.py                  # CatBoost training + CV + evaluation + model bundle
├── predictor.py              # Predictor class: predict + SHAP explanations
├── feature_engineering.py    # Single source of truth for the feature schema
├── image_features.py         # Classical (OpenCV/Pillow) creative analysis
├── recommendation_engine.py  # Rule-based recommendations + copy heuristics
├── policy_compliance.py      # Meta Ads policy compliance checker
├── audience_engine.py        # Best-fit target-audience recommender
├── ad_optimizer.py           # "Improve Ad" engine — rewrites + Before/After
├── pdf_report.py             # Enterprise visual PDF report (fpdf2 + matplotlib)
├── synthetic_data.py         # Realistic 10k-row synthetic dataset generator
├── utils.py                  # Paths, palette, formatting, CSS, components
├── models/model.pkl          # Trained model bundle (created by train.py)
├── sample_data/synthetic_ads.csv
├── assets/
├── requirements.txt
└── README.md
```

**Design principles**

- **One schema, everywhere.** `feature_engineering.py` defines the categorical/numeric feature contract used by the data generator, the trainer, the predictor and the UI — so columns never drift out of alignment.
- **Learnable labels, not random ones.** `synthetic_data.py` builds latent quality factors (brand, creative, audience, offer, funnel), derives correlated marketing metrics, then thresholds a weighted latent score → a genuinely predictable target.
- **Explainability first.** Predictions ship with native CatBoost **SHAP** values and a business narrative.

---

## ⚙️ Installation

Requires **Python 3.11+**.

```bash
cd meta_ads_ai
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

---

## 🏋️ Training

```bash
python train.py
```

This generates `sample_data/synthetic_ads.csv` (if missing), runs a train/test split and 5-fold stratified cross-validation, fits a `CatBoostClassifier`, evaluates it (accuracy, precision, recall, F1, ROC AUC, ROC curve, confusion matrix, feature importance) and saves everything to `models/model.pkl`.

You can also train from inside the app on the **Train Model** page.

---

## ▶️ Running

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (default http://localhost:8501).

---

## 🖼️ Screenshots

_Add screenshots here:_

- `assets/screenshot_dashboard.png`
- `assets/screenshot_predict.png`
- `assets/screenshot_explain.png`
- `assets/screenshot_recommendations.png`

---

## 🗺️ Future Roadmap

- **CLIP creative embeddings** — a placeholder hook (`get_clip_embedding`) is already wired in.
- **Live Meta Marketing API** ingestion to replace synthetic data.
- **Model registry & A/B monitoring** for deployed campaigns.
- **LLM-generated copy rewrites** integrated into the Copy Analyzer.
- **Multi-model ensemble** (CatBoost + LightGBM + logistic baseline).
- **User accounts & team workspaces** with persistent history in a database.

---

## 🧰 Tech Stack

Python · Streamlit · Pandas · NumPy · CatBoost · scikit-learn · SHAP · Plotly · OpenCV · Pillow · Joblib · Matplotlib · fpdf2

> Prototype for demonstration purposes. Synthetic data is illustrative and not real advertising performance.

## 👤 Author

**Ahmed Ashraf AbdelTawab**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/ahmed-ashraf-aa00b5304) · [Kaggle](https://www.kaggle.com/ahmedashraf299)

MIT License.
