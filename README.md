# E-Commerce Customer Purchase Prediction

**SapphireIQ Data Analytics Portfolio — Project 4**

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Logistic%20Regression-orange?logo=scikitlearn)
![Next.js](https://img.shields.io/badge/Next.js-14-black?logo=next.js)
![Netlify](https://img.shields.io/badge/Deploy-Netlify-00C7B7?logo=netlify)

<!-- TODO: paste the live Netlify URL after first deploy -->
**Live Dashboard:** _https://ecommerce-purchase-prediction.netlify.app_ (update after deploy)

Predicting whether an online shopper will complete a purchase from **10,000 customer
records** (session browsing behavior + demographics, **64.8% baseline conversion
rate**), then serving the trained Logistic Regression model **live in production**
through an executive dashboard with a real-time propensity simulator and an
NVIDIA NIM–powered AI marketing strategist.

---

## Deliverables

| Deliverable | Location |
|---|---|
| Executive PDF report | [`reports/ecommerce_purchase_prediction_report.pdf`](reports/ecommerce_purchase_prediction_report.pdf) |
| Executed end-to-end notebook | [`notebooks/ecommerce_purchase_prediction.ipynb`](notebooks/ecommerce_purchase_prediction.ipynb) |
| Executive dashboard (React + NIM) | [`dashboard/`](dashboard/) |
| Verified model/EDA JSON exports | [`dashboard/public/data/`](dashboard/public/data/) |
| Publication-grade figures | [`reports/figures/`](reports/figures/) |

## Key Results (verified on the held-out 20% test set)

- **ROC-AUC 0.740** · 5-fold StratifiedKFold CV AUC **0.729 ± 0.008**
- Cross-validated grid search selected **C = 0.01, class_weight = None**

| Metric | Balanced cutoff 0.50 | Retargeting cutoff 0.414 |
|---|---|---|
| Accuracy | 0.705 | 0.695 |
| Precision | 0.723 | 0.692 |
| Recall (buyer capture) | 0.882 | **0.955** |
| F1-Score | 0.795 | **0.802** |
| TP / FP / TN / FN | 1143 / 438 / 266 / 153 | 1237 / 551 / 153 / 59 |

**Top conversion drivers** (odds ratios, standardized features — directly comparable):

| Driver | Odds ratio |
|---|---|
| Items in cart | **1.74×** |
| Cart value (₹) | **1.45×** |
| Time on site | 1.28× |
| Pages / products viewed | 1.27× |
| Premium membership | 1.22× (converts at 72.1% vs 64.8% baseline) |
| Returns last year | **0.74×** (suppresses purchase) |

> **Business takeaway:** behavioral engagement (cart depth, cart value, session
> activity) beats demographics and device for targeting — retarget carts, upsell
> Premium, and treat a history of returns as a friction signal, not just a
> logistics problem.

## Repository Architecture

```text
ecommerce-customer-purchase-prediction/
├── CLAUDE.md / CONTEXT.md          # Project spec & domain contract
├── data/raw/                       # Raw dataset (~10,000 records)
├── src/                            # Modular ML & analytics pipeline
│   ├── config.py                   # Paths, seed 42, features, threshold grid
│   ├── data_loader.py              # Ingestion, target normalization, audit
│   ├── preprocess.py               # Leak-free ColumnTransformer (impute, IQR cap, scale, OHE)
│   ├── train_evaluate.py           # LR + 5-fold CV grid, metrics, figures
│   ├── export_artifacts.py         # JSON single source of truth for dashboard
│   └── generate_report.py          # Executive PDF (ReportLab)
├── notebooks/                      # Executed end-to-end analysis
├── reports/                        # PDF report + high-res figures
├── tests/                          # 20 pytest checks (leakage, parity, schema)
└── dashboard/                      # Next.js App Router + Tailwind + Recharts + NVIDIA NIM
    └── src/app/api/ai-insights/    # Serverless AI strategist (grounded in verified JSONs)
```

## Quickstart

```bash
# 1) Python pipeline (train, export JSONs, build PDF report)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.train_evaluate && python -m src.export_artifacts && python -m src.generate_report

# 2) Verification suite
pytest -v

# 3) Dashboard locally  (optional: set NVIDIA_API_KEY in dashboard/.env for the AI panel)
cd dashboard && npm install && npm run dev

# 4) Production build
cd dashboard && npm run build
```

## Data Engineering Highlights

- **Zero data leakage:** stratified 80/20 split (seed 42) *before* fitting; every
  imputer, IQR capper, scaler and encoder is fitted strictly on the training split.
- **IQR winsorization on train fit:** cart value capped ₹88,343 → ₹4,382; session
  duration 227.8 → 31.0 min; days since visit 671.8 → 35.9.
- **Exact client-side parity:** the dashboard simulator replays the fitted scaler,
  one-hot map, coefficients and the 0.414 threshold in pure TypeScript — tested
  against `sklearn.predict_proba` to a max difference of **0.0** (`tests/test_dashboard_exports.py`).
- **Single source of truth:** every number on the dashboard and in the PDF comes
  from the Python-exported JSONs — nothing is hardcoded in TypeScript or prose.

## Model in Production

The trained model ships to production inside [`model_artifacts.json`](dashboard/public/data/model_artifacts.json)
(scaler parameters, capped ranges, one-hot map, coefficients, intercept, optimal
threshold). The dashboard's **Live Purchase Propensity Simulator** scores any
shopper profile in real time with the *exact* trained pipeline, returns an intent
tier (Low / Moderate / High-Intent), the top positive and negative contributing
factors, and a recommended marketing action. The AI Marketing Strategist grounds
every answer strictly in the verified JSON summaries via NVIDIA NIM
(`nvidia/nemotron-3.5-super-vl-120b-a12b`).

## Environment Variables

| Variable | Where | Purpose |
|---|---|---|
| `NVIDIA_API_KEY` | Netlify dashboard env / `dashboard/.env` | Powers the AI Marketing Strategist panel |
| `NVIDIA_BASE_URL` | optional | NIM endpoint override |
| `NVIDIA_MODEL` | optional | NIM model override |
