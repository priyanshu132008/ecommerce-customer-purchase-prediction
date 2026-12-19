# E-Commerce Customer Purchase Prediction Dashboard

**Student:** Priyanshu Sawant | **Tools used:** Python (scikit-learn, pandas, ReportLab), Next.js (TypeScript, Tailwind CSS, Recharts), NVIDIA NIM | **Live Dashboard:** https://ecommerce-purchase-prediction.netlify.app/

## 1. Project overview

E-commerce marketing leadership needs to know which shoppers will actually complete a purchase before spending retargeting budget. This project trains a Logistic Regression classification model on 10,000 customer session records to predict purchase propensity from browsing behavior, cart activity, and profile history, and ships it live in production through an executive dashboard. The dashboard serves e-commerce marketing, CRM, and growth teams with a real-time propensity simulator, threshold-controlled retargeting targeting, and an AI strategist grounded strictly in the verified model outputs.

## 2. Dataset

- **File:** `Data/raw/Ecommerce_Purchase_Prediction_DataSet.csv` (raw file unedited — consumed exactly as provided; 10,001 lines = header + 10,000 records)
- **Dimensions:** 10,000 rows × 19 columns — `Customer_ID` (identifier), 12 numeric browsing/transaction features (`Age`, `Session_Duration_Min`, `Pages_Viewed`, `Products_Viewed`, `Cart_Items`, `Cart_Value_INR`, `Discount_Percent`, `Previous_Orders`, `Days_Since_Last_Visit`, `Email_Open_Rate`, `Customer_Rating`, `Returns_Last_Year`), 5 categorical profile/channel features (`Gender`, `Device_Type`, `Traffic_Source`, `Membership_Type`, `Payment_Method`), and the binary target `Purchase`.
- **Class balance:** 6,480 purchasers = **64.8%** vs. 3,520 non-purchasers = **35.2%**
- **Data quality:** 0 duplicate rows; missing values in 9 columns ranging 1.5%–3.3% (highest: `Cart_Value_INR` and `Customer_Rating` at 3.25% each).

## 3. Data preparation

**Checks done**

- Schema and data-type audit across all 19 columns (logged to `eda_summary.json`).
- Duplicate-row check: **0 duplicates**.
- Class-distribution check: **64.8%** positive (`Purchase = 1`).
- Missing-value audit across 9 columns (**1.5%–3.3%** missing; highest in `Cart_Value_INR` and `Customer_Rating` at **3.25%** each).

**Fields & preprocessing transformations created** (leak-free 80/20 stratified split, `random_state=42`; all transforms fitted strictly on the training split)

- Train-fit median imputation (`SimpleImputer(strategy="median")`) for numeric features and mode imputation for categorical features.
- Train-fit IQR outlier capping (`[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`): `Cart_Value_INR` capped from ₹88,343 to ₹4,382; `Session_Duration` from 227.8 to 31.0 min; `Days_Since_Last_Visit` from 671.8 to 35.9 days; `Discount_Percent` from 99.2 to 30.5; `Pages_Viewed` from 148.1 to 15.0.
- `StandardScaler` across the 12 numeric features (comparable standardized coefficients).
- `OneHotEncoder(handle_unknown="ignore")` across the 5 categorical features → **31 total encoded model inputs**.

**How returned orders and low-intent traffic were treated**

`Returns_Last_Year` was deliberately retained as a predictor rather than filtering out high-return customers — this quantifies return history as the strongest negative conversion driver (**0.74×** odds per standardized step) while keeping that segment scoreable. Low-intent sessions are not discarded either: the model calibrates a recall-optimized decision cutoff (**0.414** vs. the default **0.50**) so retargeting captures **95.5%** of real buyers while screening out low-propensity traffic before ad spend is committed.

## 4. KPI & model metric definitions

| KPI / metric | Formula | Verified value |
|---|---|---|
| Baseline Conversion Rate (%) | `(Purchasers / Total Shoppers) × 100 = (6,480 / 10,000) × 100` | **64.8%** |
| Average Cart Value (INR) | `SUM(Cart_Value_INR) / Count of Shoppers` | **₹2,065** for buyers vs. **₹1,630** for non-buyers |
| Purchase Propensity | `P(Purchase = 1 \| x) = 1 / (1 + exp(-(β₀ + Σ βⱼ zⱼ)))` | served live in `model_artifacts.json` (β₀ = 0.802) |
| Accuracy | `(TP + TN) / (TP + TN + FP + FN)` | **0.7045** @ 0.50 cutoff; **0.6950** @ 0.414 cutoff |
| Precision | `TP / (TP + FP)` | **0.7230** @ 0.50 cutoff; **0.6918** @ 0.414 cutoff |
| Recall (Buyer Capture Rate) | `TP / (TP + FN)` | **0.8819** @ 0.50 cutoff; **0.9545** @ 0.414 cutoff |
| F1-Score | `2 × (Precision × Recall) / (Precision + Recall)` | **0.7946** @ 0.50 cutoff; **0.8022** @ 0.414 cutoff |
| ROC-AUC | area under the TPR vs. FPR curve | **0.7395** test set; **0.729 ± 0.008** 5-fold StratifiedKFold CV |
| Standardized Odds Ratio | `exp(βⱼ)` (multiplicative change in purchase odds per 1-SD increase in feature j) | e.g. `Cart_Items` 1.742×, `Returns_Last_Year` 0.741× |

## 5. Dashboard preview

Live: **https://ecommerce-purchase-prediction.netlify.app/** · PDF of the page: [`screenshots/dashboard.pdf`](screenshots/dashboard.pdf) · Consultant report: [`reports/ecommerce_purchase_prediction_report.pdf`](reports/ecommerce_purchase_prediction_report.pdf) · Notebook: [`notebooks/ecommerce_purchase_prediction.ipynb`](notebooks/ecommerce_purchase_prediction.ipynb)

![Dashboard](screenshots/dashboard.png)

```text
ecommerce-customer-purchase-prediction/
├── README.md
├── Data/raw/                          # Raw, unedited dataset (10,000 × 19)
├── src/                               # Python pipeline
│   ├── config.py                      # Paths, seed 42, features, threshold grid
│   ├── data_loader.py                 # Ingestion, target normalization, audit
│   ├── preprocess.py                  # Leak-free impute → IQR-cap → scale/OHE
│   ├── train_evaluate.py              # LR training, 5-fold CV grid, metrics, figures
│   ├── export_artifacts.py            # Verified JSON exports for the dashboard
│   └── generate_report.py             # Executive PDF report (ReportLab)
├── notebooks/ecommerce_purchase_prediction.ipynb
├── reports/                           # PDF report + publication-grade figures
├── screenshots/                       # dashboard.png / dashboard.pdf (submit-proof capture)
├── tests/                             # 20 pytest checks (leakage, parity, schema)
├── dashboard/                         # Next.js App Router + Tailwind + Recharts + NVIDIA NIM
│   └── public/data/                   # eda_summary.json · model_metrics.json · model_artifacts.json
├── netlify.toml
└── requirements.txt
```

## 6. Key findings

1. **Cart depth is the strongest purchase signal.** Every extra standardized item in the cart raises purchase odds by **1.74×**, and buyers' carts average **₹2,065** vs **₹1,630** for non-buyers (**1.45×** value odds). A shopper's cart is a live intent meter — target accordingly.
2. **Returns and staleness are the biggest drags.** Each prior return multiplies purchase odds by **0.74×** (−26%), and each standardized step in days-since-last-visit applies **0.91×** — retargeting spend aimed at stale, return-heavy profiles is systematically wasted.
3. **Member tier and email drive conversion more than anything demographic.** Premium members convert at **72.1%** vs **61.0%** for New members (baseline 64.8%), and Email traffic converts at **70.1%** vs 63.0–65.1% for all other sources — the clearest upsell and channel plays in the data.
4. **Device is neutral.** Conversion is effectively flat across Desktop (66.7%), Tablet (66.6%), and Mobile (63.6–66.7%) with ~1.0× odds ratios — ad splits built around device type are not earning their keep.
5. **The recall-optimized 0.414 cutoff is the retargeting sweet spot.** It captures **1,237 of 1,296 = 95.5%** of real buyers (vs **88.2%** at the balanced 0.50) at a modest precision trade-off, while lifting F1 to **0.8022** (ROC-AUC 0.7395) — the model misses only 59 of 1,296 buyers.

## 7. Recommendations

1. **Fund cart-abandonment incentives by model score, not recency.** Trigger real-time free-shipping or small-discount nudges when the simulator scores ≥0.6 (High-Intent) — the profile that moves cart items from 1 to 5 shifts odds by 1.74×, so prioritize notifications within the live session.
2. **Rebuild flows for repeat returners.** With returns cutting odds to 0.74×, route high-return shoppers to a dedicated post-purchase journey (fit guidance, transparent sizing, easy exchanges, proactive QA messaging) before any further promo offers — and exclude them from paid retargeting pools.
3. **Scale Premium-tier and Email onboarding.** Point upgrade offers at active New members (their 61.0% conversion gap vs Premium's 72.1% is ~11 points of headroom) and weight email-driven journeys first, since Email traffic converts at 70.1%.
4. **Replace device-based ad splits with propensity tiers.** Device neutrality means CPM buys should follow the model's Low / Moderate / High-Intent tiers (cutoff 0.414) — which captured 95.5% of buyers in the test set — instead of Desktop/Mobile/Tablet splits.

## 8. How to use the dashboard

- **Live ML Simulator** (default tab): enter any shopper profile or use the 3 one-click presets (**High-Intent Cart**, **Frequent Returner**, **Dormant Visitor**) plus **Reset to Median** — the 4-stage pipeline strip (IQR capping → StandardScaler → One-Hot → Logistic Regression) runs live and the gauge shows the purchase probability, Intent Tier, ± log-odds contributors, and the recommended action.
- **Executive Overview**: dark KPI hero strip (10,000 shoppers, 64.8% baseline conversion, 0.740 ROC-AUC, 95.5% buyer capture, cart-items driver) plus a 4-tile segment playbook.
- **Customer Behavior EDA**: buyer vs non-buyer comparisons across membership tier, traffic source, cart value (₹), device, and browsing behavior (tooltips with verified numbers).
- **Model Diagnostics & Thresholds**: the marketing cutoff slider with **Balanced 0.50** and **Retargeting optimal 0.414** presets, live-updating 2×2 confusion matrix (TP/FP/TN/FN), ROC curve, and standardized odds-ratio drivers.
- **AI Marketing Strategist** (header button): slide-over drawer with one-click executive prompts that answers strictly from the verified JSON exports via NVIDIA NIM.

**Local quickstart**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.train_evaluate && python -m src.export_artifacts && python -m src.generate_report
pytest -v
cd dashboard && npm install && npm run dev   # optional: NVIDIA_API_KEY in dashboard/.env
```

## 9. Limitations

1. **Session-level snapshot, no multi-touch attribution** — each row is one session; the model cannot connect repeated visits by the same shopper, so lifetime-funnel effects (e.g., an email converting a shopper who later arrives organically) are outside its reach.
2. **Linear log-odds boundary** — logistic regression assumes a straight-line relationship in log-odds; non-linear interactions (e.g., discount effectiveness bending at high cart value) would need richer features or tree/interaction models.
3. **No margin or COGS data** — recommendations are conversion-driven; net profit per ad impression can't be optimized without SKU-level margin, so spend decisions should be sanity-checked against finance data.
4. **No calendar timestamps** — without date/time fields the model can't learn seasonality (festival spikes, weekday patterns); temporal drift monitoring would rely on re-running the pipeline, not the model itself.
