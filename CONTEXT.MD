
---

## `CONTEXT.md`

```markdown
# CONTEXT.md — Project 4 Specifications & Domain Contract

## 1. Business Problem (SapphireIQ Case Study #4)
An e-commerce company wants to predict whether an online shopper will complete a purchase based on session browsing behavior and customer demographics (~10,000 customer records). Marketing and product leadership need:
- Reliable identification of high-intent buyers to prioritize retargeting spend and promotional offers.
- Quantified behavioral and demographic drivers of purchase conversion (via Logistic Regression coefficients and odds ratios).
- Actionable segmentation recommendations to lift overall conversion rates while minimizing wasted ad spend on low-propensity traffic.

## 2. Dataset & Preprocessing Requirements
- **Source Location:** `data/` (inspect directory at runtime to load the primary `.csv` or `.xlsx` dataset of ~10,000 customer records).
- **Mandatory Preprocessing Pipeline:**
  1. **Data Audit:** Log exact row count, column names, data types, duplicate rows, missing value counts/percentages, and target class balance.
  2. **Missing Value Handling:** Median/mode or domain-appropriate imputation fit strictly on training data (`SimpleImputer`), with explicit documentation of imputed columns.
  3. **Outlier Handling:** Detect extreme skew/outliers in continuous browsing metrics (e.g., session duration, page views, bounce/exit metrics, monetary/basket metrics) using IQR bounds; apply training-fit IQR winsorization/capping and log pre- vs. post-capping summary statistics.
  4. **Encoding & Feature Scaling:** Apply `OneHotEncoder(handle_unknown="ignore")` to nominal categorical features and `StandardScaler()` to numerical features so Logistic Regression coefficients are directly comparable on a standardized scale.

## 3. Modeling & Evaluation Contract
- **Algorithm:** Supervised binary classification using **Logistic Regression** (`LogisticRegression(max_iter=1000, random_state=42)`).
- **Model Selection & Thresholding:**
  - Compare standard vs. class-weighted (`class_weight="balanced"`) and regularized (`C` grid search via `StratifiedKFold`) configurations using ROC-AUC and F1-Score.
  - Evaluate both the default `0.50` probability threshold and an optimal F1/business-calibrated threshold.
- **Required Evaluation Metrics:**
  - **Accuracy**
  - **Precision**
  - **Recall**
  - **F1-Score**
  - **ROC-AUC**
  - Full Confusion Matrix (`TP`, `FP`, `TN`, `FN`), ROC curve points, Precision-Recall curve points, and top positive/negative feature drivers with Odds Ratios.

## 4. Dashboard & Deliverable Specifications
1. **Verified JSON Exports (`dashboard/public/data/`):**
   - `eda_summary.json`: Dataset overview, conversion rate, missing/outlier audit summary, numerical distributions, and categorical conversion breakdowns.
   - `model_metrics.json`: Cross-validation summary, test-set Accuracy, Precision, Recall, F1-Score, ROC-AUC, confusion matrix, ROC/PR curve arrays, threshold sensitivity table, and standardized coefficients/odds ratios.
   - `model_artifacts.json`: Serialized preprocessing & Logistic Regression weights for live client-side propensity scoring.
2. **Next.js Executive Dashboard (`dashboard/` + `netlify.toml`):**
   - **Executive Overview:** Top-line KPI cards (Total Customers, Conversion Rate, Test ROC-AUC, Test F1-Score, Top Conversion Lift Segment).
   - **Customer Behavior & Conversion EDA:** Interactive charts comparing purchasers vs. non-purchasers across key browsing and demographic dimensions.
   - **Model Performance & Drivers:** Confusion matrix, interactive ROC/threshold explorer, and Odds Ratio driver chart.
   - **Live Purchase Propensity Simulator:** Interactive controls for customer browsing & demographic inputs computing real-time purchase probability, risk/intent tier (`Low`, `Medium`, `High Intent`), and recommended marketing action.
   - **AI Marketing Strategist:** Powered by NVIDIA NIM (`nvidia/nemotron-3.5-super-vl-120b-a12b`) grounded in `eda_summary.json` and `model_metrics.json`.
3. **Executive PDF Report (`reports/ecommerce_purchase_prediction_report.pdf`):**
   - Structured consultant-style report covering Executive Summary, Data Quality & Preprocessing, Exploratory Findings, Logistic Regression Performance, Feature Drivers, and Prioritized Marketing Recommendations.
4. **Jupyter Notebook (`notebooks/ecommerce_purchase_prediction.ipynb`):**
   - Clean, executed notebook reproducing the end-to-end analysis with inline visualizations and commentary.
