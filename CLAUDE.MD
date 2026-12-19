# CLAUDE.md — E-Commerce Customer Purchase Prediction (SapphireIQ Portfolio Project 4)

## Project Overview
This repository implements Project 4 of the SapphireIQ Data Analytics Portfolio: **E-Commerce Customer Purchase Prediction**. It follows a dual-track architecture combining a reproducible Python machine learning and analytics pipeline with an executive Next.js App Router dashboard deployed on Netlify and powered by NVIDIA NIM (`nvidia/nemotron-3.5-super-vl-120b-a12b`).

## Repository Architecture
```text
ecommerce-customer-purchase-prediction/
├── CLAUDE.md
├── CONTEXT.md
├── netlify.toml
├── requirements.txt
├── .gitignore
├── data/                                # Raw input dataset (~10,000 customer records)
├── src/                                 # Modular Python ML & analytics pipeline
│   ├── __init__.py
│   ├── config.py                        # Paths, random seed (42), feature & threshold settings
│   ├── data_loader.py                   # Schema inspection, ingestion, target normalization
│   ├── preprocess.py                    # Leak-free ColumnTransformer (imputation, outlier capping, scaling, encoding)
│   ├── train_evaluate.py                # Logistic Regression training, StratifiedKFold CV, metrics & diagnostics
│   ├── export_artifacts.py              # Exports verified JSON metrics & model weights for Next.js
│   └── generate_report.py               # Generates executive PDF report with high-DPI charts
├── notebooks/
│   └── ecommerce_purchase_prediction.ipynb
├── reports/
│   ├── figures/                         # High-resolution PNG charts (EDA, ROC, PR, Confusion Matrix, Odds Ratios)
│   └── ecommerce_purchase_prediction_report.pdf
├── tests/                               # Automated pytest verification suite
│   ├── test_preprocessing.py
│   ├── test_model_pipeline.py
│   └── test_dashboard_exports.py
└── dashboard/                           # Next.js App Router + Tailwind + NVIDIA NIM frontend
    ├── package.json
    ├── public/
    │   └── data/                        # Single-source-of-truth JSON files exported by Python
    └── src/
        ├── app/
        │   ├── page.tsx
        │   └── api/ai-insights/route.ts # NVIDIA NIM executive analyst endpoint
        └── components/                  # KPI cards, EDA charts, ROC/Confusion Matrix, Propensity Simulator, AI panel
Core Engineering & ML Rules
Python as Single Source of Truth: All descriptive statistics, conversion rates, evaluation metrics, ROC/PR curve coordinates, and model parameters MUST be computed in Python and exported as JSON to dashboard/public/data/. Never hardcode or approximate metrics in TypeScript.
Zero Data Leakage: Perform a stratified 80/20 train-test split (random_state=42) before fitting imputers, outlier cappers, scalers (StandardScaler), or categorical encoders (OneHotEncoder). Encapsulate all transformations inside a scikit-learn Pipeline / ColumnTransformer.
Primary Model Mandate: Logistic Regression (sklearn.linear_model.LogisticRegression) is the primary classification model. Evaluate and report Accuracy, Precision, Recall, F1-Score, and ROC-AUC on the held-out test set alongside 5-fold StratifiedKFold cross-validation scores, confusion matrix counts, and feature odds ratios ($\exp(\beta)$).
Deterministic Frontend Inference: Export the fitted scaler parameters (mean_, scale_), one-hot encoder feature map, logistic regression coefficients (coef_), intercept (intercept_), and optimal F1/Youden decision threshold to dashboard/public/data/model_artifacts.json so the dashboard's interactive Purchase Propensity Simulator reproduces exact scikit-learn predict_proba outputs client-side.
Executive-Ready Copy: All dashboard labels, tooltips, AI prompts, and PDF report sections must use clear, jargon-free business language tailored for marketing and e-commerce leadership.
NVIDIA NIM Integration: Use nvidia/nemotron-3.5-super-vl-120b-a12b via https://integrate.api.nvidia.com/v1/chat/completions (NVIDIA_API_KEY environment variable) in the Next.js API route. Ground every AI response strictly in the verified JSON summaries passed in context.
Automated Verification: Every pipeline stage must pass pytest checks covering schema integrity, post-preprocessing null/outlier bounds, minimum ROC-AUC/F1 quality gates, and JSON export parity.
Commands
Run full Python pipeline: python -m src.train_evaluate && python -m src.export_artifacts && python -m src.generate_report
Run test suite: pytest -v
Run dashboard locally: cd dashboard && npm install && npm run dev
Build dashboard for Netlify: cd dashboard && npm run build