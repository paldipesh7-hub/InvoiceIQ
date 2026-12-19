# InvoiceIQ – Invoice Payment Delay & Cash-Flow Intelligence Platform

## Project Overview

InvoiceIQ is an AI/ML project focused on analysing invoice and payment information to understand payment behaviour, identify outstanding invoices, assess invoice risk, and support cash-flow intelligence.

The project is being developed as part of an 8-week AI/ML internship.

The project covers:

- Data collection, cleaning and validation.
- Exploratory Data Analysis (EDA).
- Feature engineering and leakage prevention.
- Classification experiments and evaluation.
- Payment-delay regression and expected payment date estimation.
- Invoice risk scoring and cash-flow forecasting.
- Explainable AI using SHAP.
- FastAPI development and automated API testing.

**Important:** The available dataset contains no verified positive late-payment examples among paid invoices. Consequently, the project documents the limitations of late-payment prediction rather than presenting unverified predictions as reliable outcomes.

---

# Week 1 – Data Collection and Cleaning

## Objective

Transform the original invoice dataset into a clean, structured and analysis-ready dataset.

### Dataset Information

| Attribute | Value |
|---|---:|
| Total records | 2,000,000 |
| Original columns | 31 |
| Cleaned columns | 39 |
| Missing values in original columns | 0 |
| Duplicate invoice IDs | 0 |
| Duplicate complete rows | 0 |

### Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook
- VS Code

### Data Cleaning Activities

1. Loaded the original invoice dataset using Pandas.
2. Inspected dataset dimensions and data types.
3. Checked missing values and duplicate records.
4. Converted invoice, due and payment dates into datetime format.
5. Checked invalid dates and impossible date combinations.
6. Checked negative financial values.
7. Validated subtotal and total amount calculations.
8. Standardised currency and text fields.
9. Created additional analytical columns.
10. Saved the cleaned dataset and documentation.

### Important Data Quality Finding

All Paid invoices have payment dates on or before their due dates. The dataset contains no Paid invoices with a positive payment delay.

Additionally, Pending, Overdue and Cancelled records have payment dates equal to their due dates. These dates have therefore not been treated as confirmed actual payment dates.

This limitation is documented and considered in subsequent modelling activities.

### New Columns Created

- `payment_date_clean`
- `invoice_to_due_days`
- `days_to_pay`
- `payment_delay_days`
- `paid_late_flag`
- `is_paid`
- `is_open`
- `overdue_target`

### Week 1 Deliverables

- Cleaned invoice dataset.
- Data dictionary.
- Data cleaning log.
- Data cleaning Jupyter Notebook.
- Project documentation.

---

# Week 2 – Exploratory Data Analysis (EDA)

## Objective

Analyse the cleaned invoice dataset, understand payment behaviour, identify outstanding invoices, and extract business insights that can support future machine learning development.

### EDA Activities

1. Analysed overall invoice distribution and financial amounts.
2. Studied payment behaviour using Days to Pay and Payment Delay.
3. Analysed payment statuses: Paid, Pending, Overdue and Cancelled.
4. Examined outstanding invoice balances separately across currencies.
5. Performed customer-level and country-level payment analysis.
6. Analysed monthly invoice volume and payment trends.
7. Conducted outstanding invoice ageing analysis.
8. Examined correlations between numerical features.
9. Identified potential features and targets for future machine learning models.
10. Documented business insights, data limitations and modelling considerations.

### Key Dataset Findings

| Metric | Value |
|---|---:|
| Total invoices analysed | 2,000,000 |
| Original columns | 31 |
| Engineered columns | 39 |
| Verified paid invoices | 1,358,819 |
| Pending invoices | 341,015 |
| Overdue invoices | 199,777 |
| Cancelled invoices | 100,389 |
| Outstanding invoices (Pending + Overdue) | 540,792 |

- Approximately 67.94% of invoices were marked as Paid.
- Approximately 27.04% were classified as outstanding.
- Average Days to Pay for verified paid invoices was 15 days.
- Average Payment Delay was approximately -15.02 days, indicating early payment behaviour.
- No verified positive payment-delay examples were found among paid invoices.
- Outstanding balances were analysed separately by currency to avoid misleading cross-currency aggregation.
- Approximately 87.14% of past-due outstanding invoices fell into the 90+ days ageing category, using a provisional analysis cutoff of 31 December 2025.

### Business Insights and Visualisations

- Invoice amount distribution across currencies.
- Days to Pay and Payment Delay distributions.
- Outstanding invoice ageing analysis.
- Invoice amount versus payment delay.
- Country-wise payment behaviour.
- Monthly invoice volume and payment trends.
- Customer-level overdue-status analysis.
- Correlation analysis between numerical features.

### Important Modelling Considerations

The dataset does not contain verified positive late-payment examples among paid invoices. Therefore, a reliable model for predicting actual late payments cannot be developed from the current verified paid-payment outcomes alone.

Payment Delay and Days to Pay must also be excluded from features used for predictions made before payment, as these values depend on future payment information and could cause data leakage.

### Week 2 Deliverables

- Exploratory Data Analysis Jupyter Notebook.
- EDA report and business insights.
- Data visualisation charts.
- Customer, country and payment-status analysis.
- Outstanding invoice ageing analysis.
- Machine learning feasibility observations.
- Project documentation and submission report.

---

# Week 3 – Feature Engineering and ML Dataset Preparation

## Objective

Transform the cleaned invoice dataset into machine-learning-ready features while maintaining chronological separation, preventing data leakage, and preparing datasets for regression modelling.

### Feature Engineering Activities

1. Created invoice time-based features, including invoice month, weekday, month-end indicator and payment-term days.
2. Generated historical customer behaviour features using eligible previous invoices and payment records.
3. Created customer and same-currency historical amount features.
4. Developed amount buckets using quartile boundaries calculated exclusively from training data.
5. Applied chronological train, validation and test splitting based on invoice dates.
6. Built numerical, categorical and frequency-encoding preprocessing pipelines.
7. Applied training-only imputation, scaling, categorical encoding and frequency mapping.
8. Audited predictor features for target leakage.
9. Saved sparse feature matrices, target arrays, preprocessing objects and feature catalogues.
10. Reloaded saved deliverables and verified their consistency.

### Chronological Data Split

| Dataset | Records | Invoice Date Range |
|---|---:|---|
| Training | 1,001,116 | 2024-01-01 to 2024-12-31 |
| Validation | 495,347 | 2025-01-01 to 2025-06-30 |
| Testing | 503,537 | 2025-07-01 to 2025-12-31 |

The regression datasets contain paid invoices with known payment-delay targets.

| Regression dataset | Records |
|---|---:|
| Training | 680,398 |
| Validation | 336,301 |
| Testing | 342,120 |

### Final ML Feature Set

The final pipeline contains 31 raw predictor columns before encoding.

| Raw feature group | Count |
|---|---:|
| Numerical | 20 |
| Categorical | 10 |
| Frequency encoded | 1 |
| Total | 31 |

After preprocessing, the final feature matrices contain 193 predictor features.

| Encoded feature group | Count |
|---|---:|
| Numerical | 20 |
| One-hot encoded categorical | 172 |
| Frequency encoded | 1 |
| Total | 193 |

The final feature matrices are stored in sparse CSR format.

### Amount Bucket Engineering

The total invoice amount was divided into four categories:

- Low Amount
- Medium Amount
- High Amount
- Very High Amount

Training-only quartile boundaries:

- Q1: 9,487.945
- Q2: 25,372.315
- Q3: 51,515.99

The same boundaries were applied to training, validation and testing datasets.

### Leakage Prevention and Validation

- Chronological splitting was used to preserve invoice time order.
- Preprocessing components were fitted using training data only.
- Historical customer features used eligible earlier records.
- Same-day records were excluded from historical calculations.
- Outcome-related columns were excluded from model predictors.
- An independent point-in-time audit checked 1,000 feature comparisons, with zero failures.
- Saved deliverables passed all nine reload verification checks.

### Week 3 Deliverables

The following 13 files were saved in `data/processed/`:

- `X_train.npz`
- `X_validation.npz`
- `X_test.npz`
- `y_train.npy`
- `y_validation.npy`
- `y_test.npy`
- `feature_catalogue.csv`
- `detailed_feature_catalogue.csv`
- `preprocessor.joblib`
- `sales_rep_frequency_map.joblib`
- `chronological_split_summary.csv`
- `leakage_audit.csv`
- `amount_bucket_config.joblib`

Additional documentation:

- Week 3 Feature Engineering Jupyter Notebook.
- Week 3 Feature Engineering Report.
- Updated project README.

### Important Modelling Limitation

The verified paid invoices contain no positive late-payment examples. The observed payment-delay target ranges from -60 to 0 days.

Therefore:

- A reliable paid-late classification model cannot currently be trained.
- Regression modelling is limited to observed early and on-time payment delays.
- Model performance on actual late payments cannot be established using the current dataset.
- Additional representative late-payment data may be required.

---

# Week 4 – Classification Models and Evaluation

## Objective

Develop and evaluate classification models for invoice payment risk.

### Original Target Feasibility Audit

The original objective was to predict whether an invoice would be paid after its due date.

An audit of the available raw and cleaned datasets found zero verified paid-after-due-date examples. Therefore, the original true late-payment classification target could not be trained or evaluated reliably.

Rather than inventing positive labels or treating unpaid overdue invoices as confirmed late payments, an alternative experiment was conducted.

### Alternative Experiment: Invoice Recorded Overdue-Status Classification

The alternative experiment classified whether an invoice had `Overdue` as its recorded `payment_status`, using invoice-time information.

The dataset does not contain a timestamp indicating when the payment status was recorded. Therefore, this experiment is not proof of future overdue prediction or actual late-payment prediction.

### Models Evaluated

- Majority-class baseline.
- Logistic Regression with balanced class weights.
- Random Forest with balanced subsampling.
- XGBoost with class weighting and exploratory time-aware hyperparameter tuning.

### Data Preparation and Evaluation

- Training period: 2019–2022.
- Validation period: 2023.
- Final test period: 2024–2025.
- Training and validation data were kept separate from the final test period.
- Predictors were restricted to invoice-time information.
- Outcome-related and post-invoice information was excluded from model predictors.
- Preprocessing was fitted within the training workflow.
- XGBoost tuning used a 200,000-row chronological sample and two expanding-window folds.

### Final Experimental Test Results

| Metric | Tuned XGBoost |
|---|---:|
| Accuracy | 0.5610 |
| Precision | 0.0998 |
| Recall | 0.4232 |
| F1-score | 0.1615 |
| ROC-AUC | 0.4994 |
| PR-AUC | 0.0997 |
| Brier Score | 0.2472 |

The actual positive-class prevalence in the final test dataset was approximately 9.99%.

The ROC-AUC was approximately 0.50 and PR-AUC was approximately equal to the positive-class prevalence. These results indicate no meaningful predictive discrimination. The experimental model is not suitable for operational deployment or reliable invoice-level risk scoring.

### Week 4 Deliverables

- `notebooks/InvoiceIQ_Week4_Classification_Models.ipynb`
- `reports/InvoiceIQ_Week4_Classification_Models_Report.md`
- `models/InvoiceIQ_Week4_Tuned_XGBoost_Experimental.joblib`
- ROC curve, precision-recall curve, confusion matrix and calibration curve in `reports/figures/`

The saved experimental pipeline was reloaded and its predictions were verified.

### Week 4 Conclusion

Week 4 classification experiments and evaluation were completed using an explicitly documented alternative target because the original verified late-payment target was unavailable.

The results demonstrate the importance of representative labelled data, reliable outcome timestamps and honest evaluation before deploying predictive models.

---

# Week 5 – Regression and Payment Date Prediction

## Objective

Develop regression models that estimate the signed payment offset in days and use the predicted offset to calculate an expected payment date.

The experiment reused the validated Week 3 feature matrices and chronological train, validation and test datasets.

### Target Definition

The regression target was defined as:

`payment_delay_days = payment_date_clean - due_date`

Interpretation:

- Negative values represent early payments.
- Zero represents payment on the due date.
- Positive values would represent late payments.

The model predicts a signed payment offset in days, rather than a probability of late payment.

### Data and Alignment Validation

| Dataset | Verified paid records | Invoice Date Range |
|---|---:|---|
| Training | 680,398 | 2024-01-01 to 2024-12-31 |
| Validation | 336,301 | 2025-01-01 to 2025-06-30 |
| Testing | 342,120 | 2025-07-01 to 2025-12-31 |

The final feature matrices contained 193 transformed features.

Invoice IDs, due dates, target values and row alignment were validated. The existing Week 3 preprocessor was retained for provenance; the already-transformed matrices were not transformed a second time.

### Target Distribution

| Split | Negative (Early) | Zero (On Due Date) | Positive (Late) |
|---|---:|---:|---:|
| Training | 653,476 | 26,922 | 0 |
| Validation | 322,994 | 13,307 | 0 |
| Testing | 328,597 | 13,523 | 0 |

The target ranged from -60 to 0 days in all three splits.

**Important limitation:** No verified positive late-payment examples were present in the training, validation or test targets. Week 5 evaluates early/on-time payment offset regression only. It does not establish a validated late-payment forecasting capability.

### Models Evaluated

- Mean baseline.
- Median baseline.
- Ridge Regression.
- Random Forest Regressor.
- Gradient Boosting Regressor.

The models were evaluated using validation MAE, RMSE and R².

For resource control, tree-based models used deterministic 100,000-row training samples. Ridge Regression used all available training rows.

### Validation Model Comparison

| Model | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|
| Ridge Regression | 7.7451 | 9.8443 | 0.3442 |
| Gradient Boosting Regressor | 7.7467 | 9.8500 | 0.3434 |
| Random Forest Regressor | 7.7535 | 9.8619 | 0.3418 |
| Median Baseline | 9.2049 | 12.5304 | -0.0626 |
| Mean Baseline | 9.5309 | 12.1558 | -0.0000 |

Ridge Regression was selected because it achieved the lowest validation MAE.

The selected model was refitted using the combined training and validation data before final test evaluation.

### Final Test Results

| Metric | Ridge Regression |
|---|---:|
| MAE | 7.7445 days |
| RMSE | 9.8384 days |
| R² | 0.3460 |

The final model fit used 1,016,699 training and validation records. The test set was kept separate from model selection and fitting.

### Expected Payment Date Calculation

`Expected Payment Date = Due Date + Rounded Predicted Payment Offset`

The complete test prediction output includes:

- Invoice ID and invoice number.
- Due date and actual payment date.
- Actual payment offset.
- Predicted payment offset.
- Rounded predicted offset.
- Expected payment date.
- Actual and predicted delay buckets.

These expected dates are model estimates, not guaranteed payment dates.

### Delay Bucket Analysis

The predicted and actual offsets were grouped into:

- On time (offset ≤ 0).
- 1–30 days late.
- 31–60 days late.
- 60+ days late.

All 342,120 test records fell into the On time bucket for both actual and predicted offsets. The late buckets were empty because the verified test target contained no positive payment-delay examples.

### Invoice ID Lookup

A reusable invoice lookup helper was implemented to return invoice details, predicted payment offset, expected payment date and actual payment information when available.

**Late-payment probability is deliberately unavailable.** A regression output is not a calibrated probability, and the verified target contains no positive late-payment examples from which to establish a reliable late-risk probability.

### Week 5 Deliverables

**Notebook**

- `notebooks/InvoiceIQ_Week5_Regression_Payment_Date_Prediction.ipynb`

**Selected Model**

- `models/week5/InvoiceIQ_Week5_Selected_Regression_Model.joblib`

**Reports**

- `reports/week5/Week5_Regression_Report.md`
- `reports/week5/final_test_metrics.json`
- `reports/week5/target_distribution.json`

**Prediction and Lookup Outputs**

- `reports/week5/expected_payment_date_test_results.csv`
- `reports/week5/invoice_id_lookup_sample.csv`
- `reports/week5/payment_delay_bucket_distribution.csv`

**Error Analysis**

- `reports/week5/test_residual_analysis.csv`
- `reports/week5/residuals_by_customer.csv`
- `reports/week5/residuals_by_customer_country.csv`
- `reports/week5/residuals_by_invoice_amount.csv`
- `reports/week5/residuals_by_payment_term_proxy.csv`
- `reports/week5/validation_model_comparison.csv`

**Visualisations**

- `reports/figures/week5/predicted_vs_actual.png`
- `reports/figures/week5/residuals_vs_predicted.png`
- `reports/figures/week5/residual_distribution.png`
- `reports/figures/week5/target_distribution.png`

### Week 5 Conclusion

Week 5 delivered a regression workflow, validation-based model selection, final test evaluation, expected payment date calculations, an invoice lookup helper and residual diagnostics.

Ridge Regression achieved a final test MAE of approximately 7.74 days.

However, the absence of verified positive late-payment examples remains a major data limitation. Model performance on genuinely late invoices is unknown.

---

# Week 6 – Invoice Risk Scoring and Cash-Flow Forecasting

## Objective

Develop an invoice-level risk assessment workflow and an aggregate cash-flow forecasting module using the processed invoice data.

Week 6 extended the project from historical analysis and regression experiments towards operational risk visibility and financial planning.

### Invoice Risk Scoring

An additive, rule-based invoice risk score was implemented using the available invoice and customer-history information.

The score combines five components:

| Component | Maximum contribution |
|---|---:|
| Overdue days component | 45 |
| Customer overdue-history component | 25 |
| Invoice age component | 10 |
| Payment history component | 10 |
| Amount exposure component | 10 |
| **Total** | **100** |

The resulting score is constrained to a range of 0–100.

### Risk Categories

| Risk Score | Category |
|---|---|
| 0–35 | LOW |
| Above 35–65 | MEDIUM |
| Above 65 | HIGH |

The Week 6 invoice risk snapshot contained 500,722 open invoices.

| Risk Category | Invoice Count |
|---|---:|
| HIGH | 383,243 |
| MEDIUM | 46,394 |
| LOW | 71,085 |
| **Total** | **500,722** |

These categories represent a transparent rule-based assessment, not calibrated probabilities of future late payment.

### Customer Risk Analysis

A customer-level risk table was generated using customer and currency groupings.

The output includes:

- Customer ID and name.
- Currency.
- Risk score.
- Outstanding amount.
- Open invoice count.
- Average overdue days.
- Historical overdue share.
- Average payment delay.
- High-risk invoice count.
- Historical overdue percentage.
- Late-payment probability availability note.

Customer exposure is kept separate by currency to avoid combining incomparable financial amounts.

### Cash-Flow Forecasting

A cash-flow forecasting module was developed to estimate expected collections and remaining outstanding amounts across multiple forecasting horizons and scenarios.

The forecasting output covers:

- Six currencies: AUD, CAD, EUR, GBP, INR and USD.
- Three forecasting horizons: 30, 60 and 90 days.
- Three scenarios: BASE_CASE, BEST_CASE and WORST_CASE.

This produces 54 forecast records.

### Forecast Scenarios

- **BASE_CASE:** Uses the base collection-rate assumption.
- **BEST_CASE:** Applies a more favourable collection-rate assumption.
- **WORST_CASE:** Applies a less favourable collection-rate assumption.

The output includes opening invoice count, opening outstanding balance, historical collection rate, scenario collection-rate assumption, expected collection amount and expected remaining amount.

Forecast validation checked:

- Missing and negative forecast values.
- Scenario ordering: Best Case ≥ Base Case ≥ Worst Case.
- Forecast horizon ordering: 30 days ≤ 60 days ≤ 90 days.

The forecast estimates aggregate collection amounts. It does not generate calibrated individual invoice payment probabilities.

### Historical Backtesting

A time-based backtesting workflow was implemented to compare forecast estimates against observed collection outcomes.

| Backtest Attribute | Value |
|---|---|
| Training origin | 2025-03-31 |
| Testing origin | 2025-06-30 |
| Test period | 2025-07-01 to 2025-09-28 |
| Source rows | 2,000,000 |
| Latest verified payment date in source audit | 2026-03-01 |

The backtest includes currency-wise MAE, RMSE and WAPE.

| Currency | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| AUD | 11,041,014.57 | 11,043,624.30 | 14.76% |
| CAD | 13,863,717.93 | 13,864,900.83 | 21.46% |
| EUR | 26,573,766.18 | 26,585,619.00 | 19.12% |
| GBP | 15,815,312.67 | 15,817,998.68 | 17.31% |
| INR | 44,175,595.36 | 44,194,987.91 | 15.72% |
| USD | 54,659,251.43 | 54,739,685.14 | 20.07% |

These errors are currency-specific and should not be directly compared as raw monetary amounts across currencies.

### Week 6 Deliverables

**Scripts**

- `scripts/risk_scoring.py`
- `scripts/cash_flow_forecasting.py`
- `scripts/create_week6_forecast_chart.py`
- `scripts/week6_time_based_backtest.py`

**Processed Outputs**

- `data/processed/week6/invoice_risk_scores.csv`
- `data/processed/week6/customer_risk_table.csv`
- `data/processed/week6/cash_flow_forecast_30_60_90.csv`
- `data/processed/week6/current_outstanding_by_currency.csv`
- `data/processed/week6/historical_collection_patterns_30_60_90.csv`
- Week 6 backtesting outputs in `data/processed/week6/`

**Reports and Visualisations**

- `reports/week6/`
- `reports/week6/figures/InvoiceIQ_Week6_Cash_Flow_Forecast.png`

### Week 6 Limitations

- Risk scores are rule-based, not calibrated probabilities.
- No verified positive late-payment outcomes are available for reliable individual late-payment probability estimation.
- Cash-flow forecasts estimate aggregate collections rather than individual payment events.
- Backtesting uses a limited historical split and should not be treated as proof of future performance.
- Cancellations and data limitations must be considered when interpreting historical collection metrics.

### Week 6 Conclusion

Week 6 delivered invoice risk scoring, customer risk analysis, multi-currency cash-flow forecasts, scenario comparisons and historical backtesting.

The work provides transparent risk indicators and aggregate financial estimates while explicitly distinguishing rule-based scores from machine learning probabilities.

---

# Week 7 – Explainable AI (SHAP) and FastAPI

## Objective

Add explainability to the experimental machine learning workflow and expose InvoiceIQ functionality through a REST API with validation, error handling and automated tests.

Week 7 consists of two separate components:

1. SHAP-based explanations for the Week 4 experimental XGBoost classifier.
2. FastAPI endpoints that expose Week 6 invoice risk and cash-flow data.

These components use different explanation mechanisms and must not be interpreted as the same risk model.

## Part A – SHAP Explainability

### Model Used

The saved Week 4 experimental XGBoost pipeline was used for SHAP analysis.

The model receives 22 raw invoice-time features. Its preprocessing pipeline transforms these into 107 encoded features.

The original test dataset was used as the explanation data source. A deterministic sample was selected to keep the SHAP computation manageable.

### SHAP Analysis

The notebook produces four forms of explainability:

1. **Global Feature Importance:** Ranks features using their mean absolute SHAP contributions.
2. **Beeswarm Plot:** Displays the distribution and direction of feature contributions across sampled records.
3. **Waterfall Plot:** Explains the contributions for an individual invoice record.
4. **Force Plot:** Provides an interactive individual-record explanation in HTML format.

A top-five feature driver table is also generated with plain-language interpretations.

### SHAP Deliverables

**Notebook**

- `notebooks/InvoiceIQ_Week7_SHAP_Explainability.ipynb`

**Top Drivers**

- `reports/week7/Week7_SHAP_Top_Drivers.csv`

**Visualisations**

- `reports/week7/figures/Week7_SHAP_Global_Importance.png`
- `reports/week7/figures/Week7_SHAP_Beeswarm.png`
- `reports/week7/figures/Week7_SHAP_Waterfall.png`
- `reports/week7/figures/Week7_SHAP_Force_Plot.html`

All five expected output files were generated and verified.

### SHAP Interpretation and Limitations

SHAP values explain how features influence the output of the selected model. They do not prove causal relationships.

The Week 4 classifier uses recorded `payment_status == "Overdue"` as its experimental target, not verified future late-payment outcomes.

Its final test performance was:

- ROC-AUC: approximately 0.4994.
- PR-AUC: approximately 0.0997.
- Positive-class prevalence: approximately 9.99%.

These results indicate weak predictive discrimination.

Consequently, SHAP explanations are intended for model transparency and educational analysis. They do not establish that the classifier is suitable for operational late-payment prediction.

## Part B – FastAPI Development

### Objective

Expose invoice-level information, customer risk summaries, cash-flow forecasts and transparent invoice risk-score explanations through REST API endpoints.

### Technology Stack

- FastAPI
- Python
- Pandas
- Pydantic
- Uvicorn
- Pytest
- HTTPX

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check API health and data availability |
| GET | `/invoice/{invoice_id}` | Retrieve invoice risk information |
| GET | `/customers/risk` | Retrieve filtered and paginated customer risk records |
| GET | `/cashflow` | Retrieve cash-flow forecasts |
| GET | `/explain/{invoice_id}` | Return an invoice risk-score component breakdown |

### API Features

- Pydantic response validation.
- Query parameter validation.
- Currency, risk category and scenario filtering.
- Customer risk pagination.
- Support for 30-, 60- and 90-day forecast horizons.
- HTTP 404 handling for unknown invoice IDs.
- HTTP 422 handling for invalid query parameters.
- Cached dataset loading to avoid repeatedly loading the large CSV files.
- JSON-safe conversion of data values.

### Invoice Explanation Endpoint

The `/explain/{invoice_id}` endpoint returns the components of the Week 6 additive rule-based risk score.

It provides a transparent breakdown of the factors contributing to the invoice's rule-based score.

**Important distinction:** This endpoint is not a SHAP explanation. It does not calculate SHAP values or use the Week 4 XGBoost classifier.

### Running the API Locally

From the project root:

```powershell
cd "C:\Users\palar\OneDrive\Desktop\InvoiceIQ"
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies if required:

```powershell
pip install -r requirements.txt
```

Start the API:

```powershell
python -m uvicorn api.main:app --reload
```

Open the following URL in a browser:

```text
http://127.0.0.1:8000/docs
```

The Swagger UI provides interactive API documentation and allows endpoints to be tested directly.

### Automated API Testing

A Pytest suite was created in:

`tests/test_api.py`

The suite contains 11 tests covering:

- Health endpoint.
- Existing invoice retrieval.
- Unknown invoice handling.
- Customer risk retrieval.
- Customer risk pagination.
- Cash-flow forecast retrieval.
- All forecast records.
- Individual invoice explanation.
- Unknown invoice explanation.
- Invalid cash-flow horizon.
- Invalid customer risk limit.

**Latest verified test result:**

| Test Result | Count |
|---|---:|
| Tests collected | 11 |
| Passed | 11 |
| Failed | 0 |

The test run completed successfully. Deprecation warnings from the underlying testing and FastAPI lifecycle APIs were observed; they were warnings, not test failures.

### Week 7 Deliverables

**SHAP**

- `notebooks/InvoiceIQ_Week7_SHAP_Explainability.ipynb`
- `reports/week7/Week7_SHAP_Top_Drivers.csv`
- Four SHAP visualisation outputs.

**FastAPI**

- `api/main.py`
- `tests/test_api.py`

**Documentation and API Testing**

- API endpoint documentation available through Swagger UI at `/docs`.
- Automated test suite with 11 passing tests.

### Week 7 Conclusion

Week 7 added model explainability through SHAP and developed a REST API for accessing InvoiceIQ invoice, customer risk and cash-flow information.

The API exposes the Week 6 rule-based risk assessment and forecast outputs. SHAP separately explains the Week 4 experimental classifier.

The project continues to document the distinction between recorded overdue status, verified payment outcomes, rule-based risk scores and model-generated explanations.

---

# Project Structure

The following is the main project layout. Some folders contain additional reports, figures and generated data files.

```text
InvoiceIQ/
│
├── api/
│   └── main.py
│
├── data/
│   ├── raw/
│   ├── cleaned/
│   └── processed/
│       └── week6/
│
├── models/
│   ├── InvoiceIQ_Week4_Tuned_XGBoost_Experimental.joblib
│   └── week5/
│       └── InvoiceIQ_Week5_Selected_Regression_Model.joblib
│
├── notebooks/
│   ├── InvoiceIQ_Week2_EDA.ipynb
│   ├── InvoiceIQ_Week3_Feature_Engineering.ipynb
│   ├── InvoiceIQ_Week4_Classification_Models.ipynb
│   ├── InvoiceIQ_Week5_Regression_Payment_Date_Prediction.ipynb
│   └── InvoiceIQ_Week7_SHAP_Explainability.ipynb
│
├── reports/
│   ├── figures/
│   ├── week5/
│   ├── week6/
│   └── week7/
│       ├── figures/
│       └── Week7_SHAP_Top_Drivers.csv
│
├── scripts/
│   ├── risk_scoring.py
│   ├── cash_flow_forecasting.py
│   ├── create_week6_forecast_chart.py
│   └── week6_time_based_backtest.py
│
├── tests/
│   └── test_api.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualisation | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| API Development | FastAPI, Pydantic |
| API Server | Uvicorn |
| Testing | Pytest, HTTPX |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

---

# Overall Project Limitations

The following limitations are important when interpreting the results of InvoiceIQ:

1. The verified paid-invoice records contain no positive late-payment examples.
2. The Week 4 classifier uses recorded overdue status as an alternative experimental target and does not establish future late-payment prediction.
3. The Week 5 regression model evaluates early and on-time payment offsets only.
4. Week 6 invoice risk scores are rule-based indicators, not calibrated probabilities.
5. Cash-flow forecasts estimate aggregate collection amounts and not individual invoice payment probabilities.
6. Week 7 SHAP explanations describe the Week 4 experimental classifier, not the Week 6 rule-based risk engine.
7. Historical backtesting and test metrics do not guarantee future business performance.
8. Additional representative late-payment data and reliable outcome timestamps are required to develop and validate a dependable late-payment prediction system.

---

# Upcoming Work – Week 8

Future tasks will follow the internship organisation's assigned requirements and subsequent project milestones.

Potential areas for further development include:

- Final integration and validation of completed modules.
- Documentation improvements.
- API demonstration and submission preparation.
- Review of project limitations and future improvements.

These are future development areas, not claims of completed Week 8 work.

---

**Project:** InvoiceIQ  
**Internship:** AI/ML Internship  
**Current Stage:** Week 7 – Explainable AI (SHAP) and FastAPI
**Project Repository:** GitHub – `paldipesh7-hub/InvoiceIQ`
