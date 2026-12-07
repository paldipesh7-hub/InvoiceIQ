# InvoiceIQ – Invoice Payment Delay & Cash-Flow Intelligence Platform

## Project Overview

InvoiceIQ is an AI/ML project focused on analysing invoice and payment information to understand payment behaviour, identify overdue invoices, and support cash-flow intelligence.

This project is being developed as part of an 8-week AI/ML internship.

## Week 1 – Data Collection and Cleaning

The objective of Week 1 was to transform raw invoice data into a clean, structured and analysis-ready dataset.

### Dataset Information

- Total records: 2,000,000
- Original columns: 31
- Cleaned columns: 39
- Missing values in original columns: 0
- Duplicate invoice IDs: 0
- Duplicate complete rows: 0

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

This limitation has been documented and must be considered during future modelling.

### New Columns Created

- payment_date_clean
- invoice_to_due_days
- days_to_pay
- payment_delay_days
- paid_late_flag
- is_paid
- is_open
- overdue_target

### Project Structure

```text
InvoiceIQ/
│
├── data/
│   ├── raw/
│   └── cleaned/
│
├── notebooks/
│
├── scripts/
│
├── models/
│
├── reports/
│
└── README.md
```

### Week 1 Deliverables

- Cleaned invoice dataset
- Data dictionary
- Data cleaning log
- Data cleaning Jupyter Notebook
- Project documentation

## Week 2 – Exploratory Data Analysis (EDA)

The objective of Week 2 was to analyse the cleaned invoice dataset, understand payment behaviour, identify outstanding invoices, and extract meaningful business insights that can support future predictive modelling.

### EDA Activities

1. Analysed the overall invoice distribution and financial amounts.
2. Studied payment behaviour using Days to Pay and Payment Delay.
3. Analysed invoice payment statuses: Paid, Pending, Overdue and Cancelled.
4. Examined outstanding invoice balances separately across currencies.
5. Performed customer-level and country-level payment analysis.
6. Analysed monthly invoice volume and payment trends.
7. Conducted outstanding invoice ageing analysis.
8. Examined correlations between numerical features.
9. Identified potential features and targets for future machine learning models.
10. Documented business insights, data limitations and modelling considerations.

### Key Dataset Findings

- Total invoices analysed: 2,000,000
- Total original columns: 31
- Engineered columns: 39
- Verified paid invoices: 1,358,819
- Pending invoices: 341,015
- Overdue invoices: 199,777
- Cancelled invoices: 100,389
- Outstanding invoices (Pending + Overdue): 540,792

### Important Analytical Findings

- Approximately 67.94% of invoices were marked as Paid.
- Approximately 27.04% of invoices were classified as outstanding.
- Average Days to Pay for verified paid invoices was 15 days.
- The average Payment Delay was approximately -15.02 days, indicating early payment behaviour.
- No verified positive payment-delay examples were found among paid invoices.
- Outstanding balances were analysed separately by currency to avoid misleading cross-currency aggregation.
- Approximately 87.14% of past-due outstanding invoices fell into the 90+ days ageing category, using a provisional analysis cutoff of 31 December 2025.

### Business Insights and Visualisations

The analysis included:

- Invoice amount distribution across currencies.
- Days to Pay and Payment Delay distributions.
- Outstanding invoice ageing analysis.
- Invoice amount versus payment delay.
- Country-wise payment behaviour.
- Monthly invoice volume and payment trends.
- Customer-level overdue-status analysis.
- Correlation analysis between numerical features.

### Machine Learning Considerations

The EDA identified potential directions for future machine learning development, including:

- Invoice payment-status classification.
- Outstanding invoice analysis.
- Customer payment behaviour analysis.
- Cash-flow and outstanding-balance intelligence.

**Important limitation:** The dataset does not contain verified positive late-payment examples among paid invoices. Therefore, a reliable model for predicting actual late payments cannot be developed from the current verified paid-payment outcomes alone. Additional representative labelled data may be required.

Payment Delay and Days to Pay must also be excluded from features used for predictions made before payment, as these values depend on future payment information and could cause data leakage.

### Week 2 Deliverables

- Exploratory Data Analysis Jupyter Notebook.
- EDA report and business insights.
- Data visualisation charts.
- Customer, country and payment-status analysis.
- Outstanding invoice ageing analysis.
- Machine learning feasibility observations.
- Project documentation and submission report.

## Week 3 – Feature Engineering and ML Dataset Preparation

The objective of Week 3 was to transform the cleaned invoice dataset into machine-learning-ready features while maintaining chronological separation, preventing data leakage, and preparing datasets for regression modelling.

### Feature Engineering Activities

1. Created invoice time-based features, including invoice month, weekday, month-end indicator and payment-term days.
2. Generated historical customer behaviour features using only eligible previous invoices and payment records.
3. Created customer and same-currency historical amount features.
4. Developed amount buckets using quartile boundaries calculated exclusively from the training dataset.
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

The quartile boundaries were calculated using training data only:

- Q1: 9,487.945
- Q2: 25,372.315
- Q3: 51,515.99

The same boundaries were applied to the training, validation and testing datasets.

### Leakage Prevention and Validation

- Chronological splitting was used to preserve the time order of invoices.
- Preprocessing components were fitted using training data only.
- Historical customer features used eligible earlier records.
- Same-day records were excluded from historical calculations.
- Outcome-related columns were excluded from model predictors.
- An independent point-in-time audit checked 1,000 feature comparisons, with zero failures.
- Saved deliverables passed all nine reload verification checks.

### Week 3 Deliverables

The following 13 files were saved in `data/processed/`:

- X_train.npz
- X_validation.npz
- X_test.npz
- y_train.npy
- y_validation.npy
- y_test.npy
- feature_catalogue.csv
- detailed_feature_catalogue.csv
- preprocessor.joblib
- sales_rep_frequency_map.joblib
- chronological_split_summary.csv
- leakage_audit.csv
- amount_bucket_config.joblib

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

## Week 4 – Classification Models and Evaluation

The objective of Week 4 was to develop and evaluate classification models for invoice payment risk.

### Original Target Feasibility Audit

The original objective was to predict whether an invoice would be paid after its due date.

An audit of the available raw and cleaned datasets found zero verified paid-after-due-date examples. Therefore, the original true late-payment classification target could not be trained or evaluated reliably.

Rather than inventing positive labels or treating unpaid overdue invoices as confirmed late payments, an alternative experiment was conducted.

### Alternative Experiment: Invoice Recorded Overdue-Status Classification

The alternative experiment classified whether an invoice had `Overdue` as its recorded `payment_status`, using invoice-time information.

**Important limitation:** The dataset does not contain a timestamp indicating when the payment status was recorded. Therefore, this experiment is not proof of future overdue prediction or actual late-payment prediction.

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

## Week 5 – Regression and Payment Date Prediction

The objective of Week 5 was to develop regression models that estimate the signed payment offset in days and use the predicted offset to calculate an expected payment date.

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

Before training, the Week 3 feature matrices, target arrays and invoice metadata were checked for consistency.

| Dataset | Verified paid records | Invoice Date Range |
|---|---:|---|
| Training | 680,398 | 2024-01-01 to 2024-12-31 |
| Validation | 336,301 | 2025-01-01 to 2025-06-30 |
| Testing | 342,120 | 2025-07-01 to 2025-12-31 |

The final feature matrices contained 193 transformed features.

Invoice IDs, due dates, target values and row alignment were validated. The existing Week 3 preprocessor was retained for provenance; the already-transformed matrices were not transformed a second time.

### Target Distribution and Important Limitation

The verified paid-invoice target had the following distribution:

| Split | Negative (Early) | Zero (On Due Date) | Positive (Late) |
|---|---:|---:|---:|
| Training | 653,476 | 26,922 | 0 |
| Validation | 322,994 | 13,307 | 0 |
| Testing | 328,597 | 13,523 | 0 |

The target ranged from -60 to 0 days in all three splits.

**Important limitation:** No verified positive late-payment examples were present in the training, validation or test targets. Therefore, Week 5 evaluates early/on-time payment offset regression only. It does not establish a validated late-payment forecasting capability.

### Models Evaluated

The following models and baselines were compared:

- Mean baseline.
- Median baseline.
- Ridge Regression.
- Random Forest Regressor.
- Gradient Boosting Regressor.

The models were evaluated using validation MAE, RMSE and R².

For resource control, the tree-based models used deterministic 100,000-row training samples. Ridge Regression used all available training rows.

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

The expected payment date was calculated by adding the rounded predicted payment offset to the invoice due date.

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

This result must not be interpreted as evidence that the model can reliably identify future late payments.

### Residual and Error Analysis

Residuals were calculated as:

`Residual = Actual Payment Offset - Predicted Payment Offset`

The analysis included:

- Predicted versus actual plot.
- Residuals versus predicted plot.
- Residual distribution plot.
- Target distribution plot.
- Residual analysis by customer.
- Residual analysis by customer country.
- Residual analysis by invoice amount.
- Residual analysis by payment-term proxy.

These outputs support further investigation of model error patterns.

### Invoice ID Lookup

A reusable invoice lookup helper was implemented to return:

- Invoice ID.
- Whether the invoice exists in the test lookup population.
- Predicted payment offset.
- Rounded predicted offset.
- Due date.
- Expected payment date.
- Actual payment information when available.
- Late-payment probability availability note.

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

Week 5 successfully delivered a regression workflow, validation-based model selection, final test evaluation, expected payment date calculations, an invoice lookup helper and residual diagnostics.

Ridge Regression outperformed the mean and median baselines on validation MAE and achieved a final test MAE of approximately 7.74 days.

However, the absence of verified positive late-payment examples remains a major data limitation. Model performance on genuinely late invoices is unknown. Additional representative late-payment data is required before developing and validating a reliable late-payment forecasting or probability model.

## Upcoming Work

Future tasks will follow the internship organisation's assigned requirements and subsequent project milestones.

---

**Project:** InvoiceIQ  
**Internship:** AI/ML Internship  
**Current Stage:** Week 5 – Regression and Payment Date Prediction