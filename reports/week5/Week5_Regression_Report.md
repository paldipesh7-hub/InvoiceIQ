# InvoiceIQ Week 5 - Regression & Payment Date Prediction

## Objective
Predict the signed number of days between an invoice due date and its actual payment date, then calculate an expected payment date.

## Data and alignment
- Reused Week 3 transformed feature matrices and 193-feature catalogue.
- Chronological train: 2024-01-01 to 2024-12-31 (680,398 verified paid invoices).
- Validation: 2025-01-01 to 2025-06-30 (336,301 verified paid invoices).
- Test: 2025-07-01 to 2025-12-31 (342,120 verified paid invoices).
- Invoice IDs, due dates, matrix row counts, and target values were validated before training.
- Existing Week 3 preprocessor was loaded for provenance; matrices were already transformed, so they were not transformed a second time.

## Target interpretation and limitation
The target is `payment_date_clean - due_date` in days. Negative values mean early payment, zero means payment on the due date, and positive values would mean late payment.
The verified target contains no positive values in train, validation, or test. Consequently, this dataset supports evaluation of early/on-time payment offsets only. It cannot establish reliable late-payment prediction.

## Models
Mean and median baselines, Ridge Regression, Random Forest Regressor, and Gradient Boosting Regressor were compared using validation MAE, RMSE, and R-squared.
Ridge used all training rows. Tree models used deterministic 100,000-row samples for resource control. The selected model was refitted on train+validation; tree-based final fits used up to 120,000 rows. These sample sizes are disclosed for reproducibility.
Selected model: **Ridge Regression**

## Final untouched test metrics
- MAE: 7.7445 days
- RMSE: 9.8384 days
- R-squared: 0.3460

## Expected payment date
Expected payment date = due date + rounded predicted signed payment offset. The complete test prediction table is saved as `expected_payment_date_test_results.csv`.

## Delay buckets
Actual and predicted signed offsets are bucketed as On time (offset <= 0), 1-30 days late, 31-60 days late, and 60+ days late. Actual late buckets are empty because the verified target contains no positive delays. Predicted late buckets, if any, are model extrapolations and are not validated by observed late outcomes.

## Probability
Late-payment probability is deliberately unavailable. A regression prediction is not a calibrated probability, and the verified training data contains no positive late-payment examples.

## Error analysis
Residual = actual offset - predicted offset. See residual plots and diagnostic CSVs for the test residual distribution, amount bands, and customer countries.

## Artifacts
- `models/week5/InvoiceIQ_Week5_Selected_Regression_Model.joblib`
- `reports/week5/validation_model_comparison.csv`
- `reports/week5/final_test_metrics.json`
- `reports/week5/expected_payment_date_test_results.csv`
- `reports/week5/payment_delay_bucket_distribution.csv`
- `reports/week5/test_residual_analysis.csv`
- `reports/week5/residuals_by_customer.csv`
- `reports/week5/residuals_by_customer_country.csv`
- `reports/week5/residuals_by_invoice_amount.csv`
- `reports/week5/residuals_by_payment_term_proxy.csv`
- `reports/figures/week5/*.png`

## Reusable lookup
The script exposes `lookup_invoice(invoice_id)` for invoice IDs in the test lookup population. It returns the predicted offset and expected payment date. Late probability remains unavailable.
