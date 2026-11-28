# InvoiceIQ – Week 4: Classification Models & Evaluation Report

**Project:** InvoiceIQ – Invoice Payment Delay & Cash-Flow Intelligence Platform
**Organization:** Orvians Technologies
**Report:** Week 4 – Classification Models
**Date:** 28 November 2026

---

## 1. Executive Summary

The original Week 4 objective was to predict whether an invoice would be paid late.

An audit of the available raw and cleaned datasets found **zero verified paid-after-due-date invoices**. Consequently, the requested true late-payment classification target could not be trained or evaluated honestly.

An alternative experiment was conducted with the explicitly limited target:

**Invoice Recorded Overdue-Status Classification**

The experiment attempts to classify whether an invoice has `Overdue` as its recorded `payment_status`, using invoice-time information. The dataset does not provide a timestamp for when the payment status was recorded. Therefore, this experiment must not be interpreted as a verified prediction of future overdue status or actual late payment.

Three classification approaches were evaluated: Logistic Regression, Random Forest, and XGBoost. A majority-class baseline was also established.

The tuned XGBoost model achieved a final test ROC-AUC of approximately 0.4994 and PR-AUC of approximately 0.0997, against a positive-class prevalence of approximately 9.99%. These results indicate no meaningful predictive discrimination.

**Conclusion:** The experimental model is not suitable for operational deployment or reliable invoice-level risk scoring.

---

## 2. Original Target Audit and Data Limitation

The original target was intended to identify invoices paid after their due dates.

The dataset audit found:

| Dataset | Paid invoices | Paid early | Paid on time | Paid late |
|---|---:|---:|---:|---:|
| Raw training data | 1,700,035 | 1,632,697 | 67,338 | 0 |
| Raw test data | 1,358,819 | 1,305,067 | 53,752 | 0 |
| Combined | 3,058,854 | 2,937,764 | 121,090 | 0 |

There are no verified positive examples for the original late-paid target.

The unpaid `Overdue` status was not relabelled as a confirmed late payment. Doing so would change the meaning of the original target.

### Alternative experiment target

For this exploratory experiment:

- Target value `1`: `payment_status == "Overdue"`
- Target value `0`: all other recorded payment statuses

This target represents a recorded status category, not a verified future outcome.

The status-recording timestamp is unavailable. This is a fundamental limitation of the experiment.

---

## 3. Data Preparation and Chronological Split

The original training and test CSV files were used.

| Dataset partition | Date period | Records |
|---|---|---:|
| Training | 2019–2022 | 2,000,456 |
| Validation | 2023 | 499,544 |
| Final test | 2024–2025 | 2,000,000 |

The final test dataset was kept separate from model training and tuning.

### Target distribution

| Partition | Not Overdue (0) | Overdue (1) | Positive rate |
|---|---:|---:|---:|
| Training | 1,800,725 | 199,731 | 9.98% |
| Validation | 449,561 | 49,983 | 10.01% |
| Final test | 1,800,223 | 199,777 | 9.99% |

No missing values were found in the prepared training and validation features or in the final test features.

### Selected features

**Numeric features:**
- Invoice year, month, weekday and day
- Month-end indicator
- Invoice-to-due-date days
- Quantity
- Unit price
- Discount percentage
- Tax percentage
- Subtotal
- Discount amount
- Tax amount
- Shipping cost
- Total amount

**Categorical features:**
- Customer country
- Customer state
- Customer city
- Product category
- Currency
- Payment method
- Order channel

Payment method and order channel were assumed to be known at invoice issue time.

Identifiers and personal information were excluded from the model features. Target-derived and payment-outcome fields were also excluded, including payment status, payment date, `is_overdue`, `paid_late_flag`, `days_to_pay`, `payment_delay_days`, `is_paid`, `is_open`, and `overdue_target`.

### Preprocessing

- Numeric columns: median imputation and StandardScaler.
- Categorical columns: most-frequent imputation and OneHotEncoder with unknown-category handling.
- Preprocessing was fitted on the relevant training data and applied to validation/test data.
- During time-aware tuning, preprocessing was fitted independently inside each fold.

---

## 4. Majority-Class Baseline

A `DummyClassifier` using the most-frequent class was used as the baseline.

| Metric | Validation |
|---|---:|
| Accuracy | 0.8999 |
| Precision | 0.0000 |
| Recall | 0.0000 |
| F1 | 0.0000 |
| ROC-AUC | 0.5000 |
| PR-AUC | 0.1001 |

The baseline predicts every invoice as Not Overdue. Its high accuracy is driven by the approximately 90% majority class, while it fails to identify any Overdue invoices.

---

## 5. Classification Model Experiments

Three models were evaluated using the same prepared feature definitions and 2023 validation period.

### 5.1 Logistic Regression

Configuration:
- Class balancing enabled.
- Maximum iterations: 300.
- Saga solver.
- Random state: 42.
- Trained using the full training set.

### 5.2 Random Forest

Configuration:
- 100 estimators.
- Maximum depth: 15.
- Minimum samples per leaf: 10.
- Square-root feature selection.
- Balanced subsample class weights.
- Trained using a stratified 200,000-record training sample.

### 5.3 Initial XGBoost

Configuration:
- 200 estimators.
- Maximum depth: 6.
- Learning rate: 0.05.
- Subsample: 0.8.
- Column sample by tree: 0.8.
- Binary logistic objective.
- Histogram tree method.
- Class imbalance adjustment using `scale_pos_weight`.
- Trained using the same stratified 200,000-record sample.

### Initial validation comparison

| Model | Training data | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Majority baseline | Full | 0.8999 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1001 |
| Logistic Regression | Full | 0.4617 | 0.1001 | 0.5480 | 0.1692 | 0.4998 | 0.0999 |
| Random Forest | 200K sample | 0.8482 | 0.0971 | 0.0623 | 0.0759 | 0.4978 | 0.0993 |
| Initial XGBoost | 200K sample | 0.6301 | 0.0994 | 0.3347 | 0.1533 | 0.4986 | 0.0997 |

The training sample sizes differ, so this is an exploratory comparison rather than a perfectly controlled comparison of training conditions.

All three models produced ROC-AUC values close to 0.50 and PR-AUC values close to the positive-class prevalence. No meaningful discrimination was demonstrated.

---

## 6. Time-Aware Hyperparameter Tuning

A limited exploratory XGBoost tuning experiment was performed on a 200,000-record sample.

The sample contained 50,000 records from each training year, 2019 through 2022.

### Expanding-window folds

| Fold | Training period | Training records | Validation period | Validation records |
|---|---|---:|---|---:|
| 1 | 2019–2020 | 100,000 | 2021 | 50,000 |
| 2 | 2019–2021 | 150,000 | 2022 | 50,000 |

The folds preserve chronological order. Preprocessing was fitted independently within each fold.

### Configurations tested

| Configuration | Estimators | Max depth | Learning rate | Min child weight | Mean ROC-AUC | Mean PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Config 1 | 100 | 3 | 0.05 | 5 | 0.4976 | 0.0989 |
| Config 2 | 150 | 4 | 0.05 | 5 | 0.5005 | 0.0997 |
| Config 3 | 100 | 5 | 0.03 | 10 | 0.4971 | 0.0991 |
| Config 4 | 150 | 3 | 0.10 | 10 | 0.4994 | 0.0997 |

Config 2 was selected as the best exploratory configuration based on the mean fold metrics.

It did not demonstrate useful predictive performance.

The final experimental pipeline was fitted on the 200,000-record tuning sample. It was not refitted on the full 2,000,456-record training partition after tuning.

Selected configuration:
- 150 estimators
- Maximum depth: 4
- Learning rate: 0.05
- Minimum child weight: 5
- Class imbalance adjustment using the tuning sample

---

## 7. Tuned XGBoost: Validation and Final Test Evaluation

The tuned pipeline was evaluated on the 2023 validation partition and the untouched 2024–2025 final test partition.

| Metric | 2023 Validation | 2024–2025 Final Test |
|---|---:|---:|
| Accuracy | 0.560497 | 0.560956 |
| Precision | 0.099977 | 0.099766 |
| Recall | 0.423944 | 0.423177 |
| F1 | 0.161798 | 0.161466 |
| ROC-AUC | 0.499816 | 0.499427 |
| PR-AUC | 0.100193 | 0.099672 |
| Brier Score | 0.247133 | 0.247152 |

### Final test confusion matrix

Rows represent actual classes and columns represent predicted classes.

| | Predicted Not Overdue | Predicted Overdue |
|---|---:|---:|
| Actual Not Overdue | 1,037,372 | 762,851 |
| Actual Overdue | 115,236 | 84,541 |

The model generated a large number of false positive classifications. It also missed 115,236 actual Overdue-status records.

Although validation and test metrics are very similar, both show random-level discrimination. Similarity between the two periods does not establish predictive usefulness.

---

## 8. Threshold Analysis

Thresholds were examined on the 2023 validation probabilities.

| Threshold | Precision | Recall |
|---|---:|---:|
| 0.10 | 0.1001 | 1.0000 |
| 0.20 | 0.1001 | 1.0000 |
| 0.30 | 0.1001 | 1.0000 |
| 0.40 | 0.1001 | 0.9989 |
| 0.50 | 0.1000 | 0.4239 |

Lower thresholds classified nearly every invoice as Overdue. The 0.50 threshold still produced a high number of false positives.

No threshold demonstrated a useful precision-recall balance. Therefore, no operational decision threshold is recommended.

---

## 9. Probability Calibration

The tuned model's validation Brier score was 0.247133 and its final test Brier score was 0.247152.

The observed overdue rate was approximately 10%, while predicted probabilities were concentrated around approximately 46%–53%.

This indicates substantial overestimation of the recorded Overdue-status frequency. The model's probabilities should not be treated as reliable invoice-level risk estimates.

No production calibration claim is made.

---

## 10. Error Analysis

The notebook includes:
- False positive and false negative counts.
- Error-category percentages.
- Descriptive error patterns by currency.
- Descriptive error patterns by payment method.
- Descriptive error patterns by order channel.
- Descriptive error patterns by product category.

These analyses are descriptive. They do not establish causal relationships or prove why individual predictions were incorrect.

The final test confusion matrix shows that false positives substantially outnumber true positives. False negatives also remain material.

No confidential invoice identifiers or personal information are required for the reported analysis.

---

## 11. Evaluation Figures

The following figures were generated and saved in `reports/figures/`:

1. [ROC Curve](figures/Week4_ROC_Curve.png)
2. [Precision-Recall Curve](figures/Week4_Precision_Recall_Curve.png)
3. [Final Test Confusion Matrix](figures/Week4_Confusion_Matrix.png)
4. [Probability Calibration Curve](figures/Week4_Calibration_Curve.png)

---

## 12. Saved Model Artifact

The fitted experimental pipeline, including preprocessing and the XGBoost classifier, was saved using Joblib.

**Artifact:**

`models/InvoiceIQ_Week4_Tuned_XGBoost_Experimental.joblib`

File size at save time: approximately 0.26 MB.

The saved artifact was reloaded and tested on 100 sample records. Its predicted probabilities matched those of the original in-memory pipeline.

This confirms artifact serialization and reload consistency; it does not establish model quality or production readiness.

---

## 13. Limitations

1. The original dataset contains no verified paid-after-due-date positive examples.
2. The alternative target is a recorded payment-status category, not a confirmed future overdue outcome.
3. The timestamp at which payment status was recorded is unavailable.
4. Payment method and order channel were assumed to be known at invoice issue time.
5. The final tuned pipeline was trained on a 200,000-record sample rather than refitted on the full training partition.
6. Time-aware tuning used two expanding-window folds on sampled yearly data.
7. All evaluated models showed ROC-AUC close to 0.50 and PR-AUC close to the positive-class prevalence.
8. Predicted probabilities were poorly calibrated.
9. No operational threshold or production deployment recommendation is justified by these results.

---

## 14. Conclusion

Week 4's classification workflow was implemented as an exploratory recorded overdue-status classification experiment because the original dataset did not contain verified late-paid positive examples.

The workflow included:
- Data auditing and target definition.
- Chronological training, validation and test separation.
- Majority-class baseline.
- Logistic Regression, Random Forest and XGBoost experiments.
- Class-imbalance handling.
- Limited time-aware hyperparameter tuning.
- Validation and untouched final test evaluation.
- Threshold analysis.
- Calibration assessment.
- Error analysis.
- Model serialization and reload verification.

The experiment did not produce a useful predictive model. This is an honest and important finding rather than evidence of a successful late-payment prediction system.

A future true late-payment model requires a dataset containing reliable invoice due dates, actual payment dates, verified late-payment examples, and clear outcome timestamps.

**Final status:** Experimental workflow completed; predictive performance insufficient for operational use.
