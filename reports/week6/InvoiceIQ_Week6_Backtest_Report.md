# InvoiceIQ Week 6 - Chronological Time-Based Back-Test

## Objective

Evaluate cash-flow forecasting performance using a chronological out-of-time test period. Training outcomes end before the test outcome period begins. Invoice-level overlap between opening cohorts is possible.

## Methodology

- Training origin: 2025-03-31
- Training outcome windows: 30, 60 and 90 days after the training origin.
- Test origin: 2025-06-30
- Test outcome windows: 30, 60 and 90 days after the test origin.
- Training collection rates are applied to the test cohort's opening
  outstanding balances.
- Currencies are evaluated separately. No foreign exchange conversion
  or cross-currency aggregation is performed.

## Forecast evaluation

Forecast = Test opening outstanding x Training amount collection rate.

Forecast error = Forecast collection - Actual collection.

MAE = Mean absolute forecast error.

RMSE = Root mean squared forecast error.

WAPE = Sum of absolute forecast errors / Sum of actual collections x 100.

## Currency-wise results

| currency   |   horizon_rows |         MAE |        RMSE |   WAPE_pct |
|:-----------|---------------:|------------:|------------:|-----------:|
| AUD        |              3 | 11041014.57 | 11043624.30 |      14.76 |
| CAD        |              3 | 13863717.93 | 13864900.83 |      21.46 |
| EUR        |              3 | 26573766.18 | 26585619.00 |      19.12 |
| GBP        |              3 | 15815312.67 | 15817998.68 |      17.31 |
| INR        |              3 | 44175595.36 | 44194987.91 |      15.72 |
| USD        |              3 | 54659251.43 | 54739685.14 |      20.07 |

## Important limitations

1. The dataset contains no verified positive late-payment labels.
   Therefore, this back-test evaluates aggregate cash collections,
   not calibrated individual late-payment probabilities.

2. Cancelled invoices are excluded because a reliable cancellation
   timestamp is unavailable. This can introduce historical cohort bias.

3. Verified payment dates are available through 2026-03-01. The test
   outcome window ends on 2025-09-28. Calendar coverage is available,
   but this does not independently prove that every possible payment
   outcome was captured.

4. Collection rates are based on historical aggregate amounts, not
   individual payment probabilities.

5. Currency metrics are not directly comparable as absolute MAE/RMSE
   values because currencies have different units and scales.

6. This is a single chronological train/test split. Results may not
   generalize to other economic periods or customer populations.

## Interpretation

Lower MAE, RMSE and WAPE indicate better aggregate collection forecasts.
A positive forecast error means the model overestimated collections;
a negative forecast error means it underestimated collections.

## Generated files

- data/processed/week6/week6_backtest_cohort_statistics.csv
- data/processed/week6/week6_time_based_backtest_results.csv
- data/processed/week6/week6_backtest_error_summary.csv


## Data coverage audit

- Source records: 2,000,000
- Invoice date range: 2024-01-01 to 2025-12-31
- Latest verified payment date: 2026-03-01
- Test payment window: 2025-07-01 to 2025-09-28
- Recorded payments across the full dataset during test window: 167,381
- Recorded payment amount across currencies: 5,682,717,208.74 (not aggregated as a financial KPI).

