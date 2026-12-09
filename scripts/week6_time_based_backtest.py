from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "cleaned"
    / "InvoiceIQ_Cleaned_Data.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "week6"
REPORT_DIR = ROOT / "reports" / "week6"

CHUNK_SIZE = 200_000
HORIZONS = [30, 60, 90]

TRAIN_ORIGIN = pd.Timestamp("2025-03-31")
TEST_ORIGIN = pd.Timestamp("2025-06-30")

ORIGINS = {
    "TRAIN": TRAIN_ORIGIN,
    "TEST": TEST_ORIGIN,
}


def collect_cohort_statistics():
    """
    Reconstruct historical open invoices at two origins.

    TRAIN origin: 2025-03-31
    TEST origin: 2025-06-30

    Collection rates are learned exclusively from the
    TRAIN cohort and evaluated on the separate TEST cohort.
    """

    usecols = [
        "invoice_id",
        "invoice_date",
        "payment_date_clean",
        "payment_status",
        "currency",
        "total_amount",
    ]

    stats = {
        name: {}
        for name in ORIGINS
    }

    for name in ORIGINS:
        stats[name]["OPENING"] = {}

        for horizon in HORIZONS:
            stats[name][horizon] = {}

    print("\nReading historical invoice data in chunks...")

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            DATA_PATH,
            usecols=usecols,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ),
        start=1,
    ):

        invoice_date = pd.to_datetime(
            chunk["invoice_date"], errors="coerce"
        )

        payment_date = pd.to_datetime(
            chunk["payment_date_clean"], errors="coerce"
        )

        amount = pd.to_numeric(
            chunk["total_amount"], errors="coerce"
        )

        status = chunk["payment_status"].astype("string")
        currency = chunk["currency"].astype("string")

        valid = (
            invoice_date.notna()
            & amount.notna()
            & currency.notna()
            & status.ne("Cancelled")
        )

        for cohort_name, origin in ORIGINS.items():

            # Reconstruct invoices open at the historical origin.
            open_mask = (
                valid
                & invoice_date.le(origin)
                & (
                    payment_date.isna()
                    | payment_date.gt(origin)
                )
            )

            if not open_mask.any():
                continue

            selected = pd.DataFrame({
                "currency": currency[open_mask].values,
                "amount": amount[open_mask].values,
                "payment_date": payment_date[open_mask].values,
            })

            grouped_open = selected.groupby("currency").agg(
                opening_invoice_count=("amount", "size"),
                opening_outstanding=("amount", "sum"),
            )

            for curr, row in grouped_open.iterrows():

                bucket = stats[cohort_name]["OPENING"].setdefault(
                    curr,
                    {
                        "opening_invoice_count": 0,
                        "opening_outstanding": 0.0,
                    },
                )

                bucket["opening_invoice_count"] += int(
                    row["opening_invoice_count"]
                )

                bucket["opening_outstanding"] += float(
                    row["opening_outstanding"]
                )

            # Count and value invoices paid within each horizon.
            paid_after_origin = (
                selected["payment_date"].notna()
                & (selected["payment_date"] > origin)
            )

            for horizon in HORIZONS:

                end_date = origin + pd.Timedelta(days=horizon)

                paid_mask = (
                    paid_after_origin
                    & (
                        selected["payment_date"]
                        <= end_date
                    )
                )

                if not paid_mask.any():
                    continue

                paid = selected.loc[paid_mask]

                grouped_paid = paid.groupby("currency").agg(
                    paid_invoice_count=("amount", "size"),
                    collected_amount=("amount", "sum"),
                )

                for curr, row in grouped_paid.iterrows():

                    bucket = stats[cohort_name][horizon].setdefault(
                        curr,
                        {
                            "paid_invoice_count": 0,
                            "collected_amount": 0.0,
                        },
                    )

                    bucket["paid_invoice_count"] += int(
                        row["paid_invoice_count"]
                    )

                    bucket["collected_amount"] += float(
                        row["collected_amount"]
                    )

        print(f"Processed historical chunk {chunk_number}")

    return stats


def make_cohort_tables(stats):

    rows = []

    for cohort_name, origin in ORIGINS.items():

        currencies = set(
            stats[cohort_name]["OPENING"].keys()
        )

        for currency in sorted(currencies):

            opening = stats[cohort_name]["OPENING"][currency]

            for horizon in HORIZONS:

                paid = stats[cohort_name][horizon].get(
                    currency,
                    {
                        "paid_invoice_count": 0,
                        "collected_amount": 0.0,
                    },
                )

                opening_amount = opening["opening_outstanding"]

                collection_rate = (
                    paid["collected_amount"] / opening_amount * 100
                    if opening_amount > 0 else np.nan
                )

                rows.append({
                    "cohort": cohort_name,
                    "origin_date": origin.date(),
                    "horizon_days": horizon,
                    "currency": currency,
                    "opening_invoice_count": opening[
                        "opening_invoice_count"
                    ],
                    "opening_outstanding": opening_amount,
                    "paid_invoice_count": paid[
                        "paid_invoice_count"
                    ],
                    "actual_collected_amount": paid[
                        "collected_amount"
                    ],
                    "actual_amount_collection_rate_pct": collection_rate,
                })

    return pd.DataFrame(rows)


def evaluate_backtest(cohorts):

    train = cohorts.loc[
        cohorts["cohort"].eq("TRAIN")
    ].copy()

    test = cohorts.loc[
        cohorts["cohort"].eq("TEST")
    ].copy()

    train = train.rename(columns={
        "opening_outstanding": "training_opening_outstanding",
        "actual_collected_amount": "training_collected_amount",
        "actual_amount_collection_rate_pct": "training_collection_rate_pct",
    })

    test = test.rename(columns={
        "opening_outstanding": "test_opening_outstanding",
        "actual_collected_amount": "actual_collected_amount",
        "actual_amount_collection_rate_pct": "actual_collection_rate_pct",
    })

    metrics = train[
        [
            "currency",
            "horizon_days",
            "training_opening_outstanding",
            "training_collected_amount",
            "training_collection_rate_pct",
        ]
    ].merge(
        test[
            [
                "currency",
                "horizon_days",
                "test_opening_outstanding",
                "paid_invoice_count",
                "actual_collected_amount",
                "actual_collection_rate_pct",
            ]
        ],
        on=["currency", "horizon_days"],
        how="inner",
    )

    # Forecast uses TRAIN rates only.
    metrics["forecast_collection_amount"] = (
        metrics["test_opening_outstanding"]
        * metrics["training_collection_rate_pct"]
        / 100
    )

    metrics["forecast_error"] = (
        metrics["forecast_collection_amount"]
        - metrics["actual_collected_amount"]
    )

    metrics["absolute_error"] = (
        metrics["forecast_error"].abs()
    )

    metrics["squared_error"] = (
        metrics["forecast_error"] ** 2
    )

    metrics["absolute_percentage_error"] = np.where(
        metrics["actual_collected_amount"].ne(0),
        (
            metrics["absolute_error"]
            / metrics["actual_collected_amount"]
            * 100
        ),
        np.nan,
    )

    metrics["forecast_collection_rate_pct"] = (
        metrics["forecast_collection_amount"]
        / metrics["test_opening_outstanding"]
        * 100
    )

    return metrics


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n========== WEEK 6 TIME-BASED BACKTEST ==========")
    print("Training origin:", TRAIN_ORIGIN.date())
    print("Testing origin:", TEST_ORIGIN.date())

    stats = collect_cohort_statistics()

    cohorts = make_cohort_tables(stats)

    cohort_path = (
        OUTPUT_DIR / "week6_backtest_cohort_statistics.csv"
    )

    cohorts.to_csv(cohort_path, index=False)

    metrics = evaluate_backtest(cohorts)

    if metrics.empty:
        raise ValueError(
            "No matching currency/horizon records found."
        )

    metrics_path = (
        OUTPUT_DIR / "week6_time_based_backtest_results.csv"
    )

    metrics.to_csv(metrics_path, index=False)

    # Currency-wise metrics: do not combine different currencies.
    summary_rows = []

    for currency, group in metrics.groupby("currency"):

        errors = group["forecast_error"].to_numpy()

        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))

        actual_total = group["actual_collected_amount"].sum()
        absolute_error_total = group["absolute_error"].sum()

        wape = (
            absolute_error_total / actual_total * 100
            if actual_total > 0 else np.nan
        )

        summary_rows.append({
            "currency": currency,
            "horizon_rows": len(group),
            "MAE": mae,
            "RMSE": rmse,
            "WAPE_pct": wape,
        })

    summary = pd.DataFrame(summary_rows)

    summary_path = (
        OUTPUT_DIR / "week6_backtest_error_summary.csv"
    )

    summary.to_csv(summary_path, index=False)

    # Documentation report.
    report_path = (
        REPORT_DIR / "InvoiceIQ_Week6_Backtest_Report.md"
    )

    report = f"""# InvoiceIQ Week 6 - Independent Time-Based Back-Test

## Objective

Evaluate cash-flow forecasting performance on a historical test cohort
that is separate from the cohort used to estimate collection rates.

## Methodology

- Training origin: {TRAIN_ORIGIN.date()}
- Training outcome windows: 30, 60 and 90 days after the training origin.
- Test origin: {TEST_ORIGIN.date()}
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

{summary.to_markdown(index=False, floatfmt=".2f")}

## Important limitations

1. The dataset contains no verified positive late-payment labels.
   Therefore, this back-test evaluates aggregate cash collections,
   not calibrated individual late-payment probabilities.

2. Cancelled invoices are excluded because a reliable cancellation
   timestamp is unavailable. This can introduce historical cohort bias.

3. Payment outcomes are observed only through the dataset snapshot
   date. The test windows must be fully observable for valid comparison.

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
"""

    report_path.write_text(report, encoding="utf-8")

    print("\n========== BACKTEST RESULTS ==========")
    print(metrics.to_string(index=False))

    print("\n========== CURRENCY ERROR SUMMARY ==========")
    print(summary.to_string(index=False))

    print("\nCohort statistics:", cohort_path)
    print("Detailed results:", metrics_path)
    print("Error summary:", summary_path)
    print("Report:", report_path)

    print("\nTIME-BASED BACKTEST COMPLETED")


if __name__ == "__main__":
    main()
