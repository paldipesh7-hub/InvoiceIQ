from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "cleaned"
    / "InvoiceIQ_Cleaned_Data.csv"
)

HISTORICAL_PATH = (
    PROJECT_ROOT / "data" / "processed" / "week6"
    / "historical_collection_patterns_30_60_90.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "week6"

SNAPSHOT_DATE = pd.Timestamp("2026-03-01")
CHUNK_SIZE = 200_000

SCENARIOS = {
    "WORST_CASE": 0.75,
    "BASE_CASE": 1.00,
    "BEST_CASE": 1.25,
}


def calculate_current_outstanding(
    data_path=DATA_PATH,
    snapshot_date=SNAPSHOT_DATE,
    chunk_size=CHUNK_SIZE,
):
    """
    Reconstruct outstanding invoices at the 1 March 2026 snapshot.

    Only invoices issued by snapshot_date, not cancelled, and
    without a clean payment date on or before snapshot_date
    are considered outstanding.
    """

    totals = {}

    usecols = [
        "invoice_id",
        "invoice_date",
        "payment_date_clean",
        "payment_status",
        "currency",
        "total_amount",
    ]

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            data_path,
            usecols=usecols,
            chunksize=chunk_size,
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

        open_mask = (
            invoice_date.le(snapshot_date)
            & status.ne("Cancelled")
            & (
                payment_date.isna()
                | payment_date.gt(snapshot_date)
            )
        )

        if open_mask.any():
            selected = chunk.loc[
                open_mask, ["currency"]
            ].copy()

            selected["amount"] = amount[open_mask].values

            grouped = selected.groupby("currency").agg(
                invoice_count=("amount", "size"),
                outstanding_amount=("amount", "sum"),
            )

            for currency, row in grouped.iterrows():
                current = totals.get(
                    currency,
                    {"invoice_count": 0, "outstanding_amount": 0.0},
                )

                current["invoice_count"] += int(row["invoice_count"])
                current["outstanding_amount"] += float(
                    row["outstanding_amount"]
                )

                totals[currency] = current

        print(f"Processed current snapshot chunk {chunk_number}")

    return totals


def build_forecast(
    historical_path=HISTORICAL_PATH,
    output_dir=OUTPUT_DIR,
):
    """
    Apply historical amount-collection rates to current
    outstanding balances under transparent stress scenarios.

    Scenario multipliers are assumptions, not calibrated
    payment probabilities.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not Path(historical_path).exists():
        raise FileNotFoundError(
            f"Historical collection file not found: {historical_path}"
        )

    historical = pd.read_csv(historical_path)

    required = {
        "currency",
        "horizon_days",
        "amount_collection_rate_pct",
    }

    missing = required.difference(historical.columns)

    if missing:
        raise ValueError(
            f"Historical file missing columns: {sorted(missing)}"
        )

    print("\nReconstructing current outstanding balances...")
    current = calculate_current_outstanding()

    current_rows = []

    for currency, values in sorted(current.items()):
        current_rows.append({
            "snapshot_date": SNAPSHOT_DATE.date(),
            "currency": currency,
            "open_invoice_count": values["invoice_count"],
            "outstanding_amount": round(
                values["outstanding_amount"], 2
            ),
        })

    current_df = pd.DataFrame(current_rows)

    current_path = output_dir / "current_outstanding_by_currency.csv"
    current_df.to_csv(current_path, index=False)

    print("\nCurrent outstanding by currency:")
    print(current_df.to_string(index=False))

    forecast_rows = []

    for _, historical_row in historical.iterrows():
        currency = historical_row["currency"]
        horizon = int(historical_row["horizon_days"])

        matching = current_df.loc[
            current_df["currency"].eq(currency)
        ]

        if matching.empty:
            continue

        opening_amount = float(
            matching.iloc[0]["outstanding_amount"]
        )

        opening_count = int(
            matching.iloc[0]["open_invoice_count"]
        )

        historical_rate = (
            float(historical_row["amount_collection_rate_pct"]) / 100
        )

        for scenario, multiplier in SCENARIOS.items():
            scenario_rate = min(
                historical_rate * multiplier, 1.0
            )

            expected_collection = min(
                opening_amount * scenario_rate,
                opening_amount,
            )

            remaining_amount = max(
                opening_amount - expected_collection,
                0.0,
            )

            forecast_rows.append({
                "forecast_origin": SNAPSHOT_DATE.date(),
                "currency": currency,
                "horizon_days": horizon,
                "scenario": scenario,
                "scenario_multiplier": multiplier,
                "opening_invoice_count": opening_count,
                "opening_outstanding": round(opening_amount, 2),
                "historical_amount_collection_rate_pct": round(
                    historical_rate * 100, 4
                ),
                "assumed_scenario_collection_rate_pct": round(
                    scenario_rate * 100, 4
                ),
                "expected_collection_amount": round(
                    expected_collection, 2
                ),
                "expected_remaining_amount": round(
                    remaining_amount, 2
                ),
                "individual_payment_probability": "N/A",
                "probability_note": (
                    "No calibrated late-payment/payment probability "
                    "available; scenario rate is a historical "
                    "aggregate collection-rate stress assumption."
                ),
            })

    forecast = pd.DataFrame(forecast_rows)

    if forecast.empty:
        raise ValueError(
            "No forecast rows generated. Check currency alignment."
        )

    forecast_path = output_dir / "cash_flow_forecast_30_60_90.csv"

    forecast.to_csv(forecast_path, index=False)

    print("\n========== CASH FLOW FORECAST SUMMARY ==========")

    for scenario in SCENARIOS:
        print(f"\n{scenario}")

        subset = forecast.loc[
            forecast["scenario"].eq(scenario)
        ]

        for horizon in [30, 60, 90]:
            horizon_df = subset.loc[
                subset["horizon_days"].eq(horizon)
            ]

            print(f"\n  {horizon}-day forecast:")

            for _, row in horizon_df.iterrows():
                print(
                    f"    {row['currency']}: "
                    f"Expected collection "
                    f"{row['expected_collection_amount']:,.2f} | "
                    f"Remaining "
                    f"{row['expected_remaining_amount']:,.2f}"
                )

    print("\nCurrent outstanding file:", current_path)
    print("Forecast file:", forecast_path)
    print("\nCASH FLOW FORECAST COMPLETED")


if __name__ == "__main__":
    build_forecast()
