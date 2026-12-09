from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "cleaned" / "InvoiceIQ_Cleaned_Data.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "week6"

ORIGIN_DATE = pd.Timestamp("2025-09-30")
CHUNK_SIZE = 200_000

USECOLS = [
    "invoice_id",
    "customer_id",
    "customer_name",
    "invoice_date",
    "due_date",
    "payment_date_clean",
    "payment_status",
    "currency",
    "total_amount",
]


def calculate_invoice_risk(df, origin_date=ORIGIN_DATE):
    """
    Calculate an explainable operational collection-priority score.

    This is NOT a calibrated late-payment probability.
    All features must be available on or before origin_date.
    """

    result = df.copy()

    result["overdue_days"] = (
        origin_date - result["due_date"]
    ).dt.days.clip(lower=0)

    result["invoice_age_days"] = (
        origin_date - result["invoice_date"]
    ).dt.days.clip(lower=0)

    result["overdue_component"] = (
        result["overdue_days"].clip(upper=90) / 90 * 45
    )

    result["customer_overdue_component"] = (
        result["customer_historical_overdue_share"].fillna(0)
        .clip(0, 1) * 25
    )

    result["invoice_age_component"] = (
        result["invoice_age_days"].clip(upper=180) / 180 * 10
    )

    # Earlier payments have negative signed delay.
    # A zero-day average receives the maximum score for this component.
    historical_delay = (
        result["customer_previous_avg_delay"].fillna(-30)
    )

    result["payment_history_component"] = (
        ((historical_delay + 30) / 30)
        .clip(0, 1) * 10
    )

    # Exposure is ranked within each currency.
    result["amount_exposure_component"] = (
        result.groupby("currency")["total_amount"]
        .rank(pct=True)
        .fillna(0) * 10
    )

    component_columns = [
        "overdue_component",
        "customer_overdue_component",
        "invoice_age_component",
        "payment_history_component",
        "amount_exposure_component",
    ]

    result["risk_score"] = (
        result[component_columns]
        .sum(axis=1)
        .round(2)
        .clip(0, 100)
    )

    result["risk_category"] = pd.cut(
        result["risk_score"],
        bins=[-0.01, 35, 65, 100],
        labels=["LOW", "MEDIUM", "HIGH"],
        include_lowest=True,
    ).astype("string")

    result["late_payment_probability"] = np.nan
    result["probability_note"] = (
        "Unavailable: no positive late-payment examples "
        "in verified paid-invoice outcomes."
    )

    return result


def build_risk_scores(
    data_path=DATA_PATH,
    output_dir=OUTPUT_DIR,
    origin_date=ORIGIN_DATE,
    chunk_size=CHUNK_SIZE,
):
    """
    Reconstruct open invoices at the historical origin date,
    calculate point-in-time customer history, and export:
      1. Invoice-level operational risk scores.
      2. Customer-currency risk summary.
    """

    data_path = Path(data_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    invoice_parts = []
    history_parts = []

    print("Starting chunked historical snapshot processing...")
    print("Origin date:", origin_date.date())

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            data_path,
            usecols=USECOLS,
            chunksize=chunk_size,
            low_memory=False,
        ),
        start=1,
    ):
        chunk["invoice_date"] = pd.to_datetime(
            chunk["invoice_date"], errors="coerce"
        )
        chunk["due_date"] = pd.to_datetime(
            chunk["due_date"], errors="coerce"
        )
        chunk["payment_date_clean"] = pd.to_datetime(
            chunk["payment_date_clean"], errors="coerce"
        )
        chunk["total_amount"] = pd.to_numeric(
            chunk["total_amount"], errors="coerce"
        )

        status = chunk["payment_status"].astype("string")

        issued = (
            chunk["invoice_date"].le(origin_date)
            & status.ne("Cancelled")
        )

        # Historical customer behaviour:
        # Only invoices issued strictly before the origin date
        # and already due by the origin date are included.
        historical = (
            issued
            & chunk["invoice_date"].lt(origin_date)
            & chunk["due_date"].le(origin_date)
        )

        if historical.any():
            hist = chunk.loc[
                historical,
                [
                    "customer_id",
                    "payment_date_clean",
                    "due_date",
                ],
            ].copy()

            hist["was_overdue_at_origin"] = (
                hist["payment_date_clean"].isna()
                | hist["payment_date_clean"].gt(origin_date)
            ).astype("int8")

            hist["paid_by_origin"] = (
                hist["payment_date_clean"].notna()
                & hist["payment_date_clean"].le(origin_date)
            )

            hist["signed_payment_delay"] = (
                hist["payment_date_clean"] - hist["due_date"]
            ).dt.days

            hist["valid_paid_delay"] = (
                hist["paid_by_origin"]
                & hist["signed_payment_delay"].notna()
            )

            hist["delay_sum"] = (
                hist["signed_payment_delay"]
                .where(hist["valid_paid_delay"], 0)
            )

            hist["delay_count"] = (
                hist["valid_paid_delay"].astype("int32")
            )

            summary = hist.groupby("customer_id").agg(
                historical_matured_invoice_count=(
                    "was_overdue_at_origin", "size"
                ),
                historical_overdue_count=(
                    "was_overdue_at_origin", "sum"
                ),
                previous_delay_sum=("delay_sum", "sum"),
                previous_paid_count=("delay_count", "sum"),
            ).reset_index()

            history_parts.append(summary)

        # Reconstruct invoices open at the origin.
        open_mask = (
            issued
            & (
                chunk["payment_date_clean"].isna()
                | chunk["payment_date_clean"].gt(origin_date)
            )
        )

        if open_mask.any():
            invoice_parts.append(
                chunk.loc[
                    open_mask,
                    [
                        "invoice_id",
                        "customer_id",
                        "customer_name",
                        "invoice_date",
                        "due_date",
                        "currency",
                        "total_amount",
                    ],
                ].copy()
            )

        print(f"Processed chunk {chunk_number}")

    if not invoice_parts:
        raise ValueError("No open invoices found at the origin date.")

    invoices = pd.concat(invoice_parts, ignore_index=True)

    print("\nCombining customer historical summaries...")

    if history_parts:
        history = pd.concat(history_parts, ignore_index=True)

        history = history.groupby("customer_id", as_index=False).agg(
            historical_matured_invoice_count=(
                "historical_matured_invoice_count", "sum"
            ),
            historical_overdue_count=(
                "historical_overdue_count", "sum"
            ),
            previous_delay_sum=("previous_delay_sum", "sum"),
            previous_paid_count=("previous_paid_count", "sum"),
        )
    else:
        history = pd.DataFrame(
            columns=[
                "customer_id",
                "historical_matured_invoice_count",
                "historical_overdue_count",
                "previous_delay_sum",
                "previous_paid_count",
            ]
        )

    invoices = invoices.merge(
        history,
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    count_columns = [
        "historical_matured_invoice_count",
        "historical_overdue_count",
        "previous_paid_count",
    ]

    invoices[count_columns] = (
        invoices[count_columns].fillna(0)
    )

    invoices["customer_historical_overdue_share"] = (
        invoices["historical_overdue_count"]
        / invoices["historical_matured_invoice_count"].replace(0, np.nan)
    )

    invoices["customer_previous_avg_delay"] = (
        invoices["previous_delay_sum"]
        / invoices["previous_paid_count"].replace(0, np.nan)
    )

    print("Calculating invoice-level risk scores...")

    invoices = calculate_invoice_risk(
        invoices,
        origin_date=origin_date,
    )

    invoice_output = output_dir / "invoice_risk_scores.csv"

    invoice_columns = [
        "invoice_id",
        "customer_id",
        "customer_name",
        "currency",
        "total_amount",
        "invoice_date",
        "due_date",
        "overdue_days",
        "invoice_age_days",
        "historical_matured_invoice_count",
        "historical_overdue_count",
        "customer_historical_overdue_share",
        "customer_previous_avg_delay",
        "overdue_component",
        "customer_overdue_component",
        "invoice_age_component",
        "payment_history_component",
        "amount_exposure_component",
        "risk_score",
        "risk_category",
        "late_payment_probability",
        "probability_note",
    ]

    invoices[invoice_columns].to_csv(
        invoice_output,
        index=False,
    )

    print("Creating customer-currency risk table...")

    # Amounts are deliberately grouped by currency.
    # Different currencies must not be added together.
    customer_table = invoices.groupby(
        ["customer_id", "customer_name", "currency"],
        as_index=False,
        dropna=False,
    ).agg(
        risk_score=("risk_score", "mean"),
        outstanding=("total_amount", "sum"),
        open_invoice_count=("invoice_id", "count"),
        average_overdue_days=("overdue_days", "mean"),
        historical_overdue_share=(
            "customer_historical_overdue_share", "first"
        ),
        average_delay=("customer_previous_avg_delay", "first"),
        high_risk_invoice_count=(
            "risk_category",
            lambda x: int((x == "HIGH").sum()),
        ),
    )

    customer_table["risk_score"] = (
        customer_table["risk_score"].round(2)
    )

    customer_table["average_overdue_days"] = (
        customer_table["average_overdue_days"].round(2)
    )

    customer_table["historical_overdue_percent"] = (
        customer_table["historical_overdue_share"] * 100
    ).round(2)

    customer_table["late_payment_percent"] = "N/A"

    customer_table["late_payment_note"] = (
        "Not estimable: no positive late-payment examples "
        "in verified paid-invoice outcomes."
    )

    customer_table["average_delay"] = (
        customer_table["average_delay"].round(2)
    )

    customer_output = output_dir / "customer_risk_table.csv"

    customer_table.to_csv(
        customer_output,
        index=False,
    )

    print("\n========== RISK SCORING SUMMARY ==========")
    print("Snapshot date:", origin_date.date())
    print("Open invoices:", f"{len(invoices):,}")
    print(
        "Unique customers:",
        f"{invoices['customer_id'].nunique():,}",
    )

    print("\nRisk categories:")
    print(
        invoices["risk_category"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nInvoice output:", invoice_output)
    print("Customer output:", customer_output)
    print("\nRISK SCORING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    build_risk_scores()
