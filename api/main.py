
from functools import lru_cache
from pathlib import Path
from typing import Optional, Literal, Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict


# ---------------------------------------------------------
# PROJECT PATHS AND DATA CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "week6"

INVOICE_FILE = DATA_DIR / "invoice_risk_scores.csv"
CUSTOMER_FILE = DATA_DIR / "customer_risk_table.csv"
CASHFLOW_FILE = DATA_DIR / "cash_flow_forecast_30_60_90.csv"


INVOICE_COLUMNS = [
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
    "probability_note",
]

CUSTOMER_COLUMNS = [
    "customer_id",
    "customer_name",
    "currency",
    "risk_score",
    "outstanding",
    "open_invoice_count",
    "average_overdue_days",
    "historical_overdue_share",
    "average_delay",
    "high_risk_invoice_count",
    "historical_overdue_percent",
    "late_payment_percent",
    "late_payment_note",
]

CASHFLOW_COLUMNS = [
    "forecast_origin",
    "currency",
    "horizon_days",
    "scenario",
    "opening_invoice_count",
    "opening_outstanding",
    "historical_amount_collection_rate_pct",
    "assumed_scenario_collection_rate_pct",
    "expected_collection_amount",
    "expected_remaining_amount",
    "probability_note",
]


# ---------------------------------------------------------
# PYDANTIC RESPONSE MODELS
# ---------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    service: str
    datasets: dict[str, bool]


class InvoiceResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    invoice_id: str
    customer_id: str
    customer_name: Optional[str] = None
    currency: str
    total_amount: float
    risk_score: float
    risk_category: str
    late_payment_probability: None = None


class CustomerRiskResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    customer_id: str
    customer_name: Optional[str] = None
    currency: str
    risk_score: float
    outstanding: float
    open_invoice_count: int


class CashflowResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    forecast_origin: str
    currency: str
    horizon_days: int
    scenario: str
    opening_outstanding: float
    expected_collection_amount: float
    expected_remaining_amount: float


class ExplainResponse(BaseModel):
    invoice_id: str
    risk_score: float
    risk_category: str
    explanation_type: str
    components: dict[str, float]
    top_drivers: list[str]
    late_payment_probability: None = None
    probability_note: str


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

@lru_cache(maxsize=1)
def load_datasets() -> dict[str, pd.DataFrame]:
    """
    Load only the columns needed by the API.
    Cache the datasets to avoid repeated CSV loading.
    """

    required_files = [
        INVOICE_FILE,
        CUSTOMER_FILE,
        CASHFLOW_FILE,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required dataset not found: {file_path}"
            )

    invoices = pd.read_csv(
        INVOICE_FILE,
        usecols=INVOICE_COLUMNS,
        dtype={
            "invoice_id": "string",
            "customer_id": "string",
            "currency": "string",
        },
    )

    customers = pd.read_csv(
        CUSTOMER_FILE,
        usecols=CUSTOMER_COLUMNS,
        dtype={
            "customer_id": "string",
            "currency": "string",
        },
    )

    cashflow = pd.read_csv(
        CASHFLOW_FILE,
        usecols=CASHFLOW_COLUMNS,
    )

    return {
        "invoices": invoices,
        "customers": customers,
        "cashflow": cashflow,
    }


# ---------------------------------------------------------
# RESPONSE SERIALIZATION
# ---------------------------------------------------------

def clean_record(record: dict[str, Any]) -> dict[str, Any]:
    """Convert pandas and NumPy values into JSON-safe values."""

    cleaned = {}

    for key, value in record.items():

        if value is None:
            cleaned[key] = None
            continue

        try:
            if pd.isna(value):
                cleaned[key] = None
                continue
        except (TypeError, ValueError):
            pass

        if hasattr(value, "item"):
            value = value.item()

        if hasattr(value, "isoformat"):
            value = value.isoformat()

        cleaned[key] = value

    return cleaned


def risk_category(score: float) -> str:
    if score <= 35:
        return "LOW"
    if score <= 65:
        return "MEDIUM"
    return "HIGH"


# ---------------------------------------------------------
# APPLICATION
# ---------------------------------------------------------

app = FastAPI(
    title="InvoiceIQ API",
    description=(
        "Invoice risk, customer collection priority, "
        "cash-flow forecasts and explainability API. "
        "Late-payment probabilities are not available "
        "because verified positive late-payment labels "
        "were absent from the historical outcomes."
    ),
    version="1.0.0",
)


@app.on_event("startup")
def startup_event():
    """Validate and load the required Week 6 datasets."""
    load_datasets()


# ---------------------------------------------------------
# 1. HEALTH ENDPOINT
# ---------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
)
def health_check():

    datasets = {
        "invoice_risk_scores": INVOICE_FILE.exists(),
        "customer_risk_table": CUSTOMER_FILE.exists(),
        "cash_flow_forecast": CASHFLOW_FILE.exists(),
    }

    all_available = all(datasets.values())

    return {
        "status": "healthy" if all_available else "degraded",
        "service": "InvoiceIQ API",
        "datasets": datasets,
    }


# ---------------------------------------------------------
# 2. INVOICE DETAILS ENDPOINT
# ---------------------------------------------------------

@app.get(
    "/invoice/{invoice_id}",
    response_model=InvoiceResponse,
    tags=["Invoices"],
)
def get_invoice(invoice_id: str):

    data = load_datasets()
    invoices = data["invoices"]

    matches = invoices[
        invoices["invoice_id"] == invoice_id
    ]

    if matches.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Invoice '{invoice_id}' not found.",
        )

    return clean_record(matches.iloc[0].to_dict())


# ---------------------------------------------------------
# 3. CUSTOMER RISK ENDPOINT
# ---------------------------------------------------------

@app.get(
    "/customers/risk",
    response_model=list[CustomerRiskResponse],
    tags=["Customers"],
)
def get_customer_risk(
    currency: Optional[str] = Query(
        default=None,
        min_length=3,
        max_length=3,
    ),
    category: Optional[
        Literal["LOW", "MEDIUM", "HIGH"]
    ] = None,
    min_risk: float = Query(
        default=0,
        ge=0,
        le=100,
    ),
    limit: int = Query(
        default=20,
        ge=1,
        le=100,
    ),
    offset: int = Query(
        default=0,
        ge=0,
    ),
):

    data = load_datasets()
    customers = data["customers"]

    result = customers.copy()

    if currency:
        result = result[
            result["currency"].str.upper()
            == currency.upper()
        ]

    result = result[
        result["risk_score"] >= min_risk
    ]

    if category:
        result = result[
            result["risk_score"].apply(risk_category)
            == category
        ]

    result = result.sort_values(
        "risk_score",
        ascending=False,
    )

    records = result.iloc[
        offset:offset + limit
    ].to_dict(orient="records")

    return [
        clean_record(record)
        for record in records
    ]


# ---------------------------------------------------------
# 4. CASH-FLOW FORECAST ENDPOINT
# ---------------------------------------------------------

@app.get(
    "/cashflow",
    response_model=list[CashflowResponse],
    tags=["Cash Flow"],
)
def get_cashflow(
    currency: Optional[str] = Query(
        default=None,
        min_length=3,
        max_length=3,
    ),
    horizon_days: Optional[int] = Query(
        default=None,
        description="Allowed values: 30, 60, 90",
    ),
    scenario: Optional[
        Literal["BASE_CASE", "BEST_CASE", "WORST_CASE"]
    ] = None,
):

    # Explicit validation: only 30, 60 and 90 are allowed.
    if horizon_days is not None and horizon_days not in (30, 60, 90):
        raise HTTPException(
            status_code=422,
            detail="horizon_days must be one of: 30, 60, 90",
        )

    data = load_datasets()
    forecasts = data["cashflow"]

    result = forecasts.copy()

    if currency:
        result = result[
            result["currency"].str.upper()
            == currency.upper()
        ]

    if horizon_days is not None:
        result = result[
            result["horizon_days"] == horizon_days
        ]

    if scenario:
        result = result[
            result["scenario"] == scenario
        ]

    result = result.sort_values(
        ["currency", "horizon_days", "scenario"]
    )

    return [
        clean_record(record)
        for record in result.to_dict(orient="records")
    ]


# ---------------------------------------------------------
# 5. INVOICE EXPLANATION ENDPOINT
# ---------------------------------------------------------

@app.get(
    "/explain/{invoice_id}",
    response_model=ExplainResponse,
    tags=["Explainability"],
)
def explain_invoice(invoice_id: str):

    data = load_datasets()
    invoices = data["invoices"]

    matches = invoices[
        invoices["invoice_id"] == invoice_id
    ]

    if matches.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Invoice '{invoice_id}' not found.",
        )

    invoice = matches.iloc[0]

    component_mapping = {
        "Overdue duration": "overdue_component",
        "Customer historical overdue behaviour":
            "customer_overdue_component",
        "Invoice age": "invoice_age_component",
        "Previous payment history":
            "payment_history_component",
        "Amount exposure within currency":
            "amount_exposure_component",
    }

    components = {
        label: round(float(invoice[column]), 2)
        for label, column in component_mapping.items()
    }

    sorted_components = sorted(
        components.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    top_drivers = [
        (
            f"{name} contributed {value:.2f} "
            "points to the operational risk score."
        )
        for name, value in sorted_components[:3]
    ]

    return {
        "invoice_id": str(invoice["invoice_id"]),
        "risk_score": float(invoice["risk_score"]),
        "risk_category": str(invoice["risk_category"]),
        "explanation_type": (
            "Transparent additive rule-based score breakdown; "
            "not a SHAP explanation."
        ),
        "components": components,
        "top_drivers": top_drivers,
        "late_payment_probability": None,
        "probability_note": str(invoice["probability_note"]),
    }
