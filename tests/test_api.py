
import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


# ---------------------------------------------------------
# HEALTH TESTS
# ---------------------------------------------------------

def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["service"] == "InvoiceIQ API"
    assert all(data["datasets"].values())


# ---------------------------------------------------------
# INVOICE TESTS
# ---------------------------------------------------------

def test_get_existing_invoice(client):
    response = client.get("/invoice/2500005")

    assert response.status_code == 200

    data = response.json()

    assert data["invoice_id"] == "2500005"
    assert data["currency"] in [
        "AUD", "CAD", "EUR", "GBP", "INR", "USD"
    ]
    assert 0 <= data["risk_score"] <= 100
    assert data["risk_category"] in [
        "LOW", "MEDIUM", "HIGH"
    ]


def test_invoice_not_found(client):
    response = client.get("/invoice/INVALID_INVOICE_123")

    assert response.status_code == 404


# ---------------------------------------------------------
# CUSTOMER RISK TESTS
# ---------------------------------------------------------

def test_customer_risk_endpoint(client):
    response = client.get(
        "/customers/risk",
        params={
            "currency": "USD",
            "category": "HIGH",
            "limit": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert isinstance(data, list)
    assert len(data) <= 5

    for customer in data:
        assert customer["currency"] == "USD"
        assert customer["risk_score"] > 65


def test_customer_risk_pagination(client):
    response = client.get(
        "/customers/risk",
        params={
            "limit": 3,
            "offset": 0,
        },
    )

    assert response.status_code == 200
    assert len(response.json()) <= 3


# ---------------------------------------------------------
# CASHFLOW TESTS
# ---------------------------------------------------------

def test_cashflow_endpoint(client):
    response = client.get(
        "/cashflow",
        params={
            "currency": "USD",
            "horizon_days": 30,
            "scenario": "BASE_CASE",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 1
    assert data[0]["currency"] == "USD"
    assert data[0]["horizon_days"] == 30
    assert data[0]["scenario"] == "BASE_CASE"


def test_cashflow_all_forecasts(client):
    response = client.get("/cashflow")

    assert response.status_code == 200
    assert len(response.json()) == 54


# ---------------------------------------------------------
# EXPLAINABILITY TESTS
# ---------------------------------------------------------

def test_invoice_explanation(client):
    response = client.get("/explain/2500005")

    assert response.status_code == 200

    data = response.json()

    assert data["invoice_id"] == "2500005"
    assert len(data["components"]) == 5
    assert len(data["top_drivers"]) == 3

    assert data["explanation_type"].startswith(
        "Transparent additive rule-based"
    )

    assert data["late_payment_probability"] is None


def test_explanation_not_found(client):
    response = client.get(
        "/explain/INVALID_INVOICE_123"
    )

    assert response.status_code == 404


# ---------------------------------------------------------
# INPUT VALIDATION TESTS
# ---------------------------------------------------------

def test_invalid_cashflow_horizon(client):
    response = client.get(
        "/cashflow",
        params={"horizon_days": 45},
    )

    assert response.status_code == 422


def test_invalid_customer_limit(client):
    response = client.get(
        "/customers/risk",
        params={"limit": 500},
    )

    assert response.status_code == 422
