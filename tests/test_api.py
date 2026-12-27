import pytest

from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def customer():

    return {
        "customerID": "TEST-001",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 94.0,
        "TotalCharges": 94.0,
    }


def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"

    assert response.json()["model_loaded"] is True


def test_single_prediction(client, customer):

    response = client.post(
        "/predict",
        json=customer,
    )

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["churn_probability"] <= 1

    assert result["prediction"] in [0, 1]

    assert result["prediction"] == int(
        result["churn_probability"]
        >= result["threshold"]
    )

    assert result["customerID"] == "TEST-001"

    assert len(result["explanations"]) == 5


def test_batch_prediction(client, customer):

    second_customer = customer.copy()

    second_customer["customerID"] = "TEST-002"

    response = client.post(
        "/predict/batch",
        json={
            "customers": [
                customer,
                second_customer,
            ]
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total_customers"] == 2

    assert len(result["predictions"]) == 2

    assert result["predictions"][0][
        "churn_probability"
    ] == pytest.approx(
        result["predictions"][1][
            "churn_probability"
        ]
    )


def test_negative_charges_rejected(
    client,
    customer,
):

    customer["MonthlyCharges"] = -100

    response = client.post(
        "/predict",
        json=customer,
    )

    assert response.status_code == 422


def test_invalid_service_configuration(
    client,
    customer,
):

    customer["InternetService"] = "No"

    response = client.post(
        "/predict",
        json=customer,
    )

    assert response.status_code == 422


def test_missing_required_feature(
    client,
    customer,
):

    del customer["Contract"]

    response = client.post(
        "/predict",
        json=customer,
    )

    assert response.status_code == 422


def test_empty_batch_rejected(client):

    response = client.post(
        "/predict/batch",
        json={"customers": []},
    )

    assert response.status_code == 422