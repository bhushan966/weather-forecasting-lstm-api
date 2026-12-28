import sys
from copy import deepcopy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from api.main import app

@pytest.fixture
def client():

    # Context manager runs FastAPI lifespan
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["model_loaded"] is True

def test_valid_prediction(client, valid_payload):

    response = client.post(
        "/predict",
        json=valid_payload
    )

    print("\nSTATUS CODE:", response.status_code)

    print("\nRESPONSE BODY:", response.json())

    assert response.status_code == 200

    data = response.json()

    assert "predicted_temperature_celsius" in data
    assert data["forecast_horizon_hours"] == 1
    assert "forecast_for" in data


def test_invalid_humidity(client, valid_payload):

    payload = deepcopy(valid_payload)

    payload["observations"][0]["humidity"] = 159

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_invalid_timestamp(client, valid_payload):

    payload = deepcopy(valid_payload)

    payload["observations"][1]["timestamp"] = (
        payload["observations"][0]["timestamp"]
    )

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_missing_temperature(client, valid_payload):

    payload = deepcopy(valid_payload)

    del payload["observations"][0]["temperature"]

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_incorrect_observation_count(client, valid_payload):

    payload = deepcopy(valid_payload)

    payload["observations"].pop()

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_invalid_pressure(client, valid_payload):

    payload = deepcopy(valid_payload)

    payload["observations"][0]["pressure"] = -10

    response = client.post("/predict", json=payload)

    assert response.status_code == 422