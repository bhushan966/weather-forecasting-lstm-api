from datetime import datetime, timedelta

import pytest
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import api.main as api_module

@pytest.fixture
def valid_payload():

    start_time = datetime(2016, 12, 31, 1, 0)

    observations = []

    for i in range(24):

        timestamp = start_time + timedelta(hours=i)

        observations.append({
            "timestamp": timestamp.isoformat(),
            "temperature": -5.0 + i * 0.05,
            "pressure": 1005.0,
            "humidity": 80.0,
            "wind_speed": 1.0
        })

    return {
        "observations": observations
    }



class MockScaler:

    def __init__(self):
        self.data_min_ = np.array([-20.0, 900.0, 0.0, 0.0])
        self.data_range_ = np.array([60.0, 200.0, 100.0, 30.0])

    def transform(self, data):
        values = np.asarray(data, dtype=float)
        return (values - self.data_min_) / self.data_range_


class MockModel:

    def predict(self, X, verbose=0):
        return np.array([[0.5]], dtype=np.float32)


@pytest.fixture
def client(monkeypatch):

    monkeypatch.setattr(
        api_module,
        "load_artifacts",
        lambda: (MockModel(), MockScaler())
    )

    with TestClient(api_module.app) as test_client:
        yield test_client