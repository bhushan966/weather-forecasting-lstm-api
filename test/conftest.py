from datetime import datetime, timedelta

import pytest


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