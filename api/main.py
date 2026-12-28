from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict, model_validator

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from src.predict import load_artifacts, predict_temperature


# ======================================
# REQUEST MODELS
# ======================================

class WeatherObservation(BaseModel):

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime

    temperature: float = Field(allow_inf_nan=False)

    pressure: float = Field(
        gt=0,
        allow_inf_nan=False
    )

    humidity: float = Field(
        ge=0,
        le=100,
        allow_inf_nan=False
    )

    wind_speed: float = Field(
        ge=0,
        allow_inf_nan=False
    )


class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    observations: list[WeatherObservation] = Field(
        min_length=24,
        max_length=24
    )

    @model_validator(mode="after")
    def validate_timestamps(self):

        timestamps = [
            obs.timestamp
            for obs in self.observations
        ]

        # Require timezone-naive timestamps for this dataset
        if any(ts.tzinfo is not None for ts in timestamps):
            raise ValueError(
                "Use local timestamps without timezone offsets"
            )

        # Check hourly continuity and chronological order
        for i in range(1, len(timestamps)):

            difference = timestamps[i] - timestamps[i - 1]

            if difference != timedelta(hours=1):
                raise ValueError(
                    "Observations must be in chronological "
                    "order with exactly 1-hour intervals"
                )

        return self


class PredictionResponse(BaseModel):

    predicted_temperature_celsius: float

    forecast_horizon_hours: int

    forecast_for: datetime


# ======================================
# MODEL LOADING
# ======================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.model, app.state.scaler = load_artifacts()

    yield


app = FastAPI(
    title="Weather Forecasting API",
    description="One-hour temperature forecasting using LSTM",
    version="1.1.0",
    lifespan=lifespan
)


# ======================================
# ENDPOINTS
# ======================================

@app.get("/")
def home():

    return {
        "message": "Weather Forecasting API is running"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": app.state.model is not None
    }


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: PredictionRequest):

    weather_data = [
        [
            obs.temperature,
            obs.pressure,
            obs.humidity,
            obs.wind_speed
        ]
        for obs in request.observations
    ]

    try:

        prediction = predict_temperature(
            weather_data,
            app.state.model,
            app.state.scaler
        )

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    forecast_time = (
        request.observations[-1].timestamp
        + timedelta(hours=1)
    )

    return {
        "predicted_temperature_celsius": round(
            prediction, 2
        ),
        "forecast_horizon_hours": 1,
        "forecast_for": forecast_time
    }