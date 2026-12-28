from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "weather_lstm.keras"
SCALER_PATH = BASE_DIR / "models" / "weather_scaler.pkl"

DATA_PATH = (
    BASE_DIR / "data" / "processed" / "hourly_weather.csv"
)

FEATURES = [
    "T (degC)",
    "p (mbar)",
    "rh (%)",
    "wv (m/s)"
]


def load_artifacts():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not SCALER_PATH.exists():
        raise FileNotFoundError(SCALER_PATH)

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    scaler = joblib.load(SCALER_PATH)

    return model, scaler


def predict_temperature(weather_data, model, scaler):

    # Expect 24 rows and 4 features
    weather_data = np.asarray(
        weather_data,
        dtype=np.float32
    )

    if weather_data.shape != (24, 4):
        raise ValueError(
            "Expected input shape (24, 4)"
        )

    if not np.isfinite(weather_data).all():
        raise ValueError(
            "Input contains missing or invalid values"
        )

    # Normalize input
    scaled_data = scaler.transform(
        pd.DataFrame(weather_data, columns=FEATURES)
    )

    # Reshape for LSTM
    X = scaled_data.reshape(1, 24, 4)

    # Predict
    predicted_scaled = model.predict(
        X,
        verbose=0
    )[0, 0]

    # Convert to Celsius 
    temp_min = scaler.data_min_[0]
    temp_range = scaler.data_range_[0]

    predicted_temperature = (
        predicted_scaled * temp_range + temp_min
    )

    return float(predicted_temperature)


if __name__ == "__main__":

    model, scaler = load_artifacts()

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["Date Time"]
    )

    df = df.sort_values("Date Time")

    # Use the latest 24 available hourly observations
    last_24 = df.tail(24).copy()

    # Verify consecutive hourly timestamps
    timestamps = last_24["Date Time"]

    if len(last_24) != 24:
        raise ValueError("Not enough observations")

    gaps = timestamps.diff().dropna()

    if not gaps.eq(pd.Timedelta(hours=1)).all():
        raise ValueError(
            "Last 24 observations are not consecutive hours"
        )

    weather_data = last_24[FEATURES].to_numpy()

    prediction = predict_temperature(
        weather_data,
        model,
        scaler
    )

    next_hour = (
        timestamps.iloc[-1] + pd.Timedelta(hours=1)
    )

    print("\nWEATHER FORECAST")

    print("Last observation:", timestamps.iloc[-1])

    print("Forecast for:", next_hour)

    print(
        f"Predicted Temperature: {prediction:.2f} °C"
    )