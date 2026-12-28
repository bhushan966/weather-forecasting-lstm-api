from pathlib import Path
import pandas as pd
import json

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" / "hourly_weather.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "results" / "api_request.json"
)

# Load hourly weather data
df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date Time"]
)

df = df.sort_values("Date Time")

# Select last 24 hours
last_24 = df.tail(24)

features = [
    "T (degC)",
    "p (mbar)",
    "rh (%)",
    "wv (m/s)"
]

# Validate input
if len(last_24) != 24:
    raise ValueError("Expected 24 observations")

if last_24[features].isnull().any().any():
    raise ValueError("Missing weather values")

if not last_24["Date Time"].diff().dropna().eq(
    pd.Timedelta(hours=1)
).all():
    raise ValueError("Observations must be consecutive hours")

# Create API request
observations = []

for _, row in last_24.iterrows():

    observations.append({
    "timestamp": row["Date Time"].strftime(
        "%Y-%m-%dT%H:%M:%S"
    ),
    "temperature": float(row["T (degC)"]),
    "pressure": float(row["p (mbar)"]),
    "humidity": float(row["rh (%)"]),
    "wind_speed": float(row["wv (m/s)"])
})

request_data = {
    "observations": observations
}

# Save JSON
OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(request_data, file, indent=4)

print("\nAPI INPUT CREATED SUCCESSFULLY!")

print("Total Observations:", len(observations))

print("Last Observation:", last_24["Date Time"].iloc[-1])

print("JSON saved at:", OUTPUT_PATH)