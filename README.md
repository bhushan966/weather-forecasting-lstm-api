# Weather Forecasting with LSTM and FastAPI

An end-to-end deep learning project that predicts the **next hour’s temperature** from the previous **24 hourly weather observations**. Built with TensorFlow/Keras, scikit-learn, FastAPI, pytest, and the `uv` Python package manager.

> **Scope:** This is a historical-data, one-step-ahead forecasting demonstration, not a live weather service. Each prediction requires actual measurements from the preceding 24 hours.

## Highlights

- Processed the Jena Climate weather dataset into hourly observations.
- Compared Simple RNN, LSTM, and GRU architectures using a chronological training/validation/test split.
- Fitted normalization **only on the training partition** and excluded windows containing missing values.
- Selected the LSTM model based on validation performance.
- Exposed a `/predict` API with timestamp and input validation.
- Verified the API with **7 passing pytest tests**, using independent test fixtures.

## Results

The selected LSTM was evaluated on **10,399 held-out test sequences**:

| Metric | LSTM | Persistence baseline |
| --- | ---: | ---: |
| MAE | **0.4321 °C** | 0.6475 °C |
| RMSE | **0.5979 °C** | 0.9048 °C |

The LSTM reduced test MAE by approximately **33.3%** relative to predicting the last observed temperature. Test prediction bias was **−0.0455 °C**. These figures come from one historical split and should not be interpreted as guaranteed performance on other locations or live data.

## Dataset

**Jena Climate (2009–2016)**, collected by the Max Planck Institute for Biogeochemistry and used in the [TensorFlow time-series tutorial](https://www.tensorflow.org/tutorials/structured_data/time_series).

Download: [Jena Climate CSV ZIP](https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip)

Extract `jena_climate_2009_2016.csv` into `data/raw/`.

The model uses these features in **exactly this order**:

1. `T (degC)` — temperature
2. `p (mbar)` — pressure
3. `rh (%)` — relative humidity
4. `wv (m/s)` — wind speed

Target: temperature at the next hourly time step. The dataset is resampled from approximately 10-minute readings to hourly averages. Missing hourly windows are skipped rather than fabricated.

## Project layout

```text
weather-forecasting/
├── api/
│   └── main.py                  # FastAPI routes and validation
├── src/
│   ├── data_preprocessing.py    # Cleaning, resampling, splitting, scaling, sequences
│   ├── model_builder.py         # RNN/LSTM/GRU model definitions
│   ├── train.py                 # Training and model saving
│   ├── evaluate.py              # Validation and test evaluation
│   ├── predict.py               # Load model/scaler and predict
│   └── create_api_input.py      # Generate an example JSON request
├── test/                        # pytest tests (may be named tests/ locally)
│   ├── conftest.py
│   └── test_api.py
├── data/raw/                    # Not tracked by Git
├── data/processed/              # Not tracked by Git
├── models/                      # Trained artifacts not tracked by Git
├── results/                     # Generated output not tracked by Git
├── pyproject.toml
├── uv.lock
└── README.md
```

## Setup with uv

Install [uv](https://docs.astral.sh/uv/) and a compatible Python version, then from the project root:

```powershell
uv sync
```

Download and extract the dataset as described above. Create `data/raw`, `data/processed`, `models`, and `results` directories if needed.

### Prepare data and scaler

```powershell
uv run python src/data_preprocessing.py
```

This runs the preprocessing pipeline and, in the latest project version, should save the training-fitted scaler to `models/weather_scaler.pkl`. Confirm that `save_scaler(scaler)` is called after `normalize_data(...)` in the script's main block.

### Train the LSTM model

In `src/train.py`, configure the model builder and save path for LSTM:

```python
model = build_model(model_type="LSTM", units=32, learning_rate=0.001)
# After training:
model.save("models/weather_lstm.keras")
```

The successful LSTM experiment used a 24-hour input window, 4 features, batch size 64, maximum 30 epochs, and early stopping with patience 5. Then run:

```powershell
uv run python src/train.py
```

**Important:** `train.py` was also used for RNN and GRU experiments. Check its current `model_type`, save path, and training settings before running it. Do not overwrite another model accidentally. The scaler must be fitted on the same training data and feature order used for the saved model.

### Run local inference

```powershell
uv run python src/predict.py
```

This reads the latest 24 consecutive hourly records from the historical processed CSV and predicts the following hour.

## Run the API

```powershell
uv run uvicorn api.main:app --reload
```

- Interactive documentation: <http://127.0.0.1:8000/docs>
- Health check: `GET /health`
- Prediction: `POST /predict`

The API loads `models/weather_lstm.keras` and `models/weather_scaler.pkl` at startup. Both files must exist locally.

### Prediction request

The JSON body must contain **exactly 24 observations**, ordered oldest to newest, with timestamps spaced exactly one hour apart. Each observation has:

```json
{
  "timestamp": "2016-12-31T01:00:00",
  "temperature": -5.0,
  "pressure": 1005.0,
  "humidity": 80.0,
  "wind_speed": 1.0
}
```

This is **one observation**, not a complete request. Generate a complete 24-observation request from the dataset:

```powershell
uv run python src/create_api_input.py
```

Copy the contents of `results/api_request.json` into `POST /predict` in Swagger UI. Example response from the historical-data integration test:

```json
{
  "predicted_temperature_celsius": -5.34,
  "forecast_horizon_hours": 1,
  "forecast_for": "2017-01-01T01:00:00"
}
```

The example is a historical forecast, **not a current forecast**. The API validates numeric values, required fields, the 24-item count, and hourly timestamp continuity. Invalid requests return HTTP 422.

## Run automated tests

```powershell
uv run pytest -v
```

The project currently has **7 passing API tests** covering health, valid prediction, invalid humidity, invalid timestamps, missing temperature, incorrect observation count, and invalid pressure. Test fixtures are generated independently of the manually edited `results/api_request.json`.

## Reproducibility and limitations

- `pyproject.toml` and `uv.lock` are committed; `.venv`, datasets, generated results, and trained model artifacts are excluded from Git.
- The data is from Jena, Germany, and cannot be assumed to represent other locations.
- The API expects 24 actual hourly observations, not arbitrary synthetic values or live weather pulled automatically.
- Models were compared using a fixed chronological split; evaluation on other periods and repeated seeds would provide stronger evidence.
- The current API checks hourly timestamp spacing but does not ingest a live data feed or manage time zones for arbitrary locations.
- Never load untrusted `.pkl`/joblib model artifacts.

## Future improvements

- Automated artifact/version management for the model and scaler.
- CI workflow running pytest on each push.
- More robust backtesting and model monitoring.
- Live weather ingestion and explicit time-zone handling.
- Multi-step temperature forecasting.

## Acknowledgments

Weather dataset: Max Planck Institute for Biogeochemistry, via the [TensorFlow time-series forecasting tutorial](https://www.tensorflow.org/tutorials/structured_data/time_series).
