from pathlib import Path

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from data_preprocessing import (
    load_data,
    clean_data,
    resample_hourly,
    select_features,
    split_data,
    normalize_data,
    create_sequences
)


# ======================================
# PROJECT PATHS
# ======================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATHS = {
    "RNN V1": BASE_DIR / "models" / "weather_rnn.keras",
    "RNN V2": BASE_DIR / "models" / "weather_rnn_v2.keras",
    "LSTM": BASE_DIR / "models" / "weather_lstm.keras",
    "GRU": BASE_DIR / "models" / "weather_gru.keras"
}

# ======================================
# VALIDATION COMPARISON
# ======================================

def evaluate_models():

    print("\nSTARTING VALIDATION COMPARISON")

    # 1. Check model files
    for path in MODEL_PATHS.values():

        if not path.exists():
            raise FileNotFoundError(
                f"Model not found: {path}"
            )

    # 2. Load models
    models = {}

    for name, path in MODEL_PATHS.items():

        if not path.exists():
            raise FileNotFoundError(
                f"Model not found: {path}"
            )

        models[name] = tf.keras.models.load_model(
            path,
            compile=False
        )
        
    print("\nBoth models loaded successfully!")

    # 3. Prepare dataset
    data = load_data()

    cleaned_data = clean_data(data)

    hourly_data = resample_hourly(cleaned_data)

    selected_data = select_features(hourly_data)

    train_df, val_df, test_df = split_data(
        selected_data
    )

    train_scaled, val_scaled, test_scaled, scaler = (
        normalize_data(
            train_df,
            val_df,
            test_df
        )
    )

    # 4. Create validation sequences
    X_val, y_val = create_sequences(
        val_scaled,
        time_steps=24
    )

    print("\nValidation Shape:", X_val.shape)

    # 5. Temperature scaling information
    temp_min = scaler.data_min_[0]

    temp_range = scaler.data_range_[0]

    actual = (
        y_val * temp_range + temp_min
    )


    print("\nMODEL COMPARISON RESULTS")

    for name, model in models.items():

        predicted_scaled = model.predict(
            X_val,
            batch_size=64,
            verbose=0
        ).flatten()

        predicted = (
            predicted_scaled * temp_range + temp_min
        )

        mae = mean_absolute_error(
            actual,
            predicted
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        )

        bias = np.mean(
            predicted - actual
        )

        absolute_errors = np.abs(predicted - actual)

        print(
            "Maximum Absolute Error:",
            round(np.max(absolute_errors), 4)
        )

        print(
            "95th Percentile Error:",
            round(np.percentile(absolute_errors, 95), 4)
        )

        print(f"\n{name}")

        print(f"Validation MAE: {mae:.4f} °C")

        print(f"Validation RMSE: {rmse:.4f} °C")

        print(f"Validation Bias: {bias:+.4f} °C")

    print("\nValidation comparison completed!")

def final_test_evaluation():

    print("\nFINAL LSTM TEST EVALUATION")

    model = tf.keras.models.load_model(
        MODEL_PATHS["LSTM"],
        compile=False
    )

    data = load_data()

    cleaned = clean_data(data)

    hourly = resample_hourly(cleaned)

    selected = select_features(hourly)

    train_df, val_df, test_df = split_data(selected)

    train_scaled, val_scaled, test_scaled, scaler = (
        normalize_data(
            train_df,
            val_df,
            test_df
        )
    )

    X_test, y_test = create_sequences(
        test_scaled,
        time_steps=24
    )

    predictions_scaled = model.predict(
        X_test,
        batch_size=64,
        verbose=0
    ).flatten()

    temp_min = scaler.data_min_[0]
    temp_range = scaler.data_range_[0]

    actual = y_test * temp_range + temp_min

    predicted = (
        predictions_scaled * temp_range + temp_min
    )

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    bias = np.mean(predicted - actual)

    baseline_scaled = X_test[:, -1, 0]

    baseline = (
        baseline_scaled * temp_range + temp_min
    )

    baseline_mae = mean_absolute_error(
        actual,
        baseline
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(actual, baseline)
    )

    print(f"LSTM Test MAE: {mae:.4f} °C")
    print(f"LSTM Test RMSE: {rmse:.4f} °C")
    print(f"LSTM Test Bias: {bias:+.4f} °C")

    print(f"Baseline MAE: {baseline_mae:.4f} °C")
    print(f"Baseline RMSE: {baseline_rmse:.4f} °C")


if __name__ == "__main__":
    evaluate_models()
    final_test_evaluation()