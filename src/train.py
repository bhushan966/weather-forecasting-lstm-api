import tensorflow as tf

from data_preprocessing import (
    load_data,
    clean_data,
    resample_hourly,
    select_features,
    split_data,
    normalize_data,
    create_sequences
)

from model_builder import build_model


def train_model():

    # Load and preprocess data
    data = load_data()

    cleaned = clean_data(data)

    hourly = resample_hourly(cleaned)

    selected = select_features(hourly)

    train_df, val_df, test_df = split_data(selected)

    train_scaled, val_scaled, test_scaled, scaler = normalize_data(
        train_df,
        val_df,
        test_df
    )

    # Create sequences
    X_train, y_train = create_sequences(train_scaled, 24)

    X_val, y_val = create_sequences(val_scaled, 24)

    X_test, y_test = create_sequences(test_scaled, 24)

    # Build model
    model = build_model(
        model_type="GRU",
        units=32,
        learning_rate=0.001
    )
    # Early stopping
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    # Train
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=64,
        shuffle=False,
        callbacks=[early_stopping]
    )

    # Save model
    # model.save("models/weather_rnn.keras")
    # model.save("models/weather_rnn_v2.keras")
    # model.save("models/weather_lstm.keras")
    model.save("models/weather_gru.keras")

    print("\nModel saved successfully!")

    print(
        "Epochs completed:",
        len(history.history["loss"])
    )

    print(
        "Best Validation Loss:",
        min(history.history["val_loss"])
    )


if __name__ == "__main__":
    train_model()