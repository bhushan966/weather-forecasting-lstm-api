import tensorflow as tf


def build_model(
    model_type="RNN",
    time_steps=24,
    features=4,
    units=32,
    learning_rate=0.001
):

    model = tf.keras.Sequential()

    model.add(
        tf.keras.Input(
            shape=(time_steps, features)
        )
    )

    if model_type == "RNN":

        model.add(
            tf.keras.layers.SimpleRNN(units)
        )

    elif model_type == "LSTM":

        model.add(
            tf.keras.layers.LSTM(units)
        )

    elif model_type == "GRU":

        model.add(
            tf.keras.layers.GRU(units)
        )

    else:
        raise ValueError("Invalid model type")

    model.add(tf.keras.layers.Dense(1))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="mse",
        metrics=["mae"]
    )

    return model