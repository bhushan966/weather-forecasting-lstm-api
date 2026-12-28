from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = BASE_DIR / "data" / "raw" / "jena_climate_2009_2016.csv"


def load_data():
    df = pd.read_csv(DATA_PATH)

    df["Date Time"] = pd.to_datetime(
        df["Date Time"],
        format="%d.%m.%Y %H:%M:%S"
    )

    df = df.sort_values("Date Time").reset_index(drop=True)

    return df


def explore_data(df):
    print("\nDATASET SHAPE")
    print(df.shape)

    print("\nFIRST 5 ROWS")
    print(df.head())

    print("\nCOLUMN INFORMATION")
    df.info()

    print("\nMISSING VALUES")
    print(df.isnull().sum())

    print("\nDUPLICATE ROWS")
    print(df.duplicated().sum())

    print("\nSTATISTICAL SUMMARY")
    print(df.describe())

    # Temperature statistics
    print("\nTEMPERATURE STATISTICS")

    temp = df["T (degC)"]

    print("Minimum:", temp.min())
    print("Maximum:", temp.max())
    print("Mean:", temp.mean())

    # Duplicate timestamps
    print("\nDUPLICATE TIMESTAMPS")

    print(df["Date Time"].duplicated().sum())


def clean_data(df):

    print("\nSTARTING DATA CLEANING")

    # 1. Remove duplicate rows
    df = df.drop_duplicates().copy()

    # 2. Sort chronologically
    df = df.sort_values("Date Time")

    # 3. Reset index
    df = df.reset_index(drop=True)

    print("Shape after cleaning:", df.shape)

    print(
        "Remaining duplicate timestamps:",
        df["Date Time"].duplicated().sum()
    )

    print(
        "Remaining missing values:",
        df.isnull().sum().sum()
    )

    return df

def save_cleaned_data(df):

    output_path = (
        BASE_DIR / "data" / "processed" / "cleaned_weather.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False
    )

    print("\nCleaned dataset saved successfully!")

def resample_hourly(df):

    print("\nSTARTING HOURLY RESAMPLING")

    # Set datetime as index
    df = df.set_index("Date Time")

    # Convert 10-minute observations to hourly averages
    hourly_df = df.resample("1h").mean()

    # Restore Date Time as a column
    hourly_df = hourly_df.reset_index()

    print("Hourly Dataset Shape:", hourly_df.shape)

    print("\nFirst 5 Hourly Records:")
    print(hourly_df.head())

    print(
        "\nMissing Values After Resampling:",
        hourly_df.isnull().sum().sum()
    )

    return hourly_df

def select_features(df):

    print("\nSELECTING FEATURES")

    selected_columns = [
        "Date Time",
        "T (degC)",
        "p (mbar)",
        "rh (%)",
        "wv (m/s)"
    ]

    selected_df = df[selected_columns].copy()

    print("Selected Dataset Shape:", selected_df.shape)

    print("\nSelected Features:")
    print(selected_df.columns.tolist())

    return selected_df

def save_hourly_data(df):

    output_path = (
        BASE_DIR / "data" / "processed" / "hourly_weather.csv"
    )

    df.to_csv(output_path, index=False)

    print("\nHourly dataset saved successfully!")

def inspect_missing_values(df):

    print("\nMISSING VALUE ANALYSIS")

    print("\nMissing values per column:")
    print(df.isnull().sum())

    print("\nRows containing missing values:")
    print(df.isnull().any(axis=1).sum())

    print("\nFirst 10 rows with missing values:")
    print(
        df[df.isnull().any(axis=1)].head(10)
    )

def analyze_missing_gaps(df):

    print("\nANALYZING MISSING GAPS")

    missing = df["T (degC)"].isna()

    # Identify consecutive groups
    groups = missing.ne(missing.shift()).cumsum()

    gap_sizes = (
        missing.groupby(groups)
        .sum()
    )

    gap_sizes = gap_sizes[gap_sizes > 0]

    print("Total Missing Gaps:", len(gap_sizes))

    print("Largest Gap (hours):", gap_sizes.max())

    print("\nGap Sizes:")
    print(gap_sizes.value_counts().sort_index())

def create_sequences(df, time_steps=24):

    features = [
        "T (degC)",
        "p (mbar)",
        "rh (%)",
        "wv (m/s)"
    ]

    data = df[features].to_numpy(dtype=float)

    X = []
    y = []

    skipped = 0

    for i in range(time_steps, len(data)):

        window = data[i-time_steps:i]

        target = data[i, 0]

        # Skip missing sequences
        if np.isnan(window).any() or np.isnan(target):
            skipped += 1
            continue

        X.append(window)
        y.append(target)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    print("X Shape:", X.shape)
    print("y Shape:", y.shape)
    print("Skipped Sequences:", skipped)

    return X, y


def split_data(df):

    print("\nSPLITTING DATA")

    total = len(df)

    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    train_df = df.iloc[:train_end].copy()

    val_df = df.iloc[train_end:val_end].copy()

    test_df = df.iloc[val_end:].copy()

    print("Training Shape:", train_df.shape)
    print("Validation Shape:", val_df.shape)
    print("Testing Shape:", test_df.shape)

    return train_df, val_df, test_df

def normalize_data(train_df, val_df, test_df):

    print("\nNORMALIZING DATA")

    features = [
        "T (degC)",
        "p (mbar)",
        "rh (%)",
        "wv (m/s)"
    ]

    scaler = MinMaxScaler()

    # Fit only on training data
    scaler.fit(train_df[features].dropna())

    train_scaled = train_df.copy()
    val_scaled = val_df.copy()
    test_scaled = test_df.copy()

    train_scaled[features] = scaler.transform(
        train_df[features]
    )

    val_scaled[features] = scaler.transform(
        val_df[features]
    )

    test_scaled[features] = scaler.transform(
        test_df[features]
    )

    print("Normalization completed!")

    return train_scaled, val_scaled, test_scaled, scaler

def save_scaler(scaler):

    print("\nSAVING SCALER")

    scaler_path = (
        BASE_DIR / "models" / "weather_scaler.pkl"
    )

    scaler_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        scaler,
        scaler_path
    )

    print("Scaler saved successfully!")
    print("Path:", scaler_path)

if __name__ == "__main__":

    data = load_data()

    explore_data(data)

    cleaned_data = clean_data(data)

    save_cleaned_data(cleaned_data)

    hourly_data = resample_hourly(cleaned_data)

    selected_data = select_features(hourly_data)

    inspect_missing_values(selected_data)

    analyze_missing_gaps(selected_data)

    save_hourly_data(selected_data)

    # Chronological split
    train_df, val_df, test_df = split_data(selected_data)

    # Normalize
    train_scaled, val_scaled, test_scaled, scaler = normalize_data(
        train_df,
        val_df,
        test_df
    )

    print("\nTRAINING SEQUENCES")

    X_train, y_train = create_sequences(
        train_scaled,
        time_steps=24
    )

    print("\nVALIDATION SEQUENCES")

    X_val, y_val = create_sequences(
        val_scaled,
        time_steps=24
    )

    print("\nTESTING SEQUENCES")

    X_test, y_test = create_sequences(
        test_scaled,
        time_steps=24
    )

    train_scaled, val_scaled, test_scaled, scaler = normalize_data(
    train_df,
    val_df,
    test_df
    )

    save_scaler(scaler) 