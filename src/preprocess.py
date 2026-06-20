"""
preprocess.py
-------------
Load raw sensor CSV, engineer rolling-window features, and return
train/test splits ready for modelling.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_COLS = ["temperature_C", "vibration_mm_s", "pressure_bar", "rpm"]
WINDOW = 10  # rolling window size (10 readings = 100 min)


def load_data(path: str = "data/sample/sensor_data.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling mean, std, and rate-of-change features."""
    for col in FEATURE_COLS:
        df[f"{col}_roll_mean"] = df[col].rolling(WINDOW, min_periods=1).mean()
        df[f"{col}_roll_std"]  = df[col].rolling(WINDOW, min_periods=1).std().fillna(0)
        df[f"{col}_diff"]      = df[col].diff().fillna(0)
    return df


def get_splits(path: str = "data/sample/sensor_data.csv", test_size: float = 0.2):
    df = load_data(path)
    df = engineer_features(df)

    feature_cols = (
        FEATURE_COLS
        + [f"{c}_roll_mean" for c in FEATURE_COLS]
        + [f"{c}_roll_std"  for c in FEATURE_COLS]
        + [f"{c}_diff"      for c in FEATURE_COLS]
    )

    X = df[feature_cols].values
    y = df["anomaly"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print(f"Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"Anomaly rate  train: {y_train.mean():.2%}  test: {y_test.mean():.2%}")
    return X_train, X_test, y_train, y_test, scaler
