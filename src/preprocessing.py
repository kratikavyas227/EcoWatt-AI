
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


FEATURES = [
    "consumption_kwh",
    "temperature",
    "solar_generation_kwh",
    "hour",
    "day_of_week",
    "month"
]


def load_and_prepare(path):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    for column in FEATURES:
        df[column] = df[column].interpolate().ffill().bfill()

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[FEATURES])

    return df, scaled, scaler


def create_sequences(data, sequence_length=24):
    X, y = [], []

    for i in range(sequence_length, len(data)):
        X.append(data[i-sequence_length:i])
        y.append(data[i, 0])

    return np.asarray(X), np.asarray(y)
