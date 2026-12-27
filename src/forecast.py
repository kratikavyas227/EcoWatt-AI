
import torch
import numpy as np
import pandas as pd
from pathlib import Path

from models.lstm_model import EnergyLSTM


BASE = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE / "models" / "energy_lstm.pth"
SCALER_PATH = BASE / "models" / "scaler.npz"
DATA_PATH = BASE / "data" / "energy_data.csv"


def forecast_energy(hours=24):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    df = pd.read_csv(DATA_PATH)

    scaler_data = np.load(SCALER_PATH)
    scale = scaler_data["scale"]
    minimum = scaler_data["min"]

    features = [
        "consumption_kwh",
        "temperature",
        "solar_generation_kwh",
        "hour",
        "day_of_week",
        "month"
    ]

    model = EnergyLSTM().to(device)
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model.eval()

    recent = df[features].tail(24).to_numpy(dtype=float)

    sequence = recent * scale + minimum

    results = []

    last_time = pd.to_datetime(df["timestamp"].iloc[-1])

    for step in range(1, hours + 1):

        x = torch.tensor(
            sequence[-24:][None, :, :],
            dtype=torch.float32
        ).to(device)

        with torch.no_grad():
            prediction = model(x).item()

        predicted_kwh = (
            prediction - minimum[0]
        ) / scale[0]

        predicted_kwh = max(0, predicted_kwh)

        next_time = last_time + pd.Timedelta(hours=step)

        hour = next_time.hour
        day = next_time.dayofweek
        month = next_time.month

        previous = sequence[-1].copy()

        next_row = np.array([
            predicted_kwh,
            previous[1],
            previous[2],
            hour,
            day,
            month
        ])

        sequence = np.vstack([sequence, next_row])

        results.append({
            "timestamp": next_time,
            "predicted_kwh": predicted_kwh
        })

    return pd.DataFrame(results)
