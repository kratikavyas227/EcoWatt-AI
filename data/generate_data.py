
import numpy as np
import pandas as pd
from pathlib import Path


def generate_energy_data(days=730, seed=42):
    rng = np.random.default_rng(seed)

    hours = days * 24
    timestamps = pd.date_range(
        "2024-01-01",
        periods=hours,
        freq="h"
    )

    hour = timestamps.hour.to_numpy()
    day = timestamps.dayofweek.to_numpy()
    month = timestamps.month.to_numpy()
    day_of_year = timestamps.dayofyear.to_numpy()

    temperature = (
        25
        + 8 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        + 5 * np.sin(2 * np.pi * (hour - 8) / 24)
        + rng.normal(0, 2, hours)
    )

    morning_peak = 35 * np.exp(-((hour - 9) / 2.5) ** 2)
    evening_peak = 65 * np.exp(-((hour - 19) / 3) ** 2)

    daytime = 20 * np.exp(-((hour - 14) / 4) ** 2)

    weekend_effect = np.where(day >= 5, 12, 0)

    seasonal_effect = 15 * np.sin(
        2 * np.pi * (month - 1) / 12
    )

    temperature_effect = np.maximum(
        temperature - 25, 0
    ) * 2.5

    trend = np.linspace(0, 8, hours)

    consumption = (
        120
        + morning_peak
        + evening_peak
        + daytime
        + weekend_effect
        + seasonal_effect
        + temperature_effect
        + trend
        + rng.normal(0, 8, hours)
    )

    consumption = np.maximum(consumption, 30)

    solar_generation = (
        35
        * np.maximum(np.sin(np.pi * (hour - 6) / 12), 0)
        * (1 + 0.2 * np.sin(2 * np.pi * day_of_year / 365))
    )

    solar_generation += rng.normal(0, 1.5, hours)
    solar_generation = np.maximum(solar_generation, 0)

    grid_import = np.maximum(
        consumption - solar_generation, 0
    )

    df = pd.DataFrame({
        "timestamp": timestamps,
        "temperature": temperature,
        "hour": hour,
        "day_of_week": day,
        "month": month,
        "consumption_kwh": consumption,
        "solar_generation_kwh": solar_generation,
        "grid_import_kwh": grid_import
    })

    output = Path(__file__).resolve().parent / "energy_data.csv"
    df.to_csv(output, index=False)

    print("Energy dataset generated successfully!")
    print("Rows:", len(df))
    print("Saved:", output)


if __name__ == "__main__":
    generate_energy_data()
