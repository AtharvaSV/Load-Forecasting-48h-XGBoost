"""
Compare all load forecasting methods on the same forecasts across 2020.

Each method is trained on data before 2020 only. It then makes 48-hour
forecasts from up to 50 start dates spread over 2020, and every forecast is
scored on the same timestamps (those where load and weather both exist).

Run from the repository root:
    python backtest.py
"""

import numpy as np
import pandas as pd

from load_methods import (
    NaivePersistenceMethod,
    NaiveSeasonalMethod,
    WPuQDecompositionMethod,
    WPuQXGBoostMethod,
    wpuq_loader,
)

SPLIT = pd.Timestamp("2020-01-01", tz="Europe/Berlin")
HORIZON = pd.Timedelta(hours=48)
N_STEPS = 192
MAX_ORIGINS = 50


def main() -> None:
    load = wpuq_loader.load_transformer()          # full load series, in W
    data = wpuq_loader.load_wpuq()                 # rows with load and weather
    weather = data.drop(columns="load_W")
    test = data[data.index >= SPLIT]

    methods = [
        NaiveSeasonalMethod(),
        NaivePersistenceMethod(),
        WPuQXGBoostMethod(),
        WPuQDecompositionMethod(with_interval=True),
    ]
    for method in methods:
        method.fit(load[load.index < SPLIT], weather)

    midnights = test.index[(test.index.hour == 0) & (test.index.minute == 0)]
    n = min(MAX_ORIGINS, len(midnights))
    origins = midnights[np.unique(np.linspace(0, len(midnights) - 1, n).astype(int))]

    rows = []
    for origin in origins:
        actual = test.loc[(test.index >= origin) & (test.index < origin + HORIZON), "load_W"]
        if len(actual) < 0.9 * N_STEPS:            # too many measurements missing
            continue
        history = load[load.index < origin]        # nothing from the future
        for method in methods:
            fc = method.predict(origin, history=history, weather=weather)
            fc = fc.set_index("timestamp_local").reindex(actual.index)
            error = (fc["load_W"] - actual) / 1000
            row = {
                "method": method.name,
                "MAE_kW": error.abs().mean(),
                "RMSE_kW": np.sqrt((error**2).mean()),
                "bias_kW": error.mean(),
            }
            if "load_W_lower" in fc:
                inside = actual.between(fc["load_W_lower"], fc["load_W_upper"])
                row["coverage_%"] = inside.mean() * 100
            rows.append(row)

    results = pd.DataFrame(rows).groupby("method")
    table = results.mean()
    table.insert(0, "forecasts", results.size())
    table["skill_%"] = (1 - table["MAE_kW"] / table.loc["naive_yesterday", "MAE_kW"]) * 100
    print(table.sort_values("MAE_kW").round(2).to_string())


if __name__ == "__main__":
    main()
