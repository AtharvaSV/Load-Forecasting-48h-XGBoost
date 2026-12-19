"""
Should the model get month features? Compare with and without them.

2020 is the test year, so a choice based on it makes the 2020 score slightly
optimistic. The second half of 2019 is the fairer place to decide.

Run from the repository root:
    python month_check.py
"""

import numpy as np
import pandas as pd
import xgboost as xgb

from load_methods import wpuq_loader
from load_methods.wpuq_features import make_features, to_regular_grid
from load_methods.wpuq_xgboost import XGB_PARAMS

TZ = "Europe/Berlin"
# period: (train until, first test day, test until, max. number of forecasts)
PERIODS = {
    "Jul-Dec 2019": ("2019-06-30", "2019-07-07", "2019-12-31", 25),
    "2020 (test year)": ("2020-01-01", "2020-01-01", "2021-01-02", 50),
}


def main() -> None:
    grid = to_regular_grid(wpuq_loader.load_transformer() / 1000)
    data = wpuq_loader.load_wpuq()
    load, weather = data["load_W"] / 1000, data.drop(columns="load_W")

    def features(index, history, with_month):
        X = make_features(index, history, weather)
        if with_month:
            X["month_sin"] = np.sin(2 * np.pi * index.month / 12)
            X["month_cos"] = np.cos(2 * np.pi * index.month / 12)
        return X

    for period, (cut, start, end, n_max) in PERIODS.items():
        cut, start, end = (pd.Timestamp(t, tz=TZ) for t in (cut, start, end))
        train = load[load.index < cut]
        test = load[(load.index >= start) & (load.index < end)]
        midnights = test.index[(test.index.hour == 0) & (test.index.minute == 0)]
        n = min(n_max, len(midnights))
        origins = midnights[np.unique(np.linspace(0, len(midnights) - 1, n).astype(int))]

        for with_month in (False, True):
            X = features(train.index, grid, with_month)
            ok = X.notna().all(axis=1)
            model = xgb.XGBRegressor(objective="reg:squarederror", **XGB_PARAMS)
            model.fit(X[ok], train[ok])

            errors = []
            for origin in origins:
                window = (test.index >= origin) & (test.index < origin + pd.Timedelta(hours=48))
                actual = test[window]
                if len(actual) < 0.9 * 192:
                    continue
                index = pd.date_range(origin, periods=192, freq="15min")
                X = features(index, grid[grid.index < origin], with_month)
                forecast = pd.Series(model.predict(X), index=index)
                errors.append((forecast.reindex(actual.index) - actual).abs().mean())
            label = "with month" if with_month else "without month"
            print(f"{period:18s} {label:14s} MAE {np.mean(errors):5.2f} kW  ({len(errors)} forecasts)")


if __name__ == "__main__":
    main()
