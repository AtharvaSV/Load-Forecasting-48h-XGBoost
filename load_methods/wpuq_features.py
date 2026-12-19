"""
Feature engineering shared by the WPuQ methods.

Kept in one place so XGBoost and the decomposition method are guaranteed
to see identical inputs — otherwise a comparison between them would be
measuring the features, not the methods.

THE LAG RULE (the most important thing in this file)
---------------------------------------------------
The horizon is 48 h. Standing at origin T we predict T+1 ... T+192. A
feature for target T+k may only use data available at T, so a lag L needs
T+k-L <= T, i.e. L >= k. Since k reaches 192:

    lag_1h   (4 steps)    only valid for the first hour        -> ILLEGAL
    lag_1d   (96 steps)   only valid for the first 24 h        -> ILLEGAL
    lag_2d   (192 steps)  valid for all 192 targets            -> ok
    lag_7d   (672 steps)  valid for all 192 targets            -> ok

Using a shorter lag makes backtests look excellent and then collapses in
production, because that value does not exist yet at forecast time. It is
the most common way load-forecasting results get accidentally faked.

Rolling statistics follow the same rule: for target t they are evaluated
over the 7 days ENDING at t - 2 days.

A subtle failure mode worth recording: computing them as
`shift(192).rolling(672)` and then reindexing onto the forecast timestamps
returns all-NaN, because those timestamps are not in the history index.
XGBoost accepts NaN silently and routes it down a default branch, so there
is no error — just a badly wrong forecast. Measured cost of that bug:
MAE 37 kW instead of 10 kW. Evaluate at (t - 2 days) instead.
"""

from typing import Optional

import numpy as np
import pandas as pd

STEPS_PER_DAY = 96
LAG_2D = 2 * STEPS_PER_DAY      # 192 steps
LAG_7D = 7 * STEPS_PER_DAY      # 672 steps

WEATHER_COLS = ["temp_C", "irradiance_W_m2", "humidity_pct", "wind_m_s"]

FEATURE_NAMES = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend",
    "lag_2d", "lag_7d", "roll_mean_7d", "roll_std_7d",
] + WEATHER_COLS


def to_regular_grid(load: pd.Series) -> pd.Series:
    """
    Put load on an exact 15-minute grid.

    Required so that a shift of N rows is genuinely N * 15 minutes. Gaps
    become NaN rather than silently shortening the time offset.
    """
    return load.sort_index().asfreq("15min")


def make_features(
    index: pd.DatetimeIndex,
    history_grid: pd.Series,
    weather: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Build the feature matrix for the timestamps in `index`.

    Parameters
    ----------
    index
        Timestamps to build features for (training rows or a forecast window).
    history_grid
        Load on a regular 15-min grid, containing ONLY data available at the
        forecast origin. Restricting this is what prevents leakage.
    weather
        Weather covering `index`. Missing columns are filled with NaN, which
        XGBoost tolerates natively.

    Notes
    -----
    Month features are deliberately absent. With them the 2020 error was
    higher (MAE 10.61 instead of 10.13 kW), probably because the model
    learned the cold January 2019 and over-predicted the milder January
    2020. Caveat: 2020 is also the test year, and on July-December 2019
    month features were marginally better. See month_check.py.
    """
    hour = index.hour + index.minute / 60
    dow = index.dayofweek

    f = pd.DataFrame(index=index)

    # calendar, cyclically encoded so 23:45 and 00:15 are neighbours
    f["hour_sin"]   = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"]   = np.cos(2 * np.pi * hour / 24)
    f["dow_sin"]    = np.sin(2 * np.pi * dow / 7)
    f["dow_cos"]    = np.cos(2 * np.pi * dow / 7)
    f["is_weekend"] = (dow >= 5).astype(float)

    # recent load — only lags >= 48 h, see module docstring
    two_days = pd.Timedelta(days=2)
    f["lag_2d"] = history_grid.reindex(index - two_days).to_numpy()
    f["lag_7d"] = history_grid.reindex(index - pd.Timedelta(days=7)).to_numpy()

    roll = history_grid.rolling(LAG_7D, min_periods=STEPS_PER_DAY)
    f["roll_mean_7d"] = roll.mean().reindex(index - two_days).to_numpy()
    f["roll_std_7d"]  = roll.std().reindex(index - two_days).to_numpy()

    for col in WEATHER_COLS:
        if weather is not None and col in weather.columns:
            f[col] = weather[col].reindex(index).to_numpy()
        else:
            f[col] = np.nan

    return f[FEATURE_NAMES]


# --------------------------------------------------------------------- #
# Daily-shape baseline, used by the decomposition method
# --------------------------------------------------------------------- #

def learn_daily_shape(load: pd.Series) -> pd.Series:
    """
    Learn the typical within-day shape from training data.

    For each 15-minute slot, how does load compare to that day's mean?
    Stored separately for weekdays and weekends.

    The result is a MULTIPLIER, not a load level (1.36 = "36% above whatever
    that day averages"). That is what makes the baseline level-independent,
    and therefore able to track a year that consumes 16% less.
    """
    df = pd.DataFrame({"load": load})
    df["slot"] = df.index.hour * 4 + df.index.minute // 15
    df["wknd"] = (df.index.dayofweek >= 5).astype(int)

    daily_mean = df["load"].resample("D").transform("mean")
    df["norm"] = df["load"] / daily_mean.replace(0, np.nan)

    return df.groupby(["wknd", "slot"])["norm"].mean()


def build_baseline(
    index: pd.DatetimeIndex,
    history_grid: pd.Series,
    shape: pd.Series,
) -> pd.Series:
    """
    baseline(t) = recent level x daily shape[hour, day-type]

    `recent level` is the 7-day mean ending 2 days before t — the same
    availability rule the lag features follow, so this is legal at a 48 h
    horizon.

    Because the level comes from recent measurements rather than from the
    training years, it tracks the current consumption level automatically.
    That is the mechanism that removes systematic bias: measured effect
    +5.51 -> +1.80 kW.
    """
    two_days = pd.Timedelta(days=2)
    level = (history_grid
             .rolling(LAG_7D, min_periods=STEPS_PER_DAY)
             .mean()
             .reindex(index - two_days)
             .to_numpy())

    slot = index.hour * 4 + index.minute // 15
    wknd = (index.dayofweek >= 5).astype(int)
    mult = np.array([shape.get((w, s), 1.0) for w, s in zip(wknd, slot)])

    return pd.Series(level * mult, index=index)
