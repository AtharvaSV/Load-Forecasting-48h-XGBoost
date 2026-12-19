"""
Shared interface for every load forecasting method.

This is what makes the design modular. The orchestrator depends only on
this interface, never on a specific method, so methods can be swapped or
run side by side without changing anything else.

Adding a new method = write a class inheriting LoadForecastMethod and
implement name / fit / predict. Nothing else in the system changes.

THE TWO-PHASE CONTRACT
----------------------
    fit(load, weather)      once, on historical data (may be a no-op)
    predict(...)            repeatedly, one call per forecast

    Methods needing no training (naive baselines, BDEW) simply inherit
    the default no-op fit().

NO-LEAKAGE RULE
---------------
The `history` passed to predict() never contains a value at or after
reference_time. The caller guarantees this in one place, so individual
methods cannot accidentally read the future.

Weather for the forecast window is passed separately, because in
deployment it comes from a forecast provider (e.g. DWD) rather than from
measurement.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional

import pandas as pd


class LoadForecastMethod(ABC):

    # ------------------------------------------------------------------ #
    # Identity
    # ------------------------------------------------------------------ #

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier used in column names, DB rows and logs."""

    @property
    def produces_interval(self) -> bool:
        """True if predict() also returns load_W_lower / load_W_upper."""
        return False

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #

    def fit(
        self,
        load: pd.Series,
        weather: Optional[pd.DataFrame] = None,
    ) -> "LoadForecastMethod":
        """
        Train on historical data. Default is a no-op.

        Parameters
        ----------
        load
            Measured load in Watts, DatetimeIndex, training period only.
        weather
            Optional weather covering the same period.

        Returns self, so callers can chain: method.fit(load, wx)
        """
        return self

    # ------------------------------------------------------------------ #
    # Forecasting
    # ------------------------------------------------------------------ #

    @abstractmethod
    def predict(
        self,
        reference_time: datetime,
        horizon_hours: int = 48,
        resolution_minutes: int = 15,
        history: Optional[pd.Series] = None,
        weather: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Produce a forecast starting at reference_time.

        Parameters
        ----------
        reference_time
            Start of the forecast window.
        horizon_hours
            How far ahead to forecast (default 48).
        resolution_minutes
            Step size in minutes (default 15).
        history
            Measured load in Watts, strictly BEFORE reference_time.
            Methods needing recent load (naive, lag-based, decomposition)
            use it; BDEW ignores it. When None, a method depending on it
            must fall back to something documented and log that it did.
        weather
            Weather covering the forecast window. Measured values during
            backtesting; a weather forecast in deployment.

        Returns
        -------
        DataFrame with columns:
            timestamp_local : forecast valid time
            load_W          : predicted load in Watts
        plus, when produces_interval is True:
            load_W_lower    : lower bound of the prediction interval
            load_W_upper    : upper bound
        """

    # ------------------------------------------------------------------ #
    # Helper shared by implementations
    # ------------------------------------------------------------------ #

    @staticmethod
    def _forecast_index(
        reference_time: datetime,
        horizon_hours: int,
        resolution_minutes: int,
        like: Optional[pd.Series] = None,
    ) -> pd.DatetimeIndex:
        """
        Build the timestamp index for a forecast window.

        If `like` is given, match its timezone so later joins line up.
        """
        n = int(horizon_hours * 60 / resolution_minutes)
        ts = pd.Timestamp(reference_time)
        tz = getattr(getattr(like, "index", None), "tz", None)
        if tz is not None:
            ts = ts.tz_localize(tz) if ts.tz is None else ts.tz_convert(tz)
        return pd.date_range(ts, periods=n, freq=f"{resolution_minutes}min")

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r}>"
