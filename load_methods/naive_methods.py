"""
Naive Reference Baselines.

These are the bar that every ML method must clear. In load forecasting
literature they are always reported, because households repeat their
habits so strongly that "just copy yesterday" is a surprisingly hard
baseline to beat.

If XGBoost or LSTM cannot beat these, the ML adds no value and should
not be deployed. This is the honest test.

Two variants:
  NaivePersistenceMethod  — copy the same time yesterday   (lag 24 h)
  NaiveSeasonalMethod     — copy the same time last week   (lag 7 days)

The weekly variant is usually stronger because it aligns weekday with
weekday and weekend with weekend, which the daily variant does not.
"""

import logging
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from .base import LoadForecastMethod
from .profile_method import BDEWProfileMethod

logger = logging.getLogger(__name__)


class _NaiveLagMethod(LoadForecastMethod):
    """
    Shared implementation: forecast(t) = measured load at (t - lag).

    Because the lag is always >= the forecast horizon for the weekly
    variant, every required value is genuinely available at prediction
    time. For the daily variant beyond 24 h, the lag reaches into the
    forecast window itself, so we recurse onto already-predicted values
    (documented below).
    """

    def __init__(self, lag_days: int, annual_demand_kwh: float = 3500.0):
        self.lag_days = lag_days
        self.annual_demand_kwh = annual_demand_kwh
        self._fallback = BDEWProfileMethod(annual_demand_kwh=annual_demand_kwh)

    def predict(
        self,
        reference_time: datetime,
        horizon_hours: int = 48,
        resolution_minutes: int = 15,
        history: Optional[pd.Series] = None,
        weather=None,          # accepted for interface compatibility; unused
    ) -> pd.DataFrame:
        future_idx = self._forecast_index(
            reference_time, horizon_hours, resolution_minutes, like=history
        )

        # No measured history available (e.g. live EMS before OPC-UA is
        # connected) -> fall back to BDEW so the pipeline never breaks.
        if history is None or len(history) == 0:
            logger.warning(
                "%s: no measured history supplied, falling back to BDEW profile.",
                self.name,
            )
            return self._fallback.predict(
                reference_time, horizon_hours, resolution_minutes
            )

        hist = history.dropna().sort_index()
        lag = timedelta(days=self.lag_days)

        # Build a lookup that grows as we predict, so the daily variant can
        # reference its own earlier predictions once the lag runs past the
        # end of measured history.
        known = {ts: float(v) for ts, v in hist.items()}

        values = []
        for ts in future_idx:
            source_ts = ts - lag
            val = known.get(source_ts)

            if val is None:
                # Nearest measured sample within +/- one resolution step.
                val = self._nearest(hist, source_ts, resolution_minutes)

            if val is None:
                # Still nothing usable -> last resort, most recent measurement.
                val = float(hist.iloc[-1])

            values.append(val)
            known[ts] = val  # allow recursion for lags shorter than horizon

        return pd.DataFrame({
            "timestamp_local": future_idx,
            "load_W": np.round(values, 1),
        })

    @staticmethod
    def _nearest(
        hist: pd.Series,
        target: pd.Timestamp,
        resolution_minutes: int,
    ) -> Optional[float]:
        """Nearest measured value within one resolution step of target."""
        if len(hist) == 0:
            return None
        pos = hist.index.get_indexer([target], method="nearest")[0]
        if pos < 0:
            return None
        found = hist.index[pos]
        if abs((found - target).total_seconds()) <= resolution_minutes * 60:
            return float(hist.iloc[pos])
        return None


class NaivePersistenceMethod(_NaiveLagMethod):
    """
    Forecast = measured load at the same time yesterday.

    Strong for the first 24 h. Beyond that the 24 h lag reaches into the
    forecast window, so hours 24-48 recurse onto hours 0-24 of this same
    forecast (i.e. yesterday's profile repeated twice).

    Weakness: does not distinguish weekday from weekend. A Friday
    forecast used for Saturday will be systematically wrong.
    """

    def __init__(self, annual_demand_kwh: float = 3500.0):
        super().__init__(lag_days=1, annual_demand_kwh=annual_demand_kwh)

    @property
    def name(self) -> str:
        return "naive_yesterday"


class NaiveSeasonalMethod(_NaiveLagMethod):
    """
    Forecast = measured load at the same time last week.

    Usually the stronger of the two baselines: a 7-day lag aligns Monday
    with Monday and Saturday with Saturday, so the weekday/weekend shape
    is preserved.

    Also fully legitimate for a 48 h horizon — a 7-day lag (672 steps)
    always exceeds the 192-step horizon, so every value it needs is real
    measured data. No recursion required.
    """

    def __init__(self, annual_demand_kwh: float = 3500.0):
        super().__init__(lag_days=7, annual_demand_kwh=annual_demand_kwh)

    @property
    def name(self) -> str:
        return "naive_lastweek"
