"""
BDEW H0 Standard Load Profile Method.

Uses the German BDEW H0 (Haushalt 0) standard load profile via the
demandlib library. This is the industry-standard reference profile
used by every German utility for household load estimation.

The H0 profile accounts for:
- Time of day (morning peak, evening peak, night valley)
- Day of week (weekday vs weekend patterns)
- Season (summer, winter, transition periods)

This method is deterministic — given the same date and time it always
returns the same values. It requires no training and no internet access,
making it a reliable baseline that always works.
"""

from datetime import datetime

import demandlib.bdew as bdew
import pandas as pd

from .base import LoadForecastMethod


class BDEWProfileMethod(LoadForecastMethod):
    """
    Forecast load using the BDEW H0 standard profile.

    Parameters
    ----------
    annual_demand_kwh : float
        Expected annual electricity consumption in kWh.
        Typical German household: 2000–4000 kWh/year.
        Default 3500 kWh/year.
    """

    def __init__(self, annual_demand_kwh: float = 3500.0):
        self.annual_demand_kwh = annual_demand_kwh
        self._profile_cache: dict[int, pd.DataFrame] = {}

    @property
    def name(self) -> str:
        return "bdew_profile"

    def _get_annual_profile(self, year: int) -> pd.DataFrame:
        """Generate and cache the full-year BDEW H0 profile in Watts."""
        if year not in self._profile_cache:
            e_slp = bdew.ElecSlp(year)
            profile_kw = e_slp.get_scaled_power_profiles({"h0": self.annual_demand_kwh})
            self._profile_cache[year] = (profile_kw * 1000).rename(columns={"h0": "load_W"})
        return self._profile_cache[year]

    def predict(
        self,
        reference_time: datetime,
        horizon_hours: int = 48,
        resolution_minutes: int = 15,
        history=None,          # accepted for interface compatibility; unused
        weather=None,          # ditto
    ) -> pd.DataFrame:
        ref = pd.Timestamp(reference_time)
        end = ref + pd.Timedelta(hours=horizon_hours)

        # Collect profile rows — handle year boundary transparently
        parts = []
        for year in sorted({ref.year, end.year}):
            parts.append(self._get_annual_profile(year))
        full_profile = pd.concat(parts)
        full_profile = full_profile[~full_profile.index.duplicated(keep="first")]

        window = full_profile[(full_profile.index >= ref) & (full_profile.index < end)].copy()

        # If resolution differs from the native 15-min BDEW resolution, resample
        if resolution_minutes != 15:
            window = (
                window
                .resample(f"{resolution_minutes}min")
                .mean()
                .interpolate("linear")
            )

        window = window.reset_index().rename(columns={"index": "timestamp_local"})
        window["load_W"] = window["load_W"].clip(lower=0).round(1)
        return window[["timestamp_local", "load_W"]]
