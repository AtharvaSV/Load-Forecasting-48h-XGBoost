"""
WPuQ data loader — German single-family-house district with heat pumps.

Source : Schlemminger, Ohrdes, Schneider, Knoop (2022),
         "Dataset on electrical single-family house and heat pump load
         profiles in Germany", Scientific Data 9, 56.
         https://doi.org/10.1038/s41597-022-01156-1
         Data: https://doi.org/10.5281/zenodo.5642902   (CC-BY 4.0)

Site   : residential district in Lower Saxony, Germany
Period : 2018-04-11 -> 2021-01-01, 15-minute resolution
Scope  : 38 single-family houses (34 without PV, 4 with PV)

WHAT WE LOAD AND WHY
--------------------
We forecast the load at the district TRANSFORMER — the combined demand of
all 38 houses. That is the microgrid-scale quantity an EMS dispatches
against. Aggregation also removes per-household randomness that makes a
single house nearly unforecastable:

    single household (OPSD)   corr(load, load 7d earlier) = 0.28
    district transformer      corr(load, load 7d earlier) = 0.86

The district uses HEAT PUMPS, so winter load is 5x summer load
(Jan ~112 kW vs Jul ~22 kW) and temperature is a strong predictor
(r = -0.87 on daily means). That is why weather is loaded alongside.

FILE LAYOUT
-----------
    <year>_data_15min.hdf5
        MISC/ES1/TRANSFORMER      <- district aggregate (the forecast target)
        MISC/PV1/PV               <- PV generation
        NO_PV/SFH*/HOUSEHOLD      <- individual houses without PV
        WITH_PV/SFH*/HOUSEHOLD    <- individual houses with PV
        */SFH*/HEATPUMP           <- heat pump load, measured separately

    <year>_weather.hdf5
        WEATHER_SERVICE/IN/WEATHER_<VARIABLE>/table

Two format quirks that are easy to get wrong:
  - transformer timestamps are Unix SECONDS, weather is NANOSECONDS
  - weather sampling is NOT uniform: hourly until Aug 2018, then 5-minute.
    It also contains duplicate timestamps, so each variable must be
    de-duplicated BEFORE the variables are combined
"""

import logging
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

logger = logging.getLogger(__name__)

WPUQ_DIR = Path(__file__).parent.parent / "data" / "wpuq"

YEARS = (2018, 2019, 2020)
TZ = "Europe/Berlin"

TRANSFORMER_KEY = "MISC/ES1/TRANSFORMER"
LOAD_COLUMN = "P_TOT"          # active power — see notebook section 1.4

# Weather variables retained after the selection analysis in section 1.4.
# Rejected: apparent_temperature (r=0.995 with temperature, duplicate),
# wind_gust (duplicate of wind_speed), pressure / wind_direction /
# precipitation_rate (|r| < 0.1 with load), probability_of_precipitation
# (a forecast product, not a measurement).
WEATHER_VARS = {
    "WEATHER_TEMPERATURE_TOTAL":       "temp_C",
    "WEATHER_SOLAR_IRRADIANCE_GLOBAL": "irradiance_W_m2",
    "WEATHER_RELATIVE_HUMIDITY_TOTAL": "humidity_pct",
    "WEATHER_WIND_SPEED_TOTAL":        "wind_m_s",
}


def _year_file(year: int, kind: str) -> Path:
    name = f"{year}_data_15min.hdf5" if kind == "data" else f"{year}_weather.hdf5"
    path = WPUQ_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"WPuQ file missing: {path}\n"
            "Download from https://zenodo.org/records/5642902 and place the "
            f"*_data_15min.hdf5 and *_weather.hdf5 files in {WPUQ_DIR}"
        )
    return path


def _read_cached_csv(path: Path) -> pd.DataFrame:
    """
    Read a cached CSV back with its timezone intact.

    Germany has DST, so the file holds mixed UTC offsets (+01:00/+02:00).
    Parsing as UTC first and converting is required — otherwise pandas
    returns a plain object Index and every later time operation breaks.
    """
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
    return df


# --------------------------------------------------------------------- #
# Transformer (district aggregate) load
# --------------------------------------------------------------------- #

def load_transformer(
    years: Sequence[int] = YEARS,
    use_cache: bool = True,
) -> pd.Series:
    """
    District aggregate load at the transformer, in WATTS.

    Returns a Series named 'load_W' with a Europe/Berlin DatetimeIndex,
    sorted, de-duplicated, NaN dropped.

    About 3% of samples are negative (down to -34 kW): the four PV houses
    exporting more than the district consumes. These are kept, because net
    demand is what an EMS actually dispatches against.
    """
    cache = WPUQ_DIR / "transformer_15min.csv"
    if use_cache and cache.exists():
        logger.info("WPuQ: transformer from cache %s", cache.name)
        return _read_cached_csv(cache)["load_W"]

    frames = []
    for year in years:
        path = _year_file(year, "data")
        logger.info("WPuQ: reading %s", path.name)
        df = pd.read_hdf(path, key=TRANSFORMER_KEY)
        if LOAD_COLUMN not in df.columns:
            raise KeyError(
                f"'{LOAD_COLUMN}' not in transformer table. "
                f"Available: {list(df.columns)}"
            )
        # transformer index is Unix SECONDS
        df.index = pd.to_datetime(df.index, unit="s", utc=True).tz_convert(TZ)
        frames.append(df[LOAD_COLUMN].dropna())

    s = pd.concat(frames).sort_index()
    s = s[~s.index.duplicated(keep="first")]
    s.name = "load_W"

    if use_cache:
        WPUQ_DIR.mkdir(parents=True, exist_ok=True)
        s.to_frame().to_csv(cache)
        logger.info("WPuQ: cached transformer to %s", cache.name)

    logger.info(
        "WPuQ transformer: %d rows | %s -> %s | mean %.0f W",
        len(s), s.index[0], s.index[-1], s.mean(),
    )
    return s


# --------------------------------------------------------------------- #
# Weather
# --------------------------------------------------------------------- #

def load_weather(
    years: Sequence[int] = YEARS,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Weather resampled onto the 15-minute load grid.

    Columns: temp_C, irradiance_W_m2, humidity_pct, wind_m_s
    """
    cache = WPUQ_DIR / "weather_15min.csv"
    if use_cache and cache.exists():
        logger.info("WPuQ: weather from cache %s", cache.name)
        return _read_cached_csv(cache)

    per_year = []
    for year in years:
        path = _year_file(year, "weather")
        logger.info("WPuQ: reading %s", path.name)
        series = {}
        for hdf_var, friendly in WEATHER_VARS.items():
            raw = pd.read_hdf(path, key=f"WEATHER_SERVICE/IN/{hdf_var}/table")
            # weather index is Unix NANOSECONDS (transformer was seconds)
            idx = pd.to_datetime(raw["index"], unit="ns", utc=True)
            value_col = [c for c in raw.columns if c != "index"][0]
            s = pd.Series(raw[value_col].to_numpy(), index=idx)
            s = s.tz_convert(TZ).sort_index()
            # de-duplicate EACH variable before combining, otherwise the
            # DataFrame construction fails on duplicate labels
            s = s[~s.index.duplicated(keep="first")]
            series[friendly] = s.resample("15min").mean()
        per_year.append(pd.concat(series, axis=1))

    wx = pd.concat(per_year).sort_index()
    wx = wx[~wx.index.duplicated(keep="first")]

    if use_cache:
        WPUQ_DIR.mkdir(parents=True, exist_ok=True)
        wx.to_csv(cache)
        logger.info("WPuQ: cached weather to %s", cache.name)
    return wx


# --------------------------------------------------------------------- #
# Combined
# --------------------------------------------------------------------- #

def load_wpuq(
    years: Sequence[int] = YEARS,
    with_weather: bool = True,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Transformer load joined with weather on the 15-minute grid.

    Returns a DataFrame with 'load_W' plus the weather columns, restricted
    to timestamps where all of them exist — so every method is trained and
    scored on identical rows.
    """
    load = load_transformer(years=years, use_cache=use_cache)
    out = load.to_frame()

    if with_weather:
        wx = load_weather(years=years, use_cache=use_cache)
        out = out.join(wx, how="inner").dropna()

    logger.info(
        "WPuQ combined: %d rows | %s -> %s",
        len(out), out.index[0], out.index[-1],
    )
    return out


def describe(df: pd.DataFrame) -> None:
    """Short human-readable summary, for notebooks and logs."""
    load = df["load_W"] / 1000
    print(f"rows      : {len(df):,}  (~{len(df)/96:.0f} days)")
    print(f"period    : {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}")
    print(f"load (kW) : mean {load.mean():.1f} | "
          f"min {load.min():.1f} | max {load.max():.1f}")
    neg = int((load < 0).sum())
    print(f"negative  : {neg:,} ({neg/len(load)*100:.1f}%) — PV houses exporting")
    for c in df.columns:
        if c == "load_W":
            continue
        print(f"   {c:18s} mean {df[c].mean():8.1f}")
