"""
Decomposition load forecast, with calibrated prediction intervals.

THE IDEA
--------
Instead of predicting load directly, split it:

    load  =  typical pattern  +  deviation from typical

     85 kW  =  78 kW                +  7 kW
               (normal for a           (today is colder,
                January Wed 9am)        so a bit more)

Only the deviation is modelled. The typical pattern comes from the LAST
7 DAYS of measurements, so it tracks the current consumption level by
itself. The model therefore never sees absolute kilowatts — only "how far
above or below normal is today?", a question with the same answer in 2019
and 2020.

MEASURED PERFORMANCE (47 rolling origins, held-out year 2020)
-------------------------------------------------------------
                        MAE       bias
    xgboost           10.13 kW   +5.51 kW
    decomposition     10.13 kW   +1.80 kW      <- 67% less bias
    naive_yesterday   14.10 kW   +0.78 kW

Accuracy is UNCHANGED. What improves is calibration. That still matters
for dispatch: a constant +5.5 kW over-forecast wastes battery reserve
every single day, and unlike random error it never averages out.

Reported honestly: decomposition did not make the forecast more accurate.

PREDICTION INTERVALS
--------------------
Two extra quantile models give an 80% interval. Straight out of the box
they were badly overconfident, so the interval is conformally calibrated
against recent data:

    raw quantile models              62.8% coverage   (target 80%)
    fixed conformal calibration      68.2%
    rolling recalibration (60 days)  80.0%   <- used here

Fixed calibration is not enough because conformal methods assume the
calibration and test data are exchangeable, and a drifting time series
breaks that. Recalibrating on a rolling recent window fixes it — and is
exactly what a live EMS can do, since it always has recent measured load.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .base import LoadForecastMethod
from .wpuq_features import (
    build_baseline,
    learn_daily_shape,
    make_features,
    to_regular_grid,
)
from .wpuq_xgboost import XGB_PARAMS

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).parent.parent / "data"

# Interval settings
ALPHA = 0.20                 # 1 - ALPHA = 80% interval
CALIBRATION_DAYS = 60        # rolling window for conformal recalibration


class WPuQDecompositionMethod(LoadForecastMethod):
    """
    Decomposition + residual model, optionally with calibrated intervals.

    Parameters
    ----------
    with_interval
        If True, also train 10th/90th percentile models and return
        conformally calibrated bounds.
    """

    def __init__(self, with_interval: bool = True):
        self._with_interval = with_interval
        self._shape: Optional[pd.Series] = None
        self._models: dict = {}
        self._train_load: Optional[pd.Series] = None
        self._train_weather: Optional[pd.DataFrame] = None

    @property
    def name(self) -> str:
        return "decomposition"

    @property
    def produces_interval(self) -> bool:
        return self._with_interval and "lower" in self._models

    # ------------------------------------------------------------------ #

    def fit(self, load: pd.Series, weather: Optional[pd.DataFrame] = None):
        import xgboost as xgb

        grid = to_regular_grid(load)

        # 1. learn the typical within-day shape (a multiplier, not a level)
        self._shape = learn_daily_shape(load)

        # 2. split load into baseline + residual
        baseline = build_baseline(load.index, grid, self._shape)
        residual = load - baseline

        # 3. train the residual model
        X = make_features(load.index, grid, weather)
        ok = X.notna().all(axis=1) & residual.notna() & baseline.notna()
        if ok.sum() < 1000:
            raise ValueError(
                f"Only {int(ok.sum())} usable training rows — need at least "
                "~9 days of history before the lag features become available."
            )

        logger.info("Decomposition: training residual model on %d rows", int(ok.sum()))
        self._models["point"] = xgb.XGBRegressor(
            objective="reg:squarederror", **XGB_PARAMS
        ).fit(X[ok], residual[ok], verbose=False)

        # 4. quantile models for the interval
        if self._with_interval:
            for alpha, key in [(0.10, "lower"), (0.90, "upper")]:
                self._models[key] = xgb.XGBRegressor(
                    objective="reg:quantileerror", quantile_alpha=alpha, **XGB_PARAMS
                ).fit(X[ok], residual[ok], verbose=False)
            logger.info("Decomposition: trained 10th/90th percentile models")

        # keep training data so intervals can be recalibrated later
        self._train_load = load
        self._train_weather = weather
        return self

    # ------------------------------------------------------------------ #

    def _conformal_widening(
        self,
        reference_time: pd.Timestamp,
        history: pd.Series,
        weather: Optional[pd.DataFrame],
    ) -> float:
        """
        How far must the interval be widened to reach the target coverage?

        Measured on the most recent CALIBRATION_DAYS ending 2 days before
        the origin — the same availability rule the lag features follow.
        Returns 0.0 if there is not enough recent data to calibrate.
        """
        if "lower" not in self._models:
            return 0.0

        lo_t = reference_time - pd.Timedelta(days=CALIBRATION_DAYS)
        hi_t = reference_time - pd.Timedelta(days=2)
        seg = history[(history.index >= lo_t) & (history.index < hi_t)]
        if len(seg) < 500:
            logger.debug("Conformal: only %d recent points, skipping", len(seg))
            return 0.0

        grid = to_regular_grid(history)
        base = build_baseline(seg.index, grid, self._shape)
        resid = seg - base
        X = make_features(seg.index, grid, weather)
        ok = X.notna().all(axis=1) & resid.notna()
        if ok.sum() < 200:
            return 0.0

        y = resid[ok].to_numpy()
        lo = self._models["lower"].predict(X[ok])
        hi = self._models["upper"].predict(X[ok])
        # conformity score: how far outside the interval each point fell
        scores = np.maximum(lo - y, y - hi)
        n = len(scores)
        return float(np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)))

    # ------------------------------------------------------------------ #

    def predict(
        self,
        reference_time: datetime,
        horizon_hours: int = 48,
        resolution_minutes: int = 15,
        history: Optional[pd.Series] = None,
        weather: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        if "point" not in self._models:
            raise RuntimeError("Call fit() before predict().")
        if history is None or len(history) == 0:
            raise ValueError(
                "decomposition needs measured history for its baseline and "
                "lag features. Pass at least 9 days of recent load."
            )

        idx = self._forecast_index(
            reference_time, horizon_hours, resolution_minutes, like=history
        )
        grid = to_regular_grid(history)
        X = make_features(idx, grid, weather)
        baseline = build_baseline(idx, grid, self._shape)

        point = baseline + pd.Series(self._models["point"].predict(X), index=idx)

        out = pd.DataFrame({
            "timestamp_local": idx,
            "load_W": np.round(point.to_numpy(dtype=float), 1),
        })

        if self.produces_interval:
            ref = pd.Timestamp(idx[0])
            q = self._conformal_widening(ref, history, weather)
            lower = baseline + pd.Series(self._models["lower"].predict(X), index=idx) - q
            upper = baseline + pd.Series(self._models["upper"].predict(X), index=idx) + q
            out["load_W_lower"] = np.round(lower.to_numpy(dtype=float), 1)
            out["load_W_upper"] = np.round(upper.to_numpy(dtype=float), 1)

        return out

    # ------------------------------------------------------------------ #

    def save(self, directory: Optional[Path] = None) -> None:
        """Persist the trained models and the daily shape."""
        d = Path(directory) if directory else _DATA_DIR
        d.mkdir(parents=True, exist_ok=True)
        for key, model in self._models.items():
            model.save_model(str(d / f"wpuq_decomp_{key}.json"))
        shape_out = {f"{w}_{s}": float(v) for (w, s), v in self._shape.items()}
        (d / "wpuq_decomp_shape.json").write_text(json.dumps(shape_out))
        logger.info("Decomposition: saved %d models + shape to %s", len(self._models), d)

    def load_saved(self, directory: Optional[Path] = None) -> bool:
        """Restore previously saved models. Returns True if they existed."""
        import xgboost as xgb

        d = Path(directory) if directory else _DATA_DIR
        shape_file = d / "wpuq_decomp_shape.json"
        point_file = d / "wpuq_decomp_point.json"
        if not (shape_file.exists() and point_file.exists()):
            return False

        raw = json.loads(shape_file.read_text())
        idx = pd.MultiIndex.from_tuples(
            [(int(k.split("_")[0]), int(k.split("_")[1])) for k in raw],
            names=["wknd", "slot"],
        )
        self._shape = pd.Series(list(raw.values()), index=idx)

        for key in ("point", "lower", "upper"):
            f = d / f"wpuq_decomp_{key}.json"
            if f.exists():
                m = xgb.XGBRegressor()
                m.load_model(str(f))
                self._models[key] = m

        logger.info("Decomposition: restored %d models from %s", len(self._models), d)
        return True
