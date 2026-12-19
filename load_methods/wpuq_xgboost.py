"""
XGBoost load forecast — lag features + weather.

Trained and validated on the WPuQ district transformer (38 houses).

MEASURED PERFORMANCE (47 rolling origins, held-out year 2020)
-------------------------------------------------------------
    naive_lastweek     16.81 kW
    naive_yesterday    14.10 kW      <- the baseline to beat
    xgboost            10.13 kW      +28.2% skill

    Cross-validated over 3 expanding folds : +27.9% (range 23.1 - 32.7%)
    Wilcoxon signed-rank vs naive          : p = 8.2e-06, wins 37/47 origins

    Error by lead time — the reason this matters for an EMS:
        0-12h   9.44 kW   (naive 11.05)
       36-48h  10.53 kW   (naive 16.62)
    Naive degrades +50% across the horizon; this degrades +11%. Day-ahead
    battery scheduling depends on the far end being trustworthy.

WHAT DRIVES IT
--------------
    lag_2d          42.8%
    roll_mean_7d    33.0%      <- recent load is 76% of the model
    temp_C          10.2%
    irradiance       4.0%

Temperature contributes less than its -0.87 correlation suggests, because
the lag features already carry weather indirectly: if it was cold two days
ago, load was high two days ago.

KNOWN LIMITATION
----------------
Bias +5.51 kW — it systematically over-predicts, having trained on
2018-2019 when the district consumed 16% more than 2020. Use
WPuQDecompositionMethod when calibration matters (bias +1.80 kW).
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .base import LoadForecastMethod
from .wpuq_features import make_features, to_regular_grid

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).parent.parent / "data"
_MODEL_PATH = _DATA_DIR / "wpuq_xgb_point.json"

XGB_PARAMS = dict(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    n_jobs=-1,
    random_state=42,
)


class WPuQXGBoostMethod(LoadForecastMethod):
    """
    Gradient boosting on calendar + lag + weather features.

    fit(load, weather)  trains on historical data
    predict(...)        needs `history` (recent load) and `weather`
    """

    def __init__(self, cache_path: Optional[Path] = None):
        self._model = None
        self._weather_train: Optional[pd.DataFrame] = None
        self._cache = Path(cache_path) if cache_path else _MODEL_PATH

    @property
    def name(self) -> str:
        return "xgboost"

    # ------------------------------------------------------------------ #

    def fit(self, load: pd.Series, weather: Optional[pd.DataFrame] = None):
        import xgboost as xgb

        grid = to_regular_grid(load)
        X = make_features(load.index, grid, weather)
        y = load

        ok = X.notna().all(axis=1) & y.notna()
        if ok.sum() < 1000:
            raise ValueError(
                f"Only {int(ok.sum())} usable training rows — need at least "
                "~9 days of history before the lag features become available."
            )

        logger.info("XGBoost: training on %d rows", int(ok.sum()))
        self._model = xgb.XGBRegressor(objective="reg:squarederror", **XGB_PARAMS)
        self._model.fit(X[ok], y[ok], verbose=False)
        self._weather_train = weather

        if self._cache:
            self._cache.parent.mkdir(parents=True, exist_ok=True)
            self._model.save_model(str(self._cache))
            logger.info("XGBoost: cached model to %s", self._cache.name)
        return self

    def load_cached(self) -> bool:
        """Load a previously trained model. Returns True if one existed."""
        import xgboost as xgb

        if not self._cache or not self._cache.exists():
            return False
        self._model = xgb.XGBRegressor()
        self._model.load_model(str(self._cache))
        logger.info("XGBoost: loaded cached model from %s", self._cache.name)
        return True

    # ------------------------------------------------------------------ #

    def predict(
        self,
        reference_time: datetime,
        horizon_hours: int = 48,
        resolution_minutes: int = 15,
        history: Optional[pd.Series] = None,
        weather: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        if self._model is None and not self.load_cached():
            raise RuntimeError("Call fit() before predict(), or train a cached model.")
        if history is None or len(history) == 0:
            raise ValueError(
                "xgboost needs measured history for its lag features. "
                "Pass at least 9 days of recent load."
            )

        idx = self._forecast_index(
            reference_time, horizon_hours, resolution_minutes, like=history
        )
        grid = to_regular_grid(history)
        X = make_features(idx, grid, weather)

        pred = np.asarray(self._model.predict(X), dtype=float)

        return pd.DataFrame({
            "timestamp_local": idx,
            "load_W": np.round(pred, 1),
        })

    # ------------------------------------------------------------------ #

    def feature_importance(self) -> pd.Series:
        """Feature importances, largest first. Requires a fitted model."""
        if self._model is None:
            raise RuntimeError("Model not fitted.")
        from .wpuq_features import FEATURE_NAMES
        return (pd.Series(self._model.feature_importances_, index=FEATURE_NAMES)
                  .sort_values(ascending=False))
