"""
Load forecasting methods.

Every method implements the LoadForecastMethod interface in base.py, so
they are interchangeable: the orchestrator loops over a list of them and
never needs to know which is which.

ACTIVE (validated on WPuQ district data — see load_forecast.ipynb)
    NaivePersistenceMethod    copy yesterday          MAE 14.10 kW
    NaiveSeasonalMethod       copy last week          MAE 16.81 kW
    WPuQXGBoostMethod         lags + weather          MAE 10.13 kW  (+28%)
    WPuQDecompositionMethod   baseline + residual     MAE 10.13 kW, bias 1.80,
                                                      80% interval coverage

REFERENCE
    BDEWProfileMethod         German statutory H0 profile. Kept as an
                              industry reference; note it models households
                              WITHOUT electric heating, so it is a poor fit
                              for a heat-pump district.
"""

from .base import LoadForecastMethod
from .naive_methods import NaivePersistenceMethod, NaiveSeasonalMethod
from .profile_method import BDEWProfileMethod
from .wpuq_xgboost import WPuQXGBoostMethod
from .wpuq_decomposition import WPuQDecompositionMethod
from . import wpuq_loader

__all__ = [
    "LoadForecastMethod",
    "NaivePersistenceMethod",
    "NaiveSeasonalMethod",
    "BDEWProfileMethod",
    "WPuQXGBoostMethod",
    "WPuQDecompositionMethod",
    "wpuq_loader",
]
