# 48-Hour Load Forecasting for a Heat-Pump District

Forecasts the electricity demand of 38 German houses with heat pumps, 48 hours ahead in 15-minute steps. An energy management system needs a forecast like this to plan when to charge a battery or buy from the grid.

**Result:** XGBoost has a 28% lower average error than copying yesterday's load, measured on 47 forecasts spread over 2020. See [Limitations](#limitations) for why this is slightly optimistic.

![A 48-hour XGBoost forecast compared with the measured load, the error by lead time, and the error of each forecast against the baseline](docs/images/results_summary.png)

## Background

I built this on my own between August and September 2026, as a task at INES (Institute of Sustainable Energy Systems, Hochschule Offenburg), where I am a working student. It is a standalone study and is not connected to the institute's microgrid control system.

## Results

All methods made the same 47 forecasts across 2020. The models were trained on data from before 2020 only.

| Method | Average error (MAE) | Average over-prediction (bias) | Improvement over baseline |
|---|---|---|---|
| Copy last week | 16.81 kW | +0.68 kW | −19% |
| Copy yesterday (baseline) | 14.10 kW | +0.78 kW | – |
| XGBoost | 10.13 kW | +5.51 kW | 28% |
| **Decomposition + XGBoost** | **10.13 kW** | **+1.80 kW** | **28%** |

The average load in 2020 was 53.7 kW.

- **It holds in other periods.** With three separate test periods between July 2019 and December 2020, XGBoost was 23% to 33% better than the baseline.
- **It stays accurate further ahead.** From the first 12 hours to the last 12 hours, the XGBoost error grows by 11%. The baseline error grows by 50%.
- **Decomposition reduces over-prediction.** It forecasts only the difference from a typical recent day. The average error stays the same, but the bias is 67% smaller.
- **The uncertainty band is realistic.** The 80% band contained the measured load 80.0% of the time, after adjusting it to the previous 60 days. Without that adjustment it was 62.8%.

![Forecasts with an 80% uncertainty band for two days in winter and two days in summer](docs/images/intervals.png)

## How it works

1. **Data:** load at the district transformer plus temperature, solar irradiance, humidity and wind speed.
2. **Inputs to the model:** time of day, day of week, load 2 and 7 days earlier, the average and spread of a recent week, and the weather.
3. **No look-ahead in the load data:** the forecast covers 48 hours, so the model only sees load values that are at least 48 hours old.
4. **Evaluation:** every method gets the same start dates and is scored on the same timestamps.

## Run it

You need Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost also needs `brew install libomp`.

Download these six files (about 1.4 GB in total) from [Zenodo](https://doi.org/10.5281/zenodo.5642902) into `data/wpuq/`:

- `2018_data_15min.hdf5`, `2019_data_15min.hdf5`, `2020_data_15min.hdf5`
- `2018_weather.hdf5`, `2019_weather.hdf5`, `2020_weather.hdf5`

Then open `load_forecast.ipynb`, or run the comparison from the command line:

```bash
python backtest.py
```

`backtest.py` uses the reusable classes in `load_methods/`. Its model errors differ slightly from the notebook: 10.18 kW for XGBoost and 10.28 kW for decomposition.

## Files

| Path | Content |
|---|---|
| `load_forecast.ipynb` | Full analysis with explanations, plots and results |
| `load_methods/` | Data loader and forecasting methods, all with the same `fit` / `predict` interface |
| `backtest.py` | Compares all methods on the same forecasts |
| `month_check.py` | Tests the effect of month features (see below) |

## Limitations

- **Recorded weather, not forecasts.** The model gets the weather that actually occurred. With real weather forecasts the error would probably be higher.
- **One choice used the test year.** I removed month features because they made the 2020 results worse. On July to December 2019 they were marginally better (7.53 instead of 7.66 kW). With month features, the improvement in 2020 would be 25% instead of 28%.
- **One district.** All results come from a single district in Lower Saxony.
- **Not live.** The data ends in January 2021. Live use would need a meter that supplies at least nine days of recent load.

## Data source

Schlemminger, M., Ohrdes, T., Schneider, E., Knoop, M. (2022). *Dataset on electrical single-family house and heat pump load profiles in Germany.* Scientific Data 9, 56. [Paper](https://doi.org/10.1038/s41597-022-01156-1) · [Data](https://doi.org/10.5281/zenodo.5642902), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data is not included in this repository.

## Author

Atharva Suhas Kulkarni, M.Sc. student in Renewable Energy and Data Engineering, Hochschule Offenburg
