# Forecasting Wind Power Production in Orkney

An ML pipeline that predicts wind power output in Orkney (MW) from weather forecasts. It is tracked, registered, served and packaged with MLflow.

Solo course project for Big Data Management at the IT University of Copenhagen (autumn 2026). The focus was on data engineering, reproducibility and deployment rather than maximum accuracy.

## Data

About 90 days of winter data (11 Dec 2021 to 11 Mar 2022):

- `data/power.csv`: total power output, recorded every minute
- `data/weather.csv`: weather forecasts every 3 hours (wind speed and compass direction)
- `data/future.csv`: forecasts for the following days, used for the final predictions

## Approach

- **Alignment:** power resampled to 3-hour means and joined with the forecasts.
- **Gaps and cleaning:** short gaps (up to 2 windows) interpolated, longer outages dropped, impossible readings removed (above the 36 MW capacity, or high power at almost no wind). 693 rows in the end.
- **Preprocessing:** one scikit-learn Pipeline with imputers, a wind direction encoder and, for Ridge only, a scaler. It is fitted on training data only and saved with the model, so the served model accepts raw forecast values.
- **Wind direction encoding:** one-hot, a single angle in radians, and u/v vector components (custom transformers for the last two).
- **Models:** Ridge as a linear baseline, Random Forest and XGBoost, each with all three encodings, then tuning of the two tree models.
- **Evaluation:** chronological split at 21 Feb 2022 (553 training rows, 140 test rows). Models are selected by 5-fold time-series cross-validation on the training period, not by test error.

## Results

| Model | Encoding | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|
| Ridge (best) | Vector u/v | 5.74 | 5.32 | 6.29 | 0.67 |
| Random Forest, 100 trees, depth 5 | Vector u/v | 4.32 | 3.78 | 5.21 | 0.77 |
| **XGBoost, 50 trees, depth 3 (selected)** | Radians | **4.31** | **3.86** | **5.19** | **0.77** |

Errors in MW.

- Both tree models beat Ridge by about 1.5 MW. Power stays near zero at low wind and flat at full capacity, which tree splits capture and a straight line cannot.
- The encoding barely matters for the trees (at most 0.05 MW apart).
- All tuned configurations are within 0.1 MW of each other: with 553 rows and two inputs, tuning gives little gain.

### Training window size

The test set stays fixed while the model trains only on the last N days (`-P train_days=N`):

| Training window | Rows | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| last 14 days | 106 | 4.67 | 6.05 | 0.69 |
| last 30 days | 233 | 4.39 | 5.60 | 0.74 |
| last 45 days | 353 | 4.05 | 5.35 | 0.76 |
| all history (71 days) | 553 | 3.86 | 5.19 | 0.77 |

The error is still falling at the longest window, so 90 days is probably too little history. A better setup would train on at least a full year so every season is covered.

## Limitations

- **Winter only.** The model has not seen summer conditions, and the test set comes from the same winter.
- **Grid curtailment.** About 41% of the output comes from turbines under Active Network Management, which the grid operator can limit. The same wind can give different output, and the model cannot see when this happens.
- **Forecast horizon.** Training forecasts have a 1-hour lead time, while `future.csv` goes from 3 to 105 hours, so real error on future predictions is likely higher than the test MAE.
- **Few features and coarse resolution.** Only wind speed and direction, averaged over 3 hours, so short ramps cannot be forecast.

## Repository

| File | Purpose |
|---|---|
| `exploration.ipynb` | Data exploration, encoding and model comparison, tuning, future predictions |
| `script.py` | The selected pipeline as a parameterised script |
| `MLproject` | Entry point with typed parameters and defaults |
| `python_env.yaml` | Python 3.12 environment for MLflow |
| `requirements.txt` | Pinned package versions |

## Running it

```bash
# start a tracking server
mlflow server --host 127.0.0.1 --port 5000

# train with the defaults (reproduces the registered model)
mlflow run .

# examples with parameters
mlflow run . -P encoding=vector -P max_depth=4
mlflow run . -P train_days=30
mlflow run . -P register=true
```

Runs go to the experiment `orkney-mlflow-project` and log parameters, metrics, a test prediction plot, the model and a forecast for `future.csv`. With `register=true` the model becomes a new version of `OrkneyWindPower`. The `champion` alias is moved by hand in the MLflow UI, so a reproduction run never changes the served model.

## Serving

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
mlflow models serve -m "models:/OrkneyWindPower@champion" -p 5001 --env-manager local

curl -X POST http://127.0.0.1:5001/invocations \
  -H "Content-Type: application/json" \
  -d '{"dataframe_split": {"columns": ["wind_speed", "wind_dir"], "data": [[15.2, "SE"], [5.0, "N"]]}}'
# {"predictions": [31.01..., 15.01...]}
```

Returns one forecast in MW per row.

## Tech

Python, pandas, scikit-learn, XGBoost, MLflow
