<<<<<<< HEAD
# Store Sales Forecasting Using Machine Learning and Time Series Analysis

## Dataset status
The workspace currently contains `holidays_events.csv`, `oil.csv`, `stores.csv`, `test.csv`, `transactions.csv`, and `sample_submission.csv`, but **`train.csv` is missing**. No training rows or model accuracy are fabricated.

Obtain `train.csv` from the Kaggle Store Sales – Time Series Forecasting competition and place it in:
- the project root, or
- `datasets/train.csv`

The `test.csv` file contains the 2017-08-16 through 2017-08-31 forecast period, while `train.csv` contains the historical target `sales` column.

## Project files
- `data_preprocessing.py` – loading, cleaning, merging and consistency checks
- `feature_engineering.py` – calendar, lag, rolling and seasonal features
- `eda.py` – Matplotlib/Seaborn visualizations
- `model_training.py` – chronological validation and model comparison
- `prediction.py` – 7, 30 and 90-day recursive store-family forecasting
- `app.py` – Streamlit dashboard
- `run_project.py` – end-to-end pipeline entry point

## Setup
```powershell
py -m pip install -r requirements.txt
```

After placing `train.csv`:
```powershell
py run_project.py
py -m streamlit run app.py
```

## Modelling practices
- chronological train-validation split
- lag features only use previous observations
- rolling windows shift before calculating
- outliers are winsorized using training-distribution quantiles
- missing oil prices are interpolated within the support data
- missing transactions are set to zero for absent store-date observations

## Outputs
- `outputs/model_comparison.csv`
- `outputs/actual_vs_predicted.csv`
- `outputs/future_forecast.csv`
- `outputs/forecast_7_days.csv`
- `outputs/forecast_30_days.csv`
- `outputs/forecast_90_days.csv`
- `models/best_model.joblib`
- `models/feature_config.joblib`
- `models/model_metadata.json`
- `visualizations/*.png`
=======
# Sales-Forecast
>>>>>>> 5b6f539b2fafee4d68b8f688bbdc5d79aea7656d
