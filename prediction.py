"""Future forecast generation using the saved trained model."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from data_preprocessing import merge_sales_context, load_raw_data
from feature_engineering import prepare_model_frame

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"


def require_trained_model():
    model_path = MODEL_DIR / "best_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("No trained model found. Place train.csv in the project or datasets folder, then run model_training.py.")
    return joblib.load(model_path), joblib.load(MODEL_DIR / "feature_config.joblib")


def future_forecast(horizon: int = 90):
    model, features = require_trained_model()
    data = load_raw_data()
    train_path = ROOT / "train.csv"
    if not train_path.exists():
        train_path = ROOT / "datasets" / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError("train.csv is required to seed lag and rolling sales features. Obtain it from Kaggle Store Sales competition.")

    history = pd.read_csv(train_path)
    history["date"] = pd.to_datetime(history["date"])
    history = merge_sales_context(history, data)
    history, _ = prepare_model_frame(history)

    last_date = history["date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    base = history.groupby(["store_nbr", "family"], as_index=False).tail(1).copy()
    stores = base[["store_nbr", "family"]].drop_duplicates()

    rows = []
    for _, key in stores.iterrows():
        series = history[(history["store_nbr"] == key.store_nbr) & (history["family"] == key.family)].sort_values("date")
        sales_history = series["sales"].tolist()
        template = series.iloc[-1].drop(labels=[c for c in series.columns if c in {"date", "sales"}], errors="ignore")
        for future_date in future_dates:
            row = template.copy()
            row["date"] = future_date
            row["store_nbr"] = key.store_nbr
            row["family"] = key.family
            for lag in (1, 7, 14, 28):
                row[f"lag_{lag}"] = sales_history[-lag] if len(sales_history) >= lag else float(np.mean(sales_history))
            for window in (7, 14, 28):
                vals = sales_history[-window:] if sales_history else [0]
                row[f"rolling_mean_{window}"] = float(np.mean(vals))
                row[f"rolling_std_{window}"] = float(np.std(vals))

            one_row = pd.DataFrame([row])
            one_row = merge_sales_context(one_row, data)
            one_row, _ = prepare_model_frame(one_row)
            if isinstance(model, dict):
                prediction = float(one_row[[c for c in features if c.startswith("lag_")]].iloc[0, 0])
            else:
                prediction = float(np.maximum(model.predict(one_row[features].fillna(0))[0], 0))
            prediction = max(prediction, 0.0)
            row["predicted_sales"] = prediction
            rows.append(row)
            sales_history.append(prediction)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = pd.DataFrame(rows)[["date", "store_nbr", "family", "predicted_sales"]].sort_values(["date", "store_nbr", "family"])
    output.to_csv(OUTPUT_DIR / "future_forecast.csv", index=False)
    return output


def forecast_ranges():
    all_forecast = future_forecast(90)
    for name, days in [("7_days", 7), ("30_days", 30), ("90_days", 90)]:
        all_forecast.iloc[:0]
        horizon = all_forecast[all_forecast["date"] <= all_forecast["date"].min() + pd.Timedelta(days=days-1)]
        horizon.to_csv(OUTPUT_DIR / f"forecast_{name}.csv", index=False)
    return all_forecast
