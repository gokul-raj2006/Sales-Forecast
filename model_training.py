"""Chronological model training and evaluation."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def rmsle(y_true, y_pred):
    return float(np.sqrt(np.mean((np.log1p(np.maximum(y_true, 0)) - np.log1p(np.maximum(y_pred, 0))) ** 2)))


def metrics(y_true, y_pred) -> dict:
    y_pred = np.asarray(y_pred)
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": float(mean_absolute_error(y_true, y_pred)), "MSE": float(mse), "RMSE": float(np.sqrt(mse)), "RMSLE": rmsle(np.asarray(y_true), y_pred)}


def train(df: pd.DataFrame, features: list[str], train_fraction: float = 0.85):
    df = df.dropna(subset=["sales", "date", "store_nbr", "family"]).copy()
    df = df.sort_values("date")
    usable = df.dropna(subset=features)
    split = int(len(usable) * train_fraction)
    if split < 100 or len(usable) - split < 30:
        raise ValueError("Not enough training rows for chronological validation.")

    train_df, val_df = usable.iloc[:split], usable.iloc[split:].copy()
    cat = [c for c in features if not pd.api.types.is_numeric_dtype(train_df[c])]
    num = [c for c in features if c not in cat]
    preprocessing = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True))]), cat)
    ], sparse_threshold=0.3)

    models = {
        "Baseline-Previous-Value": None,
        "LinearRegression": Pipeline([("preprocess", preprocessing), ("model", LinearRegression())]),
        "RandomForest": Pipeline([("preprocess", preprocessing), ("model", RandomForestRegressor(n_estimators=150, min_samples_leaf=2, max_depth=18, n_jobs=-1, random_state=42))]),
        "HistGradientBoosting": Pipeline([("preprocess", preprocessing), ("model", HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_leaf_nodes=31, random_state=42))])
    }

    results = []
    predictions = {}
    baseline_col = "lag_1"
    if baseline_col not in val_df:
        raise ValueError("lag_1 is required for the baseline model.")
    baseline_pred = val_df[baseline_col].clip(lower=0).fillna(val_df["sales"].median()).to_numpy()
    results.append({"model": "Baseline-Previous-Value", **metrics(val_df["sales"], baseline_pred)})
    predictions["Baseline-Previous-Value"] = baseline_pred

    best_name, best_model, best_rmse = "Baseline-Previous-Value", None, results[0]["RMSE"]
    for name, model in list(models.items())[1:]:
        model.fit(train_df[features], train_df["sales"])
        pred = np.maximum(model.predict(val_df[features]), 0)
        predictions[name] = pred
        result = {"model": name, **metrics(val_df["sales"], pred)}
        results.append(result)
        if result["RMSE"] < best_rmse:
            best_name, best_model, best_rmse = name, model, result["RMSE"]

    try:
        from xgboost import XGBRegressor
        xgb = Pipeline([("preprocess", preprocessing), ("model", XGBRegressor(n_estimators=300, max_depth=8, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror", random_state=42, n_jobs=-1))])
        xgb.fit(train_df[features], train_df["sales"])
        pred = np.maximum(xgb.predict(val_df[features]), 0)
        predictions["XGBoost"] = pred
        result = {"model": "XGBoost", **metrics(val_df["sales"], pred)}
        results.append(result)
        if result["RMSE"] < best_rmse:
            best_name, best_model, best_rmse = "XGBoost", xgb, result["RMSE"]
    except Exception as exc:
        print(f"XGBoost unavailable: {exc}")

    try:
        from lightgbm import LGBMRegressor
        lgbm = Pipeline([("preprocess", preprocessing), ("model", LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1, verbosity=-1))])
        lgbm.fit(train_df[features], train_df["sales"])
        pred = np.maximum(lgbm.predict(val_df[features]), 0)
        predictions["LightGBM"] = pred
        result = {"model": "LightGBM", **metrics(val_df["sales"], pred)}
        results.append(result)
        if result["RMSE"] < best_rmse:
            best_name, best_model, best_rmse = "LightGBM", lgbm, result["RMSE"]
    except Exception as exc:
        print(f"LightGBM unavailable: {exc}")

    comparison = pd.DataFrame(results).sort_values("RMSE")
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    actual_pred = pd.DataFrame({"date": val_df["date"].to_numpy(), "store_nbr": val_df["store_nbr"].to_numpy(), "family": val_df["family"].to_numpy(), "actual": val_df["sales"].to_numpy()})
    actual_pred["predicted"] = predictions[best_name]
    actual_pred.to_csv(OUTPUT_DIR / "actual_vs_predicted.csv", index=False)

    if best_model is not None:
        joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    else:
        joblib.dump({"model": "baseline", "lag_column": "lag_1"}, MODEL_DIR / "best_model.joblib")
    joblib.dump(features, MODEL_DIR / "feature_config.joblib")
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps({"best_model": best_name, "features": features, "validation_fraction": 1-train_fraction}, indent=2), encoding="utf-8")
    return comparison, val_df, predictions
