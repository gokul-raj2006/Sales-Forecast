"""Calendar, lag, rolling, and categorical feature creation with chronological safety."""
import pandas as pd

CALENDAR_FEATURES = ["year", "month", "day", "weekday", "week", "is_weekend", "dayofyear"]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["weekday"] = df["date"].dt.weekday
    df["week"] = df["date"].dt.isocalendar().week.astype("int16")
    df["is_weekend"] = (df["weekday"] >= 5).astype("int8")
    df["dayofyear"] = df["date"].dt.dayofyear
    df["month_sin"] = __import__("numpy").sin(2 * __import__("numpy").pi * df["month"] / 12)
    df["month_cos"] = __import__("numpy").cos(2 * __import__("numpy").pi * df["month"] / 12)
    return df


def add_historical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lag/rolling features independently per store-family series."""
    df = df.copy().sort_values(["store_nbr", "family", "date"])
    group = df.groupby(["store_nbr", "family"], sort=False)["sales"]
    for lag in (1, 7, 14, 28):
        df[f"lag_{lag}"] = group.shift(lag)
    for window in (7, 14, 28):
        shifted = group.shift(1)
        df[f"rolling_mean_{window}"] = shifted.rolling(window, min_periods=1).mean()
        df[f"rolling_std_{window}"] = shifted.rolling(window, min_periods=1).std().fillna(0)
    return df


def prepare_model_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = add_calendar_features(df)
    if "sales" in df:
        df = winsorize_sales(df)
        df["sales"] = df["sales_capped"] if "sales_capped" in df else df["sales"]
        df = add_historical_features(df)

    categorical = [c for c in ["family", "city", "state", "type", "cluster"] if c in df]
    numeric = [c for c in ["store_nbr", "dcoilwtico", "transactions", "onpromotion", "is_holiday", "year", "month", "day", "weekday", "week", "is_weekend", "dayofyear", "month_sin", "month_cos"] if c in df]
    lag_features = [c for c in df if c.startswith(("lag_", "rolling_mean_", "rolling_std_"))]
    features = numeric + lag_features + categorical
    return df, features


def winsorize_sales(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    low, high = df["sales"].quantile([0.001, 0.999])
    df["sales_capped"] = df["sales"].clip(low, high)
    return df
