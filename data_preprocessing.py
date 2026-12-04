"""Data loading and preprocessing for Store Sales Forecasting."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"


def find_dataset(name: str) -> Path:
    candidates = [DATA_DIR / name, ROOT / name]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Required dataset '{name}' was not found in {DATA_DIR} or {ROOT}.")


def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(find_dataset(name))


def clean_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for column in df.select_dtypes(include=["object", "category"]):
        df[column] = df[column].fillna("Unknown")
    for column in df.select_dtypes(include=[np.number]):
        df[column] = df[column].fillna(df[column].median())
    return df


def load_raw_data() -> dict[str, pd.DataFrame]:
    names = ["holidays_events.csv", "oil.csv", "stores.csv", "test.csv", "transactions.csv", "sample_submission.csv"]
    data = {name: clean_missing(load_csv(name).drop_duplicates()) for name in names}
    for name, df in data.items():
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
    data["train_available"] = (DATA_DIR / "train.csv").exists() or (ROOT / "train.csv").exists()
    return data


def preprocess_support_data(data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    oil = data["oil.csv"].sort_values("date").copy()
    oil["dcoilwtico"] = oil["dcoilwtico"].interpolate(method="linear").ffill().bfill()

    holidays = data["holidays_events.csv"].copy()
    holiday_dates = (holidays.query("transferred == False or transferred == 'False'")
                     if "transferred" in holidays else holidays)
    holiday_dates = holiday_dates[["date"]].drop_duplicates()
    holiday_dates["is_holiday"] = 1

    stores = data["stores.csv"].copy()
    transactions = data["transactions.csv"].copy()
    transactions = transactions.groupby(["date", "store_nbr"], as_index=False)["transactions"].sum()
    return oil, holiday_dates, stores, transactions


def merge_sales_context(df: pd.DataFrame, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge sales/test rows with oil, stores, holidays, and transactions."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    oil = data["oil.csv"].sort_values("date").copy()
    oil["dcoilwtico"] = oil["dcoilwtico"].interpolate(method="linear").ffill().bfill()
    df = df.merge(oil, on="date", how="left")
    df = df.merge(data["stores.csv"], on="store_nbr", how="left")

    holidays = data["holidays_events.csv"][["date"]].drop_duplicates()
    holidays["is_holiday"] = 1
    df = df.merge(holidays, on="date", how="left")
    df["is_holiday"] = df["is_holiday"].fillna(0).astype("int8")

    transactions = data["transactions.csv"].groupby(["date", "store_nbr"], as_index=False)["transactions"].sum()
    df = df.merge(transactions, on=["date", "store_nbr"], how="left")
    df["transactions"] = df["transactions"].fillna(0)
    df["dcoilwtico"] = df["dcoilwtico"].interpolate(method="linear").ffill().bfill()
    return df


def winsorize_sales(df: pd.DataFrame, lower_quantile: float = 0.001, upper_quantile: float = 0.999) -> pd.DataFrame:
    df = df.copy()
    if "sales" not in df:
        return df
    low, high = df["sales"].quantile([lower_quantile, upper_quantile])
    df["sales_capped"] = df["sales"].clip(low, high)
    return df
