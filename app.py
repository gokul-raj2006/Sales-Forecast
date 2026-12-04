"""Interactive Streamlit dashboard for Store Sales Forecasting."""
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_preprocessing import load_raw_data, find_dataset

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
MODEL = ROOT / "models"

st.set_page_config(page_title="Store Sales Forecasting", page_icon="📈", layout="wide")
st.markdown("# 📈 Store Sales Forecasting")
st.caption("Machine learning and time-series analysis dashboard")

try:
    data = load_raw_data()
except Exception as exc:
    st.error(f"Unable to load datasets: {exc}")
    st.stop()

train_exists = bool(data["train_available"])
with st.sidebar:
    st.header("Controls")
    store_options = sorted(data["stores.csv"]["store_nbr"].unique().tolist())
    selected_store = st.selectbox("Store", store_options)
    test_df = data["test.csv"]
    family_options = sorted(test_df["family"].unique().tolist())
    selected_family = st.selectbox("Product family", family_options)
    st.divider()
    st.write("**Training status**")
    st.success("Available datasets loaded") if train_exists else st.warning("train.csv missing")

page = st.tabs(["Overview", "Dataset", "EDA", "Forecast", "Model"])

with page[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stores", len(store_options))
    c2.metric("Product families", len(family_options))
    c3.metric("Test rows", f"{len(test_df):,}")
    c4.metric("Training data", "Available" if train_exists else "Missing")
    st.info("This project predicts store-family sales. Actual model results are shown only after a valid train.csv is added and training is run.")

with page[1]:
    st.subheader("Dataset inventory")
    inventory = []
    for name in ["holidays_events.csv", "oil.csv", "stores.csv", "test.csv", "transactions.csv", "sample_submission.csv"]:
        df = data[name]
        inventory.append({"Dataset": name, "Rows": len(df), "Columns": len(df.columns), "Missing cells": int(df.isna().sum().sum()), "Duplicates": int(df.duplicated().sum())})
    st.dataframe(pd.DataFrame(inventory), use_container_width=True)
    selected = st.selectbox("Preview dataset", ["holidays_events.csv", "oil.csv", "stores.csv", "test.csv", "transactions.csv", "sample_submission.csv"])
    st.dataframe(data[selected].head(100), use_container_width=True)

with page[2]:
    st.subheader("Historical context")
    if not train_exists:
        st.warning("Detailed sales EDA requires train.csv. Its absence is not compensated with fabricated values.")
    else:
        train_path = find_dataset("train.csv")
        train = pd.read_csv(train_path)
        train["date"] = pd.to_datetime(train["date"])
        train["month"] = train["date"].dt.to_period("M").astype(str)
        store_family = train[(train["store_nbr"] == selected_store) & (train["family"] == selected_family)].copy()
        if store_family.empty:
            st.info("No historical rows for this store-family selection.")
        else:
            daily = store_family.groupby("date", as_index=False)["sales"].sum()
            fig = px.line(daily, x="date", y="sales", title=f"Historical Sales — Store {selected_store}, {selected_family}")
            st.plotly_chart(fig, use_container_width=True)
            monthly = store_family.groupby("month", as_index=False)["sales"].sum()
            st.plotly_chart(px.bar(monthly, x="month", y="sales", title="Monthly Sales"), use_container_width=True)

        family_sales = train.groupby("family", as_index=False)["sales"].sum().sort_values("sales", ascending=False).head(15)
        st.plotly_chart(px.bar(family_sales, x="sales", y="family", orientation="h", title="Top Product Families"), use_container_width=True)

        corr_cols = [c for c in ["sales", "onpromotion"] if c in train]
        if len(corr_cols) > 1:
            st.plotly_chart(px.imshow(train[corr_cols].corr(), text_auto=".2f", title="Correlation Heatmap"), use_container_width=True)

with page[3]:
    st.subheader("Future sales forecast")
    forecast_path = OUTPUT / "future_forecast.csv"
    if not forecast_path.exists():
        st.info("No forecast file found. Add train.csv, run model_training.py, then run prediction.py.")
    else:
        forecast = pd.read_csv(forecast_path, parse_dates=["date"])
        filtered = forecast[(forecast["store_nbr"] == selected_store) & (forecast["family"] == selected_family)]
        if filtered.empty:
            st.warning("No forecast is available for this selection.")
        else:
            fig = px.line(filtered, x="date", y="predicted_sales", title="Future Sales Forecast")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(filtered.head(90), use_container_width=True)

with page[4]:
    st.subheader("Model performance")
    comparison = OUTPUT / "model_comparison.csv"
    actual_pred = OUTPUT / "actual_vs_predicted.csv"
    if comparison.exists():
        metrics = pd.read_csv(comparison)
        st.dataframe(metrics, use_container_width=True)
        fig = px.bar(metrics.sort_values("RMSE"), x="model", y="RMSE", title="Model RMSE Comparison")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Model metrics will appear after chronological training is executed.")
    if actual_pred.exists():
        ap = pd.read_csv(actual_pred)
        sample = ap.groupby("date", as_index=False)[["actual", "predicted"]].sum()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sample["date"], y=sample["actual"], mode="lines", name="Actual"))
        fig.add_trace(go.Scatter(x=sample["date"], y=sample["predicted"], mode="lines", name="Predicted"))
        fig.update_layout(title="Actual vs Predicted Sales", xaxis_title="Date", yaxis_title="Sales")
        st.plotly_chart(fig, use_container_width=True)
