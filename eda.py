"""Exploratory data analysis and visualizations."""
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

OUTPUT = Path(__file__).resolve().parent / "visualizations"
OUTPUT.mkdir(parents=True, exist_ok=True)


def save_plot(fig, name: str) -> str:
    path = OUTPUT / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def generate_eda(df: pd.DataFrame) -> dict[str, str]:
    if "sales" not in df:
        return {}
    sns.set_theme(style="whitegrid")
    daily = df.groupby("date", as_index=False)["sales"].sum()
    daily["month"] = daily["date"].dt.to_period("M").astype(str)
    daily["year"] = daily["date"].dt.year
    paths = {}

    fig, ax = plt.subplots(figsize=(14, 5)); ax.plot(daily["date"], daily["sales"]); ax.set(title="Daily Sales Trend", xlabel="Date", ylabel="Sales")
    paths["daily"] = save_plot(fig, "daily_sales.png")

    monthly = daily.groupby("month", as_index=False)["sales"].sum()
    fig, ax = plt.subplots(figsize=(14, 5)); sns.barplot(data=monthly, x="month", y="sales", ax=ax); ax.tick_params(axis="x", rotation=90); ax.set(title="Monthly Sales")
    paths["monthly"] = save_plot(fig, "monthly_sales.png")

    yearly = daily.groupby("year", as_index=False)["sales"].sum()
    fig, ax = plt.subplots(figsize=(8, 5)); sns.barplot(data=yearly, x="year", y="sales", ax=ax); ax.set(title="Yearly Sales")
    paths["yearly"] = save_plot(fig, "yearly_sales.png")

    store = df.groupby("store_nbr", as_index=False)["sales"].sum().sort_values("sales", ascending=False)
    fig, ax = plt.subplots(figsize=(12, 6)); sns.barplot(data=store, x="store_nbr", y="sales", ax=ax); ax.set(title="Store-wise Sales Comparison")
    paths["stores"] = save_plot(fig, "store_sales.png")

    family = df.groupby("family", as_index=False)["sales"].sum().sort_values("sales", ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(12, 7)); sns.barplot(data=family, y="family", x="sales", ax=ax); ax.set(title="Top Product Families by Sales")
    paths["families"] = save_plot(fig, "family_sales.png")

    if "is_holiday" in df:
        holiday = df.groupby("is_holiday", as_index=False)["sales"].mean()
        holiday["Holiday"] = holiday["is_holiday"].map({0: "Non-holiday", 1: "Holiday"})
        fig, ax = plt.subplots(figsize=(7, 5)); sns.barplot(data=holiday, x="Holiday", y="sales", ax=ax); ax.set(title="Holiday vs Non-holiday Average Sales")
        paths["holidays"] = save_plot(fig, "holiday_sales.png")

    fig, ax = plt.subplots(figsize=(8, 5)); sns.histplot(df["sales"], bins=50, kde=True, ax=ax); ax.set(title="Sales Distribution", xlabel="Sales")
    paths["distribution"] = save_plot(fig, "sales_distribution.png")

    cols = [c for c in ["sales", "dcoilwtico", "transactions", "onpromotion"] if c in df]
    if len(cols) > 1:
        corr = df[cols].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(7, 6)); sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax); ax.set(title="Correlation Heatmap")
        paths["correlation"] = save_plot(fig, "correlation_heatmap.png")

    if "dcoilwtico" in df:
        oil = df.groupby("date", as_index=False)[["sales", "dcoilwtico"]].mean()
        fig, ax1 = plt.subplots(figsize=(14, 5)); ax1.plot(oil["date"], oil["sales"], label="Sales"); ax2 = ax1.twinx(); ax2.plot(oil["date"], oil["dcoilwtico"], color="orange", label="Oil")
        ax1.set(title="Oil Price vs Sales", xlabel="Date", ylabel="Sales"); ax2.set_ylabel("Oil price")
        paths["oil_sales"] = save_plot(fig, "oil_vs_sales.png")

    if "transactions" in df:
        fig, ax = plt.subplots(figsize=(8, 6)); sns.scatterplot(data=df.sample(min(50000, len(df))), x="transactions", y="sales", alpha=0.25, ax=ax); ax.set(title="Transactions vs Sales")
        paths["transactions"] = save_plot(fig, "transactions_vs_sales.png")
    return paths
