"""Main entry point for the complete Store Sales forecasting pipeline."""
from data_preprocessing import load_raw_data, merge_sales_context, find_dataset
from feature_engineering import prepare_model_frame
from eda import generate_eda
from model_training import train
from prediction import forecast_ranges


def main():
    data = load_raw_data()
    if not data["train_available"]:
        print("BLOCKED: train.csv is missing.")
        print("Download train.csv from Kaggle's Store Sales - Time Series Forecasting competition and place it in this project or the datasets folder.")
        print("No training or future prediction will be fabricated.")
        return

    train_df = __import__("pandas").read_csv(find_dataset("train.csv"))
    train_df["date"] = __import__("pandas").to_datetime(train_df["date"])
    train_df = merge_sales_context(train_df, data)
    train_df, features = prepare_model_frame(train_df)
    eda_paths = generate_eda(train_df)
    print("EDA visualizations:", eda_paths)

    comparison, _, _ = train(train_df, features)
    print(comparison.to_string(index=False))
    forecast = forecast_ranges()
    print(f"Generated {len(forecast):,} future store-family forecast rows")


if __name__ == "__main__":
    main()
