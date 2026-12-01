"""
Swiggy Food Delivery Data Analysis
----------------------------------
End-to-end data cleaning and exploratory data analysis (EDA) for the
Swiggy dataset supplied with the SapphireIQ project brief.


"""

from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)

REQUIRED_COLUMNS = [
    "Order_ID", "Customer_ID", "City", "Restaurant_Name", "Food_Category",
    "Order_Date", "Order_Time", "Order_Value", "Delivery_Time", "Rating",
    "Payment_Method", "Order_Status", "Distance_km", "Discount", "Delivery_Fee",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Swiggy food delivery EDA")
    parser.add_argument(
        "--input",
        default="Swiggy Food Delivery Data Analysis.csv",
        help="Path to the input CSV file",
    )
    parser.add_argument(
        "--output-dir",
        default="swiggy_eda_output",
        help="Directory in which reports and charts will be saved",
    )
    return parser.parse_args()


def save_plot(filename: str):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close()


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, list[str]]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find '{csv_path}'. Keep the CSV beside this Python file "
            "or pass its path with --input."
        )

    df = pd.read_csv(csv_path)
    initial_rows = len(df)
    quality_notes = [f"Rows loaded: {initial_rows}", f"Columns loaded: {len(df.columns)}"]

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "The input CSV does not contain the expected Swiggy columns: "
            + ", ".join(missing_columns)
        )

    # Remove exact duplicate records.
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    quality_notes.append(f"Exact duplicate rows removed: {duplicate_count}")

    # Normalize text columns.
    text_columns = [
        "Order_ID", "Customer_ID", "City", "Restaurant_Name", "Food_Category",
        "Order_Time", "Payment_Method", "Order_Status",
    ]
    for col in text_columns:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace("", pd.NA)

    # Convert numeric fields safely.
    numeric_columns = [
        "Order_Value", "Delivery_Time", "Rating", "Distance_km",
        "Discount", "Delivery_Fee",
    ]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Parse date and time.
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    df["Order_Time_Parsed"] = pd.to_datetime(
        df["Order_Time"], format="%H:%M", errors="coerce"
    )

    # Report missing values before filling categorical fields.
    missing_before = df.isna().sum()
    quality_notes.append("\nMissing values before treatment:")
    quality_notes.extend(
        f"  {col}: {int(count)}" for col, count in missing_before.items() if count > 0
    )

    # Rows without core grouping/date information are not useful for this EDA.
    core_fields = ["Order_ID", "City", "Food_Category", "Order_Date"]
    before_core_drop = len(df)
    df = df.dropna(subset=core_fields).copy()
    quality_notes.append(
        f"Rows removed due to missing core fields: {before_core_drop - len(df)}"
    )

    # Keep missing categorical values explicit instead of silently guessing.
    for col in ["Restaurant_Name", "Payment_Method", "Order_Status"]:
        df[col] = df[col].fillna("Unknown")

    # Invalid negative values are treated as missing; they are not replaced with
    # arbitrary averages.
    nonnegative_columns = [
        "Order_Value", "Delivery_Time", "Distance_km", "Discount", "Delivery_Fee"
    ]
    for col in nonnegative_columns:
        invalid = int((df[col] < 0).sum())
        if invalid:
            df.loc[df[col] < 0, col] = np.nan
            quality_notes.append(f"Negative values changed to missing in {col}: {invalid}")

    # Ratings outside the usual 1-5 scale are invalid.
    invalid_ratings = int((~df["Rating"].between(1, 5) & df["Rating"].notna()).sum())
    if invalid_ratings:
        df.loc[~df["Rating"].between(1, 5), "Rating"] = np.nan
    quality_notes.append(f"Ratings outside 1-5 changed to missing: {invalid_ratings}")

    # Derive time features for trend analysis.
    df["Order_Hour"] = df["Order_Time_Parsed"].dt.hour
    df["Order_Day"] = df["Order_Date"].dt.day_name()
    df["Order_Month"] = df["Order_Date"].dt.to_period("M").astype(str)
    df["Order_Weekday"] = df["Order_Date"].dt.dayofweek
    df["Is_Weekend"] = df["Order_Weekday"] >= 5

    quality_notes.append(f"Rows retained after cleaning: {len(df)}")
    quality_notes.append(f"Columns in cleaned dataset: {len(df.columns)}")
    quality_notes.append("\nMissing values after treatment:")
    quality_notes.extend(
        f"  {col}: {int(count)}" for col, count in df.isna().sum().items() if count > 0
    )
    return df, quality_notes


def create_quality_report(df: pd.DataFrame, notes: list[str]):
    with open(OUTPUT_DIR / "data_quality_report.txt", "w", encoding="utf-8") as file:
        file.write("SWIGGY FOOD DELIVERY DATA - DATA QUALITY REPORT\n")
        file.write("=" * 55 + "\n")
        file.write("\n".join(notes))
        file.write("\n\nData types after cleaning:\n")
        file.write(df.dtypes.astype(str).to_string())
        file.write("\n")


def chart_order_status(df):
    counts = df["Order_Status"].value_counts()
    plt.figure(figsize=(9, 5))
    sns.barplot(x=counts.index, y=counts.values, color="#4C72B0")
    plt.title("Order Status Distribution")
    plt.xlabel("Order status")
    plt.ylabel("Number of orders")
    plt.xticks(rotation=25, ha="right")
    save_plot("01_order_status_distribution.png")


def chart_city_orders(df):
    data = df["City"].value_counts().head(12).sort_values()
    plt.figure(figsize=(10, 6))
    sns.barplot(x=data.values, y=data.index, color="#4C72B0")
    plt.title("Top Cities by Number of Orders")
    plt.xlabel("Number of orders")
    plt.ylabel("City")
    save_plot("02_orders_by_city.png")


def chart_category_orders(df):
    data = df["Food_Category"].value_counts().head(12).sort_values()
    plt.figure(figsize=(10, 6))
    sns.barplot(x=data.values, y=data.index, color="#4C72B0")
    plt.title("Most Popular Food Categories")
    plt.xlabel("Number of orders")
    plt.ylabel("Food category")
    save_plot("03_popular_food_categories.png")


def chart_top_restaurants(df):
    data = df["Restaurant_Name"].value_counts().head(12).sort_values()
    plt.figure(figsize=(10, 6))
    sns.barplot(x=data.values, y=data.index, color="#4C72B0")
    plt.title("Top Restaurants by Number of Orders")
    plt.xlabel("Number of orders")
    plt.ylabel("Restaurant")
    save_plot("04_top_restaurants.png")


def chart_payment_methods(df):
    data = df["Payment_Method"].value_counts()
    plt.figure(figsize=(8, 5))
    plt.pie(data.values, labels=data.index, autopct="%1.1f%%", startangle=90)
    plt.title("Payment Method Distribution")
    save_plot("05_payment_method_distribution.png")


def chart_hourly_orders(df):
    data = df["Order_Hour"].dropna().astype(int).value_counts().sort_index()
    plt.figure(figsize=(10, 5))
    sns.lineplot(x=data.index, y=data.values, marker="o", color="#4C72B0")
    plt.title("Orders by Hour of Day")
    plt.xlabel("Hour of day (24-hour clock)")
    plt.ylabel("Number of orders")
    plt.xticks(range(0, 24))
    save_plot("06_orders_by_hour.png")


def chart_daily_orders(df):
    day_order = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday",
    ]
    data = df["Order_Day"].value_counts().reindex(day_order)
    plt.figure(figsize=(10, 5))
    sns.barplot(x=data.index, y=data.values, color="#4C72B0")
    plt.title("Orders by Day of Week")
    plt.xlabel("Day")
    plt.ylabel("Number of orders")
    plt.xticks(rotation=25, ha="right")
    save_plot("07_orders_by_day.png")


def chart_monthly_orders(df):
    data = df.groupby("Order_Month").size()
    plt.figure(figsize=(11, 5))
    sns.lineplot(x=data.index, y=data.values, marker="o", color="#4C72B0")
    plt.title("Monthly Order Trend")
    plt.xlabel("Month")
    plt.ylabel("Number of orders")
    plt.xticks(rotation=45, ha="right")
    save_plot("08_monthly_order_trend.png")


def chart_order_value(df):
    values = df["Order_Value"].dropna()
    plt.figure(figsize=(9, 5))
    sns.histplot(values, bins=30, kde=True, color="#4C72B0")
    plt.title("Distribution of Order Values")
    plt.xlabel("Order value")
    plt.ylabel("Number of orders")
    save_plot("09_order_value_distribution.png")


def chart_city_order_value(df):
    data = (
        df.groupby("City")["Order_Value"].mean()
        .dropna().sort_values(ascending=False).head(12).sort_values()
    )
    plt.figure(figsize=(10, 6))
    sns.barplot(x=data.values, y=data.index, color="#4C72B0")
    plt.title("Cities by Average Order Value")
    plt.xlabel("Average order value")
    plt.ylabel("City")
    save_plot("10_average_order_value_by_city.png")


def chart_delivery_time(df):
    values = df["Delivery_Time"].dropna()
    plt.figure(figsize=(9, 5))
    sns.histplot(values, bins=30, kde=True, color="#4C72B0")
    plt.title("Distribution of Delivery Time")
    plt.xlabel("Delivery time (minutes)")
    plt.ylabel("Number of orders")
    save_plot("11_delivery_time_distribution.png")


def chart_delivery_vs_rating(df):
    data = df[["Delivery_Time", "Rating"]].dropna()
    plt.figure(figsize=(9, 6))
    sns.regplot(data=data, x="Delivery_Time", y="Rating",
                scatter_kws={"alpha": 0.25, "s": 18}, line_kws={"color": "red"})
    plt.title("Delivery Time vs Customer Rating")
    plt.xlabel("Delivery time (minutes)")
    plt.ylabel("Customer rating")
    save_plot("12_delivery_time_vs_rating.png")


def chart_order_value_vs_delivery(df):
    data = df[["Order_Value", "Delivery_Time"]].dropna()
    plt.figure(figsize=(9, 6))
    sns.regplot(data=data, x="Order_Value", y="Delivery_Time",
                scatter_kws={"alpha": 0.25, "s": 18}, line_kws={"color": "red"})
    plt.title("Order Value vs Delivery Time")
    plt.xlabel("Order value")
    plt.ylabel("Delivery time (minutes)")
    save_plot("13_order_value_vs_delivery_time.png")


def chart_category_ratings(df):
    data = (
        df.groupby("Food_Category")["Rating"].mean()
        .dropna().sort_values(ascending=False).head(12).sort_values()
    )
    plt.figure(figsize=(10, 6))
    sns.barplot(x=data.values, y=data.index, color="#4C72B0")
    plt.title("Average Customer Rating by Food Category")
    plt.xlabel("Average rating")
    plt.ylabel("Food category")
    save_plot("14_average_rating_by_category.png")


def chart_city_delivery(df):
    data = (
        df.groupby("City")["Delivery_Time"].mean()
        .dropna().sort_values(ascending=False).head(12).sort_values()
    )
    plt.figure(figsize=(10, 6))
    sns.barplot(x=data.values, y=data.index, color="#4C72B0")
    plt.title("Cities with Highest Average Delivery Time")
    plt.xlabel("Average delivery time (minutes)")
    plt.ylabel("City")
    save_plot("15_average_delivery_time_by_city.png")


def chart_correlation(df):
    cols = [
        "Order_Value", "Delivery_Time", "Rating",
        "Distance_km", "Discount", "Delivery_Fee",
    ]
    corr = df[cols].corr(numeric_only=True)
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
    plt.title("Correlation Between Numeric Variables")
    save_plot("16_numeric_correlation_heatmap.png")


def generate_tables(df):
    df.describe(include="all").transpose().to_csv(
        OUTPUT_DIR / "descriptive_statistics.csv"
    )

    summaries = {
        "city_performance.csv": df.groupby("City").agg(
            Orders=("Order_ID", "count"),
            Average_Order_Value=("Order_Value", "mean"),
            Average_Delivery_Time=("Delivery_Time", "mean"),
            Average_Rating=("Rating", "mean"),
        ).sort_values("Orders", ascending=False),
        "category_performance.csv": df.groupby("Food_Category").agg(
            Orders=("Order_ID", "count"),
            Average_Order_Value=("Order_Value", "mean"),
            Average_Rating=("Rating", "mean"),
        ).sort_values("Orders", ascending=False),
        "restaurant_performance.csv": df.groupby("Restaurant_Name").agg(
            Orders=("Order_ID", "count"),
            Average_Order_Value=("Order_Value", "mean"),
            Average_Rating=("Rating", "mean"),
            Average_Delivery_Time=("Delivery_Time", "mean"),
        ).sort_values("Orders", ascending=False),
        "payment_method_summary.csv": df.groupby("Payment_Method").agg(
            Orders=("Order_ID", "count"),
            Average_Order_Value=("Order_Value", "mean"),
        ).sort_values("Orders", ascending=False),
        "order_status_summary.csv": df.groupby("Order_Status").size().rename(
            "Orders"
        ).to_frame().sort_values("Orders", ascending=False),
    }
    for filename, table in summaries.items():
        table.to_csv(OUTPUT_DIR / filename)


def write_key_insights(df):
    total_orders = len(df)
    unique_customers = df["Customer_ID"].nunique()
    avg_order_value = df["Order_Value"].mean()
    median_order_value = df["Order_Value"].median()
    avg_delivery = df["Delivery_Time"].mean()
    avg_rating = df["Rating"].mean()
    delivered_share = (
        df["Order_Status"].astype(str).str.lower().eq("delivered").mean() * 100
    )

    city_counts = df["City"].value_counts()
    category_counts = df["Food_Category"].value_counts()
    restaurant_counts = df["Restaurant_Name"].value_counts()
    payment_counts = df["Payment_Method"].value_counts()
    hourly_counts = df["Order_Hour"].dropna().astype(int).value_counts()
    daily_counts = df["Order_Day"].value_counts()

    lines = [
        "SWIGGY FOOD DELIVERY - KEY EDA FINDINGS",
        "=" * 48,
        f"Total cleaned orders: {total_orders:,}",
        f"Unique customers: {unique_customers:,}",
        f"Average order value: {avg_order_value:.2f}" if pd.notna(avg_order_value) else "Average order value: unavailable",
        f"Median order value: {median_order_value:.2f}" if pd.notna(median_order_value) else "Median order value: unavailable",
        f"Average delivery time: {avg_delivery:.2f} minutes" if pd.notna(avg_delivery) else "Average delivery time: unavailable",
        f"Average rating: {avg_rating:.2f}/5" if pd.notna(avg_rating) else "Average rating: unavailable",
        f"Delivered order share: {delivered_share:.2f}%",
        "",
        f"City with most orders: {city_counts.index[0]} ({city_counts.iloc[0]:,})" if len(city_counts) else "City with most orders: unavailable",
        f"Most ordered food category: {category_counts.index[0]} ({category_counts.iloc[0]:,})" if len(category_counts) else "Most ordered food category: unavailable",
        f"Most ordered restaurant: {restaurant_counts.index[0]} ({restaurant_counts.iloc[0]:,})" if len(restaurant_counts) else "Most ordered restaurant: unavailable",
        f"Most used payment method: {payment_counts.index[0]} ({payment_counts.iloc[0]:,})" if len(payment_counts) else "Most used payment method: unavailable",
        f"Busiest order hour: {int(hourly_counts.index[0]):02d}:00 ({hourly_counts.iloc[0]:,} orders)" if len(hourly_counts) else "Busiest order hour: unavailable",
        f"Day with most orders: {daily_counts.index[0]} ({daily_counts.iloc[0]:,})" if len(daily_counts) else "Day with most orders: unavailable",
        "",
        "Interpretation reminders:",
        "- These findings are descriptive and do not establish causation.",
        "- Correlation does not prove that one variable causes another.",
        "- Check the accompanying CSV summary tables and PNG charts before making business recommendations.",
        "- Treat missing ratings or delivery times carefully; they may not represent delivered orders.",
    ]

    # Add correlations only when enough complete observations are available.
    pair_data = df[["Order_Value", "Delivery_Time", "Rating"]].dropna()
    if len(pair_data) >= 3:
        corr_value_delivery = pair_data["Order_Value"].corr(pair_data["Delivery_Time"])
        corr_delivery_rating = pair_data["Delivery_Time"].corr(pair_data["Rating"])
        lines.extend([
            "",
            f"Correlation (order value vs delivery time): {corr_value_delivery:.3f}",
            f"Correlation (delivery time vs rating): {corr_delivery_rating:.3f}",
        ])

    (OUTPUT_DIR / "key_insights.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main():
    global OUTPUT_DIR
    args = parse_args()
    input_path = Path(args.input).expanduser()
    OUTPUT_DIR = Path(args.output_dir).expanduser()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", palette="deep")
    df, quality_notes = load_and_clean_data(input_path)

    df.to_csv(OUTPUT_DIR / "cleaned_swiggy_data.csv", index=False)
    create_quality_report(df, quality_notes)
    generate_tables(df)
    write_key_insights(df)

    chart_functions = [
        chart_order_status,
        chart_city_orders,
        chart_category_orders,
        chart_top_restaurants,
        chart_payment_methods,
        chart_hourly_orders,
        chart_daily_orders,
        chart_monthly_orders,
        chart_order_value,
        chart_city_order_value,
        chart_delivery_time,
        chart_delivery_vs_rating,
        chart_order_value_vs_delivery,
        chart_category_ratings,
        chart_city_delivery,
        chart_correlation,
    ]

    for chart_function in chart_functions:
        try:
            chart_function(df)
        except Exception as error:
            print(f"[WARNING] Could not create {chart_function.__name__}: {error}")

    print("\nAnalysis completed successfully.")
    print(f"Input file : {input_path.resolve()}")
    print(f"Output dir : {OUTPUT_DIR.resolve()}")
    print(f"Cleaned rows: {len(df):,}")
    print("Review key_insights.txt, data_quality_report.txt, CSV summary tables, and PNG charts.")


if __name__ == "__main__":
    main()
