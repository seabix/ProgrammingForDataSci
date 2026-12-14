"""Synthetic data + groupby/agg + multiple visual views.

Run:
    python visualization_groupby_demo.py

The script writes one CSV, four PNG charts, and prints several grouped
summaries.  It is intentionally explicit for classroom discussion.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Write image files reliably even when running from a terminal without a GUI.


SEED = 42
N_ROWS = 50_000
OUTPUT_DIR = Path("output/visualization_groupby_demo")


def make_data(n_rows=N_ROWS, seed=SEED):
    """Create a reproducible fake retail-order dataset."""
    rng = np.random.default_rng(seed)

    regions = ["West", "Midwest", "South", "Northeast"]
    categories = ["Technology", "Furniture", "Office Supplies", "Outdoor"]
    segments = ["Consumer", "Corporate", "Home Office", "Small Business"]
    channels = ["Web", "Store", "Partner"]

    dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    region = rng.choice(regions, n_rows, p=[0.29, 0.22, 0.27, 0.22])
    category = rng.choice(categories, n_rows, p=[0.27, 0.25, 0.33, 0.15])
    segment = rng.choice(segments, n_rows, p=[0.44, 0.22, 0.20, 0.14])
    channel = rng.choice(channels, n_rows, p=[0.55, 0.30, 0.15])

    # Create mild relationships so the charts show patterns worth discussing.
    category_base_price = {
        "Technology": 420,
        "Furniture": 310,
        "Office Supplies": 85,
        "Outdoor": 190,
    }
    category_margin = {
        "Technology": 0.18,
        "Furniture": 0.12,
        "Office Supplies": 0.25,
        "Outdoor": 0.20,
    }
    channel_discount = {"Web": 0.06, "Store": 0.10, "Partner": 0.15}

    quantity = rng.choice([1, 2, 3, 4, 5, 6], n_rows, p=[0.32, 0.28, 0.18, 0.12, 0.07, 0.03])
    unit_price = np.array([category_base_price[c] for c in category], dtype=float)
    unit_price *= rng.lognormal(mean=0, sigma=0.32, size=n_rows)
    discount = np.clip(
        np.array([channel_discount[c] for c in channel])
        + rng.normal(0, 0.035, n_rows),
        0,
        0.40,
    )
    sales = quantity * unit_price * (1 - discount)
    base_margin = np.array([category_margin[c] for c in category])
    # Heavier discounting reduces profit; random noise keeps the data realistic.
    profit = sales * (base_margin - 0.45 * discount + rng.normal(0, 0.035, n_rows))

    orders = pd.DataFrame(
        {
            "order_date": rng.choice(dates, n_rows),
            "region": region,
            "category": category,
            "segment": segment,
            "channel": channel,
            "quantity": quantity,
            "discount": discount,
            "sales": sales.round(2),
            "profit": profit.round(2),
        }
    ).sort_values("order_date").reset_index(drop=True)

    orders["month"] = orders["order_date"].dt.to_period("M").dt.to_timestamp()
    orders["weekday"] = orders["order_date"].dt.day_name()
    return orders


def summarize(orders):
    """Demonstrate several useful groupby + agg summaries."""
    region_summary = (
        orders.groupby("region", as_index=False)
        .agg(
            orders=("order_date", "size"),
            customers=("segment", "nunique"),
            total_sales=("sales", "sum"),
            average_order=("sales", "mean"),
            total_profit=("profit", "sum"),
            average_discount=("discount", "mean"),
        )
        .sort_values("total_sales", ascending=False)
    )

    category_segment_summary = (
        orders.groupby(["category", "segment"], as_index=False)
        .agg(
            orders=("order_date", "size"),
            units_sold=("quantity", "sum"),
            total_sales=("sales", "sum"),
            median_order=("sales", "median"),
            total_profit=("profit", "sum"),
        )
        .assign(profit_margin=lambda x: x["total_profit"] / x["total_sales"])
        .sort_values("total_profit", ascending=False)
    )

    monthly_summary = (
        orders.groupby("month", as_index=False)
        .agg(
            orders=("order_date", "size"),
            total_sales=("sales", "sum"),
            total_profit=("profit", "sum"),
        )
    )
    return region_summary, category_segment_summary, monthly_summary


def make_charts(orders, region_summary, category_segment_summary, monthly_summary):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Line chart: trend over time.
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.lineplot(data=monthly_summary, x="month", y="total_sales", marker="o", ax=ax)
    ax.set(title="1. Sales trend over time", xlabel="Month", ylabel="Total sales ($)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_sales_over_time.png", dpi=160)
    plt.close(fig)

    # 2. Bar chart: compare totals across regions and categories.
    region_category = (
        orders.groupby(["region", "category"], as_index=False)
        .agg(total_profit=("profit", "sum"))
    )
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(
        data=region_category,
        x="region",
        y="total_profit",
        hue="category",
        estimator="sum",
        errorbar=None,
        ax=ax,
    )
    ax.set(title="2. Total profit by region and category", xlabel="Region", ylabel="Total profit ($)")
    ax.legend(title="Category", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_profit_by_region_category.png", dpi=160)
    plt.close(fig)

    # 3. Scatter plot: inspect a relationship and identify outliers.
    sample = orders.sample(4_000, random_state=SEED)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=sample,
        x="discount",
        y="profit",
        hue="category",
        size="sales",
        sizes=(12, 170),
        alpha=0.55,
        ax=ax,
    )
    ax.axhline(0, color="black", linewidth=1, linestyle="--")
    ax.set(title="3. Discount, sales, and profit for 4,000 orders", xlabel="Discount", ylabel="Profit ($)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_discount_profit_scatter.png", dpi=160)
    plt.close(fig)

    # 4. Heatmap: show a two-dimensional pattern in an aggregated table.
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday_channel = (
        orders.groupby(["weekday", "channel"], as_index=False)
        .agg(average_order=("sales", "mean"))
        .pivot(index="weekday", columns="channel", values="average_order")
        .reindex(weekday_order)
    )
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(weekday_channel, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax)
    ax.set(title="4. Average order value by weekday and channel", xlabel="Channel", ylabel="Weekday")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_average_order_heatmap.png", dpi=160)
    plt.close(fig)


def main():
    orders = make_data()
    region_summary, category_segment_summary, monthly_summary = summarize(orders)
    make_charts(orders, region_summary, category_segment_summary, monthly_summary)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    orders.to_csv(OUTPUT_DIR / "synthetic_orders.csv", index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(f"Created {len(orders):,} rows and saved the raw data to {OUTPUT_DIR / 'synthetic_orders.csv'}")
    print("\n--- Region summary ---")
    print(region_summary.round(2).to_string(index=False))
    print("\n--- Top category/segment clusters by profit ---")
    print(category_segment_summary.head(10).round(2).to_string(index=False))
    print("\n--- Monthly summary (first 6 rows) ---")
    monthly_preview = monthly_summary.head(6).copy()
    for column in ["total_sales", "total_profit"]:
        monthly_preview[column] = monthly_preview[column].round(2)
    print(monthly_preview.to_string(index=False))
    print(f"\nCharts saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
