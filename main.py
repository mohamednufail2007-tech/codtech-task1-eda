"""
CODTECH IT SOLUTIONS - Data Science Internship
Task 1: Exploratory Data Analysis (EDA)

Performs end-to-end EDA on a retail sales dataset:
- Data loading, inspection, cleaning (missing values & duplicates)
- Descriptive statistics & KPI calculation
- Revenue analysis by category, region, payment method, and month
- Correlation analysis and visualization export
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="viridis")


def generate_dataset(path: str, n_rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Create a realistic retail sales dataset with intentional missing values/duplicates."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    categories = {
        "Electronics": (120, 900),
        "Home & Kitchen": (25, 220),
        "Apparel": (15, 130),
        "Books": (8, 45),
        "Sports": (20, 260),
    }
    regions = ["North", "South", "East", "West"]
    payments = ["Credit Card", "UPI", "Debit Card", "Net Banking"]
    segments = ["Consumer", "Corporate", "Home Office"]

    chosen_cats = rng.choice(list(categories.keys()), size=n_rows, p=[0.24, 0.20, 0.24, 0.16, 0.16])
    unit_prices = np.array([rng.uniform(*categories[c]) for c in chosen_cats]).round(2)
    quantities = rng.integers(1, 6, size=n_rows)
    discounts = rng.choice([0.0, 0.05, 0.10, 0.15, 0.20], size=n_rows, p=[0.40, 0.20, 0.20, 0.12, 0.08])
    sales = (unit_prices * quantities * (1 - discounts)).round(2)
    margin_map = {
        "Electronics": 0.18,
        "Home & Kitchen": 0.28,
        "Apparel": 0.35,
        "Books": 0.40,
        "Sports": 0.26,
    }
    profits = np.array([
        s * (margin_map[c] - d * 0.5 + rng.normal(0, 0.03))
        for s, c, d in zip(sales, chosen_cats, discounts)
    ]).round(2)

    df = pd.DataFrame({
        "Order_ID": [f"ORD-{10000 + i}" for i in range(n_rows)],
        "Order_Date": rng.choice(dates, size=n_rows),
        "Category": chosen_cats,
        "Region": rng.choice(regions, size=n_rows, p=[0.28, 0.26, 0.22, 0.24]),
        "Customer_Segment": rng.choice(segments, size=n_rows, p=[0.55, 0.28, 0.17]),
        "Payment_Method": rng.choice(payments, size=n_rows, p=[0.35, 0.38, 0.17, 0.10]),
        "Quantity": quantities,
        "Unit_Price": unit_prices,
        "Discount": discounts,
        "Sales": sales,
        "Profit": profits,
        "Customer_Rating": np.clip(rng.normal(4.1, 0.65, size=n_rows), 1.0, 5.0).round(1),
    })

    # Inject realistic missing values and duplicate rows for cleaning demonstration
    for col, count in [("Customer_Rating", 36), ("Payment_Method", 18), ("Discount", 12)]:
        idx = rng.choice(df.index, size=count, replace=False)
        df.loc[idx, col] = np.nan

    dups = df.sample(15, random_state=seed)
    df = pd.concat([df, dups], ignore_index=True)
    df.to_csv(path, index=False)
    return df


def main() -> None:
    raw_path = os.path.join(DATA_DIR, "retail_sales.csv")
    df_raw = generate_dataset(raw_path)

    raw_shape = df_raw.shape
    missing_before = df_raw.isna().sum().to_dict()
    dup_count = int(df_raw.duplicated().sum())

    # Data Cleaning
    df = df_raw.drop_duplicates().copy()
    df["Order_Date"] = pd.to_datetime(df["Order_Date"])
    df["Discount"] = df["Discount"].fillna(0.0)
    df["Customer_Rating"] = df["Customer_Rating"].fillna(df["Customer_Rating"].median())
    df["Payment_Method"] = df["Payment_Method"].fillna(df["Payment_Method"].mode()[0])
    df["Month"] = df["Order_Date"].dt.to_period("M").astype(str)
    df["Profit_Margin_Pct"] = np.where(df["Sales"] > 0, (df["Profit"] / df["Sales"]) * 100, 0.0).round(2)

    cleaned_path = os.path.join(OUT_DIR, "cleaned_retail_sales.csv")
    df.to_csv(cleaned_path, index=False)

    # Summary report
    cat_summary = df.groupby("Category")[["Sales", "Profit", "Quantity"]].sum().sort_values("Sales", ascending=False)
    region_summary = df.groupby("Region")[["Sales", "Profit"]].sum().sort_values("Sales", ascending=False)
    monthly_sales = df.groupby("Month")[["Sales", "Profit"]].sum()

    report_lines = [
        "=== EXPLORATORY DATA ANALYSIS (EDA) SUMMARY ===",
        f"Raw Dataset Shape: {raw_shape}",
        f"Duplicates Removed: {dup_count}",
        f"Missing Values Before Cleaning: {missing_before}",
        f"Cleaned Dataset Shape: {df.shape}",
        "",
        "--- Key Performance Indicators (KPIs) ---",
        f"Total Revenue:      ${df['Sales'].sum():,.2f}",
        f"Total Profit:       ${df['Profit'].sum():,.2f}",
        f"Avg Order Value:    ${df['Sales'].mean():,.2f}",
        f"Total Units Sold:   {int(df['Quantity'].sum()):,}",
        f"Avg Customer Rating:{df['Customer_Rating'].mean():.2f} / 5.0",
        "",
        "--- Sales & Profit by Category ---",
        cat_summary.to_string(),
        "",
        "--- Sales & Profit by Region ---",
        region_summary.to_string(),
        "",
        "--- Numerical Descriptive Statistics ---",
        df[["Quantity", "Unit_Price", "Discount", "Sales", "Profit", "Customer_Rating"]].describe().round(2).to_string(),
    ]
    report_path = os.path.join(OUT_DIR, "eda_summary.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    # Plot 1: Sales & Profit by Category
    fig, ax = plt.subplots(figsize=(9, 5))
    cat_melted = cat_summary[["Sales", "Profit"]].reset_index().melt(id_vars="Category", var_name="Metric", value_name="Amount")
    sns.barplot(data=cat_melted, x="Category", y="Amount", hue="Metric", ax=ax)
    ax.set_title("Total Sales & Profit by Product Category", fontsize=13, fontweight="bold")
    ax.set_ylabel("Amount ($)")
    ax.set_xlabel("Category")
    plt.xticks(rotation=15)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "01_sales_profit_by_category.png"), dpi=150)
    plt.close(fig)

    # Plot 2: Monthly Revenue & Profit Trend
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly_sales.index, monthly_sales["Sales"], marker="o", linewidth=2.2, label="Sales")
    ax.plot(monthly_sales.index, monthly_sales["Profit"], marker="s", linewidth=2.2, label="Profit")
    ax.set_title("Monthly Sales & Profit Trend (2025)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Amount ($)")
    ax.set_xlabel("Month")
    plt.xticks(rotation=45)
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "02_monthly_trend.png"), dpi=150)
    plt.close(fig)

    # Plot 3: Correlation Heatmap
    fig, ax = plt.subplots(figsize=(7.5, 6))
    corr_cols = ["Quantity", "Unit_Price", "Discount", "Sales", "Profit", "Customer_Rating"]
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap of Numerical Features", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "03_correlation_heatmap.png"), dpi=150)
    plt.close(fig)

    # Plot 4: Regional Sales Distribution & Payment Method Share
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(data=df, x="Region", y="Sales", ax=axes[0])
    axes[0].set_title("Order Sales Distribution by Region", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Sales ($)")

    pay_counts = df["Payment_Method"].value_counts()
    axes[1].pie(pay_counts.values, labels=pay_counts.index, autopct="%1.1f%%", startangle=140)
    axes[1].set_title("Orders by Payment Method", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "04_region_and_payment.png"), dpi=150)
    plt.close(fig)

    print("EDA complete! Outputs saved to:", OUT_DIR)
    print("\n".join(report_lines[:15]))


if __name__ == "__main__":
    main()
