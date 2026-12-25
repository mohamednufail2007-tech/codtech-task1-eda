# Exploratory Data Analysis (EDA)

## Internship Details
- **INTERN ID:** 7125 *(CodTech account ID — verify against your Offer Letter)*
- **FULL NAME:** M Mohamed Nufail
- **NO. OF WEEKS:** 4 Weeks *(verify against your Offer Letter)*
- **PROJECT NAME:** Exploratory Data Analysis (EDA)
- **DOMAIN:** Data Science Intern — CODTECH IT SOLUTIONS
- **PROJECT SCOPE:** Perform end-to-end exploratory data analysis on a retail sales dataset including data cleaning, handling missing values and duplicates, descriptive statistics, KPI calculation, category/regional/monthly trend analysis, correlation analysis, and publication-quality visualizations.

## Project Structure
```
task1-exploratory-data-analysis/
├── data/
│   └── retail_sales.csv
├── outputs/
│   ├── cleaned_retail_sales.csv
│   ├── eda_summary.txt
│   ├── 01_sales_profit_by_category.png
│   ├── 02_monthly_trend.png
│   ├── 03_correlation_heatmap.png
│   └── 04_region_and_payment.png
├── main.py
├── requirements.txt
└── README.md
```

## How to Run
```bash
pip install -r requirements.txt
python main.py
```

## Outputs & Visualizations

### 1. Sales & Profit by Category
![Sales & Profit by Category](outputs/01_sales_profit_by_category.png)

### 2. Monthly Revenue & Profit Trend
![Monthly Trend](outputs/02_monthly_trend.png)

### 3. Correlation Heatmap
![Correlation Heatmap](outputs/03_correlation_heatmap.png)

### 4. Regional Distribution & Payment Method Share
![Region and Payment](outputs/04_region_and_payment.png)

## Key Workflow
1. Generates/loads a 1,215-row retail sales dataset with realistic distributions, missing values, and duplicate rows.
2. Cleans the dataset (removes duplicates, imputes missing ratings/payment methods/discounts, derives `Month` and `Profit_Margin_Pct`).
3. Computes business KPIs and writes a full statistical summary to `outputs/eda_summary.txt`.
4. Exports 4 high-resolution analytical charts to `outputs/`.
