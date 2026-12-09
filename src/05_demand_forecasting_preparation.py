
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Demand Forecasting - Data Preparation
# ============================================================

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DB_PATH = BASE_DIR / "data" / "processed" / "supply_chain.duckdb"

PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = pd.Timestamp("2017-10-01")
POST_TRANSITION_DATE = pd.Timestamp("2017-11-01")


# ============================================================
# 2. EXTRACT DAILY DEMAND FROM DUCKDB
# ============================================================

print("=" * 70)
print("DEMAND FORECASTING - DATA PREPARATION")
print("=" * 70)

query = """
SELECT
    CAST(order_date AS DATE) AS demand_date,

    COUNT(*) AS total_orders,

    SUM(
        CASE WHEN is_canceled = 0
        THEN 1 ELSE 0 END
    ) AS non_canceled_orders,

    SUM(
        CASE WHEN is_canceled = 1
        THEN 1 ELSE 0 END
    ) AS canceled_orders,

    SUM(total_units) AS total_ordered_units,

    SUM(
        CASE WHEN is_canceled = 0
        THEN total_units ELSE 0 END
    ) AS demand_units,

    SUM(
        CASE WHEN is_canceled = 1
        THEN total_units ELSE 0 END
    ) AS canceled_units

FROM orders

GROUP BY CAST(order_date AS DATE)

ORDER BY demand_date
"""

with duckdb.connect(str(DB_PATH), read_only=True) as conn:
    daily = conn.execute(query).df()

daily["demand_date"] = pd.to_datetime(daily["demand_date"])

daily = daily.set_index("demand_date").sort_index()

assert daily.index.is_unique, "Duplicate daily dates detected."

print("\nDATA EXTRACTION")
print("-" * 70)

print(f"Observed daily records: {len(daily):,}")
print(f"Start date: {daily.index.min().date()}")
print(f"End date: {daily.index.max().date()}")


# ============================================================
# 3. VALIDATE TIME SERIES CONTINUITY
# ============================================================

full_date_range = pd.date_range(
    start=daily.index.min(),
    end=daily.index.max(),
    freq="D"
)

missing_dates = full_date_range.difference(daily.index)

print(f"Missing calendar dates: {len(missing_dates)}")

daily = daily.reindex(full_date_range)
daily.index.name = "demand_date"

daily["is_missing_source_date"] = daily["total_orders"].isna()

if len(missing_dates) > 0:
    print("\nWARNING: Missing source dates detected.")
    print("Missing dates are retained as unknown, not zero demand.")

numeric_columns = [
    "total_orders",
    "non_canceled_orders",
    "canceled_orders",
    "total_ordered_units",
    "demand_units",
    "canceled_units"
]

for column in numeric_columns:
    daily[column] = pd.to_numeric(daily[column])

observed = daily.loc[~daily["is_missing_source_date"]]

assert (
    observed[numeric_columns] >= 0
).all().all(), "Negative demand values detected."

assert (
    observed["total_orders"]
    == observed["non_canceled_orders"]
    + observed["canceled_orders"]
).all(), "Order counts do not reconcile."

assert (
    observed["total_ordered_units"]
    == observed["demand_units"]
    + observed["canceled_units"]
).all(), "Unit counts do not reconcile."


# ============================================================
# 4. CALENDAR FEATURES
# ============================================================

daily["year"] = daily.index.year
daily["month"] = daily.index.month
daily["quarter"] = daily.index.quarter

daily["day_of_week"] = daily.index.dayofweek
daily["day_of_month"] = daily.index.day
daily["day_of_year"] = daily.index.dayofyear

daily["week_of_year"] = (
    daily.index.isocalendar().week.astype(int)
)

daily["is_weekend"] = (
    daily["day_of_week"] >= 5
).astype(int)

daily["is_month_start"] = (
    daily.index.is_month_start.astype(int)
)

daily["is_month_end"] = (
    daily.index.is_month_end.astype(int)
)

daily["day_of_week_sin"] = np.sin(
    2 * np.pi * daily["day_of_week"] / 7
)

daily["day_of_week_cos"] = np.cos(
    2 * np.pi * daily["day_of_week"] / 7
)

daily["month_sin"] = np.sin(
    2 * np.pi * (daily["month"] - 1) / 12
)

daily["month_cos"] = np.cos(
    2 * np.pi * (daily["month"] - 1) / 12
)


# ============================================================
# 5. STRUCTURAL CHANGE IDENTIFICATION
# ============================================================

daily["structural_period"] = np.select(
    [
        daily.index < BREAK_DATE,
        daily.index < POST_TRANSITION_DATE
    ],
    [
        "Before October 2017",
        "October 2017 Transition"
    ],
    default="November 2017 Onward"
)

daily["avg_units_per_order"] = (
    daily["demand_units"]
    / daily["non_canceled_orders"].replace(0, np.nan)
)


# ============================================================
# 6. LAG FEATURES
# ============================================================

lag_periods = [1, 7, 14, 28, 56]

for lag in lag_periods:
    daily[f"demand_lag_{lag}"] = (
        daily["demand_units"].shift(lag)
    )


# ============================================================
# 7. ROLLING FEATURES
# ============================================================

rolling_windows = [7, 14, 28, 56]

# Shift by one day to prevent target leakage.

historical_demand = daily["demand_units"].shift(1)

for window in rolling_windows:

    daily[f"rolling_mean_{window}"] = (
        historical_demand
        .rolling(window, min_periods=window)
        .mean()
    )

    daily[f"rolling_std_{window}"] = (
        historical_demand
        .rolling(window, min_periods=window)
        .std()
    )

    daily[f"rolling_min_{window}"] = (
        historical_demand
        .rolling(window, min_periods=window)
        .min()
    )

    daily[f"rolling_max_{window}"] = (
        historical_demand
        .rolling(window, min_periods=window)
        .max()
    )


# ============================================================
# 8. WEEKLY AND MONTHLY AGGREGATION
# ============================================================

weekly = daily[numeric_columns].resample(
    "W-SUN"
).sum(min_count=1)

weekly["calendar_days"] = (
    daily["is_missing_source_date"]
    .resample("W-SUN")
    .size()
)

weekly["observed_days"] = (
    (~daily["is_missing_source_date"])
    .resample("W-SUN")
    .sum()
)

weekly["is_complete_period"] = (
    (weekly["calendar_days"] == 7)
    & (weekly["observed_days"] == 7)
)

weekly["avg_units_per_order"] = (
    weekly["demand_units"]
    / weekly["non_canceled_orders"].replace(0, np.nan)
)

monthly = daily[numeric_columns].resample(
    "MS"
).sum(min_count=1)

monthly["calendar_days"] = (
    daily["is_missing_source_date"]
    .resample("MS")
    .size()
)

monthly["observed_days"] = (
    (~daily["is_missing_source_date"])
    .resample("MS")
    .sum()
)

monthly["is_complete_period"] = (
    (monthly["calendar_days"] == monthly.index.days_in_month)
    & (monthly["observed_days"] == monthly.index.days_in_month)
)

monthly["avg_units_per_order"] = (
    monthly["demand_units"]
    / monthly["non_canceled_orders"].replace(0, np.nan)
)


# ============================================================
# 9. CHRONOLOGICAL TRAIN-VALIDATION-TEST SPLIT
# ============================================================

TRAIN_END = pd.Timestamp("2017-06-30")
VALIDATION_END = pd.Timestamp("2017-09-30")

daily["dataset_split"] = np.select(
    [
        daily.index <= TRAIN_END,
        daily.index <= VALIDATION_END
    ],
    [
        "Train",
        "Validation"
    ],
    default="Test"
)

train = daily.loc[daily["dataset_split"] == "Train"].copy()

validation = daily.loc[
    daily["dataset_split"] == "Validation"
].copy()

test = daily.loc[daily["dataset_split"] == "Test"].copy()

assert len(train) > 0
assert len(validation) > 0
assert len(test) > 0

assert train.index.max() < validation.index.min()
assert validation.index.max() < test.index.min()


# ============================================================
# 10. DEMAND SUMMARY
# ============================================================

print("\nDEMAND SUMMARY")
print("-" * 70)

print(f"Calendar days: {len(daily):,}")
print(f"Weekly periods: {len(weekly):,}")
print(f"Complete weekly periods: {weekly['is_complete_period'].sum():,}")
print(f"Monthly periods: {len(monthly):,}")
print(f"Complete monthly periods: {monthly['is_complete_period'].sum():,}")

print(f"Total orders: {daily['total_orders'].sum():,.0f}")
print(f"Non-canceled orders: {daily['non_canceled_orders'].sum():,.0f}")
print(f"Canceled orders: {daily['canceled_orders'].sum():,.0f}")

print(f"Total ordered units: {daily['total_ordered_units'].sum():,.0f}")
print(f"Non-canceled demand units: {daily['demand_units'].sum():,.0f}")
print(f"Canceled units: {daily['canceled_units'].sum():,.0f}")

print(f"Average daily demand: {daily['demand_units'].mean():,.2f}")
print(f"Minimum daily demand: {daily['demand_units'].min():,.0f}")
print(f"Maximum daily demand: {daily['demand_units'].max():,.0f}")
print(f"Daily demand standard deviation: {daily['demand_units'].std():,.2f}")

print(
    f"Observed zero-demand days: "
    f"{(daily['demand_units'] == 0).sum():,}"
)


# ============================================================
# 11. STRUCTURAL PERIOD SUMMARY
# ============================================================

period_summary = daily.groupby(
    "structural_period",
    sort=False
).agg(
    calendar_days=("demand_units", "size"),
    observed_days=("demand_units", "count"),
    non_canceled_orders=("non_canceled_orders", "sum"),
    demand_units=("demand_units", "sum"),
    avg_daily_demand=("demand_units", "mean"),
    demand_std=("demand_units", "std")
)

period_summary["avg_units_per_order"] = (
    period_summary["demand_units"]
    / period_summary["non_canceled_orders"].replace(0, np.nan)
)

print("\nSTRUCTURAL PERIOD SUMMARY")
print("-" * 70)

print(period_summary.round(2).to_string())


# ============================================================
# 12. DATASET SPLIT SUMMARY
# ============================================================

print("\nCHRONOLOGICAL DATASET SPLITS")
print("-" * 70)

for name, dataset in [
    ("Train", train),
    ("Validation", validation),
    ("Test", test)
]:

    print(
        f"{name}: "
        f"{dataset.index.min().date()} to "
        f"{dataset.index.max().date()} | "
        f"{len(dataset):,} days | "
        f"Average demand: "
        f"{dataset['demand_units'].mean():,.2f}"
    )


# ============================================================
# 13. WEEKDAY DEMAND PATTERNS
# ============================================================

weekday_summary = daily.groupby("day_of_week").agg(
    observed_days=("demand_units", "count"),
    total_demand=("demand_units", "sum"),
    avg_daily_demand=("demand_units", "mean"),
    demand_std=("demand_units", "std")
)

weekday_summary.index = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

print("\nWEEKDAY DEMAND PATTERNS")
print("-" * 70)

print(weekday_summary.round(2).to_string())


# ============================================================
# 14. SAVE FORECASTING DATASETS
# ============================================================

datasets = {
    "daily_demand.csv": daily,
    "weekly_demand.csv": weekly,
    "monthly_demand.csv": monthly,
    "forecast_train.csv": train,
    "forecast_validation.csv": validation,
    "forecast_test.csv": test
}

print("\nSAVING FORECASTING DATASETS")
print("-" * 70)

for filename, dataset in datasets.items():

    output_path = PROCESSED_DIR / filename

    dataset.to_csv(output_path, index_label="demand_date")

    print(f"Saved: {output_path.relative_to(BASE_DIR)}")


# ============================================================
# 15. DEMAND VISUALIZATION
# ============================================================

fig, ax = plt.subplots(figsize=(15, 6))

ax.plot(
    daily.index,
    daily["demand_units"],
    alpha=0.30,
    linewidth=0.8,
    label="Daily demand"
)

ax.plot(
    daily.index,
    daily["demand_units"].rolling(28).mean(),
    linewidth=2,
    label="28-day moving average"
)

ax.axvline(
    BREAK_DATE,
    linestyle="--",
    label="October 2017 structural change"
)

ax.set_title("Historical Daily Demand and Structural Change")
ax.set_xlabel("Date")
ax.set_ylabel("Non-canceled ordered units")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "01_daily_demand_trend.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# Monthly demand and order volume

fig, ax1 = plt.subplots(figsize=(15, 6))

line1 = ax1.plot(
    monthly.index,
    monthly["demand_units"],
    marker="o",
    label="Monthly demand units"
)

ax1.set_ylabel("Non-canceled ordered units")
ax1.set_xlabel("Month")

ax2 = ax1.twinx()

line2 = ax2.plot(
    monthly.index,
    monthly["non_canceled_orders"],
    marker="s",
    linestyle="--",
    color="tab:orange",
    label="Non-canceled orders"
)

ax2.set_ylabel("Non-canceled orders")

ax1.axvline(
    BREAK_DATE,
    linestyle=":",
    color="gray"
)

lines = line1 + line2

ax1.legend(
    lines,
    [line.get_label() for line in lines],
    loc="best"
)

ax1.set_title("Monthly Demand Units vs Order Volume")

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "02_monthly_demand_vs_orders.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# Chronological split visualization

fig, ax = plt.subplots(figsize=(15, 6))

for name, dataset in [
    ("Train", train),
    ("Validation", validation),
    ("Test", test)
]:

    ax.plot(
        dataset.index,
        dataset["demand_units"],
        linewidth=0.9,
        label=name
    )

ax.set_title("Chronological Forecasting Dataset Splits")
ax.set_xlabel("Date")
ax.set_ylabel("Non-canceled ordered units")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "03_forecasting_data_splits.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)

print("\nVISUALIZATIONS SAVED")
print("-" * 70)

print("reports/01_daily_demand_trend.png")
print("reports/02_monthly_demand_vs_orders.png")
print("reports/03_forecasting_data_splits.png")

print("\n" + "=" * 70)
print("DEMAND FORECASTING DATA PREPARATION COMPLETED")
print("=" * 70)
