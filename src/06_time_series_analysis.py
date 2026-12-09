
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Exploratory Time-Series Analysis
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

BREAK_DATE = pd.Timestamp("2017-10-01")
POST_TRANSITION_DATE = pd.Timestamp("2017-11-01")
TRAIN_END = pd.Timestamp("2017-06-30")

print("=" * 70)
print("EXPLORATORY TIME-SERIES ANALYSIS")
print("=" * 70)


# ============================================================
# 2. LOAD FORECASTING DATA
# ============================================================

daily = pd.read_csv(
    PROCESSED_DIR / "daily_demand.csv",
    parse_dates=["demand_date"],
    index_col="demand_date"
).sort_index()

weekly = pd.read_csv(
    PROCESSED_DIR / "weekly_demand.csv",
    parse_dates=["demand_date"],
    index_col="demand_date"
).sort_index()

monthly = pd.read_csv(
    PROCESSED_DIR / "monthly_demand.csv",
    parse_dates=["demand_date"],
    index_col="demand_date"
).sort_index()

assert daily.index.is_unique

daily = daily.asfreq("D")

demand = daily["demand_units"].astype(float)

train = demand.loc[:TRAIN_END]

pre_break = demand.loc[demand.index < BREAK_DATE]

transition = demand.loc[
    (demand.index >= BREAK_DATE)
    & (demand.index < POST_TRANSITION_DATE)
]

post_break = demand.loc[
    demand.index >= POST_TRANSITION_DATE
]

print("\nDATASET INFORMATION")
print("-" * 70)

print(f"Daily observations: {len(daily):,}")
print(f"Weekly observations: {len(weekly):,}")
print(f"Monthly observations: {len(monthly):,}")
print(f"Missing demand values: {demand.isna().sum():,}")

if demand.isna().any():
    raise ValueError(
        "Missing daily demand values detected. "
        "Review missing dates before time-series modeling."
    )


# ============================================================
# 3. DESCRIPTIVE STATISTICS
# ============================================================

def summarize_series(series):

    return {
        "observations": series.count(),
        "total_demand": series.sum(),
        "mean": series.mean(),
        "median": series.median(),
        "std": series.std(),
        "minimum": series.min(),
        "maximum": series.max(),
        "p25": series.quantile(0.25),
        "p75": series.quantile(0.75),
        "p95": series.quantile(0.95),
        "skewness": series.skew(),
        "coefficient_of_variation_pct": (
            100 * series.std() / series.mean()
            if series.mean() != 0
            else np.nan
        )
    }


statistics = pd.DataFrame({

    "Full History": summarize_series(demand),

    "Training": summarize_series(train),

    "Before October 2017": summarize_series(pre_break),

    "October Transition": summarize_series(transition),

    "November Onward": summarize_series(post_break)

}).T

print("\nDEMAND DESCRIPTIVE STATISTICS")
print("-" * 70)

print(statistics.round(2).to_string())

statistics.to_csv(
    REPORTS_DIR / "demand_descriptive_statistics.csv"
)


# ============================================================
# 4. STRUCTURAL CHANGE ANALYSIS
# ============================================================

pre_mean = pre_break.mean()
post_mean = post_break.mean()

mean_change_pct = (
    100 * (post_mean - pre_mean) / pre_mean
)

std_change_pct = (
    100 * (post_break.std() - pre_break.std())
    / pre_break.std()
)

print("\nSTRUCTURAL CHANGE ANALYSIS")
print("-" * 70)

print(f"Pre-break average demand: {pre_mean:,.2f}")
print(f"Post-transition average demand: {post_mean:,.2f}")
print(f"Average demand change: {mean_change_pct:.2f}%")
print(f"Standard deviation change: {std_change_pct:.2f}%")


# ============================================================
# 5. WEEKDAY SEASONALITY
# ============================================================

weekday_names = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

weekday_summary = pd.DataFrame({
    "training_mean": train.groupby(
        train.index.dayofweek
    ).mean(),

    "pre_break_mean": pre_break.groupby(
        pre_break.index.dayofweek
    ).mean(),

    "post_break_mean": post_break.groupby(
        post_break.index.dayofweek
    ).mean()
}).reindex(range(7))

weekday_summary.index = weekday_names

weekday_summary["training_seasonal_index"] = (
    weekday_summary["training_mean"] / train.mean()
)

print("\nWEEKDAY SEASONALITY")
print("-" * 70)

print(weekday_summary.round(3).to_string())

weekday_summary.to_csv(
    REPORTS_DIR / "weekday_seasonality.csv"
)


# ============================================================
# 6. MONTHLY SEASONALITY
# ============================================================

training_daily = daily.loc[:TRAIN_END].copy()

monthly_seasonality = training_daily.groupby(
    training_daily.index.month
).agg(
    observed_days=("demand_units", "count"),
    average_daily_demand=("demand_units", "mean"),
    demand_std=("demand_units", "std")
)

monthly_seasonality["seasonal_index"] = (
    monthly_seasonality["average_daily_demand"]
    / train.mean()
)

monthly_seasonality.index = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec"
]

print("\nMONTHLY SEASONALITY - TRAINING DATA")
print("-" * 70)

print(monthly_seasonality.round(3).to_string())

monthly_seasonality.to_csv(
    REPORTS_DIR / "monthly_seasonality.csv"
)


# ============================================================
# 7. AUTOCORRELATION ANALYSIS
# ============================================================

lag_periods = [1, 2, 3, 7, 14, 21, 28, 56]

autocorrelation_results = []

for lag in lag_periods:

    autocorrelation_results.append({
        "lag_days": lag,
        "training_autocorrelation": train.autocorr(lag),
        "full_history_autocorrelation": demand.autocorr(lag),
        "post_break_autocorrelation": post_break.autocorr(lag)
    })

autocorrelation_df = pd.DataFrame(
    autocorrelation_results
)

print("\nAUTOCORRELATION ANALYSIS")
print("-" * 70)

print(
    autocorrelation_df.round(4).to_string(index=False)
)

autocorrelation_df.to_csv(
    REPORTS_DIR / "demand_autocorrelation.csv",
    index=False
)


# ============================================================
# 8. STATIONARITY TESTS
# ============================================================

def stationarity_tests(series, series_name):

    series = series.dropna()

    adf_result = adfuller(
        series,
        autolag="AIC"
    )

    kpss_result = kpss(
        series,
        regression="c",
        nlags="auto"
    )

    adf_stationary = adf_result[1] < 0.05
    kpss_stationary = kpss_result[1] >= 0.05

    if adf_stationary and kpss_stationary:
        interpretation = "Both support stationarity"

    elif not adf_stationary and not kpss_stationary:
        interpretation = "Both suggest non-stationarity"

    else:
        interpretation = "Mixed evidence"

    return {
        "series": series_name,
        "observations": len(series),
        "adf_statistic": adf_result[0],
        "adf_p_value": adf_result[1],
        "kpss_statistic": kpss_result[0],
        "kpss_p_value": kpss_result[1],
        "interpretation": interpretation
    }


stationarity_results = pd.DataFrame([

    stationarity_tests(
        train,
        "Training - Original"
    ),

    stationarity_tests(
        train.diff(),
        "Training - First Difference"
    ),

    stationarity_tests(
        train.diff(7),
        "Training - Seasonal Difference"
    ),

    stationarity_tests(
        demand,
        "Full History - Original"
    ),

    stationarity_tests(
        post_break,
        "Post-Transition - Original"
    )

])

print("\nSTATIONARITY TEST RESULTS")
print("-" * 70)

print(
    stationarity_results.round(5).to_string(index=False)
)

stationarity_results.to_csv(
    REPORTS_DIR / "stationarity_test_results.csv",
    index=False
)


# ============================================================
# 9. STL DECOMPOSITION
# ============================================================

# Fit decomposition only on training observations.

stl = STL(
    train,
    period=7,
    robust=True
)

stl_result = stl.fit()

decomposition = pd.DataFrame({
    "observed": train,
    "trend": stl_result.trend,
    "seasonal": stl_result.seasonal,
    "residual": stl_result.resid
})

decomposition.to_csv(
    REPORTS_DIR / "training_stl_decomposition.csv",
    index_label="demand_date"
)

residual_variance = stl_result.resid.var()

seasonal_denominator = (
    stl_result.seasonal + stl_result.resid
).var()

trend_denominator = (
    stl_result.trend + stl_result.resid
).var()

seasonal_strength = (
    max(0, 1 - residual_variance / seasonal_denominator)
    if seasonal_denominator > 0
    else np.nan
)

trend_strength = (
    max(0, 1 - residual_variance / trend_denominator)
    if trend_denominator > 0
    else np.nan
)

print("\nSTL DECOMPOSITION RESULTS")
print("-" * 70)

print(f"Weekly seasonal strength: {seasonal_strength:.4f}")
print(f"Trend strength: {trend_strength:.4f}")
print(f"Residual standard deviation: {stl_result.resid.std():.2f}")

pd.DataFrame([{
    "weekly_seasonal_strength": seasonal_strength,
    "trend_strength": trend_strength,
    "residual_std": stl_result.resid.std()
}]).to_csv(
    REPORTS_DIR / "stl_strength_metrics.csv",
    index=False
)


# ============================================================
# 10. DEMAND DISTRIBUTION VISUALIZATION
# ============================================================

fig, ax = plt.subplots(figsize=(12, 6))

ax.hist(
    pre_break,
    bins=35,
    alpha=0.6,
    density=True,
    label="Before October 2017"
)

ax.hist(
    post_break,
    bins=25,
    alpha=0.6,
    density=True,
    label="November 2017 Onward"
)

ax.set_title("Demand Distribution Before and After Structural Change")
ax.set_xlabel("Daily non-canceled ordered units")
ax.set_ylabel("Probability density")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "04_demand_distribution.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 11. ROLLING DEMAND VOLATILITY
# ============================================================

fig, ax = plt.subplots(figsize=(15, 6))

ax.plot(
    demand.index,
    demand.rolling(28).std(),
    label="28-day rolling standard deviation"
)

ax.axvline(
    BREAK_DATE,
    linestyle="--",
    label="October 2017 structural change"
)

ax.set_title("Historical Demand Volatility")
ax.set_xlabel("Date")
ax.set_ylabel("Standard deviation of daily demand")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "05_demand_volatility.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 12. WEEKDAY SEASONALITY VISUALIZATION
# ============================================================

ax = weekday_summary[
    ["training_mean", "pre_break_mean", "post_break_mean"]
].plot(
    kind="bar",
    figsize=(13, 6)
)

ax.set_title("Average Daily Demand by Weekday")
ax.set_xlabel("Weekday")
ax.set_ylabel("Average non-canceled ordered units")
ax.tick_params(axis="x", rotation=30)
ax.grid(axis="y", alpha=0.2)

fig = ax.get_figure()

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "06_weekday_seasonality.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 13. MONTHLY SEASONALITY VISUALIZATION
# ============================================================

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(
    monthly_seasonality.index,
    monthly_seasonality["seasonal_index"]
)

ax.axhline(
    1.0,
    linestyle="--",
    label="Training average"
)

ax.set_title("Monthly Seasonal Index - Training Data")
ax.set_xlabel("Month")
ax.set_ylabel("Seasonal index")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "07_monthly_seasonality.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 14. ACF AND PACF VISUALIZATIONS
# ============================================================

fig, ax = plt.subplots(figsize=(12, 5))

plot_acf(
    train,
    lags=56,
    ax=ax,
    zero=False
)

ax.set_title("Autocorrelation - Training Demand")

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "08_demand_acf.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


fig, ax = plt.subplots(figsize=(12, 5))

plot_pacf(
    train,
    lags=56,
    ax=ax,
    method="ywm",
    zero=False
)

ax.set_title("Partial Autocorrelation - Training Demand")

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "09_demand_pacf.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 15. STL COMPONENT VISUALIZATIONS
# ============================================================

for component in ["observed", "trend", "seasonal", "residual"]:

    fig, ax = plt.subplots(figsize=(14, 4))

    ax.plot(
        decomposition.index,
        decomposition[component],
        linewidth=0.9
    )

    ax.set_title(f"STL Decomposition - {component.title()}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Units")
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        REPORTS_DIR / f"10_stl_{component}.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 16. COMPLETION SUMMARY
# ============================================================

print("\nGENERATED REPORTS")
print("-" * 70)

for filename in [
    "demand_descriptive_statistics.csv",
    "weekday_seasonality.csv",
    "monthly_seasonality.csv",
    "demand_autocorrelation.csv",
    "stationarity_test_results.csv",
    "training_stl_decomposition.csv",
    "stl_strength_metrics.csv",
    "04_demand_distribution.png",
    "05_demand_volatility.png",
    "06_weekday_seasonality.png",
    "07_monthly_seasonality.png",
    "08_demand_acf.png",
    "09_demand_pacf.png",
    "10_stl_observed.png",
    "10_stl_trend.png",
    "10_stl_seasonal.png",
    "10_stl_residual.png"
]:
    print(f"reports/{filename}")

print("\n" + "=" * 70)
print("EXPLORATORY TIME-SERIES ANALYSIS COMPLETED")
print("=" * 70)
