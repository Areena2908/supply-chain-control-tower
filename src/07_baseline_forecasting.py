
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Baseline Demand Forecasting Models
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END = pd.Timestamp("2017-06-30")
VALIDATION_END = pd.Timestamp("2017-09-30")
BREAK_DATE = pd.Timestamp("2017-10-01")
POST_TRANSITION_DATE = pd.Timestamp("2017-11-01")

print("=" * 70)
print("BASELINE DEMAND FORECASTING")
print("=" * 70)


# ============================================================
# 2. LOAD HISTORICAL DEMAND
# ============================================================

daily = pd.read_csv(
    PROCESSED_DIR / "daily_demand.csv",
    parse_dates=["demand_date"],
    index_col="demand_date"
).sort_index()

assert daily.index.is_unique

demand = daily["demand_units"].astype(float).asfreq("D")

if demand.isna().any():
    raise ValueError(
        "Missing demand values detected. "
        "Complete data validation before forecasting."
    )

if (demand < 0).any():
    raise ValueError("Negative demand values detected.")

train = demand.loc[:TRAIN_END]

validation = demand.loc[
    (demand.index > TRAIN_END)
    & (demand.index <= VALIDATION_END)
]

test = demand.loc[
    demand.index > VALIDATION_END
]

train_validation = demand.loc[:VALIDATION_END]

print("\nDATASET INFORMATION")
print("-" * 70)

for name, series in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test)
]:
    print(
        f"{name}: {series.index.min().date()} to "
        f"{series.index.max().date()} | "
        f"{len(series)} observations"
    )


# ============================================================
# 3. BASELINE MODEL DEFINITIONS
# ============================================================

MODEL_NAMES = [
    "Historical Mean",
    "Naive",
    "Seasonal Naive",
    "Moving Average 7",
    "Moving Average 14",
    "Moving Average 28",
    "Weighted Moving Average 7"
]


def predict_next(history, model_name):

    history = np.asarray(history, dtype=float)

    if len(history) < 28:
        raise ValueError(
            "At least 28 historical observations required."
        )

    if model_name == "Historical Mean":

        prediction = np.mean(history)

    elif model_name == "Naive":

        prediction = history[-1]

    elif model_name == "Seasonal Naive":

        prediction = history[-7]

    elif model_name == "Moving Average 7":

        prediction = np.mean(history[-7:])

    elif model_name == "Moving Average 14":

        prediction = np.mean(history[-14:])

    elif model_name == "Moving Average 28":

        prediction = np.mean(history[-28:])

    elif model_name == "Weighted Moving Average 7":

        weights = np.arange(1, 8)

        prediction = np.average(
            history[-7:],
            weights=weights
        )

    else:

        raise ValueError(
            f"Unknown forecasting model: {model_name}"
        )

    return max(0.0, float(prediction))


# ============================================================
# 4. FIXED-ORIGIN FORECASTING
# ============================================================

def fixed_origin_forecast(
    history,
    forecast_dates,
    model_name
):

    available_history = history.tolist()

    predictions = []

    for forecast_date in forecast_dates:

        prediction = predict_next(
            available_history,
            model_name
        )

        predictions.append(prediction)

        # Future actual observations are not available.
        # Append the prediction for recursive forecasting.

        available_history.append(prediction)

    return pd.Series(
        predictions,
        index=forecast_dates,
        name="prediction"
    )


# ============================================================
# 5. WALK-FORWARD FORECASTING
# ============================================================

def walk_forward_forecast(
    history,
    actual_future,
    model_name
):

    available_history = history.tolist()

    predictions = []

    for forecast_date, actual_value in actual_future.items():

        prediction = predict_next(
            available_history,
            model_name
        )

        predictions.append(prediction)

        # Update history only after making the prediction.

        available_history.append(float(actual_value))

    return pd.Series(
        predictions,
        index=actual_future.index,
        name="prediction"
    )


# ============================================================
# 6. FORECAST ACCURACY METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError("Forecast length mismatch.")

    if not np.isfinite(actual).all():
        raise ValueError("Invalid actual observations.")

    if not np.isfinite(predicted).all():
        raise ValueError("Invalid predictions.")

    errors = predicted - actual

    absolute_errors = np.abs(errors)

    mae = np.mean(absolute_errors)

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    total_actual = np.sum(np.abs(actual))

    wape = (
        100 * np.sum(absolute_errors) / total_actual
        if total_actual > 0
        else np.nan
    )

    nonzero_mask = actual != 0

    mape = (
        100 * np.mean(
            absolute_errors[nonzero_mask]
            / np.abs(actual[nonzero_mask])
        )
        if nonzero_mask.any()
        else np.nan
    )

    bias = np.mean(errors)

    bias_pct = (
        100 * np.sum(errors) / total_actual
        if total_actual > 0
        else np.nan
    )

    return {
        "observations": len(actual),
        "actual_total": np.sum(actual),
        "forecast_total": np.sum(predicted),
        "mae": mae,
        "rmse": rmse,
        "wape_pct": wape,
        "mape_pct": mape,
        "bias_units": bias,
        "bias_pct": bias_pct
    }


# ============================================================
# 7. EVALUATE ALL BASELINE MODELS
# ============================================================

evaluation_results = []
prediction_results = []

evaluation_periods = [
    ("Validation", train, validation),
    ("Test", train_validation, test)
]

print("\nRUNNING BASELINE FORECASTS")
print("-" * 70)

for period_name, history, actual_future in evaluation_periods:

    for model_name in MODEL_NAMES:

        fixed_predictions = fixed_origin_forecast(
            history,
            actual_future.index,
            model_name
        )

        walk_predictions = walk_forward_forecast(
            history,
            actual_future,
            model_name
        )

        forecast_methods = [
            ("Fixed Origin", fixed_predictions),
            ("Walk Forward", walk_predictions)
        ]

        for strategy, predictions in forecast_methods:

            metrics = calculate_metrics(
                actual_future,
                predictions
            )

            evaluation_results.append({
                "model": model_name,
                "dataset": period_name,
                "strategy": strategy,
                **metrics
            })

            forecast_df = pd.DataFrame({
                "demand_date": actual_future.index,
                "model": model_name,
                "dataset": period_name,
                "strategy": strategy,
                "actual_demand": actual_future.values,
                "predicted_demand": predictions.values
            })

            forecast_df["forecast_error"] = (
                forecast_df["predicted_demand"]
                - forecast_df["actual_demand"]
            )

            forecast_df["absolute_error"] = (
                forecast_df["forecast_error"].abs()
            )

            prediction_results.append(forecast_df)

        print(
            f"Completed: {period_name} | {model_name}"
        )


# ============================================================
# 8. MODEL RANKING
# ============================================================

results = pd.DataFrame(evaluation_results)

predictions = pd.concat(
    prediction_results,
    ignore_index=True
)

results["wape_rank"] = (
    results.groupby(
        ["dataset", "strategy"]
    )["wape_pct"]
    .rank(method="dense", ascending=True)
    .astype(int)
)

results["mae_rank"] = (
    results.groupby(
        ["dataset", "strategy"]
    )["mae"]
    .rank(method="dense", ascending=True)
    .astype(int)
)

results["rmse_rank"] = (
    results.groupby(
        ["dataset", "strategy"]
    )["rmse"]
    .rank(method="dense", ascending=True)
    .astype(int)
)

results = results.sort_values([
    "dataset",
    "strategy",
    "wape_rank",
    "rmse"
])

display_columns = [
    "model",
    "mae",
    "rmse",
    "wape_pct",
    "mape_pct",
    "bias_pct",
    "wape_rank"
]

for dataset_name in ["Validation", "Test"]:

    for strategy in ["Fixed Origin", "Walk Forward"]:

        subset = results.loc[
            (results["dataset"] == dataset_name)
            & (results["strategy"] == strategy)
        ]

        print(
            f"\n{dataset_name.upper()} - "
            f"{strategy.upper()}"
        )

        print("-" * 70)

        print(
            subset[display_columns]
            .round(3)
            .to_string(index=False)
        )


# ============================================================
# 9. SELECT BASELINE MODELS USING VALIDATION
# ============================================================

validation_results = results.loc[
    results["dataset"] == "Validation"
]

best_models = (
    validation_results
    .sort_values(["wape_pct", "rmse"])
    .groupby("strategy", sort=False)
    .head(1)
    .copy()
)

print("\nSELECTED BASELINE MODELS")
print("-" * 70)

selected_test_results = []

for _, row in best_models.iterrows():

    model_name = row["model"]
    strategy = row["strategy"]

    test_result = results.loc[
        (results["dataset"] == "Test")
        & (results["strategy"] == strategy)
        & (results["model"] == model_name)
    ].iloc[0]

    selected_test_results.append({
        "strategy": strategy,
        "selected_model": model_name,
        "validation_wape_pct": row["wape_pct"],
        "test_wape_pct": test_result["wape_pct"],
        "test_mae": test_result["mae"],
        "test_rmse": test_result["rmse"],
        "test_bias_pct": test_result["bias_pct"]
    })

selected_models = pd.DataFrame(
    selected_test_results
)

print(
    selected_models.round(3).to_string(index=False)
)


# ============================================================
# 10. STRUCTURAL CHANGE PERFORMANCE
# ============================================================

test_predictions = predictions.loc[
    predictions["dataset"] == "Test"
].copy()

test_predictions["structural_period"] = np.where(
    test_predictions["demand_date"] < POST_TRANSITION_DATE,
    "October Transition",
    "November Onward"
)

structural_results = []

for keys, group in test_predictions.groupby([
    "model",
    "strategy",
    "structural_period"
]):

    model_name, strategy, period_name = keys

    metrics = calculate_metrics(
        group["actual_demand"],
        group["predicted_demand"]
    )

    structural_results.append({
        "model": model_name,
        "strategy": strategy,
        "structural_period": period_name,
        **metrics
    })

structural_results = pd.DataFrame(
    structural_results
)

print("\nSTRUCTURAL CHANGE PERFORMANCE")
print("-" * 70)

print(
    structural_results[[
        "model",
        "strategy",
        "structural_period",
        "mae",
        "wape_pct",
        "bias_pct"
    ]]
    .round(3)
    .to_string(index=False)
)


# ============================================================
# 11. SAVE FORECAST RESULTS
# ============================================================

results.to_csv(
    REPORTS_DIR / "baseline_model_metrics.csv",
    index=False
)

predictions.to_csv(
    PROCESSED_DIR / "baseline_forecast_predictions.csv",
    index=False
)

selected_models.to_csv(
    REPORTS_DIR / "selected_baseline_models.csv",
    index=False
)

structural_results.to_csv(
    REPORTS_DIR / "baseline_structural_performance.csv",
    index=False
)


# ============================================================
# 12. MODEL COMPARISON VISUALIZATIONS
# ============================================================

for dataset_name in ["Validation", "Test"]:

    comparison = results.loc[
        results["dataset"] == dataset_name
    ].pivot(
        index="model",
        columns="strategy",
        values="wape_pct"
    )

    comparison = comparison.sort_values(
        "Walk Forward"
    )

    ax = comparison.plot(
        kind="barh",
        figsize=(12, 7)
    )

    ax.set_title(
        f"Baseline Forecast Comparison - {dataset_name}"
    )

    ax.set_xlabel("WAPE (%) - Lower is better")
    ax.set_ylabel("Forecasting model")
    ax.grid(axis="x", alpha=0.2)

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        REPORTS_DIR /
        f"11_baseline_{dataset_name.lower()}_comparison.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 13. ACTUAL VS FORECAST VISUALIZATIONS
# ============================================================

for strategy in ["Fixed Origin", "Walk Forward"]:

    selected_model = selected_models.loc[
        selected_models["strategy"] == strategy,
        "selected_model"
    ].iloc[0]

    subset = test_predictions.loc[
        (test_predictions["strategy"] == strategy)
        & (test_predictions["model"] == selected_model)
    ].sort_values("demand_date")

    fig, ax = plt.subplots(figsize=(15, 6))

    ax.plot(
        subset["demand_date"],
        subset["actual_demand"],
        label="Actual demand",
        linewidth=1.5
    )

    ax.plot(
        subset["demand_date"],
        subset["predicted_demand"],
        linestyle="--",
        label=f"Forecast: {selected_model}",
        linewidth=1.8
    )

    ax.axvline(
        POST_TRANSITION_DATE,
        linestyle=":",
        label="Post-transition period"
    )

    ax.set_title(
        f"Actual vs Forecast - {strategy}"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Non-canceled ordered units")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    filename = (
        strategy.lower().replace(" ", "_")
    )

    fig.savefig(
        REPORTS_DIR /
        f"12_baseline_{filename}_forecast.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 14. FORECAST BIAS VISUALIZATION
# ============================================================

test_bias = results.loc[
    results["dataset"] == "Test"
].pivot(
    index="model",
    columns="strategy",
    values="bias_pct"
)

ax = test_bias.plot(
    kind="barh",
    figsize=(12, 7)
)

ax.axvline(
    0,
    linestyle="--",
    color="black"
)

ax.set_title("Baseline Forecast Bias - Test Period")

ax.set_xlabel(
    "Bias (%) - Positive means overforecasting"
)

ax.set_ylabel("Forecasting model")

ax.grid(axis="x", alpha=0.2)

fig = ax.get_figure()

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "13_baseline_forecast_bias.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 15. COMPLETION SUMMARY
# ============================================================

print("\nGENERATED OUTPUTS")
print("-" * 70)

print("reports/baseline_model_metrics.csv")
print("reports/selected_baseline_models.csv")
print("reports/baseline_structural_performance.csv")

print(
    "data/processed/baseline_forecast_predictions.csv"
)

print("reports/11_baseline_validation_comparison.png")
print("reports/11_baseline_test_comparison.png")
print("reports/12_baseline_fixed_origin_forecast.png")
print("reports/12_baseline_walk_forward_forecast.png")
print("reports/13_baseline_forecast_bias.png")

print(f"\nTotal models evaluated: {len(MODEL_NAMES)}")

print(
    f"Total evaluation combinations: {len(results)}"
)

print(
    f"Total prediction records: {len(predictions):,}"
)

print("\n" + "=" * 70)
print("BASELINE DEMAND FORECASTING COMPLETED")
print("=" * 70)
