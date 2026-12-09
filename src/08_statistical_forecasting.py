
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Statistical Demand Forecasting
# ============================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from statsmodels.tsa.holtwinters import (
    SimpleExpSmoothing,
    Holt,
    ExponentialSmoothing
)

from statsmodels.tsa.statespace.sarimax import SARIMAX


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END = pd.Timestamp("2017-06-30")
VALIDATION_END = pd.Timestamp("2017-09-30")
POST_TRANSITION_DATE = pd.Timestamp("2017-11-01")

SEASONAL_PERIOD = 7

# Re-estimate model parameters every seven days
# during walk-forward evaluation.
REFIT_INTERVAL = 7

MODEL_NAMES = [
    "Simple Exponential Smoothing",
    "Holt Linear Trend",
    "Damped Holt Trend",
    "Holt Winters Additive",
    "ARIMA (1,0,1)",
    "ARIMA (1,1,1)",
    "SARIMA (1,0,1)(1,0,1,7)",
    "SARIMA (1,1,1)(1,0,1,7)"
]

print("=" * 70)
print("STATISTICAL DEMAND FORECASTING")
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

if not np.isfinite(demand.to_numpy()).all():
    raise ValueError("Missing or invalid demand values detected.")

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
# 3. MODEL DEFINITIONS
# ============================================================

def build_model(history, model_name):

    if model_name == "Simple Exponential Smoothing":

        return SimpleExpSmoothing(
            history,
            initialization_method="estimated"
        )

    elif model_name == "Holt Linear Trend":

        return Holt(
            history,
            initialization_method="estimated"
        )

    elif model_name == "Damped Holt Trend":

        return Holt(
            history,
            damped_trend=True,
            initialization_method="estimated"
        )

    elif model_name == "Holt Winters Additive":

        return ExponentialSmoothing(
            history,
            trend="add",
            seasonal="add",
            seasonal_periods=SEASONAL_PERIOD,
            initialization_method="estimated"
        )

    elif model_name == "ARIMA (1,0,1)":

        return SARIMAX(
            history,
            order=(1, 0, 1),
            trend="c"
        )

    elif model_name == "ARIMA (1,1,1)":

        return SARIMAX(
            history,
            order=(1, 1, 1),
            trend="n"
        )

    elif model_name == "SARIMA (1,0,1)(1,0,1,7)":

        return SARIMAX(
            history,
            order=(1, 0, 1),
            seasonal_order=(1, 0, 1, 7),
            trend="c"
        )

    elif model_name == "SARIMA (1,1,1)(1,0,1,7)":

        return SARIMAX(
            history,
            order=(1, 1, 1),
            seasonal_order=(1, 0, 1, 7),
            trend="n"
        )

    raise ValueError(f"Unknown model: {model_name}")


def is_state_space_model(model_name):

    return model_name.startswith(
        ("ARIMA", "SARIMA")
    )


# ============================================================
# 4. MODEL FITTING
# ============================================================

fit_diagnostics = []


def fit_model(history, model_name, optimize=True, params=None):

    model = build_model(history, model_name)

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        if is_state_space_model(model_name):

            if optimize:

                fitted = model.fit(
                    disp=False,
                    maxiter=100
                )

            else:

                fitted = model.filter(params)

        else:

            if optimize:

                fitted = model.fit(
                    optimized=True
                )

            else:

                fixed_params = {}

                for key in [
                    "smoothing_level",
                    "smoothing_trend",
                    "smoothing_seasonal",
                    "damping_trend"
                ]:

                    value = params.get(key)

                    if value is not None and np.isfinite(value):
                        fixed_params[key] = float(value)

                fitted = model.fit(
                    optimized=False,
                    **fixed_params
                )

    converged = True

    optimizer_result = getattr(
        fitted,
        "mle_retvals",
        None
    )

    if optimizer_result is not None:

        converged = bool(
            optimizer_result.get(
                "converged",
                optimizer_result.get("success", True)
            )
        )

    fit_diagnostics.append({
        "model": model_name,
        "history_end": history.index.max(),
        "history_size": len(history),
        "optimized": optimize,
        "converged": converged,
        "warning_count": len(caught),
        "warnings": " | ".join(
            str(item.message) for item in caught
        )
    })

    if optimize and not converged:

        raise RuntimeError(
            f"{model_name} failed to converge "
            f"at {history.index.max().date()}"
        )

    return fitted


# ============================================================
# 5. FIXED-ORIGIN FORECASTING
# ============================================================

def fixed_origin_forecast(
    history,
    forecast_dates,
    model_name
):

    fitted = fit_model(
        history,
        model_name
    )

    predictions = fitted.forecast(
        steps=len(forecast_dates)
    )

    predictions = np.maximum(
        0,
        np.asarray(predictions, dtype=float)
    )

    return pd.Series(
        predictions,
        index=forecast_dates,
        name="prediction"
    )


# ============================================================
# 6. WALK-FORWARD FORECASTING
# ============================================================

def walk_forward_forecast(
    history,
    actual_future,
    model_name
):

    available_history = history.copy()

    predictions = []

    params = None

    for step, (forecast_date, actual_value) in enumerate(
        actual_future.items()
    ):

        should_refit = (
            step % REFIT_INTERVAL == 0
            or params is None
        )

        fitted = fit_model(
            available_history,
            model_name,
            optimize=should_refit,
            params=params
        )

        if should_refit:

            params = fitted.params

        prediction = float(
            np.asarray(
                fitted.forecast(steps=1)
            )[0]
        )

        predictions.append(
            max(0.0, prediction)
        )

        # The actual observation becomes available
        # only after generating the prediction.

        new_observation = pd.Series(
            [float(actual_value)],
            index=pd.DatetimeIndex([forecast_date])
        )

        available_history = pd.concat([
            available_history,
            new_observation
        ]).asfreq("D")

    return pd.Series(
        predictions,
        index=actual_future.index,
        name="prediction"
    )


# ============================================================
# 7. FORECAST ACCURACY METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError("Forecast length mismatch.")

    if not np.isfinite(predicted).all():
        raise ValueError("Invalid forecast values.")

    errors = predicted - actual

    absolute_errors = np.abs(errors)

    total_actual = np.sum(np.abs(actual))

    nonzero_mask = actual != 0

    return {
        "observations": len(actual),

        "actual_total": np.sum(actual),

        "forecast_total": np.sum(predicted),

        "mae": np.mean(absolute_errors),

        "rmse": np.sqrt(
            np.mean(errors ** 2)
        ),

        "wape_pct": (
            100 * np.sum(absolute_errors) / total_actual
            if total_actual > 0
            else np.nan
        ),

        "mape_pct": (
            100 * np.mean(
                absolute_errors[nonzero_mask]
                / np.abs(actual[nonzero_mask])
            )
            if nonzero_mask.any()
            else np.nan
        ),

        "bias_units": np.mean(errors),

        "bias_pct": (
            100 * np.sum(errors) / total_actual
            if total_actual > 0
            else np.nan
        )
    }


# ============================================================
# 8. EVALUATE STATISTICAL MODELS
# ============================================================

evaluation_results = []
prediction_results = []
failed_models = []

evaluation_periods = [
    ("Validation", train, validation),
    ("Test", train_validation, test)
]

forecast_functions = {
    "Fixed Origin": fixed_origin_forecast,
    "Walk Forward": walk_forward_forecast
}

print("\nRUNNING STATISTICAL FORECASTS")
print("-" * 70)

for period_name, history, actual_future in evaluation_periods:

    for model_name in MODEL_NAMES:

        for strategy, forecast_function in forecast_functions.items():

            print(
                f"Running: {period_name} | "
                f"{model_name} | {strategy}",
                flush=True
            )

            try:

                if strategy == "Fixed Origin":

                    predictions = forecast_function(
                        history,
                        actual_future.index,
                        model_name
                    )

                else:

                    predictions = forecast_function(
                        history,
                        actual_future,
                        model_name
                    )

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

                prediction_results.append(
                    forecast_df
                )

                print(
                    f"Completed | "
                    f"WAPE: {metrics['wape_pct']:.2f}%",
                    flush=True
                )

            except Exception as error:

                failed_models.append({
                    "model": model_name,
                    "dataset": period_name,
                    "strategy": strategy,
                    "error": str(error)
                })

                print(
                    f"FAILED: {error}",
                    flush=True
                )


# ============================================================
# 9. SAVE MODEL DIAGNOSTICS
# ============================================================

pd.DataFrame(
    fit_diagnostics
).to_csv(
    REPORTS_DIR / "statistical_fit_diagnostics.csv",
    index=False
)

pd.DataFrame(
    failed_models,
    columns=["model", "dataset", "strategy", "error"]
).to_csv(
    REPORTS_DIR / "statistical_failed_models.csv",
    index=False
)

if not evaluation_results:

    raise RuntimeError(
        "No statistical models completed successfully. "
        "Review the diagnostic reports."
    )


# ============================================================
# 10. MODEL PERFORMANCE RANKING
# ============================================================

results = pd.DataFrame(
    evaluation_results
)

predictions = pd.concat(
    prediction_results,
    ignore_index=True
)

for metric in ["wape_pct", "mae", "rmse"]:

    rank_name = (
        "wape_rank"
        if metric == "wape_pct"
        else f"{metric}_rank"
    )

    results[rank_name] = (
        results.groupby(
            ["dataset", "strategy"]
        )[metric]
        .rank(method="dense", ascending=True)
    )

results = results.sort_values([
    "dataset",
    "strategy",
    "wape_pct",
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
# 11. SELECT MODELS USING VALIDATION RESULTS
# ============================================================

validation_results = results.loc[
    results["dataset"] == "Validation"
]

best_models = (
    validation_results
    .sort_values(["wape_pct", "rmse"])
    .groupby("strategy", sort=False)
    .head(1)
)

selected_results = []

for _, row in best_models.iterrows():

    model_name = row["model"]
    strategy = row["strategy"]

    test_result = results.loc[
        (results["dataset"] == "Test")
        & (results["strategy"] == strategy)
        & (results["model"] == model_name)
    ]

    record = {
        "strategy": strategy,
        "selected_model": model_name,
        "validation_wape_pct": row["wape_pct"],
        "test_wape_pct": np.nan,
        "test_mae": np.nan,
        "test_rmse": np.nan,
        "test_bias_pct": np.nan,
        "test_status": "Failed or unavailable"
    }

    if not test_result.empty:

        test_row = test_result.iloc[0]

        record.update({
            "test_wape_pct": test_row["wape_pct"],
            "test_mae": test_row["mae"],
            "test_rmse": test_row["rmse"],
            "test_bias_pct": test_row["bias_pct"],
            "test_status": "Completed"
        })

    selected_results.append(record)

selected_models = pd.DataFrame(
    selected_results,
    columns=[
        "strategy",
        "selected_model",
        "validation_wape_pct",
        "test_wape_pct",
        "test_mae",
        "test_rmse",
        "test_bias_pct",
        "test_status"
    ]
)

print("\nSELECTED STATISTICAL MODELS")
print("-" * 70)

print(
    selected_models.round(3).to_string(index=False)
)


# ============================================================
# 12. COMPARE BASELINE AND STATISTICAL MODELS
# ============================================================

baseline_results = pd.read_csv(
    REPORTS_DIR / "baseline_model_metrics.csv"
)

baseline_results["model_family"] = "Baseline"

results["model_family"] = "Statistical"

combined_results = pd.concat(
    [baseline_results, results],
    ignore_index=True
)

combined_results["overall_wape_rank"] = (
    combined_results.groupby(
        ["dataset", "strategy"]
    )["wape_pct"]
    .rank(method="dense", ascending=True)
)

combined_results = combined_results.sort_values([
    "dataset",
    "strategy",
    "wape_pct",
    "rmse"
])

print("\nTOP FIVE MODELS BY VALIDATION WAPE")
print("-" * 70)

for strategy in ["Fixed Origin", "Walk Forward"]:

    subset = combined_results.loc[
        (combined_results["dataset"] == "Validation")
        & (combined_results["strategy"] == strategy)
    ].head(5)

    print(f"\n{strategy}")

    print(
        subset[[
            "model",
            "model_family",
            "mae",
            "rmse",
            "wape_pct",
            "bias_pct"
        ]]
        .round(3)
        .to_string(index=False)
    )


# ============================================================
# 13. STRUCTURAL CHANGE PERFORMANCE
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
    structural_results,
    columns=[
        "model",
        "strategy",
        "structural_period",
        "observations",
        "actual_total",
        "forecast_total",
        "mae",
        "rmse",
        "wape_pct",
        "mape_pct",
        "bias_units",
        "bias_pct"
    ]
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
# 14. SAVE FORECASTING RESULTS
# ============================================================

results.to_csv(
    REPORTS_DIR / "statistical_model_metrics.csv",
    index=False
)

predictions.to_csv(
    PROCESSED_DIR / "statistical_forecast_predictions.csv",
    index=False
)

selected_models.to_csv(
    REPORTS_DIR / "selected_statistical_models.csv",
    index=False
)

combined_results.to_csv(
    REPORTS_DIR / "baseline_statistical_comparison.csv",
    index=False
)

structural_results.to_csv(
    REPORTS_DIR / "statistical_structural_performance.csv",
    index=False
)


# ============================================================
# 15. MODEL COMPARISON VISUALIZATIONS
# ============================================================

for dataset_name in ["Validation", "Test"]:

    for strategy in ["Fixed Origin", "Walk Forward"]:

        subset = combined_results.loc[
            (combined_results["dataset"] == dataset_name)
            & (combined_results["strategy"] == strategy)
        ].sort_values("wape_pct")

        if subset.empty:
            continue

        fig, ax = plt.subplots(figsize=(13, 8))

        colors = [
            "tab:blue" if family == "Baseline"
            else "tab:green"
            for family in subset["model_family"]
        ]

        ax.barh(
            subset["model"],
            subset["wape_pct"],
            color=colors
        )

        ax.invert_yaxis()

        ax.set_title(
            f"Baseline vs Statistical Models - "
            f"{dataset_name} | {strategy}"
        )

        ax.set_xlabel("WAPE (%) - Lower is better")

        ax.grid(axis="x", alpha=0.2)

        fig.tight_layout()

        strategy_name = strategy.lower().replace(" ", "_")

        fig.savefig(
            REPORTS_DIR /
            f"14_model_comparison_{dataset_name.lower()}_"
            f"{strategy_name}.png",
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)


# ============================================================
# 16. ACTUAL VS STATISTICAL FORECAST
# ============================================================

for _, row in selected_models.iterrows():

    strategy = row["strategy"]
    model_name = row["selected_model"]

    subset = test_predictions.loc[
        (test_predictions["strategy"] == strategy)
        & (test_predictions["model"] == model_name)
    ].sort_values("demand_date")

    if subset.empty:
        continue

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
        label=f"Forecast: {model_name}",
        linewidth=1.8
    )

    ax.axvline(
        POST_TRANSITION_DATE,
        linestyle=":",
        color="gray",
        label="Post-transition period"
    )

    ax.set_title(
        f"Statistical Demand Forecast - {strategy}"
    )

    ax.set_xlabel("Date")

    ax.set_ylabel("Non-canceled ordered units")

    ax.legend()

    ax.grid(alpha=0.2)

    fig.tight_layout()

    strategy_name = strategy.lower().replace(" ", "_")

    fig.savefig(
        REPORTS_DIR /
        f"15_statistical_{strategy_name}_forecast.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 17. COMPLETION SUMMARY
# ============================================================

print("\nEXECUTION SUMMARY")
print("-" * 70)

print(f"Statistical configurations: {len(MODEL_NAMES)}")

print(f"Successful evaluations: {len(results)}")

print(f"Failed evaluations: {len(failed_models)}")

print(f"Total prediction records: {len(predictions):,}")

print("\nGENERATED REPORTS")
print("-" * 70)

for filename in [
    "statistical_model_metrics.csv",
    "selected_statistical_models.csv",
    "baseline_statistical_comparison.csv",
    "statistical_structural_performance.csv",
    "statistical_fit_diagnostics.csv",
    "statistical_failed_models.csv"
]:

    print(f"reports/{filename}")

print(
    "data/processed/statistical_forecast_predictions.csv"
)

print("\n" + "=" * 70)
print("STATISTICAL DEMAND FORECASTING COMPLETED")
print("=" * 70)
