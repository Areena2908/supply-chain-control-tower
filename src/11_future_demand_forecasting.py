
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Future Demand Forecasting
# ============================================================

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import SimpleExpSmoothing


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

FORECAST_HORIZONS = [7, 14, 30]

MAX_HORIZON = max(FORECAST_HORIZONS)

POST_TRANSITION_DATE = pd.Timestamp("2017-11-01")

BACKTEST_HORIZONS = [7, 14, 30]

MIN_RECENT_HISTORY = 28

print("=" * 70)
print("FUTURE DEMAND FORECASTING")
print("=" * 70)


# ============================================================
# 2. LOAD HISTORICAL DEMAND
# ============================================================

daily = pd.read_csv(
    PROCESSED_DIR / "daily_demand.csv",
    parse_dates=["demand_date"],
    index_col="demand_date"
).sort_index()

if not daily.index.is_unique:

    raise ValueError("Duplicate historical demand dates.")

demand = daily["demand_units"].astype(float).asfreq("D")

if not np.isfinite(demand.to_numpy()).all():

    raise ValueError("Missing or invalid historical demand.")

if (demand < 0).any():

    raise ValueError("Negative historical demand detected.")

recent_demand = demand.loc[POST_TRANSITION_DATE:]

if len(recent_demand) < MIN_RECENT_HISTORY:

    raise ValueError("Insufficient post-transition history.")

last_date = demand.index.max()

future_dates = pd.date_range(
    start=last_date + pd.Timedelta(days=1),
    periods=MAX_HORIZON,
    freq="D"
)

print("\nHISTORICAL DATA SUMMARY")
print("-" * 70)

print(f"Historical start: {demand.index.min().date()}")
print(f"Historical end: {last_date.date()}")
print(f"Historical observations: {len(demand):,}")
print(f"Historical demand units: {demand.sum():,.0f}")

print(f"Recent observations: {len(recent_demand)}")
print(f"Recent average daily demand: {recent_demand.mean():.2f}")

print(f"Forecast start: {future_dates.min().date()}")
print(f"Forecast end: {future_dates.max().date()}")


# ============================================================
# 3. LOAD MODEL REGISTRY
# ============================================================

with open(
    MODELS_DIR / "forecast_model_registry.json",
    "r"
) as file:

    registry = json.load(file)

print("\nPREVIOUSLY SELECTED MODELS")
print("-" * 70)

for strategy, details in registry["model_selection"].items():

    print(f"\nStrategy: {strategy}")
    print(f"Champion: {details['champion']}")
    print(f"Fallback: {details['fallback']}")


# ============================================================
# 4. MODEL CONFIGURATIONS
# ============================================================

MODEL_CONFIGS = [

    {
        "model": "ARIMA Full History",
        "family": "Statistical",
        "algorithm": "ARIMA",
        "history": "Full History"
    },

    {
        "model": "ARIMA Recent History",
        "family": "Statistical",
        "algorithm": "ARIMA",
        "history": "Recent History"
    },

    {
        "model": "SES Full History",
        "family": "Statistical",
        "algorithm": "SES",
        "history": "Full History"
    },

    {
        "model": "SES Recent History",
        "family": "Statistical",
        "algorithm": "SES",
        "history": "Recent History"
    },

    {
        "model": "Moving Average 14",
        "family": "Baseline",
        "algorithm": "Moving Average",
        "history": "Latest Window",
        "window": 14
    },

    {
        "model": "Moving Average 28",
        "family": "Baseline",
        "algorithm": "Moving Average",
        "history": "Latest Window",
        "window": 28
    }
]

fit_diagnostics = []
failed_evaluations = []


# ============================================================
# 5. MODEL TRAINING HISTORY
# ============================================================

def get_training_history(history, config):

    if config["history"] == "Recent History":

        selected_history = history.loc[
            POST_TRANSITION_DATE:
        ]

    elif config["history"] == "Latest Window":

        selected_history = history.tail(
            config["window"]
        )

    else:

        selected_history = history

    required = (
        config["window"]
        if config["algorithm"] == "Moving Average"
        else MIN_RECENT_HISTORY
    )

    if len(selected_history) < required:

        raise ValueError(
            f"Insufficient history for {config['model']}"
        )

    return selected_history.asfreq("D")


# ============================================================
# 6. FORECAST GENERATION FUNCTION
# ============================================================

def generate_forecast(history, config, horizon):

    selected_history = get_training_history(
        history,
        config
    )

    dates = pd.date_range(
        start=history.index.max() + pd.Timedelta(days=1),
        periods=horizon,
        freq="D"
    )

    result = pd.DataFrame({
        "forecast_date": dates,
        "forecast_day": np.arange(1, horizon + 1)
    })

    fitted_model = None

    converged = True

    with warnings.catch_warnings(record=True) as captured:

        warnings.simplefilter("always")

        # ----------------------------------------------------
        # ARIMA (1,1,1)
        # ----------------------------------------------------

        if config["algorithm"] == "ARIMA":

            model = SARIMAX(
                selected_history,
                order=(1, 1, 1),
                trend="n",
                enforce_stationarity=True,
                enforce_invertibility=True
            )

            fitted_model = model.fit(
                disp=False,
                maxiter=200
            )

            converged = bool(
                fitted_model.mle_retvals.get(
                    "converged",
                    False
                )
            )

            if not converged:

                fit_diagnostics.append({
                    "model": config["model"],
                    "history_end": str(history.index.max().date()),
                    "training_observations": len(selected_history),
                    "converged": False,
                    "warnings": " | ".join(
                        str(w.message) for w in captured
                    )
                })

                raise RuntimeError(
                    f"{config['model']} failed to converge."
                )

            forecast = fitted_model.get_forecast(
                steps=horizon
            )

            result["predicted_demand"] = np.asarray(
                forecast.predicted_mean
            )

            interval_80 = np.asarray(
                forecast.conf_int(alpha=0.20)
            )

            interval_95 = np.asarray(
                forecast.conf_int(alpha=0.05)
            )

            result["lower_80"] = interval_80[:, 0]
            result["upper_80"] = interval_80[:, 1]

            result["lower_95"] = interval_95[:, 0]
            result["upper_95"] = interval_95[:, 1]

            result["interval_method"] = (
                "Model-based ARIMA prediction interval"
            )

        # ----------------------------------------------------
        # SIMPLE EXPONENTIAL SMOOTHING
        # ----------------------------------------------------

        elif config["algorithm"] == "SES":

            model = SimpleExpSmoothing(
                selected_history,
                initialization_method="estimated"
            )

            fitted_model = model.fit(
                optimized=True
            )

            optimizer_result = getattr(
                fitted_model,
                "mle_retvals",
                None
            )

            if optimizer_result is not None:

                converged = bool(
                    optimizer_result.get("success", True)
                )

            if not converged:

                fit_diagnostics.append({
                    "model": config["model"],
                    "history_end": str(history.index.max().date()),
                    "training_observations": len(selected_history),
                    "converged": False,
                    "warnings": " | ".join(
                        str(w.message) for w in captured
                    )
                })

                raise RuntimeError(
                    f"{config['model']} failed to converge."
                )

            result["predicted_demand"] = np.asarray(
                fitted_model.forecast(horizon)
            )

            result["lower_80"] = np.nan
            result["upper_80"] = np.nan

            result["lower_95"] = np.nan
            result["upper_95"] = np.nan

            result["interval_method"] = "Not estimated"

        # ----------------------------------------------------
        # MOVING AVERAGE
        # ----------------------------------------------------

        elif config["algorithm"] == "Moving Average":

            available_history = selected_history.tolist()

            predictions = []

            window = config["window"]

            for step in range(horizon):

                prediction = np.mean(
                    available_history[-window:]
                )

                prediction = max(0.0, prediction)

                predictions.append(prediction)

                available_history.append(prediction)

            result["predicted_demand"] = predictions

            result["lower_80"] = np.nan
            result["upper_80"] = np.nan

            result["lower_95"] = np.nan
            result["upper_95"] = np.nan

            result["interval_method"] = "Not estimated"

        else:

            raise ValueError("Unknown forecasting algorithm.")

    if not np.isfinite(
        result["predicted_demand"].to_numpy()
    ).all():

        raise ValueError("Invalid forecast predictions.")

    result["predicted_demand"] = (
        result["predicted_demand"].clip(lower=0)
    )

    for column in [
        "lower_80",
        "upper_80",
        "lower_95",
        "upper_95"
    ]:

        result[column] = result[column].clip(lower=0)

    result["model"] = config["model"]
    result["model_family"] = config["family"]
    result["training_history"] = config["history"]

    result["forecast_origin"] = history.index.max()

    result["training_start"] = selected_history.index.min()
    result["training_end"] = selected_history.index.max()

    result["training_observations"] = len(
        selected_history
    )

    fit_diagnostics.append({
        "model": config["model"],
        "history_end": str(history.index.max().date()),
        "training_observations": len(selected_history),
        "converged": converged,
        "warnings": " | ".join(
            str(w.message) for w in captured
        )
    })

    return result, fitted_model


# ============================================================
# 7. ACCURACY METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):

        raise ValueError("Forecast length mismatch.")

    errors = predicted - actual

    absolute_errors = np.abs(errors)

    denominator = np.sum(np.abs(actual))

    return {
        "observations": len(actual),

        "actual_total": np.sum(actual),

        "forecast_total": np.sum(predicted),

        "mae": np.mean(absolute_errors),

        "rmse": np.sqrt(
            np.mean(errors ** 2)
        ),

        "wape_pct": (
            100 * np.sum(absolute_errors) / denominator
            if denominator > 0
            else np.nan
        ),

        "bias_pct": (
            100 * np.sum(errors) / denominator
            if denominator > 0
            else np.nan
        )
    }


# ============================================================
# 8. RECENT-REGIME MULTI-HORIZON BACKTESTING
# ============================================================

# Evaluate multi-day fixed-origin forecasts separately
# from the earlier one-day walk-forward evaluation.
#
# Only use information available at each forecast origin.

backtest_predictions = []

first_origin = (
    POST_TRANSITION_DATE
    + pd.Timedelta(days=MIN_RECENT_HISTORY - 1)
)

print("\nRECENT-REGIME MULTI-HORIZON BACKTESTING")
print("-" * 70)

for horizon in BACKTEST_HORIZONS:

    final_origin = (
        last_date - pd.Timedelta(days=horizon)
    )

    origins = pd.date_range(
        start=first_origin,
        end=final_origin,
        freq="7D"
    )

    print(
        f"\nHorizon: {horizon} days | "
        f"Forecast origins: {len(origins)}"
    )

    for origin in origins:

        history = demand.loc[:origin]

        actual = demand.loc[
            origin + pd.Timedelta(days=1):
            origin + pd.Timedelta(days=horizon)
        ]

        if len(actual) != horizon:

            raise ValueError(
                "Incomplete backtest evaluation window."
            )

        for config in MODEL_CONFIGS:

            try:

                forecast, _ = generate_forecast(
                    history,
                    config,
                    horizon
                )

                forecast["actual_demand"] = actual.to_numpy()

                forecast["horizon_days"] = horizon

                forecast["forecast_error"] = (
                    forecast["predicted_demand"]
                    - forecast["actual_demand"]
                )

                forecast["absolute_error"] = (
                    forecast["forecast_error"].abs()
                )

                backtest_predictions.append(forecast)

            except Exception as error:

                failed_evaluations.append({
                    "stage": "Backtest",
                    "model": config["model"],
                    "forecast_origin": str(origin.date()),
                    "horizon_days": horizon,
                    "error": str(error)
                })

if not backtest_predictions:

    raise RuntimeError("All backtest evaluations failed.")

backtest_predictions = pd.concat(
    backtest_predictions,
    ignore_index=True
)


# ============================================================
# 9. BACKTEST PERFORMANCE SUMMARY
# ============================================================

backtest_records = []

for keys, group in backtest_predictions.groupby([
    "model",
    "model_family",
    "training_history",
    "horizon_days"
]):

    model, family, history_type, horizon = keys

    metrics = calculate_metrics(
        group["actual_demand"],
        group["predicted_demand"]
    )

    expected_origins = len(
        pd.date_range(
            start=first_origin,
            end=last_date - pd.Timedelta(days=int(horizon)),
            freq="7D"
        )
    )

    successful_origins = group["forecast_origin"].nunique()

    complete_coverage = (
        successful_origins == expected_origins
        and len(group) == expected_origins * horizon
    )

    interval_80_available = (
        group["lower_80"].notna()
        & group["upper_80"].notna()
    )

    interval_95_available = (
        group["lower_95"].notna()
        & group["upper_95"].notna()
    )

    coverage_80 = np.nan
    coverage_95 = np.nan

    if interval_80_available.any():

        subset = group.loc[interval_80_available]

        coverage_80 = 100 * (
            (subset["actual_demand"] >= subset["lower_80"])
            & (subset["actual_demand"] <= subset["upper_80"])
        ).mean()

    if interval_95_available.any():

        subset = group.loc[interval_95_available]

        coverage_95 = 100 * (
            (subset["actual_demand"] >= subset["lower_95"])
            & (subset["actual_demand"] <= subset["upper_95"])
        ).mean()

    backtest_records.append({
        "model": model,
        "model_family": family,
        "training_history": history_type,
        "horizon_days": horizon,
        "expected_origins": expected_origins,
        "successful_origins": successful_origins,
        "complete_coverage": complete_coverage,
        "interval_80_coverage_pct": coverage_80,
        "interval_95_coverage_pct": coverage_95,
        **metrics
    })

backtest_metrics = pd.DataFrame(backtest_records)

backtest_metrics = backtest_metrics.sort_values([
    "horizon_days",
    "wape_pct",
    "rmse",
    "model"
])

print("\nMULTI-HORIZON BACKTEST PERFORMANCE")
print("-" * 70)

print(
    backtest_metrics[[
        "model",
        "horizon_days",
        "successful_origins",
        "complete_coverage",
        "mae",
        "rmse",
        "wape_pct",
        "bias_pct"
    ]]
    .round(3)
    .to_string(index=False)
)


# ============================================================
# 10. SELECT HORIZON-SPECIFIC PLANNING MODELS
# ============================================================

# Selection is exploratory because the recent regime
# was already examined during earlier analysis.
#
# Do not describe these results as independent test accuracy.

eligible_models = backtest_metrics.loc[
    backtest_metrics["complete_coverage"]
    & backtest_metrics["wape_pct"].notna()
].copy()

selected_models = (
    eligible_models
    .sort_values([
        "horizon_days",
        "wape_pct",
        "rmse",
        "model"
    ])
    .groupby("horizon_days", sort=False)
    .head(1)
)

print("\nSELECTED PLANNING MODELS")
print("-" * 70)

print(
    selected_models[[
        "horizon_days",
        "model",
        "wape_pct",
        "mae",
        "bias_pct"
    ]]
    .round(3)
    .to_string(index=False)
)


# ============================================================
# 11. GENERATE FUTURE FORECASTS
# ============================================================

future_forecasts = []

exported_models = {}

print("\nGENERATING FUTURE FORECASTS")
print("-" * 70)

for config in MODEL_CONFIGS:

    print(f"Forecasting: {config['model']}")

    try:

        forecast, fitted_model = generate_forecast(
            demand,
            config,
            MAX_HORIZON
        )

        future_forecasts.append(forecast)

        model_filename = (
            config["model"]
            .lower()
            .replace(" ", "_")
        )

        if fitted_model is not None:

            output_path = (
                MODELS_DIR /
                f"future_{model_filename}.pkl"
            )

            fitted_model.save(str(output_path))

            exported_models[config["model"]] = str(
                output_path.relative_to(BASE_DIR)
            )

        else:

            output_path = (
                MODELS_DIR /
                f"future_{model_filename}.json"
            )

            with open(output_path, "w") as file:

                json.dump({
                    "model": config["model"],
                    "window": config["window"],
                    "history_end": str(last_date.date()),
                    "latest_history": (
                        demand.tail(config["window"]).tolist()
                    )
                }, file, indent=4)

            exported_models[config["model"]] = str(
                output_path.relative_to(BASE_DIR)
            )

    except Exception as error:

        failed_evaluations.append({
            "stage": "Future Forecast",
            "model": config["model"],
            "forecast_origin": str(last_date.date()),
            "horizon_days": MAX_HORIZON,
            "error": str(error)
        })

if not future_forecasts:

    raise RuntimeError("All future forecasts failed.")

future_forecasts = pd.concat(
    future_forecasts,
    ignore_index=True
)

future_forecasts = future_forecasts.sort_values([
    "model",
    "forecast_date"
])

future_forecasts["cumulative_predicted_demand"] = (
    future_forecasts.groupby("model")["predicted_demand"]
    .cumsum()
)


# ============================================================
# 12. PLANNING HORIZON SUMMARY
# ============================================================

horizon_records = []

for model, group in future_forecasts.groupby("model"):

    group = group.sort_values("forecast_date")

    for horizon in FORECAST_HORIZONS:

        subset = group.head(horizon)

        horizon_records.append({
            "model": model,
            "model_family": subset["model_family"].iloc[0],
            "training_history": subset["training_history"].iloc[0],
            "horizon_days": horizon,
            "forecast_start": subset["forecast_date"].min(),
            "forecast_end": subset["forecast_date"].max(),
            "forecast_total_units": subset["predicted_demand"].sum(),
            "average_daily_units": subset["predicted_demand"].mean(),
            "minimum_daily_forecast": subset["predicted_demand"].min(),
            "maximum_daily_forecast": subset["predicted_demand"].max()
        })

horizon_summary = pd.DataFrame(horizon_records)

print("\nFUTURE DEMAND SUMMARY")
print("-" * 70)

print(
    horizon_summary[[
        "model",
        "horizon_days",
        "forecast_total_units",
        "average_daily_units"
    ]]
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 13. RECOMMENDED PLANNING FORECASTS
# ============================================================

recommended_records = []

for horizon in FORECAST_HORIZONS:

    candidates = eligible_models.loc[
        eligible_models["horizon_days"] == horizon
    ].sort_values([
        "wape_pct",
        "rmse",
        "model"
    ])

    available_models = set(
        future_forecasts["model"]
    )

    candidates = candidates.loc[
        candidates["model"].isin(available_models)
    ]

    if candidates.empty:

        raise RuntimeError(
            f"No eligible planning model for {horizon} days."
        )

    winner = candidates.iloc[0]

    forecast_summary = horizon_summary.loc[
        (horizon_summary["model"] == winner["model"])
        & (horizon_summary["horizon_days"] == horizon)
    ].iloc[0]

    recommended_records.append({
        **forecast_summary.to_dict(),

        "backtest_wape_pct": winner["wape_pct"],

        "backtest_mae": winner["mae"],

        "backtest_bias_pct": winner["bias_pct"],

        "selection_method": (
            "Exploratory recent-regime multi-horizon backtest"
        ),

        "deployment_status": "Demonstration Only"
    })

recommended = pd.DataFrame(recommended_records)

print("\nRECOMMENDED DEMAND PLANNING FORECAST")
print("-" * 70)

print(
    recommended[[
        "horizon_days",
        "model",
        "forecast_total_units",
        "average_daily_units",
        "backtest_wape_pct"
    ]]
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 14. WEEKLY DEMAND FORECAST
# ============================================================

# Seven-day planning buckets start from the first
# forecast date rather than calendar-week boundaries.

future_forecasts["planning_week"] = (
    (future_forecasts["forecast_day"] - 1) // 7 + 1
)

weekly_forecast = (
    future_forecasts.groupby([
        "model",
        "planning_week"
    ])
    .agg(
        forecast_start=("forecast_date", "min"),
        forecast_end=("forecast_date", "max"),
        forecast_days=("forecast_day", "count"),
        forecast_units=("predicted_demand", "sum"),
        average_daily_units=("predicted_demand", "mean")
    )
    .reset_index()
)

weekly_forecast["is_complete_week"] = (
    weekly_forecast["forecast_days"] == 7
)

print("\nWEEKLY PLANNING FORECAST")
print("-" * 70)

print(
    weekly_forecast.round(2).to_string(index=False)
)


# ============================================================
# 15. DEMAND LEVEL COMPARISON
# ============================================================

recent_7 = demand.tail(7).mean()
recent_14 = demand.tail(14).mean()
recent_28 = demand.tail(28).mean()

demand_comparison = pd.DataFrame([
    {
        "period": "Full Historical Average",
        "average_daily_units": demand.mean()
    },
    {
        "period": "Post-transition Average",
        "average_daily_units": recent_demand.mean()
    },
    {
        "period": "Latest 7 Days",
        "average_daily_units": recent_7
    },
    {
        "period": "Latest 14 Days",
        "average_daily_units": recent_14
    },
    {
        "period": "Latest 28 Days",
        "average_daily_units": recent_28
    }
])

print("\nDEMAND LEVEL COMPARISON")
print("-" * 70)

print(
    demand_comparison.round(2).to_string(index=False)
)


# ============================================================
# 16. FUTURE FORECAST VISUALIZATION
# ============================================================

fig, ax = plt.subplots(figsize=(15, 7))

ax.plot(
    recent_demand.index,
    recent_demand.values,
    label="Historical actual demand",
    color="black",
    linewidth=1.5
)

for model, group in future_forecasts.groupby("model"):

    ax.plot(
        group["forecast_date"],
        group["predicted_demand"],
        linestyle="--",
        label=model
    )

ax.axvline(
    last_date,
    color="gray",
    linestyle=":",
    label="Forecast origin"
)

ax.set_title(
    "30-Day Future Demand Forecast - Model Comparison"
)

ax.set_xlabel("Date")
ax.set_ylabel("Non-canceled ordered units")

ax.legend(fontsize=8)

ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "22_future_demand_model_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 17. SELECTED 30-DAY FORECAST VISUALIZATION
# ============================================================

selected_30 = recommended.loc[
    recommended["horizon_days"] == 30
].iloc[0]["model"]

selected_forecast = future_forecasts.loc[
    future_forecasts["model"] == selected_30
].sort_values("forecast_date")

fig, ax = plt.subplots(figsize=(15, 7))

ax.plot(
    recent_demand.index,
    recent_demand.values,
    color="black",
    label="Historical actual demand"
)

ax.plot(
    selected_forecast["forecast_date"],
    selected_forecast["predicted_demand"],
    linestyle="--",
    color="tab:blue",
    linewidth=2,
    label=f"Forecast: {selected_30}"
)

if selected_forecast["lower_95"].notna().all():

    ax.fill_between(
        selected_forecast["forecast_date"],
        selected_forecast["lower_95"],
        selected_forecast["upper_95"],
        color="tab:blue",
        alpha=0.12,
        label="95% prediction interval"
    )

if selected_forecast["lower_80"].notna().all():

    ax.fill_between(
        selected_forecast["forecast_date"],
        selected_forecast["lower_80"],
        selected_forecast["upper_80"],
        color="tab:blue",
        alpha=0.20,
        label="80% prediction interval"
    )

ax.axvline(
    last_date,
    linestyle=":",
    color="gray"
)

ax.set_title(
    "Selected 30-Day Demand Planning Forecast"
)

ax.set_xlabel("Date")
ax.set_ylabel("Non-canceled ordered units")

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "23_selected_future_demand_forecast.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 18. CUMULATIVE DEMAND VISUALIZATION
# ============================================================

fig, ax = plt.subplots(figsize=(13, 6))

for model, group in future_forecasts.groupby("model"):

    ax.plot(
        group["forecast_date"],
        group["cumulative_predicted_demand"],
        label=model
    )

ax.set_title("Cumulative 30-Day Forecast Demand")

ax.set_xlabel("Forecast date")

ax.set_ylabel("Cumulative predicted units")

ax.legend(fontsize=8)

ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "24_cumulative_future_demand.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 19. BACKTEST PERFORMANCE VISUALIZATION
# ============================================================

for horizon in FORECAST_HORIZONS:

    subset = backtest_metrics.loc[
        (backtest_metrics["horizon_days"] == horizon)
        & backtest_metrics["complete_coverage"]
    ].sort_values("wape_pct")

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(
        subset["model"],
        subset["wape_pct"]
    )

    ax.invert_yaxis()

    ax.set_title(
        f"{horizon}-Day Recent-Regime Backtest"
    )

    ax.set_xlabel("WAPE (%) - Lower is better")

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        REPORTS_DIR /
        f"25_backtest_{horizon}_day_comparison.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 20. SAVE FORECAST OUTPUTS
# ============================================================

future_forecasts.to_csv(
    PROCESSED_DIR / "future_demand_forecasts.csv",
    index=False
)

backtest_predictions.to_csv(
    PROCESSED_DIR / "future_forecast_backtest_predictions.csv",
    index=False
)

backtest_metrics.to_csv(
    REPORTS_DIR / "future_forecast_backtest_metrics.csv",
    index=False
)

horizon_summary.to_csv(
    REPORTS_DIR / "future_forecast_horizon_summary.csv",
    index=False
)

recommended.to_csv(
    REPORTS_DIR / "recommended_demand_forecast.csv",
    index=False
)

weekly_forecast.to_csv(
    REPORTS_DIR / "weekly_future_demand_forecast.csv",
    index=False
)

demand_comparison.to_csv(
    REPORTS_DIR / "historical_demand_level_comparison.csv",
    index=False
)

pd.DataFrame(fit_diagnostics).to_csv(
    REPORTS_DIR / "future_forecast_fit_diagnostics.csv",
    index=False
)

pd.DataFrame(
    failed_evaluations,
    columns=[
        "stage",
        "model",
        "forecast_origin",
        "horizon_days",
        "error"
    ]
).to_csv(
    REPORTS_DIR / "future_forecast_failed_evaluations.csv",
    index=False
)


# ============================================================
# 21. FUTURE FORECAST METADATA
# ============================================================

metadata = {
    "project": "Supply Chain Operations Control Tower",

    "target": "Daily non-canceled ordered units",

    "historical_data_end": str(last_date.date()),

    "forecast_start": str(future_dates.min().date()),

    "forecast_end": str(future_dates.max().date()),

    "forecast_horizons": FORECAST_HORIZONS,

    "recent_history_start": str(
        POST_TRANSITION_DATE.date()
    ),

    "selection_method": (
        "Exploratory recent-regime multi-horizon backtest"
    ),

    "selected_models": {},

    "exported_models": exported_models,

    "limitations": [
        "Forecasts are historical demonstrations, not current predictions.",
        "Recent-regime backtests are exploratory, not independent holdouts.",
        "Backtest forecast windows may overlap.",
        "Prediction intervals are model-based and not guaranteed.",
        "Daily prediction intervals must not be summed into horizon intervals.",
        "SES and moving-average prediction intervals were not estimated.",
        "Forecasts represent ordered units, not confirmed fulfilled demand.",
        "Inventory levels, lead times and service targets are unavailable.",
        "Different horizon-specific models may produce inconsistent totals.",
        "Only load pickle model files from trusted sources."
    ]
}

for _, row in recommended.iterrows():

    metadata["selected_models"][
        str(int(row["horizon_days"]))
    ] = {
        "model": row["model"],
        "forecast_total_units": float(
            row["forecast_total_units"]
        ),
        "average_daily_units": float(
            row["average_daily_units"]
        ),
        "backtest_wape_pct": float(
            row["backtest_wape_pct"]
        )
    }

with open(
    MODELS_DIR / "future_forecast_metadata.json",
    "w"
) as file:

    json.dump(
        metadata,
        file,
        indent=4,
        allow_nan=False
    )


# ============================================================
# 22. EXECUTION SUMMARY
# ============================================================

print("\nFINAL EXECUTION SUMMARY")
print("-" * 70)

print(f"Historical observations: {len(demand):,}")

print(
    f"Recent-regime observations: "
    f"{len(recent_demand)}"
)

print(f"Model configurations: {len(MODEL_CONFIGS)}")

print(
    f"Successful future models: "
    f"{future_forecasts['model'].nunique()}"
)

print(
    f"Backtest prediction records: "
    f"{len(backtest_predictions):,}"
)

print(
    f"Future forecast records: "
    f"{len(future_forecasts):,}"
)

print(
    f"Failed evaluations: "
    f"{len(failed_evaluations)}"
)

print(
    f"Selected planning horizons: "
    f"{len(recommended)}"
)

print("\nGENERATED REPORTS")
print("-" * 70)

for filename in [
    "future_forecast_backtest_metrics.csv",
    "future_forecast_horizon_summary.csv",
    "recommended_demand_forecast.csv",
    "weekly_future_demand_forecast.csv",
    "historical_demand_level_comparison.csv",
    "future_forecast_fit_diagnostics.csv",
    "future_forecast_failed_evaluations.csv"
]:

    print(f"reports/{filename}")

print("data/processed/future_demand_forecasts.csv")

print(
    "data/processed/"
    "future_forecast_backtest_predictions.csv"
)

print("models/future_forecast_metadata.json")

print("\n" + "=" * 70)
print("FUTURE DEMAND FORECASTING COMPLETED")
print("=" * 70)
