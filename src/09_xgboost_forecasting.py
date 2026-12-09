
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# XGBoost Demand Forecasting
# ============================================================

from pathlib import Path
from itertools import product
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from xgboost import XGBRegressor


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

RANDOM_STATE = 42
REFIT_INTERVAL = 7

LAGS = [1, 7, 14, 28, 56]
WINDOWS = [7, 14, 28, 56]

MIN_HISTORY = max(LAGS + WINDOWS)

print("=" * 70)
print("XGBOOST DEMAND FORECASTING")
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
    raise ValueError("Missing or invalid demand values.")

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
# 3. FEATURE ENGINEERING
# ============================================================

def create_features(history, forecast_date):

    history = np.asarray(history, dtype=float)

    if len(history) < MIN_HISTORY:
        raise ValueError("Insufficient historical observations.")

    forecast_date = pd.Timestamp(forecast_date)

    features = {}

    # Historical demand lag features

    for lag in LAGS:

        features[f"demand_lag_{lag}"] = history[-lag]

    # Rolling demand statistics

    for window in WINDOWS:

        recent = history[-window:]

        features[f"rolling_mean_{window}"] = np.mean(recent)

        features[f"rolling_std_{window}"] = np.std(
            recent,
            ddof=1
        )

        features[f"rolling_min_{window}"] = np.min(recent)

        features[f"rolling_max_{window}"] = np.max(recent)

    # Calendar features

    features["day_of_week"] = forecast_date.dayofweek

    features["day_of_month"] = forecast_date.day

    features["day_of_year"] = forecast_date.dayofyear

    features["month"] = forecast_date.month

    features["quarter"] = forecast_date.quarter

    features["week_of_year"] = int(
        forecast_date.isocalendar().week
    )

    features["is_weekend"] = int(
        forecast_date.dayofweek >= 5
    )

    features["is_month_start"] = int(
        forecast_date.is_month_start
    )

    features["is_month_end"] = int(
        forecast_date.is_month_end
    )

    # Cyclical calendar features

    features["day_of_week_sin"] = np.sin(
        2 * np.pi * forecast_date.dayofweek / 7
    )

    features["day_of_week_cos"] = np.cos(
        2 * np.pi * forecast_date.dayofweek / 7
    )

    features["month_sin"] = np.sin(
        2 * np.pi * (forecast_date.month - 1) / 12
    )

    features["month_cos"] = np.cos(
        2 * np.pi * (forecast_date.month - 1) / 12
    )

    # Recent demand momentum

    features["demand_momentum_7_28"] = (
        np.mean(history[-7:])
        - np.mean(history[-28:])
    )

    features["demand_momentum_14_56"] = (
        np.mean(history[-14:])
        - np.mean(history[-56:])
    )

    features["demand_ratio_7_28"] = (
        np.mean(history[-7:])
        / max(np.mean(history[-28:]), 1e-8)
    )

    features["demand_change_1_7"] = (
        history[-1] - history[-7]
    )

    return features


# ============================================================
# 4. CREATE SUPERVISED LEARNING DATASET
# ============================================================

def create_training_dataset(series):

    feature_rows = []
    targets = []
    dates = []

    values = series.to_numpy()

    for position in range(MIN_HISTORY, len(series)):

        forecast_date = series.index[position]

        # Only observations before the target date
        # are used to construct features.

        historical_values = values[:position]

        features = create_features(
            historical_values,
            forecast_date
        )

        feature_rows.append(features)

        targets.append(values[position])

        dates.append(forecast_date)

    X = pd.DataFrame(
        feature_rows,
        index=pd.DatetimeIndex(dates)
    )

    y = pd.Series(
        targets,
        index=X.index,
        name="demand_units"
    )

    return X, y


X_train, y_train = create_training_dataset(train)

FEATURE_NAMES = X_train.columns.tolist()

print("\nFEATURE ENGINEERING SUMMARY")
print("-" * 70)

print(f"Training observations: {len(X_train):,}")
print(f"Total features: {len(FEATURE_NAMES)}")

print("\nFEATURES")

for feature in FEATURE_NAMES:

    print(f"- {feature}")

X_train.to_csv(
    PROCESSED_DIR / "xgboost_training_features.csv",
    index_label="demand_date"
)


# ============================================================
# 5. MODEL CONFIGURATION
# ============================================================

def build_model(params):

    return XGBRegressor(
        objective="reg:squarederror",
        eval_metric="mae",
        random_state=RANDOM_STATE,
        n_jobs=2,
        tree_method="hist",
        verbosity=0,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        **params
    )


def fit_model(history, params):

    X, y = create_training_dataset(history)

    model = build_model(params)

    model.fit(X, y)

    return model


def predict_next(model, history, forecast_date):

    features = create_features(
        history,
        forecast_date
    )

    X = pd.DataFrame(
        [features],
        columns=FEATURE_NAMES
    )

    prediction = float(
        model.predict(X)[0]
    )

    if not np.isfinite(prediction):

        raise ValueError("Invalid XGBoost prediction.")

    return max(0.0, prediction)


# ============================================================
# 6. FIXED-ORIGIN FORECASTING
# ============================================================

def fixed_origin_forecast(
    history,
    forecast_dates,
    params
):

    model = fit_model(
        history,
        params
    )

    available_history = history.tolist()

    predictions = []

    for forecast_date in forecast_dates:

        prediction = predict_next(
            model,
            available_history,
            forecast_date
        )

        predictions.append(prediction)

        # Recursive forecasting uses earlier predictions,
        # not future actual demand.

        available_history.append(prediction)

    return pd.Series(
        predictions,
        index=forecast_dates,
        name="prediction"
    )


# ============================================================
# 7. WALK-FORWARD FORECASTING
# ============================================================

def walk_forward_forecast(
    history,
    actual_future,
    params
):

    available_history = history.copy()

    predictions = []

    model = None

    for step, (forecast_date, actual_value) in enumerate(
        actual_future.items()
    ):

        if model is None or step % REFIT_INTERVAL == 0:

            model = fit_model(
                available_history,
                params
            )

        prediction = predict_next(
            model,
            available_history.to_numpy(),
            forecast_date
        )

        predictions.append(prediction)

        # Actual demand is added only after prediction.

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
# 8. FORECAST ACCURACY METRICS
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
# 9. HYPERPARAMETER SEARCH
# ============================================================

parameter_grid = {
    "n_estimators": [100, 200],
    "max_depth": [2, 3, 5],
    "learning_rate": [0.03, 0.1]
}

parameter_combinations = [

    dict(zip(parameter_grid.keys(), values))

    for values in product(
        *parameter_grid.values()
    )
]

print("\nHYPERPARAMETER TUNING")
print("-" * 70)

print(
    f"Parameter combinations: "
    f"{len(parameter_combinations)}"
)

tuning_results = []

forecast_functions = {
    "Fixed Origin": fixed_origin_forecast,
    "Walk Forward": walk_forward_forecast
}

for config_id, params in enumerate(
    parameter_combinations,
    start=1
):

    print(
        f"\nConfiguration {config_id}/"
        f"{len(parameter_combinations)}: {params}",
        flush=True
    )

    for strategy, forecast_function in forecast_functions.items():

        if strategy == "Fixed Origin":

            predictions = forecast_function(
                train,
                validation.index,
                params
            )

        else:

            predictions = forecast_function(
                train,
                validation,
                params
            )

        metrics = calculate_metrics(
            validation,
            predictions
        )

        tuning_results.append({
            "configuration_id": config_id,
            "strategy": strategy,
            **params,
            **metrics
        })

        print(
            f"{strategy} | "
            f"WAPE: {metrics['wape_pct']:.3f}%",
            flush=True
        )


tuning_results = pd.DataFrame(tuning_results)

tuning_results = tuning_results.sort_values([
    "strategy",
    "wape_pct",
    "rmse"
])

tuning_results.to_csv(
    REPORTS_DIR / "xgboost_hyperparameter_tuning.csv",
    index=False
)


# ============================================================
# 10. SELECT BEST HYPERPARAMETERS
# ============================================================

best_configurations = (
    tuning_results
    .groupby("strategy", sort=False)
    .head(1)
)

best_parameters = {}

print("\nBEST XGBOOST CONFIGURATIONS")
print("-" * 70)

for _, row in best_configurations.iterrows():

    strategy = row["strategy"]

    params = {
        "n_estimators": int(row["n_estimators"]),
        "max_depth": int(row["max_depth"]),
        "learning_rate": float(row["learning_rate"])
    }

    best_parameters[strategy] = params

    print(f"\nStrategy: {strategy}")

    print(f"Parameters: {params}")

    print(
        f"Validation WAPE: {row['wape_pct']:.3f}%"
    )

with open(
    MODELS_DIR / "xgboost_best_parameters.json",
    "w"
) as file:

    json.dump(
        best_parameters,
        file,
        indent=4
    )


# ============================================================
# 11. FINAL MODEL EVALUATION
# ============================================================

evaluation_results = []
prediction_results = []

evaluation_periods = [
    ("Validation", train, validation),
    ("Test", train_validation, test)
]

print("\nFINAL XGBOOST EVALUATION")
print("-" * 70)

for dataset_name, history, actual_future in evaluation_periods:

    for strategy, forecast_function in forecast_functions.items():

        params = best_parameters[strategy]

        print(
            f"Running: {dataset_name} | {strategy}",
            flush=True
        )

        if strategy == "Fixed Origin":

            predictions = forecast_function(
                history,
                actual_future.index,
                params
            )

        else:

            predictions = forecast_function(
                history,
                actual_future,
                params
            )

        metrics = calculate_metrics(
            actual_future,
            predictions
        )

        evaluation_results.append({
            "model": "XGBoost",
            "model_family": "Machine Learning",
            "dataset": dataset_name,
            "strategy": strategy,
            **metrics
        })

        forecast_df = pd.DataFrame({
            "demand_date": actual_future.index,
            "model": "XGBoost",
            "dataset": dataset_name,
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


results = pd.DataFrame(evaluation_results)

predictions = pd.concat(
    prediction_results,
    ignore_index=True
)

print("\nXGBOOST MODEL PERFORMANCE")
print("-" * 70)

print(
    results[[
        "dataset",
        "strategy",
        "mae",
        "rmse",
        "wape_pct",
        "mape_pct",
        "bias_pct"
    ]]
    .round(3)
    .to_string(index=False)
)


# ============================================================
# 12. STRUCTURAL CHANGE PERFORMANCE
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
    "strategy",
    "structural_period"
]):

    strategy, period_name = keys

    metrics = calculate_metrics(
        group["actual_demand"],
        group["predicted_demand"]
    )

    structural_results.append({
        "model": "XGBoost",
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
        "strategy",
        "structural_period",
        "mae",
        "rmse",
        "wape_pct",
        "bias_pct"
    ]]
    .round(3)
    .to_string(index=False)
)


# ============================================================
# 13. FEATURE IMPORTANCE ANALYSIS
# ============================================================

importance_results = []

for strategy, params in best_parameters.items():

    # Fit on training and validation only.
    # Test observations are excluded.

    model = fit_model(
        train_validation,
        params
    )

    importance = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "importance": model.feature_importances_,
        "strategy": strategy
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    )

    importance_results.append(importance)

    strategy_name = strategy.lower().replace(" ", "_")

    model.save_model(
        str(
            MODELS_DIR /
            f"xgboost_pretest_{strategy_name}.json"
        )
    )

    print(f"\nTOP FEATURES - {strategy}")
    print("-" * 70)

    print(
        importance.head(10)
        .round(4)
        .to_string(index=False)
    )

    top_features = importance.head(15).sort_values(
        "importance"
    )

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.barh(
        top_features["feature"],
        top_features["importance"]
    )

    ax.set_title(
        f"XGBoost Feature Importance - {strategy}"
    )

    ax.set_xlabel("Feature importance")

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        REPORTS_DIR /
        f"16_xgboost_feature_importance_{strategy_name}.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


feature_importance = pd.concat(
    importance_results,
    ignore_index=True
)

feature_importance.to_csv(
    REPORTS_DIR / "xgboost_feature_importance.csv",
    index=False
)

with open(
    MODELS_DIR / "xgboost_feature_names.json",
    "w"
) as file:

    json.dump(
        FEATURE_NAMES,
        file,
        indent=4
    )


# ============================================================
# 14. COMPARE ALL MODEL FAMILIES
# ============================================================

previous_results = pd.read_csv(
    REPORTS_DIR / "baseline_statistical_comparison.csv"
)

combined_results = pd.concat(
    [previous_results, results],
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

print("\nTOP FIVE MODELS - VALIDATION PERFORMANCE")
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
# 15. XGBOOST VS BEST BASELINE
# ============================================================

improvement_results = []

for strategy in ["Fixed Origin", "Walk Forward"]:

    baseline_validation = combined_results.loc[
        (combined_results["dataset"] == "Validation")
        & (combined_results["strategy"] == strategy)
        & (combined_results["model_family"] == "Baseline")
    ].sort_values(["wape_pct", "rmse"])

    best_baseline = baseline_validation.iloc[0]["model"]

    for dataset_name in ["Validation", "Test"]:

        baseline_row = combined_results.loc[
            (combined_results["dataset"] == dataset_name)
            & (combined_results["strategy"] == strategy)
            & (combined_results["model"] == best_baseline)
        ].iloc[0]

        xgboost_row = results.loc[
            (results["dataset"] == dataset_name)
            & (results["strategy"] == strategy)
        ].iloc[0]

        baseline_wape = baseline_row["wape_pct"]

        xgboost_wape = xgboost_row["wape_pct"]

        improvement = (
            100 * (baseline_wape - xgboost_wape)
            / baseline_wape
            if baseline_wape > 0
            else np.nan
        )

        improvement_results.append({
            "dataset": dataset_name,
            "strategy": strategy,
            "baseline_model": best_baseline,
            "baseline_wape_pct": baseline_wape,
            "xgboost_wape_pct": xgboost_wape,
            "relative_error_reduction_pct": improvement
        })

improvement_results = pd.DataFrame(
    improvement_results
)

print("\nXGBOOST VS VALIDATION-SELECTED BASELINE")
print("-" * 70)

print(
    improvement_results.round(3).to_string(index=False)
)


# ============================================================
# 16. ACTUAL VS FORECAST VISUALIZATIONS
# ============================================================

for strategy in ["Fixed Origin", "Walk Forward"]:

    subset = test_predictions.loc[
        test_predictions["strategy"] == strategy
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
        label="XGBoost forecast",
        linewidth=1.8
    )

    ax.axvline(
        POST_TRANSITION_DATE,
        linestyle=":",
        label="Post-transition period"
    )

    ax.set_title(
        f"XGBoost Demand Forecast - {strategy}"
    )

    ax.set_xlabel("Date")

    ax.set_ylabel("Non-canceled ordered units")

    ax.legend()

    ax.grid(alpha=0.2)

    fig.tight_layout()

    strategy_name = strategy.lower().replace(" ", "_")

    fig.savefig(
        REPORTS_DIR /
        f"17_xgboost_{strategy_name}_forecast.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 17. MODEL FAMILY COMPARISON CHARTS
# ============================================================

for dataset_name in ["Validation", "Test"]:

    for strategy in ["Fixed Origin", "Walk Forward"]:

        subset = combined_results.loc[
            (combined_results["dataset"] == dataset_name)
            & (combined_results["strategy"] == strategy)
        ].sort_values("wape_pct")

        fig, ax = plt.subplots(figsize=(13, 9))

        color_map = {
            "Baseline": "tab:blue",
            "Statistical": "tab:green",
            "Machine Learning": "tab:orange"
        }

        colors = [
            color_map.get(family, "gray")
            for family in subset["model_family"]
        ]

        ax.barh(
            subset["model"],
            subset["wape_pct"],
            color=colors
        )

        ax.invert_yaxis()

        ax.set_title(
            f"All Forecasting Models - "
            f"{dataset_name} | {strategy}"
        )

        ax.set_xlabel("WAPE (%) - Lower is better")

        ax.grid(axis="x", alpha=0.2)

        fig.tight_layout()

        strategy_name = strategy.lower().replace(" ", "_")

        fig.savefig(
            REPORTS_DIR /
            f"18_all_models_{dataset_name.lower()}_"
            f"{strategy_name}.png",
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)


# ============================================================
# 18. SAVE MODEL RESULTS
# ============================================================

results.to_csv(
    REPORTS_DIR / "xgboost_model_metrics.csv",
    index=False
)

predictions.to_csv(
    PROCESSED_DIR / "xgboost_forecast_predictions.csv",
    index=False
)

structural_results.to_csv(
    REPORTS_DIR / "xgboost_structural_performance.csv",
    index=False
)

combined_results.to_csv(
    REPORTS_DIR / "all_forecasting_model_comparison.csv",
    index=False
)

improvement_results.to_csv(
    REPORTS_DIR / "xgboost_baseline_improvement.csv",
    index=False
)


# ============================================================
# 19. COMPLETION SUMMARY
# ============================================================

print("\nEXECUTION SUMMARY")
print("-" * 70)

print(f"Engineered features: {len(FEATURE_NAMES)}")

print(
    f"Hyperparameter configurations: "
    f"{len(parameter_combinations)}"
)

print(
    f"Hyperparameter evaluations: "
    f"{len(tuning_results)}"
)

print(
    f"XGBoost final evaluations: {len(results)}"
)

print(
    f"XGBoost prediction records: {len(predictions):,}"
)

print(
    f"Combined model evaluations: "
    f"{len(combined_results)}"
)

print("\nGENERATED REPORTS")
print("-" * 70)

for filename in [
    "xgboost_hyperparameter_tuning.csv",
    "xgboost_model_metrics.csv",
    "xgboost_feature_importance.csv",
    "xgboost_structural_performance.csv",
    "xgboost_baseline_improvement.csv",
    "all_forecasting_model_comparison.csv"
]:

    print(f"reports/{filename}")

print(
    "data/processed/xgboost_forecast_predictions.csv"
)

print("models/xgboost_best_parameters.json")
print("models/xgboost_feature_names.json")
print("models/xgboost_pretest_fixed_origin.json")
print("models/xgboost_pretest_walk_forward.json")

print("\n" + "=" * 70)
print("XGBOOST DEMAND FORECASTING COMPLETED")
print("=" * 70)
