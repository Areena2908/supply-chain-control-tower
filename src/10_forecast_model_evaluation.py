
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Final Forecast Model Evaluation
# ============================================================

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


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

STRATEGIES = ["Fixed Origin", "Walk Forward"]

# Illustrative operational monitoring thresholds.
# These are not validated business service targets.

WAPE_WARNING = 15
WAPE_CRITICAL = 25
BIAS_WARNING = 10
BIAS_CRITICAL = 20

print("=" * 70)
print("FINAL FORECAST MODEL EVALUATION")
print("=" * 70)


# ============================================================
# 2. LOAD HISTORICAL DEMAND
# ============================================================

daily = pd.read_csv(
    PROCESSED_DIR / "daily_demand.csv",
    parse_dates=["demand_date"],
    index_col="demand_date"
).sort_index()

demand = daily["demand_units"].astype(float).asfreq("D")

if not np.isfinite(demand.to_numpy()).all():
    raise ValueError("Invalid historical demand values.")

if (demand < 0).any():
    raise ValueError("Negative historical demand.")

expected_dates = {
    "Validation": demand.loc[
        (demand.index > TRAIN_END)
        & (demand.index <= VALIDATION_END)
    ].index,

    "Test": demand.loc[
        demand.index > VALIDATION_END
    ].index
}


# ============================================================
# 3. LOAD MODEL PREDICTIONS
# ============================================================

prediction_files = {
    "Baseline": "baseline_forecast_predictions.csv",
    "Statistical": "statistical_forecast_predictions.csv",
    "Machine Learning": "xgboost_forecast_predictions.csv"
}

prediction_frames = []

for family, filename in prediction_files.items():

    frame = pd.read_csv(
        PROCESSED_DIR / filename,
        parse_dates=["demand_date"]
    )

    frame["model_family"] = family

    prediction_frames.append(frame)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

prediction_keys = [
    "model_family",
    "model",
    "dataset",
    "strategy",
    "demand_date"
]

if predictions.duplicated(prediction_keys).any():

    raise ValueError(
        "Duplicate forecast predictions detected."
    )

print("\nPREDICTION DATA SUMMARY")
print("-" * 70)

print(f"Prediction records: {len(predictions):,}")

print(
    f"Unique forecasting models: "
    f"{predictions['model'].nunique()}"
)

print(
    predictions.groupby("model_family")
    .size()
    .to_string()
)


# ============================================================
# 4. VALIDATE FORECAST COVERAGE
# ============================================================

group_columns = [
    "model_family",
    "model",
    "dataset",
    "strategy"
]

validation_checks = []

for keys, group in predictions.groupby(group_columns):

    family, model, dataset, strategy = keys

    group = group.sort_values("demand_date")

    dates = pd.DatetimeIndex(
        group["demand_date"]
    )

    expected = expected_dates[dataset]

    complete_coverage = dates.equals(expected)

    expected_actuals = demand.reindex(dates).to_numpy()

    actuals_match = np.allclose(
        group["actual_demand"].to_numpy(),
        expected_actuals,
        atol=1e-8,
        rtol=0
    )

    valid_predictions = np.isfinite(
        group["predicted_demand"].to_numpy()
    ).all()

    nonnegative_predictions = (
        group["predicted_demand"] >= 0
    ).all()

    passed = (
        complete_coverage
        and actuals_match
        and valid_predictions
        and nonnegative_predictions
    )

    validation_checks.append({
        "model_family": family,
        "model": model,
        "dataset": dataset,
        "strategy": strategy,
        "expected_observations": len(expected),
        "actual_observations": len(group),
        "complete_coverage": complete_coverage,
        "actuals_match": actuals_match,
        "valid_predictions": valid_predictions,
        "nonnegative_predictions": nonnegative_predictions,
        "passed": passed
    })

validation_checks = pd.DataFrame(
    validation_checks
)

validation_checks.to_csv(
    REPORTS_DIR / "forecast_data_quality_checks.csv",
    index=False
)

print("\nFORECAST DATA QUALITY")
print("-" * 70)

print(
    f"Passed checks: "
    f"{validation_checks['passed'].sum()}"
)

print(
    f"Failed checks: "
    f"{(~validation_checks['passed']).sum()}"
)

if not validation_checks["passed"].all():

    raise ValueError(
        "Forecast data quality checks failed. "
        "Review forecast_data_quality_checks.csv."
    )


# ============================================================
# 5. RECALCULATE ACCURACY METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(predicted, dtype=float)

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


metric_records = []

for keys, group in predictions.groupby(group_columns):

    family, model, dataset, strategy = keys

    metrics = calculate_metrics(
        group["actual_demand"],
        group["predicted_demand"]
    )

    metric_records.append({
        "model_family": family,
        "model": model,
        "dataset": dataset,
        "strategy": strategy,
        **metrics
    })

metrics = pd.DataFrame(metric_records)


# ============================================================
# 6. RECONCILE PREVIOUSLY REPORTED METRICS
# ============================================================

previous_metrics = pd.read_csv(
    REPORTS_DIR / "all_forecasting_model_comparison.csv"
)

reconciliation = metrics.merge(
    previous_metrics[
        group_columns + ["mae", "rmse", "wape_pct", "bias_pct"]
    ],
    on=group_columns,
    how="outer",
    suffixes=("_recalculated", "_reported"),
    indicator=True,
    validate="one_to_one"
)

reconciliation["passed"] = (
    reconciliation["_merge"] == "both"
)

for metric in ["mae", "rmse", "wape_pct", "bias_pct"]:

    reconciliation[f"{metric}_difference"] = (
        reconciliation[f"{metric}_recalculated"]
        - reconciliation[f"{metric}_reported"]
    )

    reconciliation["passed"] &= np.isclose(
        reconciliation[f"{metric}_recalculated"],
        reconciliation[f"{metric}_reported"],
        atol=1e-6,
        rtol=0,
        equal_nan=True
    )

reconciliation.to_csv(
    REPORTS_DIR / "forecast_metric_reconciliation.csv",
    index=False
)

if not reconciliation["passed"].all():

    raise ValueError(
        "Forecast metrics do not reconcile."
    )

print("\nMETRIC RECONCILIATION")
print("-" * 70)

print("All reported metrics successfully reconciled.")


# ============================================================
# 7. OVERALL MODEL RANKING
# ============================================================

for metric in ["mae", "rmse", "wape_pct"]:

    rank_name = (
        "wape_rank"
        if metric == "wape_pct"
        else f"{metric}_rank"
    )

    metrics[rank_name] = (
        metrics.groupby(
            ["dataset", "strategy"]
        )[metric]
        .rank(method="dense", ascending=True)
    )

metrics = metrics.sort_values([
    "dataset",
    "strategy",
    "wape_pct",
    "rmse",
    "model"
])

print("\nFINAL VALIDATION LEADERBOARD")
print("-" * 70)

validation_metrics = metrics.loc[
    metrics["dataset"] == "Validation"
].copy()

for strategy in STRATEGIES:

    print(f"\n{strategy}")

    leaderboard = validation_metrics.loc[
        validation_metrics["strategy"] == strategy
    ]

    print(
        leaderboard[[
            "model",
            "model_family",
            "mae",
            "rmse",
            "wape_pct",
            "bias_pct",
            "wape_rank"
        ]]
        .round(3)
        .to_string(index=False)
    )


# ============================================================
# 8. CHAMPION AND FALLBACK MODEL SELECTION
# ============================================================

selected_records = []

for strategy in STRATEGIES:

    candidates = validation_metrics.loc[
        validation_metrics["strategy"] == strategy
    ].sort_values([
        "wape_pct",
        "rmse",
        "model"
    ])

    champion = candidates.iloc[0]

    fallback = candidates.loc[
        candidates["model_family"] == "Baseline"
    ].iloc[0]

    for role, selected in [
        ("Champion", champion),
        ("Baseline Fallback", fallback)
    ]:

        test_result = metrics.loc[
            (metrics["dataset"] == "Test")
            & (metrics["strategy"] == strategy)
            & (metrics["model"] == selected["model"])
            & (
                metrics["model_family"]
                == selected["model_family"]
            )
        ]

        record = {
            "strategy": strategy,
            "role": role,
            "model": selected["model"],
            "model_family": selected["model_family"],
            "validation_wape_pct": selected["wape_pct"],
            "validation_mae": selected["mae"],
            "validation_rmse": selected["rmse"],
            "test_wape_pct": np.nan,
            "test_mae": np.nan,
            "test_rmse": np.nan,
            "test_bias_pct": np.nan,
            "test_status": "Unavailable"
        }

        if not test_result.empty:

            row = test_result.iloc[0]

            record.update({
                "test_wape_pct": row["wape_pct"],
                "test_mae": row["mae"],
                "test_rmse": row["rmse"],
                "test_bias_pct": row["bias_pct"],
                "test_status": "Completed"
            })

        selected_records.append(record)

selected_models = pd.DataFrame(
    selected_records
)

print("\nCHAMPION AND FALLBACK MODELS")
print("-" * 70)

print(
    selected_models.round(3).to_string(index=False)
)


# ============================================================
# 9. MODEL IMPROVEMENT OVER BASELINE
# ============================================================

improvement_records = []

for strategy in STRATEGIES:

    champion = selected_models.loc[
        (selected_models["strategy"] == strategy)
        & (selected_models["role"] == "Champion")
    ].iloc[0]

    fallback = selected_models.loc[
        (selected_models["strategy"] == strategy)
        & (selected_models["role"] == "Baseline Fallback")
    ].iloc[0]

    for dataset in ["Validation", "Test"]:

        column = (
            "validation_wape_pct"
            if dataset == "Validation"
            else "test_wape_pct"
        )

        champion_wape = champion[column]

        baseline_wape = fallback[column]

        improvement = (
            100 * (baseline_wape - champion_wape)
            / baseline_wape
            if baseline_wape > 0
            else np.nan
        )

        improvement_records.append({
            "strategy": strategy,
            "dataset": dataset,
            "champion_model": champion["model"],
            "baseline_model": fallback["model"],
            "champion_wape_pct": champion_wape,
            "baseline_wape_pct": baseline_wape,
            "relative_error_reduction_pct": improvement
        })

improvement = pd.DataFrame(
    improvement_records
)

print("\nCHAMPION MODEL IMPROVEMENT")
print("-" * 70)

print(
    improvement.round(3).to_string(index=False)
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

structural_records = []

for keys, group in test_predictions.groupby([
    "model_family",
    "model",
    "strategy",
    "structural_period"
]):

    family, model, strategy, period = keys

    structural_records.append({
        "model_family": family,
        "model": model,
        "strategy": strategy,
        "structural_period": period,
        **calculate_metrics(
            group["actual_demand"],
            group["predicted_demand"]
        )
    })

structural_metrics = pd.DataFrame(
    structural_records
)

print("\nSTRUCTURAL CHANGE PERFORMANCE - CHAMPIONS")
print("-" * 70)

champions = selected_models.loc[
    selected_models["role"] == "Champion"
]

champion_structural = structural_metrics.merge(
    champions[[
        "model_family",
        "model",
        "strategy"
    ]],
    on=["model_family", "model", "strategy"],
    how="inner"
)

print(
    champion_structural[[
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
# 11. FORECAST MONITORING
# ============================================================

def monitoring_status(wape, bias):

    if not np.isfinite(wape) or not np.isfinite(bias):

        return "Insufficient Data"

    if wape >= WAPE_CRITICAL or abs(bias) >= BIAS_CRITICAL:

        return "Critical"

    if wape >= WAPE_WARNING or abs(bias) >= BIAS_WARNING:

        return "Warning"

    return "Normal"


monitoring_frames = []

for _, champion in champions.iterrows():

    subset = test_predictions.loc[
        (test_predictions["model"] == champion["model"])
        & (
            test_predictions["strategy"]
            == champion["strategy"]
        )
        & (
            test_predictions["model_family"]
            == champion["model_family"]
        )
    ].sort_values("demand_date").copy()

    if subset.empty:
        continue

    subset["forecast_error"] = (
        subset["predicted_demand"]
        - subset["actual_demand"]
    )

    subset["absolute_error"] = (
        subset["forecast_error"].abs()
    )

    for window in [7, 28]:

        rolling_actual = (
            subset["actual_demand"]
            .rolling(window, min_periods=window)
            .sum()
            .replace(0, np.nan)
        )

        subset[f"rolling_wape_{window}"] = (
            100
            * subset["absolute_error"]
            .rolling(window, min_periods=window)
            .sum()
            / rolling_actual
        )

        subset[f"rolling_bias_{window}"] = (
            100
            * subset["forecast_error"]
            .rolling(window, min_periods=window)
            .sum()
            / rolling_actual
        )

    subset["monitoring_status"] = [

        monitoring_status(wape, bias)

        for wape, bias in zip(
            subset["rolling_wape_7"],
            subset["rolling_bias_7"]
        )
    ]

    monitoring_frames.append(subset)

monitoring = pd.concat(
    monitoring_frames,
    ignore_index=True
)

monitoring_summary = (
    monitoring.groupby([
        "model",
        "strategy",
        "monitoring_status"
    ])
    .size()
    .reset_index(name="days")
)

print("\nFORECAST MONITORING SUMMARY")
print("-" * 70)

print(
    monitoring_summary.to_string(index=False)
)


# ============================================================
# 12. MONTHLY FORECAST PERFORMANCE
# ============================================================

monthly_records = []

monitoring["month"] = (
    monitoring["demand_date"]
    .dt.to_period("M")
    .astype(str)
)

for keys, group in monitoring.groupby([
    "model",
    "strategy",
    "month"
]):

    model, strategy, month = keys

    monthly_records.append({
        "model": model,
        "strategy": strategy,
        "month": month,
        **calculate_metrics(
            group["actual_demand"],
            group["predicted_demand"]
        )
    })

monthly_performance = pd.DataFrame(
    monthly_records
)

print("\nMONTHLY CHAMPION PERFORMANCE")
print("-" * 70)

print(
    monthly_performance[[
        "model",
        "strategy",
        "month",
        "actual_total",
        "forecast_total",
        "wape_pct",
        "bias_pct"
    ]]
    .round(3)
    .to_string(index=False)
)


# ============================================================
# 13. MODEL REGISTRY
# ============================================================

model_registry = {
    "project": "Supply Chain Operations Control Tower",

    "target": "Daily non-canceled ordered units",

    "historical_data_end": str(
        demand.index.max().date()
    ),

    "training_end": str(TRAIN_END.date()),

    "validation_end": str(VALIDATION_END.date()),

    "selection_metric": "WAPE",

    "selection_dataset": "Validation",

    "model_selection": {},

    "monitoring_thresholds": {
        "wape_warning_pct": WAPE_WARNING,
        "wape_critical_pct": WAPE_CRITICAL,
        "absolute_bias_warning_pct": BIAS_WARNING,
        "absolute_bias_critical_pct": BIAS_CRITICAL,
        "rolling_window_days": 7,
        "threshold_status": "Illustrative"
    },

    "limitations": [
        "Historical dataset ends in January 2018.",
        "Structural demand change occurred in October 2017.",
        "Test period is a retrospective stress test.",
        "Walk-forward assumes prior finalized demand is available.",
        "Model selection uses validation results only.",
        "Fixed-origin forecasts showed substantial test-period error.",
        "Operational deployment requires additional validation."
    ]
}

for strategy in STRATEGIES:

    champion = selected_models.loc[
        (selected_models["strategy"] == strategy)
        & (selected_models["role"] == "Champion")
    ].iloc[0]

    fallback = selected_models.loc[
        (selected_models["strategy"] == strategy)
        & (selected_models["role"] == "Baseline Fallback")
    ].iloc[0]

    model_registry["model_selection"][strategy] = {
        "champion": champion["model"],
        "champion_family": champion["model_family"],
        "fallback": fallback["model"],
        "validation_wape_pct": float(
            champion["validation_wape_pct"]
        ),
        "test_wape_pct": (
            float(champion["test_wape_pct"])
            if pd.notna(champion["test_wape_pct"])
            else None
        )
    }

with open(
    MODELS_DIR / "forecast_model_registry.json",
    "w"
) as file:

    json.dump(
        model_registry,
        file,
        indent=4,
        allow_nan=False
    )


# ============================================================
# 14. SAVE FINAL EVALUATION REPORTS
# ============================================================

metrics.to_csv(
    REPORTS_DIR / "final_forecast_model_metrics.csv",
    index=False
)

selected_models.to_csv(
    REPORTS_DIR / "forecast_champion_models.csv",
    index=False
)

improvement.to_csv(
    REPORTS_DIR / "champion_baseline_improvement.csv",
    index=False
)

structural_metrics.to_csv(
    REPORTS_DIR / "final_structural_performance.csv",
    index=False
)

monitoring_summary.to_csv(
    REPORTS_DIR / "forecast_monitoring_summary.csv",
    index=False
)

monthly_performance.to_csv(
    REPORTS_DIR / "monthly_forecast_performance.csv",
    index=False
)

monitoring.to_csv(
    PROCESSED_DIR / "forecast_monitoring.csv",
    index=False
)

predictions.to_csv(
    PROCESSED_DIR / "all_forecast_predictions.csv",
    index=False
)


# ============================================================
# 15. CHAMPION FORECAST VISUALIZATIONS
# ============================================================

for strategy in STRATEGIES:

    subset = monitoring.loc[
        monitoring["strategy"] == strategy
    ].sort_values("demand_date")

    if subset.empty:
        continue

    strategy_name = strategy.lower().replace(" ", "_")

    model_name = subset["model"].iloc[0]

    fig, ax = plt.subplots(figsize=(15, 6))

    ax.plot(
        subset["demand_date"],
        subset["actual_demand"],
        label="Actual demand"
    )

    ax.plot(
        subset["demand_date"],
        subset["predicted_demand"],
        linestyle="--",
        label=f"Forecast: {model_name}"
    )

    ax.axvline(
        POST_TRANSITION_DATE,
        linestyle=":",
        label="Post-transition period"
    )

    ax.set_title(
        f"Champion Forecast - {strategy}"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Non-canceled ordered units")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        REPORTS_DIR /
        f"19_champion_forecast_{strategy_name}.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 16. ROLLING FORECAST ERROR VISUALIZATION
# ============================================================

for strategy in STRATEGIES:

    subset = monitoring.loc[
        monitoring["strategy"] == strategy
    ].sort_values("demand_date")

    if subset.empty:
        continue

    strategy_name = strategy.lower().replace(" ", "_")

    fig, ax = plt.subplots(figsize=(15, 6))

    ax.plot(
        subset["demand_date"],
        subset["rolling_wape_7"],
        label="7-day rolling WAPE"
    )

    ax.plot(
        subset["demand_date"],
        subset["rolling_wape_28"],
        label="28-day rolling WAPE"
    )

    ax.axhline(
        WAPE_WARNING,
        linestyle="--",
        color="orange",
        label="Illustrative warning threshold"
    )

    ax.axhline(
        WAPE_CRITICAL,
        linestyle="--",
        color="red",
        label="Illustrative critical threshold"
    )

    ax.set_title(
        f"Forecast Error Monitoring - {strategy}"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Rolling WAPE (%)")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        REPORTS_DIR /
        f"20_forecast_monitoring_{strategy_name}.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 17. MONTHLY FORECAST BIAS VISUALIZATION
# ============================================================

monthly_bias = monthly_performance.pivot(
    index="month",
    columns="strategy",
    values="bias_pct"
)

ax = monthly_bias.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.axhline(
    0,
    linestyle="--",
    color="black"
)

ax.set_title("Monthly Champion Forecast Bias")

ax.set_xlabel("Month")

ax.set_ylabel("Forecast Bias (%)")

ax.tick_params(axis="x", rotation=0)

ax.grid(axis="y", alpha=0.2)

fig = ax.get_figure()

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "21_monthly_forecast_bias.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 18. DOCUMENT FAILED EVALUATIONS
# ============================================================

failed_models = pd.read_csv(
    REPORTS_DIR / "statistical_failed_models.csv"
)

print("\nDOCUMENTED FAILED EVALUATIONS")
print("-" * 70)

print(
    failed_models.to_string(index=False)
)


# ============================================================
# 19. COMPLETION SUMMARY
# ============================================================

print("\nFINAL EXECUTION SUMMARY")
print("-" * 70)

print(
    f"Forecasting models: "
    f"{metrics['model'].nunique()}"
)

print(
    f"Successful evaluations: {len(metrics)}"
)

print(
    f"Documented failed evaluations: "
    f"{len(failed_models)}"
)

print(
    f"Prediction records: {len(predictions):,}"
)

print(
    f"Champion models: "
    f"{len(champions)}"
)

print(
    f"Monitoring records: {len(monitoring):,}"
)

print("\nMODEL REGISTRY CREATED")

print("models/forecast_model_registry.json")

print("\n" + "=" * 70)
print("FINAL FORECAST MODEL EVALUATION COMPLETED")
print("=" * 70)
