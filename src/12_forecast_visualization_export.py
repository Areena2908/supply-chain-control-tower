
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Forecast Visualization and Model Export
# ============================================================

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAXResults
from statsmodels.tsa.holtwinters.results import HoltWintersResults


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

DASHBOARD_DATA_DIR = PROCESSED_DIR / "dashboard"

DASHBOARD_DATA_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [7, 14, 30]

print("=" * 70)
print("FORECAST VISUALIZATION AND MODEL EXPORT")
print("=" * 70)


# ============================================================
# 2. LOAD FORECASTING OUTPUTS
# ============================================================

daily = pd.read_csv(
    PROCESSED_DIR / "daily_demand.csv",
    parse_dates=["demand_date"]
).sort_values("demand_date")

metrics = pd.read_csv(
    REPORTS_DIR / "final_forecast_model_metrics.csv"
)

champions = pd.read_csv(
    REPORTS_DIR / "forecast_champion_models.csv"
)

improvement = pd.read_csv(
    REPORTS_DIR / "champion_baseline_improvement.csv"
)

structural = pd.read_csv(
    REPORTS_DIR / "final_structural_performance.csv"
)

monitoring = pd.read_csv(
    PROCESSED_DIR / "forecast_monitoring.csv",
    parse_dates=["demand_date"]
)

historical_predictions = pd.read_csv(
    PROCESSED_DIR / "all_forecast_predictions.csv",
    parse_dates=["demand_date"]
)

future = pd.read_csv(
    PROCESSED_DIR / "future_demand_forecasts.csv",
    parse_dates=[
        "forecast_date",
        "forecast_origin",
        "training_start",
        "training_end"
    ]
)

recommended = pd.read_csv(
    REPORTS_DIR / "recommended_demand_forecast.csv",
    parse_dates=["forecast_start", "forecast_end"]
)

backtest = pd.read_csv(
    REPORTS_DIR / "future_forecast_backtest_metrics.csv"
)

weekly = pd.read_csv(
    REPORTS_DIR / "weekly_future_demand_forecast.csv"
)

feature_importance = pd.read_csv(
    REPORTS_DIR / "xgboost_feature_importance.csv"
)

statistical_failures = pd.read_csv(
    REPORTS_DIR / "statistical_failed_models.csv"
)

future_failures = pd.read_csv(
    REPORTS_DIR / "future_forecast_failed_evaluations.csv"
)

with open(
    MODELS_DIR / "forecast_model_registry.json"
) as file:

    registry = json.load(file)

with open(
    MODELS_DIR / "future_forecast_metadata.json"
) as file:

    metadata = json.load(file)

print("\nINPUT DATA SUMMARY")
print("-" * 70)

print(f"Historical demand records: {len(daily):,}")
print(f"Model evaluations: {len(metrics):,}")
print(f"Historical predictions: {len(historical_predictions):,}")
print(f"Future predictions: {len(future):,}")
print(f"Planning horizons: {len(recommended)}")


# ============================================================
# 3. VALIDATE FORECAST OUTPUTS
# ============================================================

last_date = daily["demand_date"].max()

expected_dates = pd.date_range(
    start=last_date + pd.Timedelta(days=1),
    periods=30,
    freq="D"
)

quality_checks = []


def add_check(check_name, passed, details):

    quality_checks.append({
        "check": check_name,
        "passed": bool(passed),
        "details": str(details)
    })


add_check(
    "Unique historical demand dates",
    daily["demand_date"].is_unique,
    len(daily)
)

add_check(
    "Valid historical demand",
    np.isfinite(daily["demand_units"]).all()
    and (daily["demand_units"] >= 0).all(),
    "Demand must be finite and nonnegative"
)

add_check(
    "Unique future model-date combinations",
    not future.duplicated([
        "model", "forecast_date"
    ]).any(),
    len(future)
)

add_check(
    "Valid future predictions",
    np.isfinite(future["predicted_demand"]).all()
    and (future["predicted_demand"] >= 0).all(),
    "Predictions must be finite and nonnegative"
)

add_check(
    "Complete planning horizons",
    sorted(recommended["horizon_days"].tolist())
    == HORIZONS,
    recommended["horizon_days"].tolist()
)

for model, group in future.groupby("model"):

    group = group.sort_values("forecast_date")

    dates = pd.DatetimeIndex(group["forecast_date"])

    add_check(
        f"{model}: complete forecast dates",
        dates.equals(expected_dates),
        len(group)
    )

    add_check(
        f"{model}: correct forecast origin",
        (group["forecast_origin"] == last_date).all(),
        last_date.date()
    )

    for level in [80, 95]:

        lower = group[f"lower_{level}"]
        upper = group[f"upper_{level}"]

        available = lower.notna() & upper.notna()

        if available.any():

            valid = (
                available.all()
                and np.isfinite(lower).all()
                and np.isfinite(upper).all()
                and (lower >= 0).all()
                and (lower <= group["predicted_demand"]).all()
                and (upper >= group["predicted_demand"]).all()
            )

            add_check(
                f"{model}: valid {level}% intervals",
                valid,
                available.sum()
            )

for _, row in recommended.iterrows():

    horizon = int(row["horizon_days"])

    subset = future.loc[
        future["model"] == row["model"]
    ].sort_values("forecast_date").head(horizon)

    calculated_total = subset["predicted_demand"].sum()

    add_check(
        f"{horizon}-day forecast total reconciliation",
        len(subset) == horizon
        and np.isclose(
            calculated_total,
            row["forecast_total_units"],
            atol=1e-6,
            rtol=0
        ),
        calculated_total
    )

quality = pd.DataFrame(quality_checks)

quality.to_csv(
    REPORTS_DIR / "forecast_export_quality_checks.csv",
    index=False
)

print("\nFORECAST QUALITY CHECKS")
print("-" * 70)

print(quality.to_string(index=False))

if not quality["passed"].all():

    raise ValueError(
        "Forecast quality checks failed. "
        "Review forecast_export_quality_checks.csv."
    )


# ============================================================
# 4. VERIFY EXPORTED MODEL FILES
# ============================================================

reload_records = []

print("\nMODEL RELOAD VALIDATION")
print("-" * 70)

# Only load trusted model files generated locally
# by our previous forecasting script.

for model_name, relative_path in metadata[
    "exported_models"
].items():

    model_path = BASE_DIR / relative_path

    record = {
        "model": model_name,
        "file": relative_path,
        "file_exists": model_path.exists(),
        "reload_success": False,
        "prediction_match": False,
        "maximum_absolute_difference": np.nan,
        "error": ""
    }

    try:

        if not model_path.exists():

            raise FileNotFoundError(model_path)

        if model_name.startswith("ARIMA"):

            loaded = SARIMAXResults.load(
                str(model_path)
            )

            reproduced = np.asarray(
                loaded.get_forecast(
                    steps=30
                ).predicted_mean
            )

        elif model_name.startswith("SES"):

            loaded = HoltWintersResults.load(
                str(model_path)
            )

            reproduced = np.asarray(
                loaded.forecast(30)
            )

        elif model_name.startswith("Moving Average"):

            with open(model_path) as file:

                saved = json.load(file)

            history = list(saved["latest_history"])

            window = int(saved["window"])

            reproduced = []

            for step in range(30):

                prediction = max(
                    0.0,
                    float(np.mean(history[-window:]))
                )

                reproduced.append(prediction)

                history.append(prediction)

            reproduced = np.asarray(reproduced)

        else:

            raise ValueError("Unsupported model type.")

        record["reload_success"] = True

        reproduced = np.maximum(reproduced, 0)

        expected = future.loc[
            future["model"] == model_name
        ].sort_values(
            "forecast_date"
        )["predicted_demand"].to_numpy()

        if len(expected) != len(reproduced):

            raise ValueError("Prediction length mismatch.")

        difference = np.abs(reproduced - expected)

        record["maximum_absolute_difference"] = (
            float(difference.max())
        )

        record["prediction_match"] = bool(
            np.allclose(
                reproduced,
                expected,
                atol=1e-6,
                rtol=0
            )
        )

    except Exception as error:

        record["error"] = str(error)

    reload_records.append(record)

reload_validation = pd.DataFrame(
    reload_records,
    columns=[
        "model",
        "file",
        "file_exists",
        "reload_success",
        "prediction_match",
        "maximum_absolute_difference",
        "error"
    ]
)

reload_validation.to_csv(
    REPORTS_DIR / "forecast_model_reload_validation.csv",
    index=False
)

print(reload_validation.to_string(index=False))

# Confirm every recommended model has a verified export.

verified_models = set(
    reload_validation.loc[
        reload_validation["reload_success"]
        & reload_validation["prediction_match"],
        "model"
    ]
)

unverified_recommended = (
    set(recommended["model"]) - verified_models
)

if unverified_recommended:

    raise RuntimeError(
        "Recommended model exports failed validation: "
        + ", ".join(sorted(unverified_recommended))
    )


# ============================================================
# 5. PREPARE SELECTED FORECAST DATA
# ============================================================

selected_forecasts = []

for _, row in recommended.iterrows():

    horizon = int(row["horizon_days"])

    subset = future.loc[
        future["model"] == row["model"]
    ].sort_values("forecast_date").head(horizon).copy()

    subset["planning_horizon"] = horizon

    subset["backtest_wape_pct"] = row[
        "backtest_wape_pct"
    ]

    subset["deployment_status"] = "Demonstration Only"

    selected_forecasts.append(subset)

selected_forecasts = pd.concat(
    selected_forecasts,
    ignore_index=True
)

selected_forecasts.to_csv(
    DASHBOARD_DATA_DIR / "selected_demand_forecasts.csv",
    index=False
)


# ============================================================
# 6. EXECUTIVE FORECASTING KPIS
# ============================================================

kpi_records = []


def add_kpi(metric, value, unit, description):

    kpi_records.append({
        "metric": metric,
        "value": value,
        "unit": unit,
        "description": description
    })


add_kpi(
    "Historical observations",
    len(daily),
    "days",
    "Number of historical daily demand observations"
)

add_kpi(
    "Historical demand",
    daily["demand_units"].sum(),
    "units",
    "Total non-canceled ordered units"
)

add_kpi(
    "Forecasting candidates",
    metrics["model"].nunique(),
    "models",
    "Unique historical forecasting candidates"
)

add_kpi(
    "Successful historical evaluations",
    len(metrics),
    "evaluations",
    "Completed model and strategy evaluations"
)

add_kpi(
    "Failed historical evaluations",
    len(statistical_failures),
    "evaluations",
    "Documented historical statistical model failures"
)

add_kpi(
    "Verified exported models",
    len(verified_models),
    "models",
    "Models successfully reloaded and reproduced"
)

add_kpi(
    "Latest 28-day average demand",
    daily["demand_units"].tail(28).mean(),
    "units/day",
    "Recent historical demand level"
)

for _, row in champions.loc[
    champions["role"] == "Champion"
].iterrows():

    strategy = row["strategy"]

    add_kpi(
        f"{strategy} validation WAPE",
        row["validation_wape_pct"],
        "%",
        row["model"]
    )

    add_kpi(
        f"{strategy} test WAPE",
        row["test_wape_pct"],
        "%",
        row["model"]
    )

for _, row in recommended.iterrows():

    horizon = int(row["horizon_days"])

    add_kpi(
        f"{horizon}-day forecast demand",
        row["forecast_total_units"],
        "units",
        row["model"]
    )

    add_kpi(
        f"{horizon}-day backtest WAPE",
        row["backtest_wape_pct"],
        "%",
        "Exploratory recent-regime backtest"
    )

kpis = pd.DataFrame(kpi_records)

kpis.to_csv(
    DASHBOARD_DATA_DIR / "forecast_kpis.csv",
    index=False
)

print("\nEXECUTIVE FORECASTING KPIS")
print("-" * 70)

print(kpis.round(3).to_string(index=False))


# ============================================================
# 7. DASHBOARD-READY DATASETS
# ============================================================

dashboard_exports = {
    "historical_daily_demand.csv": daily,
    "forecast_model_metrics.csv": metrics,
    "forecast_champion_models.csv": champions,
    "champion_baseline_improvement.csv": improvement,
    "forecast_structural_performance.csv": structural,
    "forecast_monitoring.csv": monitoring,
    "historical_forecast_predictions.csv": historical_predictions,
    "future_demand_forecasts.csv": future,
    "recommended_demand_forecast.csv": recommended,
    "future_forecast_backtest_metrics.csv": backtest,
    "weekly_demand_forecast.csv": weekly,
    "xgboost_feature_importance.csv": feature_importance,
    "forecast_model_reload_validation.csv": reload_validation
}

for filename, frame in dashboard_exports.items():

    frame.to_csv(
        DASHBOARD_DATA_DIR / filename,
        index=False
    )


# ============================================================
# 8. EXECUTIVE DEMAND TREND VISUALIZATION
# ============================================================

monthly = daily.set_index(
    "demand_date"
)["demand_units"].resample("MS").sum()

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    monthly.index,
    monthly.values,
    color="#2563EB",
    linewidth=2,
    marker="o",
    markersize=3
)

ax.axvline(
    pd.Timestamp("2017-10-01"),
    color="#DC2626",
    linestyle="--",
    label="October 2017 structural change"
)

ax.set_title(
    "Historical Monthly Demand and Structural Change"
)

ax.set_xlabel("Month")
ax.set_ylabel("Non-canceled ordered units")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "26_executive_demand_trend.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 9. FINAL MODEL LEADERBOARD VISUALIZATION
# ============================================================

for strategy in ["Fixed Origin", "Walk Forward"]:

    subset = metrics.loc[
        (metrics["dataset"] == "Validation")
        & (metrics["strategy"] == strategy)
    ].sort_values("wape_pct")

    colors = [
        "#059669" if rank == 0 else "#64748B"
        for rank in range(len(subset))
    ]

    fig, ax = plt.subplots(figsize=(12, 9))

    ax.barh(
        subset["model"],
        subset["wape_pct"],
        color=colors
    )

    ax.invert_yaxis()

    ax.set_title(
        f"Final Validation Leaderboard - {strategy}"
    )

    ax.set_xlabel("WAPE (%) - Lower is better")
    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    strategy_name = strategy.lower().replace(" ", "_")

    fig.savefig(
        REPORTS_DIR /
        f"27_final_leaderboard_{strategy_name}.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 10. PLANNING HORIZON VISUALIZATION
# ============================================================

planning = recommended.sort_values("horizon_days")

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    planning["horizon_days"].astype(str) + " Days",
    planning["forecast_total_units"],
    color="#2563EB"
)

ax.bar_label(
    bars,
    labels=[
        f"{value:,.0f}"
        for value in planning["forecast_total_units"]
    ],
    padding=4
)

ax.set_title("Recommended Demand by Planning Horizon")
ax.set_ylabel("Forecast units")
ax.set_ylim(
    0,
    planning["forecast_total_units"].max() * 1.15 + 1
)

ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "28_planning_horizon_forecast.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 11. SELECTED FORECAST VISUALIZATIONS
# ============================================================

recent_actual = daily.tail(60)

for horizon, group in selected_forecasts.groupby(
    "planning_horizon"
):

    group = group.sort_values("forecast_date")

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        recent_actual["demand_date"],
        recent_actual["demand_units"],
        color="#334155",
        label="Historical demand"
    )

    ax.plot(
        group["forecast_date"],
        group["predicted_demand"],
        color="#2563EB",
        linestyle="--",
        linewidth=2,
        label=group["model"].iloc[0]
    )

    if group["lower_95"].notna().all():

        ax.fill_between(
            group["forecast_date"],
            group["lower_95"].to_numpy(),
            group["upper_95"].to_numpy(),
            color="#2563EB",
            alpha=0.12,
            label="95% prediction interval"
        )

    if group["lower_80"].notna().all():

        ax.fill_between(
            group["forecast_date"],
            group["lower_80"].to_numpy(),
            group["upper_80"].to_numpy(),
            color="#2563EB",
            alpha=0.20,
            label="80% prediction interval"
        )

    ax.axvline(
        last_date,
        color="#64748B",
        linestyle=":"
    )

    ax.set_title(
        f"{horizon}-Day Selected Demand Forecast"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Non-canceled ordered units")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        REPORTS_DIR /
        f"29_selected_{horizon}_day_forecast.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 12. FORECASTING EXECUTIVE SUMMARY
# ============================================================

summary_lines = [

    "# Demand Forecasting Executive Summary",

    "",

    "## Project",

    "Supply Chain Operations Control Tower",

    "",

    "## Historical data",

    f"- Start date: {daily['demand_date'].min().date()}",

    f"- End date: {last_date.date()}",

    f"- Daily observations: {len(daily):,}",

    f"- Non-canceled ordered units: "
    f"{daily['demand_units'].sum():,.0f}",

    "",

    "## Model evaluation",

    f"- Forecasting candidates: "
    f"{metrics['model'].nunique()}",

    f"- Successful historical evaluations: {len(metrics)}",

    f"- Failed historical evaluations: "
    f"{len(statistical_failures)}",

    "",

    "## Validation-selected champion models",

    ""
]

for _, row in champions.loc[
    champions["role"] == "Champion"
].iterrows():

    summary_lines.extend([

        f"### {row['strategy']}",

        f"- Model: {row['model']}",

        f"- Validation WAPE: "
        f"{row['validation_wape_pct']:.2f}%",

        f"- Test WAPE: "
        f"{row['test_wape_pct']:.2f}%",

        ""
    ])

summary_lines.extend([

    "## Future demand planning forecasts",

    "",

    "| Horizon | Model | Forecast units | Backtest WAPE |",

    "|---|---|---:|---:|"
])

for _, row in recommended.sort_values(
    "horizon_days"
).iterrows():

    summary_lines.append(

        f"| {int(row['horizon_days'])} days "
        f"| {row['model']} "
        f"| {row['forecast_total_units']:,.2f} "
        f"| {row['backtest_wape_pct']:.2f}% |"
    )

summary_lines.extend([

    "",

    "## Business recommendations",

    "- Monitor rolling forecast error and bias.",

    "- Investigate structural demand changes before "
    "using historical forecasts for planning.",

    "- Maintain simpler baseline models as fallbacks.",

    "- Reassess forecasting models when demand "
    "patterns change.",

    "- Use forecast quantities as planning inputs, "
    "not automatic purchase order quantities.",

    "",

    "## Model export validation",

    f"- Successfully verified exports: "
    f"{len(verified_models)}",

    f"- Future forecast failures recorded: "
    f"{len(future_failures)}",

    "",

    "## Limitations",

    "- The dataset ends in January 2018.",

    "- Future forecasts are historical demonstrations.",

    "- Recent-regime backtesting is exploratory.",

    "- Overlapping backtest windows are not independent.",

    "- Forecast intervals are not guaranteed.",

    "- Horizon-specific forecasts may use different models.",

    "- Inventory levels, supplier lead times and service "
    "targets are not available.",

    "- Forecasting error reduction is not equivalent "
    "to realized cost savings.",

    "- Operational deployment requires additional validation."
])

summary_path = (
    REPORTS_DIR / "forecasting_executive_summary.md"
)

summary_path.write_text(
    "\n".join(summary_lines),
    encoding="utf-8"
)


# ============================================================
# 13. DASHBOARD DATA MANIFEST
# ============================================================

manifest_records = []

for path in sorted(DASHBOARD_DATA_DIR.glob("*.csv")):

    frame = pd.read_csv(path)

    manifest_records.append({
        "file": path.name,
        "rows": len(frame),
        "columns": len(frame.columns),
        "size_bytes": path.stat().st_size
    })

manifest = pd.DataFrame(manifest_records)

manifest.to_csv(
    REPORTS_DIR / "forecast_dashboard_data_manifest.csv",
    index=False
)

dashboard_metadata = {

    "project": "Supply Chain Operations Control Tower",

    "module": "Demand Forecasting",

    "historical_data_end": str(last_date.date()),

    "forecast_start": metadata["forecast_start"],

    "forecast_end": metadata["forecast_end"],

    "target": metadata["target"],

    "planning_horizons": HORIZONS,

    "deployment_status": "Demonstration Only",

    "verified_models": sorted(verified_models),

    "model_selection": registry["model_selection"],

    "future_model_selection": metadata["selected_models"],

    "limitations": metadata["limitations"],

    "dashboard_files": manifest_records
}

with open(
    DASHBOARD_DATA_DIR / "forecast_dashboard_metadata.json",
    "w"
) as file:

    json.dump(
        dashboard_metadata,
        file,
        indent=4,
        allow_nan=False
    )


# ============================================================
# 14. FINAL COMPLETION SUMMARY
# ============================================================

print("\nDASHBOARD DATA MANIFEST")
print("-" * 70)

print(manifest.to_string(index=False))

print("\nFINAL FORECASTING SUMMARY")
print("-" * 70)

print(f"Historical observations: {len(daily):,}")

print(
    f"Forecasting candidates: "
    f"{metrics['model'].nunique()}"
)

print(f"Successful evaluations: {len(metrics)}")

print(
    f"Quality checks passed: "
    f"{quality['passed'].sum()}/{len(quality)}"
)

print(
    f"Verified exported models: "
    f"{len(verified_models)}"
)

print(f"Selected planning horizons: {len(recommended)}")

print(
    f"Selected forecast records: "
    f"{len(selected_forecasts)}"
)

print(f"Dashboard CSV datasets: {len(manifest)}")

print("\nEXECUTIVE SUMMARY")

print("reports/forecasting_executive_summary.md")

print("\nDASHBOARD DATA DIRECTORY")

print("data/processed/dashboard/")

print("\n" + "=" * 70)
print("FORECAST VISUALIZATION AND EXPORT COMPLETED")
print("PHASE 7 - DEMAND FORECASTING COMPLETED")
print("=" * 70)
