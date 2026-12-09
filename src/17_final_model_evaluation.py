
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Final Model Evaluation, Explainability and Risk Scoring
# ============================================================

from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import sparse
from scipy.special import expit

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

DASHBOARD_DIR = PROCESSED_DIR / "dashboard"

DASHBOARD_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_STATE = 42
REVIEW_CAPACITY = 0.20
EXPLANATION_SAMPLE = 300

print("=" * 70)
print("FINAL CLASSIFICATION EVALUATION AND RISK SCORING")
print("=" * 70)


# ============================================================
# 2. LOAD MODEL REGISTRIES
# ============================================================

def load_json(path):

    with open(path) as file:

        return json.load(file)


preprocessing = load_json(
    MODELS_DIR / "late_delivery_preprocessing_registry.json"
)

baseline_registry = load_json(
    MODELS_DIR / "baseline_logistic_registry.json"
)

tree_registry = load_json(
    MODELS_DIR / "tree_classification_registry.json"
)


# ============================================================
# 3. LOAD CLASSIFICATION RESULTS
# ============================================================

metrics = pd.read_csv(
    REPORTS_DIR / "all_classification_model_metrics.csv"
)

predictions = pd.read_csv(

    PROCESSED_DIR / "all_classification_predictions.csv",

    parse_dates=["order_date"]
)

capacity = pd.read_csv(
    REPORTS_DIR / "all_classification_review_capacity.csv"
)

sensitivity = pd.read_csv(
    REPORTS_DIR / "classification_shipping_sensitivity.csv"
)

structural = pd.read_csv(
    REPORTS_DIR / "classification_structural_performance.csv"
)

improvement = pd.read_csv(
    REPORTS_DIR
    / "classification_shipping_baseline_improvement.csv"
)

test_data = pd.read_csv(

    PROCESSED_DIR / "late_delivery_eligible_test.csv",

    parse_dates=["order_date"]
)

validation_data = pd.read_csv(

    PROCESSED_DIR / "late_delivery_eligible_validation.csv",

    parse_dates=["order_date"]
)

target = preprocessing["target"]

print("\nINPUT DATA SUMMARY")

print(
    f"Classification models: "
    f"{metrics['model'].nunique()}"
)

print(
    f"Prediction records: {len(predictions):,}"
)


# ============================================================
# 4. DATA QUALITY VALIDATION
# ============================================================

quality_records = []


def check(name, condition, details):

    quality_records.append({

        "check": name,

        "passed": bool(condition),

        "details": str(details)
    })


check(

    "Nine classification models",

    metrics["model"].nunique() == 9,

    metrics["model"].nunique()
)

check(

    "No duplicate model predictions",

    not predictions.duplicated(
        ["model", "dataset", "order_id"]
    ).any(),

    len(predictions)
)

check(

    "Valid probability range",

    predictions["predicted_probability"]
    .between(0, 1).all(),

    "All probabilities must be between zero and one"
)

check(

    "Valid binary targets",

    predictions["actual_late_delivery"]
    .isin([0, 1]).all(),

    "Binary classification"
)

for model_name in predictions["model"].unique():

    for dataset_name, source in [

        ("Validation", validation_data),

        ("Test", test_data)
    ]:

        frame = predictions.loc[

            (predictions["model"] == model_name)

            & (
                predictions["dataset"] == dataset_name
            )
        ]

        aligned = frame.merge(

            source[["order_id", target]],

            on="order_id",

            how="inner",

            validate="one_to_one"
        )

        valid = (

            len(aligned) == len(source)

            and len(frame) == len(source)

            and np.array_equal(

                aligned["actual_late_delivery"],

                aligned[target]
            )
        )

        check(

            f"{model_name} - {dataset_name} alignment",

            valid,

            f"{len(aligned):,} aligned orders"
        )

quality = pd.DataFrame(
    quality_records
)

quality.to_csv(

    REPORTS_DIR / "final_classification_quality_checks.csv",

    index=False
)

if not quality["passed"].all():

    raise RuntimeError(
        "Classification quality checks failed."
    )

print(
    f"\nQuality checks passed: {len(quality)}"
)


# ============================================================
# 5. RECOMPUTE PERFORMANCE METRICS
# ============================================================

reconciliation_records = []

for (model_name, dataset_name), frame in (
    predictions.groupby(["model", "dataset"])
):

    y_true = frame[
        "actual_late_delivery"
    ].to_numpy()

    probability = frame[
        "predicted_probability"
    ].to_numpy()

    threshold = float(
        frame["selected_threshold"].iloc[0]
    )

    classified = (
        probability >= threshold
    ).astype(int)

    calculated = {

        "average_precision": average_precision_score(
            y_true, probability
        ),

        "roc_auc": roc_auc_score(
            y_true, probability
        ),

        "brier_score": brier_score_loss(
            y_true, probability
        ),

        "precision": precision_score(
            y_true,
            classified,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            classified,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_true,
            classified,
            zero_division=0
        )
    }

    recorded = metrics.loc[

        (metrics["model"] == model_name)

        & (metrics["dataset"] == dataset_name)

        & (
            metrics["threshold_type"]
            == "Validation Optimized"
        )

    ].iloc[0]

    for metric_name, value in calculated.items():

        difference = abs(

            value - recorded[metric_name]
        )

        reconciliation_records.append({

            "model": model_name,

            "dataset": dataset_name,

            "metric": metric_name,

            "recorded_value": recorded[metric_name],

            "recalculated_value": value,

            "absolute_difference": difference,

            "passed": difference <= 1e-6
        })

reconciliation = pd.DataFrame(
    reconciliation_records
)

reconciliation.to_csv(

    REPORTS_DIR / "classification_metric_reconciliation.csv",

    index=False
)

if not reconciliation["passed"].all():

    raise RuntimeError(
        "Classification metric reconciliation failed."
    )


# ============================================================
# 6. SELECT VALIDATION CHAMPION
# ============================================================

leaderboard = metrics.loc[

    (metrics["dataset"] == "Validation")

    & (
        metrics["threshold_type"]
        == "Validation Optimized"
    )

].sort_values(

    [
        "average_precision",
        "roc_auc",
        "brier_score"
    ],

    ascending=[False, False, True]

).copy()

leaderboard["validation_rank"] = np.arange(

    1,

    len(leaderboard) + 1
)

champion = leaderboard.iloc[0]

champion_name = champion["model"]

champion_family = champion["model_family"]

champion_threshold = float(
    champion["threshold"]
)

test_metrics = metrics.loc[

    (metrics["dataset"] == "Test")

    & (
        metrics["threshold_type"]
        == "Validation Optimized"
    )

].copy()

champion_test = test_metrics.loc[

    test_metrics["model"] == champion_name

].iloc[0]

shipping_test = test_metrics.loc[

    test_metrics["model"] == "Shipping Mode Baseline"

].iloc[0]

print("\nFINAL VALIDATION CHAMPION")
print("-" * 70)

print("Model:", champion_name)

print(
    "Validation Average Precision:",
    round(champion["average_precision"], 5)
)

print(
    "Test Average Precision:",
    round(champion_test["average_precision"], 5)
)

print(
    "Test ROC-AUC:",
    round(champion_test["roc_auc"], 5)
)

print(
    "Selected threshold:",
    round(champion_threshold, 4)
)


# ============================================================
# 7. RESOLVE CHAMPION MODEL ARTIFACTS
# ============================================================

model = None
preprocessor = None
pipeline_name = None
model_file = None
preprocessor_file = None
input_format = None
feature_names = []
raw_features = []

if champion_family == "Logistic Regression":

    feature_set = champion["feature_set"]

    pipeline_name = f"{feature_set}_scaled"

    model_file = baseline_registry[
        "selected_logistic_parameters"
    ][feature_set]["model_file"]

    input_format = "sparse"

elif champion_family in ["Random Forest", "XGBoost"]:

    details = tree_registry[
        "selected_models"
    ][champion_name]

    pipeline_name = details[
        "preprocessing_pipeline"
    ]

    model_file = details["model_file"]

    input_format = details["input_format"]

if pipeline_name is not None:

    pipeline_details = preprocessing[
        "pipelines"
    ][pipeline_name]

    preprocessor_file = pipeline_details["file"]

    raw_features = pipeline_details["raw_features"]

    feature_names = pipeline_details[
        "transformed_features"
    ]

    model = joblib.load(
        BASE_DIR / model_file
    )

    preprocessor_path = Path(
        preprocessor_file
    )

    if not preprocessor_path.is_absolute():

        preprocessor_path = (
            BASE_DIR / preprocessor_path
        )

    if not preprocessor_path.exists():

        preprocessor_path = (

            MODELS_DIR

            / Path(preprocessor_file).name
        )

    preprocessor = joblib.load(
        preprocessor_path
    )


# ============================================================
# 8. REUSABLE INFERENCE FUNCTION
# ============================================================

def predict_risk(frame):

    if champion_name == "Majority Class Baseline":

        return np.full(

            len(frame),

            baseline_registry["majority_class"],

            dtype=float
        )

    if champion_name == "Historical Probability Baseline":

        return np.full(

            len(frame),

            baseline_registry["training_late_rate"],

            dtype=float
        )

    if champion_name == "Shipping Mode Baseline":

        return (

            frame["shipping_mode"]

            .fillna("__MISSING__")

            .astype(str)

            .map(
                baseline_registry[
                    "shipping_probability_map"
                ]
            )

            .fillna(
                baseline_registry[
                    "training_late_rate"
                ]
            )

            .to_numpy(dtype=float)
        )

    features = frame[raw_features].copy()

    categorical_features = set(
        preprocessing["active_categorical_features"]
    )

    for column in raw_features:

        if column in categorical_features:

            features[column] = (

                features[column]

                .astype(object)

                .where(
                    features[column].notna(),
                    np.nan
                )
            )

        else:

            features[column] = pd.to_numeric(

                features[column],

                errors="coerce"
            )

    transformed = preprocessor.transform(
        features
    )

    if input_format == "dense":

        if sparse.issparse(transformed):

            transformed = transformed.toarray()

        transformed = np.asarray(

            transformed,

            dtype=np.float32
        )

    return model.predict_proba(
        transformed
    )[:, 1]


# ============================================================
# 9. END-TO-END MODEL VERIFICATION
# ============================================================

verification_records = []

for dataset_name, source in [

    ("Validation", validation_data),

    ("Test", test_data)
]:

    expected = predictions.loc[

        (predictions["model"] == champion_name)

        & (predictions["dataset"] == dataset_name),

        ["order_id", "predicted_probability"]
    ]

    aligned = source.merge(

        expected,

        on="order_id",

        validate="one_to_one"
    )

    reproduced = predict_risk(aligned)

    difference = float(

        np.max(

            np.abs(

                reproduced

                - aligned["predicted_probability"]
                .to_numpy()
            )
        )
    )

    verification_records.append({

        "dataset": dataset_name,

        "model": champion_name,

        "observations": len(aligned),

        "maximum_probability_difference": difference,

        "passed": difference <= 1e-6
    })

verification = pd.DataFrame(
    verification_records
)

verification.to_csv(

    REPORTS_DIR / "champion_end_to_end_validation.csv",

    index=False
)

if not verification["passed"].all():

    raise RuntimeError(

        "Champion model failed end-to-end verification. "
        "Inspect preprocessing and feature data types."
    )

print("\nChampion inference verification passed.")


# ============================================================
# 10. ORDER-LEVEL RISK SCORING
# ============================================================

risk_scores = test_data.copy()

risk_scores["late_delivery_probability"] = (
    predict_risk(risk_scores)
)

risk_scores["risk_score"] = (

    risk_scores["late_delivery_probability"] * 100

).round(2)

risk_scores["risk_level"] = np.select(

    [

        risk_scores["late_delivery_probability"] >= 0.85,

        risk_scores["late_delivery_probability"] >= 0.65,

        risk_scores["late_delivery_probability"] >= 0.40
    ],

    [

        "Critical",

        "High",

        "Medium"
    ],

    default="Low"
)

risk_scores["predicted_late_delivery"] = (

    risk_scores["late_delivery_probability"]

    >= champion_threshold

).astype(int)

rng = np.random.default_rng(
    RANDOM_STATE
)

risk_scores["tie_breaker"] = rng.random(
    len(risk_scores)
)

risk_scores = risk_scores.sort_values(

    [
        "late_delivery_probability",
        "tie_breaker"
    ],

    ascending=[False, True]

).reset_index(drop=True)

risk_scores["risk_rank"] = np.arange(

    1,

    len(risk_scores) + 1
)

review_count = int(

    np.ceil(
        len(risk_scores) * REVIEW_CAPACITY
    )
)

risk_scores["selected_for_review"] = (

    risk_scores["risk_rank"] <= review_count

).astype(int)

risk_scores["recommended_action"] = np.select(

    [

        risk_scores["selected_for_review"] == 1,

        risk_scores["risk_level"] == "Critical",

        risk_scores["risk_level"] == "High",

        risk_scores["risk_level"] == "Medium"
    ],

    [

        "Prioritize logistics review",

        "Monitor closely and review available capacity",

        "Check shipment schedule and fulfillment readiness",

        "Monitor through standard exception process"
    ],

    default="Routine monitoring"
)

risk_scores["actual_late_delivery"] = (
    risk_scores[target]
)

risk_scores["model"] = champion_name

risk_scores["evaluation_type"] = (
    "Historical retrospective simulation"
)

risk_scores = risk_scores.drop(
    columns=["tie_breaker"]
)

risk_scores.to_csv(

    PROCESSED_DIR / "late_delivery_risk_scores.csv",

    index=False
)


# ============================================================
# 11. RISK LEVEL SUMMARY
# ============================================================

risk_summary = risk_scores.groupby(

    "risk_level"

).agg(

    total_orders=("order_id", "size"),

    actual_late_orders=("actual_late_delivery", "sum"),

    average_risk_score=("risk_score", "mean"),

    selected_for_review=("selected_for_review", "sum"),

    recorded_net_order_value=("net_order_value", "sum")

).reset_index()

risk_summary["actual_late_rate_pct"] = (

    100

    * risk_summary["actual_late_orders"]

    / risk_summary["total_orders"]
)

risk_summary["order_share_pct"] = (

    100

    * risk_summary["total_orders"]

    / len(risk_scores)
)

risk_order = {

    "Critical": 1,

    "High": 2,

    "Medium": 3,

    "Low": 4
}

risk_summary["sort_order"] = (

    risk_summary["risk_level"]

    .map(risk_order)
)

risk_summary = risk_summary.sort_values(
    "sort_order"
)

risk_summary.to_csv(

    REPORTS_DIR / "late_delivery_risk_level_summary.csv",

    index=False
)

print("\nRISK LEVEL SUMMARY")
print("-" * 70)

print(
    risk_summary.round(3).to_string(index=False)
)


# ============================================================
# 12. OPERATIONAL CAPACITY SIMULATION
# ============================================================

capacity_records = []

total_late = int(

    risk_scores["actual_late_delivery"].sum()
)

overall_late_rate = (

    total_late / len(risk_scores)
)

for review_pct in [

    0.05, 0.10, 0.15, 0.20,

    0.25, 0.30, 0.40, 0.50
]:

    count = int(

        np.ceil(
            len(risk_scores) * review_pct
        )
    )

    reviewed = risk_scores.head(count)

    captured = int(

        reviewed["actual_late_delivery"].sum()
    )

    expected_random = (

        count * overall_late_rate
    )

    capacity_records.append({

        "review_capacity_pct": review_pct * 100,

        "reviewed_orders": count,

        "captured_late_orders": captured,

        "review_precision_pct": (
            100 * captured / count
        ),

        "late_order_capture_pct": (
            100 * captured / total_late
        ),

        "expected_random_late_orders": (
            expected_random
        ),

        "additional_late_orders_identified": (

            captured - expected_random
        ),

        "lift": (

            (captured / count)

            / overall_late_rate
        ),

        "reviewed_net_order_value": (

            reviewed["net_order_value"].sum()
        )
    })

capacity_simulation = pd.DataFrame(
    capacity_records
)

capacity_simulation.to_csv(

    REPORTS_DIR / "risk_review_capacity_simulation.csv",

    index=False
)

operational_result = capacity_simulation.loc[

    capacity_simulation["review_capacity_pct"] == 20

].iloc[0]


# ============================================================
# 13. GLOBAL AND LOCAL MODEL EXPLAINABILITY
# ============================================================

explanation_status = "Completed"

explanation_method = None

explanation_scale = None

explanation_error = None

importance_records = []

local_records = []

sample = risk_scores.sample(

    n=min(
        EXPLANATION_SAMPLE,
        len(risk_scores)
    ),

    random_state=RANDOM_STATE

).copy()

try:

    if champion_family in ["Random Forest", "XGBoost"]:

        import shap

        X_sample = preprocessor.transform(
            sample[raw_features]
        )

        if sparse.issparse(X_sample):

            X_sample = X_sample.toarray()

        X_sample = np.asarray(

            X_sample,

            dtype=np.float32
        )

        explainer = shap.TreeExplainer(model)

        raw_shap = explainer.shap_values(
            X_sample
        )

        expected = np.asarray(
            explainer.expected_value
        )

        if isinstance(raw_shap, list):

            shap_values = np.asarray(
                raw_shap[1]
            )

            base_value = float(
                expected.ravel()[1]
            )

        else:

            shap_values = np.asarray(
                raw_shap
            )

            if shap_values.ndim == 3:

                shap_values = shap_values[:, :, 1]

                base_value = float(
                    expected.ravel()[1]
                )

            else:

                base_value = float(
                    expected.ravel()[0]
                )

        reconstructed = (

            base_value

            + shap_values.sum(axis=1)
        )

        if champion_family == "XGBoost":

            reconstructed = expit(
                reconstructed
            )

            explanation_scale = "Log odds"

        else:

            explanation_scale = "Probability"

        if not np.allclose(

            reconstructed,

            sample["late_delivery_probability"],

            atol=1e-4,

            rtol=1e-4
        ):

            raise ValueError(
                "SHAP additivity verification failed."
            )

        explanation_method = "Tree SHAP"

    elif champion_family == "Logistic Regression":

        X_sample = preprocessor.transform(
            sample[raw_features]
        )

        if sparse.issparse(X_sample):

            X_sample = X_sample.toarray()

        # Exact contributions to the linear log-odds score.
        # These are not labeled as SHAP values.

        shap_values = (

            X_sample

            * model.coef_[0]
        )

        base_value = float(
            model.intercept_[0]
        )

        reconstructed = expit(

            base_value

            + shap_values.sum(axis=1)
        )

        if not np.allclose(

            reconstructed,

            sample["late_delivery_probability"],

            atol=1e-6
        ):

            raise ValueError(
                "Logistic contribution verification failed."
            )

        explanation_method = (
            "Exact Logistic Regression Contributions"
        )

        explanation_scale = "Log odds"

    elif champion_name == "Shipping Mode Baseline":

        feature_names = ["shipping_mode"]

        base_value = float(

            baseline_registry["training_late_rate"]
        )

        shap_values = (

            sample["late_delivery_probability"]

            .to_numpy()

            - base_value

        ).reshape(-1, 1)

        explanation_method = (
            "Shipping Mode Historical Risk Contribution"
        )

        explanation_scale = "Probability"

    else:

        feature_names = []

        shap_values = np.empty(
            (len(sample), 0)
        )

        base_value = float(

            sample["late_delivery_probability"].iloc[0]
        )

        explanation_method = "Constant Baseline"

        explanation_scale = "Probability"

    if shap_values.shape != (

        len(sample),

        len(feature_names)
    ):

        raise ValueError(
            "Explanation dimensions do not match."
        )

    for index, feature in enumerate(
        feature_names
    ):

        values = shap_values[:, index]

        importance_records.append({

            "model": champion_name,

            "feature": feature,

            "mean_absolute_contribution": (

                float(np.abs(values).mean())
            ),

            "mean_signed_contribution": (

                float(values.mean())
            ),

            "method": explanation_method,

            "scale": explanation_scale,

            "sample_size": len(sample)
        })

    for row_index, (_, row) in enumerate(
        sample.iterrows()
    ):

        contributions = shap_values[row_index]

        top_indices = np.argsort(

            -np.abs(contributions)

        )[:5]

        for rank, index in enumerate(

            top_indices,

            start=1
        ):

            contribution = float(
                contributions[index]
            )

            local_records.append({

                "order_id": row["order_id"],

                "risk_score": row["risk_score"],

                "feature": feature_names[index],

                "contribution": contribution,

                "direction": (

                    "Increases predicted risk"

                    if contribution > 0

                    else "Decreases predicted risk"

                    if contribution < 0

                    else "Neutral"
                ),

                "contribution_rank": rank,

                "base_value": base_value,

                "method": explanation_method,

                "scale": explanation_scale
            })

except Exception as error:

    explanation_status = "Unavailable"

    explanation_error = str(error)

    importance_records = []

    local_records = []

    print(
        "\nExplanation warning:",
        explanation_error
    )

importance_columns = [

    "model",

    "feature",

    "mean_absolute_contribution",

    "mean_signed_contribution",

    "method",

    "scale",

    "sample_size"
]

global_importance = pd.DataFrame(

    importance_records,

    columns=importance_columns

).sort_values(

    "mean_absolute_contribution",

    ascending=False
)

global_importance["rank"] = np.arange(

    1,

    len(global_importance) + 1
)

local_explanations = pd.DataFrame(

    local_records,

    columns=[

        "order_id",

        "risk_score",

        "feature",

        "contribution",

        "direction",

        "contribution_rank",

        "base_value",

        "method",

        "scale"
    ]
)

global_importance.to_csv(

    REPORTS_DIR / "champion_global_feature_explanations.csv",

    index=False
)

local_explanations.to_csv(

    PROCESSED_DIR / "champion_local_order_explanations.csv",

    index=False
)


# ============================================================
# 14. RISK PERFORMANCE BY SHIPPING MODE
# ============================================================

shipping_summary = risk_scores.groupby(

    "shipping_mode",

    dropna=False

).agg(

    total_orders=("order_id", "size"),

    actual_late_orders=("actual_late_delivery", "sum"),

    average_predicted_risk=("risk_score", "mean"),

    selected_for_review=("selected_for_review", "sum")

).reset_index()

shipping_summary["actual_late_rate_pct"] = (

    100

    * shipping_summary["actual_late_orders"]

    / shipping_summary["total_orders"]
)

shipping_summary["risk_calibration_gap_pp"] = (

    shipping_summary["average_predicted_risk"]

    - shipping_summary["actual_late_rate_pct"]
)

shipping_summary.to_csv(

    REPORTS_DIR / "champion_shipping_risk_summary.csv",

    index=False
)


# ============================================================
# 15. MONTHLY RISK MONITORING
# ============================================================

risk_scores["order_month_period"] = (

    risk_scores["order_date"]

    .dt.to_period("M")

    .astype(str)
)

monthly_records = []

for month, frame in risk_scores.groupby(

    "order_month_period"
):

    actual = frame["actual_late_delivery"]

    probability = frame[
        "late_delivery_probability"
    ]

    observed_rate = float(actual.mean())

    predicted_rate = float(probability.mean())

    gap = (

        100 * (predicted_rate - observed_rate)
    )

    monthly_records.append({

        "month": month,

        "total_orders": len(frame),

        "actual_late_rate_pct": (
            100 * observed_rate
        ),

        "average_predicted_risk_pct": (
            100 * predicted_rate
        ),

        "calibration_gap_pp": gap,

        "brier_score": brier_score_loss(
            actual, probability
        ),

        "average_precision": (

            average_precision_score(
                actual, probability
            )

            if actual.nunique() == 2

            else np.nan
        ),

        "roc_auc": (

            roc_auc_score(
                actual, probability
            )

            if actual.nunique() == 2

            else np.nan
        ),

        "monitoring_status": (

            "Critical"

            if abs(gap) >= 10

            else "Warning"

            if abs(gap) >= 5

            else "Normal"
        )
    })

monthly_monitoring = pd.DataFrame(
    monthly_records
)

monthly_monitoring.to_csv(

    REPORTS_DIR / "late_delivery_monthly_monitoring.csv",

    index=False
)


# ============================================================
# 16. VISUALIZATIONS
# ============================================================

# Risk level distribution

fig, ax = plt.subplots(
    figsize=(9, 6)
)

bars = ax.bar(

    risk_summary["risk_level"],

    risk_summary["total_orders"]
)

ax.bar_label(
    bars,
    fmt="%.0f",
    padding=4
)

ax.set_title(
    "Historical Order Risk Distribution"
)

ax.set_ylabel("Number of orders")

ax.grid(
    axis="y",
    alpha=0.2
)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR / "50_order_risk_distribution.png",

    dpi=150
)

plt.close(fig)


# Predicted risk versus observed late rate

fig, ax = plt.subplots(
    figsize=(10, 6)
)

positions = np.arange(
    len(risk_summary)
)

ax.bar(

    positions - 0.18,

    risk_summary["average_risk_score"],

    width=0.36,

    label="Average predicted risk"
)

ax.bar(

    positions + 0.18,

    risk_summary["actual_late_rate_pct"],

    width=0.36,

    label="Observed late delivery rate"
)

ax.set_xticks(

    positions,

    risk_summary["risk_level"]
)

ax.set_ylim(0, 110)

ax.set_ylabel("Percentage")

ax.set_title(
    "Predicted Risk vs Observed Late Delivery"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.2
)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR / "51_risk_calibration_by_level.png",

    dpi=150
)

plt.close(fig)


# Operational capacity capture curve

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.plot(

    capacity_simulation["review_capacity_pct"],

    capacity_simulation["late_order_capture_pct"],

    marker="o",

    label="Model prioritization"
)

ax.plot(

    [0, 50],

    [0, 50],

    linestyle="--",

    label="Expected random selection"
)

ax.set_xlabel(
    "Orders reviewed (%)"
)

ax.set_ylabel(
    "Actual late orders captured (%)"
)

ax.set_title(
    "Operational Review Capacity Simulation"
)

ax.legend()

ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR / "52_operational_capture_curve.png",

    dpi=150
)

plt.close(fig)


# Feature contribution chart

if not global_importance.empty:

    top = global_importance.head(15).sort_values(

        "mean_absolute_contribution"
    )

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    ax.barh(

        top["feature"],

        top["mean_absolute_contribution"]
    )

    ax.set_xlabel(

        f"Mean absolute contribution "
        f"({explanation_scale})"
    )

    ax.set_title(

        f"Champion Model Explainability\n"
        f"{champion_name}"
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(

        REPORTS_DIR
        / "53_champion_feature_explanations.png",

        dpi=150
    )

    plt.close(fig)


# Monthly monitoring chart

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.plot(

    monthly_monitoring["month"],

    monthly_monitoring["actual_late_rate_pct"],

    marker="o",

    label="Observed late rate"
)

ax.plot(

    monthly_monitoring["month"],

    monthly_monitoring["average_predicted_risk_pct"],

    marker="s",

    label="Average predicted risk"
)

ax.set_ylabel("Percentage")

ax.set_title(
    "Monthly Late Delivery Risk Monitoring"
)

ax.legend()

ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR / "54_monthly_risk_monitoring.png",

    dpi=150
)

plt.close(fig)


# ============================================================
# 17. EXECUTIVE KPI EXPORT
# ============================================================

kpis = pd.DataFrame([

    {
        "metric": "Classification Models",
        "value": metrics["model"].nunique(),
        "unit": "models"
    },

    {
        "metric": "Champion Model",
        "value": champion_name,
        "unit": "model"
    },

    {
        "metric": "Validation Average Precision",
        "value": champion["average_precision"],
        "unit": "score"
    },

    {
        "metric": "Test ROC-AUC",
        "value": champion_test["roc_auc"],
        "unit": "score"
    },

    {
        "metric": "Test Average Precision",
        "value": champion_test["average_precision"],
        "unit": "score"
    },

    {
        "metric": "Test F1 Score",
        "value": champion_test["f1_score"],
        "unit": "score"
    },

    {
        "metric": "Test Orders",
        "value": len(risk_scores),
        "unit": "orders"
    },

    {
        "metric": "Actual Late Orders",
        "value": total_late,
        "unit": "orders"
    },

    {
        "metric": "Review Capacity",
        "value": 20,
        "unit": "percent"
    },

    {
        "metric": "Prioritized Orders",
        "value": review_count,
        "unit": "orders"
    },

    {
        "metric": "Captured Late Orders",
        "value": operational_result["captured_late_orders"],
        "unit": "orders"
    },

    {
        "metric": "Operational Lift",
        "value": operational_result["lift"],
        "unit": "times"
    },

    {
        "metric": "Additional Late Orders Identified",
        "value": operational_result[
            "additional_late_orders_identified"
        ],
        "unit": "orders versus expected random selection"
    },

    {
        "metric": "Shipping Baseline AP Gain",
        "value": 100 * (

            champion_test["average_precision"]

            - shipping_test["average_precision"]
        ),
        "unit": "percentage points"
    }

])

kpis.to_csv(

    REPORTS_DIR / "predictive_risk_kpis.csv",

    index=False
)


# ============================================================
# 18. DASHBOARD DATA EXPORT
# ============================================================

# Exclude unnecessary raw modeling features.
# Use only fields required for the dashboard.

dashboard_risk_columns = [

    "order_id",

    "order_date",

    "shipping_mode",

    "market",

    "order_region",

    "total_units",

    "net_order_value",

    "late_delivery_probability",

    "risk_score",

    "risk_level",

    "risk_rank",

    "selected_for_review",

    "recommended_action",

    "actual_late_delivery",

    "predicted_late_delivery",

    "evaluation_type"
]

dashboard_risk = risk_scores[
    dashboard_risk_columns
].copy()

dashboard_exports = {

    "predictive_risk_kpis.csv": kpis,

    "classification_model_metrics.csv": metrics,

    "classification_validation_leaderboard.csv": leaderboard,

    "classification_test_performance.csv": test_metrics,

    "classification_review_capacity.csv": capacity,

    "classification_shipping_sensitivity.csv": sensitivity,

    "classification_structural_performance.csv": structural,

    "classification_baseline_improvement.csv": improvement,

    "order_risk_scores.csv": dashboard_risk,

    "risk_level_summary.csv": risk_summary,

    "risk_review_capacity_simulation.csv": capacity_simulation,

    "risk_global_explanations.csv": global_importance,

    "risk_local_explanations.csv": local_explanations,

    "shipping_risk_summary.csv": shipping_summary,

    "monthly_risk_monitoring.csv": monthly_monitoring,

    "champion_model_verification.csv": verification
}

manifest_records = []

for filename, frame in dashboard_exports.items():

    output_path = DASHBOARD_DIR / filename

    frame.to_csv(

        output_path,

        index=False
    )

    manifest_records.append({

        "file": filename,

        "rows": len(frame),

        "columns": len(frame.columns),

        "size_bytes": output_path.stat().st_size
    })

manifest = pd.DataFrame(
    manifest_records
)

manifest.to_csv(

    REPORTS_DIR / "risk_dashboard_data_manifest.csv",

    index=False
)


# ============================================================
# 19. FINAL MODEL REGISTRY
# ============================================================

final_registry = {

    "project": "Supply Chain Operations Control Tower",

    "module": "Late Delivery Risk Prediction",

    "deployment_status": "Historical portfolio demonstration",

    "champion_model": champion_name,

    "champion_family": champion_family,

    "model_file": model_file,

    "preprocessor_file": preprocessor_file,

    "preprocessing_pipeline": pipeline_name,

    "input_format": input_format,

    "raw_features": raw_features,

    "classification_threshold": champion_threshold,

    "selection_dataset": "Validation",

    "selection_metric": "Average Precision",

    "validation_average_precision": float(
        champion["average_precision"]
    ),

    "test_average_precision": float(
        champion_test["average_precision"]
    ),

    "test_roc_auc": float(
        champion_test["roc_auc"]
    ),

    "test_f1_score": float(
        champion_test["f1_score"]
    ),

    "test_brier_score": float(
        champion_test["brier_score"]
    ),

    "shipping_baseline_test_average_precision": float(
        shipping_test["average_precision"]
    ),

    "review_capacity": REVIEW_CAPACITY,

    "risk_thresholds": {

        "critical": 0.85,

        "high": 0.65,

        "medium": 0.40
    },

    "explanation_status": explanation_status,

    "explanation_method": explanation_method,

    "explanation_scale": explanation_scale,

    "explanation_error": explanation_error,

    "model_verification_passed": bool(
        verification["passed"].all()
    ),

    "limitations": [

        "Historical data ends January 2018.",

        "Predictions are conditional on non-cancellation.",

        "Shipping date is an outcome availability proxy.",

        "Shipping features may reflect dataset artifacts.",

        "Financial feature availability is assumed.",

        "Risk thresholds are illustrative business rules.",

        "Review capacity is simulated across the test period.",

        "This is not a live daily dispatch simulation.",

        "Risk scores are not guaranteed calibrated probabilities.",

        "Identified late orders are not necessarily preventable.",

        "Recorded order value is not a verified financial loss.",

        "Model explanations do not establish causality.",

        "No actual operational savings have been demonstrated."
    ]
}

with open(

    MODELS_DIR / "final_late_delivery_model_registry.json",

    "w"

) as file:

    json.dump(

        final_registry,

        file,

        indent=4,

        allow_nan=False
    )

with open(

    DASHBOARD_DIR / "risk_dashboard_metadata.json",

    "w"

) as file:

    json.dump(

        final_registry,

        file,

        indent=4,

        allow_nan=False
    )


# ============================================================
# 20. EXECUTIVE BUSINESS SUMMARY
# ============================================================

summary = f"""
# Late Delivery Risk Prediction

## Business Objective

Identify orders with elevated late delivery risk
and prioritize limited logistics review capacity.

## Model Selection

- Models compared: {metrics['model'].nunique()}
- Champion: {champion_name}
- Selection metric: Validation Average Precision
- Validation AP: {champion['average_precision']:.4f}
- Test AP: {champion_test['average_precision']:.4f}
- Test ROC-AUC: {champion_test['roc_auc']:.4f}
- Test F1: {champion_test['f1_score']:.4f}

## Shipping Baseline Comparison

- Shipping baseline test AP:
  {shipping_test['average_precision']:.4f}
- Champion test AP:
  {champion_test['average_precision']:.4f}
- AP gain:
  {100 * (champion_test['average_precision'] - shipping_test['average_precision']):.2f}
  percentage points

## Operational Review Simulation

- Historical test orders: {len(risk_scores):,}
- Actual late orders: {total_late:,}
- Review capacity: 20%
- Orders reviewed: {review_count:,}
- Actual late orders identified:
  {int(operational_result['captured_late_orders']):,}
- Expected late orders under random review:
  {operational_result['expected_random_late_orders']:.1f}
- Additional late orders identified:
  {operational_result['additional_late_orders_identified']:.1f}
- Operational lift:
  {operational_result['lift']:.3f}x

## Explainability

- Status: {explanation_status}
- Method: {explanation_method}
- Explanation scale: {explanation_scale}

## Model Governance

The model was selected using chronological validation data.
The test period is a retrospective stress test.

Saved champion inference was verified against previously
recorded predictions.

The shipping date is only a proxy for outcome availability.
Shipping features may reflect dataset-specific artifacts.

Risk levels and review capacity are illustrative.
The simulation does not establish prevented delays,
financial savings, or production readiness.
"""

(
    REPORTS_DIR / "predictive_risk_executive_summary.md"

).write_text(
    summary,
    encoding="utf-8"
)


# ============================================================
# 21. FINAL EXECUTION SUMMARY
# ============================================================

print("\nFINAL MODEL EVALUATION SUMMARY")
print("-" * 70)

print(
    f"Models compared: "
    f"{metrics['model'].nunique()}"
)

print(
    f"Champion model: {champion_name}"
)

print(
    f"Validation AP: "
    f"{champion['average_precision']:.5f}"
)

print(
    f"Test AP: "
    f"{champion_test['average_precision']:.5f}"
)

print(
    f"Test ROC-AUC: "
    f"{champion_test['roc_auc']:.5f}"
)

print(
    f"Test F1 score: "
    f"{champion_test['f1_score']:.5f}"
)

print(
    f"Risk-scored orders: {len(risk_scores):,}"
)

print(
    f"Prioritized orders: {review_count:,}"
)

print(
    f"Captured late orders: "
    f"{int(operational_result['captured_late_orders']):,}"
)

print(
    f"Operational lift: "
    f"{operational_result['lift']:.3f}x"
)

print(
    f"Explanation status: {explanation_status}"
)

print(
    f"Explanation method: {explanation_method}"
)

print(
    f"Quality checks passed: "
    f"{quality['passed'].sum()}"
)

print(
    f"Metric reconciliation checks passed: "
    f"{reconciliation['passed'].sum()}"
)

print(
    f"Model verification checks passed: "
    f"{verification['passed'].sum()}"
)

print(
    f"Dashboard CSV files exported: "
    f"{len(manifest)}"
)

print("\n" + "=" * 70)

print(
    "FINAL MODEL EVALUATION AND RISK SCORING COMPLETED"
)

print("=" * 70)
