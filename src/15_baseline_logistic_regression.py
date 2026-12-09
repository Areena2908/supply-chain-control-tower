
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Baseline Classification and Logistic Regression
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

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve
)

from sklearn.calibration import calibration_curve


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

RANDOM_STATE = 42

REVIEW_CAPACITY = 0.20

C_VALUES = [0.01, 0.1, 1.0, 10.0]

SPLITS = ["train", "validation", "test"]

print("=" * 70)
print("BASELINE CLASSIFICATION AND LOGISTIC REGRESSION")
print("=" * 70)


# ============================================================
# 2. LOAD PREPROCESSING REGISTRY
# ============================================================

with open(
    MODELS_DIR / "late_delivery_preprocessing_registry.json"
) as file:

    registry = json.load(file)

TARGET = registry["target"]

pipeline_validation = pd.read_csv(
    REPORTS_DIR / "late_delivery_preprocessor_validation.csv"
)

if (
    len(pipeline_validation) != 4
    or not pipeline_validation["passed"]
    .astype(str).str.lower().eq("true").all()
):

    raise ValueError(
        "Preprocessor validation failed."
    )


# ============================================================
# 3. LOAD DATASETS AND TARGETS
# ============================================================

datasets = {}
targets = {}
metadata = {}
matrices = {}

for split in SPLITS:

    datasets[split] = pd.read_csv(

        PROCESSED_DIR
        / f"late_delivery_eligible_{split}.csv",

        parse_dates=["order_date"]
    )

    targets[split] = np.load(

        PROCESSED_DIR
        / f"late_delivery_y_{split}.npy",

        allow_pickle=False
    )

    metadata[split] = pd.read_csv(

        PROCESSED_DIR
        / f"late_delivery_metadata_{split}.csv",

        parse_dates=["order_date"]
    )

    if not np.array_equal(

        datasets[split][TARGET].to_numpy(),

        targets[split]
    ):

        raise ValueError(
            f"Target alignment failed: {split}"
        )

    if not np.array_equal(

        datasets[split]["order_id"].to_numpy(),

        metadata[split]["order_id"].to_numpy()
    ):

        raise ValueError(
            f"Metadata alignment failed: {split}"
        )

    for feature_set in ["full", "restricted"]:

        matrix = sparse.load_npz(

            PROCESSED_DIR
            / f"late_delivery_{feature_set}_scaled_{split}.npz"
        )

        expected_columns = registry["pipelines"][
            f"{feature_set}_scaled"
        ]["transformed_feature_count"]

        if matrix.shape != (
            len(targets[split]),
            expected_columns
        ):

            raise ValueError(
                f"Matrix dimensions invalid: "
                f"{feature_set}, {split}"
            )

        if not np.isfinite(matrix.data).all():

            raise ValueError(
                "Non-finite matrix values detected."
            )

        matrices[(feature_set, split)] = matrix

print("\nDATASET SUMMARY")
print("-" * 70)

for split in SPLITS:

    print(
        f"{split.title()}: "
        f"{len(targets[split]):,} orders | "
        f"Late rate: "
        f"{100 * targets[split].mean():.2f}%"
    )


# ============================================================
# 4. MODEL EVALUATION FUNCTION
# ============================================================

def evaluate_model(y_true, probabilities, threshold):

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    if not np.isfinite(probabilities).all():

        raise ValueError("Invalid probabilities.")

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            "Probabilities outside [0, 1]."
        )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(

        y_true,

        predictions,

        labels=[0, 1]

    ).ravel()

    return {

        "observations": len(y_true),

        "threshold": float(threshold),

        "accuracy": accuracy_score(
            y_true, predictions
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),

        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_true,
            probabilities
        ),

        "average_precision": average_precision_score(
            y_true,
            probabilities
        ),

        "brier_score": brier_score_loss(
            y_true,
            probabilities
        ),

        "log_loss": log_loss(
            y_true,
            probabilities,
            labels=[0, 1]
        ),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_positives": int(tp),

        "flagged_orders": int(
            predictions.sum()
        ),

        "flagged_order_pct": (
            100 * predictions.mean()
        )
    }


# ============================================================
# 5. VALIDATION-ONLY THRESHOLD SELECTION
# ============================================================

def select_threshold(y_true, probabilities):

    thresholds = np.unique(

        np.concatenate([

            np.arange(0.05, 0.96, 0.01),

            [0.5]
        ])
    )

    records = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        records.append({

            "threshold": float(threshold),

            "precision": precision_score(
                y_true,
                predictions,
                zero_division=0
            ),

            "recall": recall_score(
                y_true,
                predictions,
                zero_division=0
            ),

            "f1_score": f1_score(
                y_true,
                predictions,
                zero_division=0
            ),

            "flagged_order_pct": (
                100 * predictions.mean()
            ),

            "distance_from_default": (
                abs(threshold - 0.5)
            )
        })

    results = pd.DataFrame(records)

    best = results.sort_values(

        [
            "f1_score",
            "precision",
            "distance_from_default"
        ],

        ascending=[False, False, True]

    ).iloc[0]

    return float(best["threshold"]), results


# ============================================================
# 6. HISTORICAL BASELINE MODELS
# ============================================================

training_late_rate = float(
    targets["train"].mean()
)

majority_class = int(
    training_late_rate >= 0.5
)

probability_predictions = {}

model_information = {}

baseline_models = [

    "Majority Class Baseline",

    "Historical Probability Baseline",

    "Shipping Mode Baseline"
]

for model in baseline_models:

    model_information[model] = {

        "model_family": "Baseline",

        "feature_set": (
            "Shipping Mode Only"
            if model == "Shipping Mode Baseline"
            else "None"
        )
    }

# Shipping mode risk is learned from training data only.

shipping_training = datasets["train"].copy()

shipping_training["shipping_mode"] = (

    shipping_training["shipping_mode"]

    .fillna("__MISSING__")

    .astype(str)
)

shipping_risk = shipping_training.groupby(
    "shipping_mode"
)[TARGET].agg(
    ["size", "sum", "mean"]
).reset_index()

shipping_risk.columns = [

    "shipping_mode",

    "training_orders",

    "training_late_orders",

    "late_probability"
]

shipping_probability_map = dict(zip(

    shipping_risk["shipping_mode"],

    shipping_risk["late_probability"]
))

shipping_risk.to_csv(

    REPORTS_DIR / "shipping_baseline_probabilities.csv",

    index=False
)

for split in SPLITS:

    n = len(targets[split])

    probability_predictions[
        ("Majority Class Baseline", split)
    ] = np.full(
        n,
        majority_class,
        dtype=float
    )

    probability_predictions[
        ("Historical Probability Baseline", split)
    ] = np.full(
        n,
        training_late_rate,
        dtype=float
    )

    shipping_probabilities = (

        datasets[split]["shipping_mode"]

        .fillna("__MISSING__")

        .astype(str)

        .map(shipping_probability_map)

        .fillna(training_late_rate)

        .to_numpy(dtype=float)
    )

    probability_predictions[
        ("Shipping Mode Baseline", split)
    ] = shipping_probabilities

print("\nSHIPPING BASELINE PROBABILITIES")
print("-" * 70)

print(
    shipping_risk.round(5).to_string(index=False)
)


# ============================================================
# 7. LOGISTIC REGRESSION HYPERPARAMETER TUNING
# ============================================================

tuning_records = []
selected_parameters = {}
coefficient_records = {}

for feature_set in ["full", "restricted"]:

    print(
        f"\nTRAINING {feature_set.upper()} "
        "LOGISTIC REGRESSION"
    )

    X_train = matrices[(feature_set, "train")]

    X_validation = matrices[
        (feature_set, "validation")
    ]

    y_train = targets["train"]

    y_validation = targets["validation"]

    candidates = []

    for c_value in C_VALUES:

        model = LogisticRegression(

            C=c_value,

            solver="lbfgs",

            max_iter=2000,

            random_state=RANDOM_STATE
        )

        model.fit(
            X_train,
            y_train
        )

        converged = bool(
            np.max(model.n_iter_) < model.max_iter
        )

        probabilities = model.predict_proba(
            X_validation
        )[:, 1]

        metrics = evaluate_model(

            y_validation,

            probabilities,

            threshold=0.5
        )

        record = {

            "feature_set": feature_set,

            "C": c_value,

            "iterations": int(
                np.max(model.n_iter_)
            ),

            "converged": converged,

            **metrics
        }

        tuning_records.append(record)

        if converged:

            candidates.append(
                (record, model)
            )

        print(

            f"C={c_value:<5} | "

            f"ROC-AUC={metrics['roc_auc']:.5f} | "

            f"AP={metrics['average_precision']:.5f} | "

            f"Brier={metrics['brier_score']:.5f} | "

            f"Converged={converged}"
        )

    if not candidates:

        raise RuntimeError(
            f"No converged models: {feature_set}"
        )

    best_record, best_model = sorted(

        candidates,

        key=lambda item: (

            -item[0]["average_precision"],

            -item[0]["roc_auc"],

            item[0]["brier_score"],

            item[0]["C"]
        )

    )[0]

    model_name = (
        f"Logistic Regression - "
        f"{feature_set.title()}"
    )

    model_path = (

        MODELS_DIR
        / f"late_delivery_logistic_{feature_set}.joblib"
    )

    joblib.dump(
        best_model,
        model_path
    )

    selected_parameters[feature_set] = {

        "C": best_record["C"],

        "validation_average_precision": (
            best_record["average_precision"]
        ),

        "validation_roc_auc": (
            best_record["roc_auc"]
        ),

        "validation_brier_score": (
            best_record["brier_score"]
        ),

        "model_file": str(
            model_path.relative_to(BASE_DIR)
        )
    }

    model_information[model_name] = {

        "model_family": "Logistic Regression",

        "feature_set": feature_set
    }

    for split in SPLITS:

        probability_predictions[
            (model_name, split)
        ] = best_model.predict_proba(

            matrices[(feature_set, split)]

        )[:, 1]

    feature_names = registry["pipelines"][
        f"{feature_set}_scaled"
    ]["transformed_features"]

    coefficients = best_model.coef_[0]

    coefficient_records[feature_set] = pd.DataFrame({

        "feature": feature_names,

        "coefficient": coefficients,

        "absolute_coefficient": np.abs(
            coefficients
        ),

        "odds_ratio": np.exp(
            np.clip(coefficients, -50, 50)
        )

    }).sort_values(

        "absolute_coefficient",

        ascending=False
    )

    print(
        f"Selected C: {best_record['C']}"
    )

tuning_results = pd.DataFrame(
    tuning_records
)

tuning_results.to_csv(

    REPORTS_DIR / "logistic_hyperparameter_tuning.csv",

    index=False
)


# ============================================================
# 8. THRESHOLD OPTIMIZATION
# ============================================================

threshold_records = []
threshold_tables = []
selected_thresholds = {}

for model_name in model_information:

    validation_probabilities = (
        probability_predictions[
            (model_name, "validation")
        ]
    )

    threshold, threshold_table = select_threshold(

        targets["validation"],

        validation_probabilities
    )

    selected_thresholds[model_name] = threshold

    threshold_table.insert(
        0,
        "model",
        model_name
    )

    threshold_tables.append(
        threshold_table
    )

    threshold_records.append({

        "model": model_name,

        "default_threshold": 0.5,

        "selected_threshold": threshold,

        "selection_dataset": "Validation",

        "selection_metric": "F1 Score"
    })

pd.concat(
    threshold_tables,
    ignore_index=True
).to_csv(

    REPORTS_DIR / "logistic_threshold_tuning.csv",

    index=False
)

threshold_summary = pd.DataFrame(
    threshold_records
)

threshold_summary.to_csv(

    REPORTS_DIR / "logistic_selected_thresholds.csv",

    index=False
)


# ============================================================
# 9. EVALUATE ALL MODELS
# ============================================================

metric_records = []
prediction_frames = []

for model_name, information in model_information.items():

    selected_threshold = selected_thresholds[
        model_name
    ]

    for split in ["validation", "test"]:

        probabilities = probability_predictions[
            (model_name, split)
        ]

        y_true = targets[split]

        for threshold_type, threshold in [

            ("Default", 0.5),

            ("Validation Optimized", selected_threshold)
        ]:

            metrics = evaluate_model(

                y_true,

                probabilities,

                threshold
            )

            metric_records.append({

                "model": model_name,

                **information,

                "dataset": split.title(),

                "threshold_type": threshold_type,

                **metrics
            })

        predictions = metadata[split].copy()

        predictions["model"] = model_name

        predictions["model_family"] = (
            information["model_family"]
        )

        predictions["feature_set"] = (
            information["feature_set"]
        )

        predictions["dataset"] = split.title()

        predictions["actual_late_delivery"] = y_true

        predictions["predicted_probability"] = (
            probabilities
        )

        predictions["default_prediction"] = (

            probabilities >= 0.5

        ).astype(int)

        predictions["selected_threshold"] = (
            selected_threshold
        )

        predictions["predicted_late_delivery"] = (

            probabilities >= selected_threshold

        ).astype(int)

        prediction_frames.append(predictions)

metrics = pd.DataFrame(metric_records)

predictions = pd.concat(

    prediction_frames,

    ignore_index=True
)

metrics.to_csv(

    REPORTS_DIR / "baseline_logistic_model_metrics.csv",

    index=False
)

predictions.to_csv(

    PROCESSED_DIR / "baseline_logistic_predictions.csv",

    index=False
)


# ============================================================
# 10. OPERATIONAL REVIEW CAPACITY ANALYSIS
# ============================================================

capacity_records = []

for model_name in model_information:

    for split in ["validation", "test"]:

        y_true = targets[split]

        probabilities = probability_predictions[
            (model_name, split)
        ]

        review_count = max(

            1,

            int(np.ceil(
                len(y_true) * REVIEW_CAPACITY
            ))
        )

        # Use a reproducible random tie-breaker.
        # Never break probability ties using actual outcomes.

        rng = np.random.default_rng(
            RANDOM_STATE
        )

        tie_breaker = rng.random(
            len(y_true)
        )

        ranked_indices = np.lexsort(

            (tie_breaker, -probabilities)
        )

        reviewed_indices = ranked_indices[
            :review_count
        ]

        captured_late_orders = int(
            y_true[reviewed_indices].sum()
        )

        total_late_orders = int(
            y_true.sum()
        )

        review_precision = (
            captured_late_orders / review_count
        )

        capture_rate = (
            captured_late_orders / total_late_orders
        )

        baseline_rate = y_true.mean()

        capacity_records.append({

            "model": model_name,

            "dataset": split.title(),

            "review_capacity_pct": (
                100 * REVIEW_CAPACITY
            ),

            "total_orders": len(y_true),

            "reviewed_orders": review_count,

            "captured_late_orders": (
                captured_late_orders
            ),

            "total_late_orders": total_late_orders,

            "review_precision_pct": (
                100 * review_precision
            ),

            "late_order_capture_pct": (
                100 * capture_rate
            ),

            "lift": (
                review_precision / baseline_rate
            )
        })

capacity_summary = pd.DataFrame(
    capacity_records
)

capacity_summary.to_csv(

    REPORTS_DIR / "baseline_logistic_review_capacity.csv",

    index=False
)


# ============================================================
# 11. STRUCTURAL PERIOD PERFORMANCE
# ============================================================

structural_records = []

test_predictions = predictions.loc[

    predictions["dataset"] == "Test"
]

for (model_name, period), frame in (
    test_predictions.groupby(
        ["model", "structural_period"]
    )
):

    if frame["actual_late_delivery"].nunique() < 2:

        continue

    result = evaluate_model(

        frame["actual_late_delivery"].to_numpy(),

        frame["predicted_probability"].to_numpy(),

        float(
            frame["selected_threshold"].iloc[0]
        )
    )

    structural_records.append({

        "model": model_name,

        "structural_period": period,

        **result
    })

structural_performance = pd.DataFrame(
    structural_records
)

structural_performance.to_csv(

    REPORTS_DIR
    / "baseline_logistic_structural_performance.csv",

    index=False
)


# ============================================================
# 12. EXPORT LOGISTIC REGRESSION COEFFICIENTS
# ============================================================

for feature_set, frame in coefficient_records.items():

    frame.to_csv(

        REPORTS_DIR
        / f"logistic_coefficients_{feature_set}.csv",

        index=False
    )


# ============================================================
# 13. MODEL LEADERBOARD
# ============================================================

validation_leaderboard = metrics.loc[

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

validation_leaderboard["validation_rank"] = (
    np.arange(
        1,
        len(validation_leaderboard) + 1
    )
)

validation_leaderboard.to_csv(

    REPORTS_DIR / "baseline_logistic_leaderboard.csv",

    index=False
)

selected_model = validation_leaderboard.iloc[0]

test_leaderboard = metrics.loc[

    (metrics["dataset"] == "Test")

    & (
        metrics["threshold_type"]
        == "Validation Optimized"
    )

].copy()

comparison_columns = [

    "model",

    "accuracy",

    "precision",

    "recall",

    "f1_score",

    "roc_auc",

    "average_precision",

    "brier_score"
]

print("\nVALIDATION MODEL LEADERBOARD")
print("-" * 70)

print(

    validation_leaderboard[comparison_columns]

    .round(4)

    .to_string(index=False)
)

print("\nTEST MODEL PERFORMANCE")
print("-" * 70)

print(

    test_leaderboard[comparison_columns]

    .round(4)

    .to_string(index=False)
)

print("\n20% OPERATIONAL REVIEW CAPACITY")
print("-" * 70)

print(

    capacity_summary.loc[
        capacity_summary["dataset"] == "Test"
    ]

    .round(4)

    .to_string(index=False)
)


# ============================================================
# 14. ROC CURVE VISUALIZATION
# ============================================================

fig, ax = plt.subplots(figsize=(10, 7))

for model_name in model_information:

    probabilities = probability_predictions[
        (model_name, "test")
    ]

    fpr, tpr, _ = roc_curve(

        targets["test"],

        probabilities
    )

    auc = roc_auc_score(

        targets["test"],

        probabilities
    )

    ax.plot(

        fpr,

        tpr,

        label=f"{model_name} ({auc:.3f})"
    )

ax.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    color="gray",

    label="Random ranking"
)

ax.set_title(
    "Baseline and Logistic Regression - Test ROC"
)

ax.set_xlabel("False positive rate")

ax.set_ylabel("True positive rate")

ax.legend(fontsize=8)

ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR / "39_logistic_roc_curves.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 15. PRECISION-RECALL CURVES
# ============================================================

fig, ax = plt.subplots(figsize=(10, 7))

for model_name in model_information:

    probabilities = probability_predictions[
        (model_name, "test")
    ]

    precision, recall, _ = precision_recall_curve(

        targets["test"],

        probabilities
    )

    ap = average_precision_score(

        targets["test"],

        probabilities
    )

    ax.step(

        recall,

        precision,

        where="post",

        label=f"{model_name} ({ap:.3f})"
    )

ax.axhline(

    targets["test"].mean(),

    linestyle="--",

    color="gray",

    label="Test prevalence"
)

ax.set_title(
    "Baseline and Logistic Regression - Precision Recall"
)

ax.set_xlabel("Recall")

ax.set_ylabel("Precision")

ax.legend(fontsize=8)

ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR
    / "40_logistic_precision_recall_curves.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 16. CONFUSION MATRICES
# ============================================================

for feature_set in ["full", "restricted"]:

    model_name = (
        f"Logistic Regression - "
        f"{feature_set.title()}"
    )

    probabilities = probability_predictions[
        (model_name, "test")
    ]

    predicted = (

        probabilities
        >= selected_thresholds[model_name]

    ).astype(int)

    cm = confusion_matrix(

        targets["test"],

        predicted,

        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(

        confusion_matrix=cm,

        display_labels=[
            "On-time / Early",
            "Late"
        ]
    )

    display.plot(

        ax=ax,

        cmap="Blues",

        colorbar=False,

        values_format="d"
    )

    ax.set_title(model_name)

    fig.tight_layout()

    fig.savefig(

        REPORTS_DIR
        / f"41_logistic_confusion_{feature_set}.png",

        dpi=150,

        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 17. PROBABILITY CALIBRATION
# ============================================================

fig, ax = plt.subplots(figsize=(9, 7))

for model_name in [

    "Historical Probability Baseline",

    "Shipping Mode Baseline",

    "Logistic Regression - Full",

    "Logistic Regression - Restricted"
]:

    probabilities = probability_predictions[
        (model_name, "test")
    ]

    observed, predicted = calibration_curve(

        targets["test"],

        probabilities,

        n_bins=10,

        strategy="quantile"
    )

    ax.plot(

        predicted,

        observed,

        marker="o",

        label=model_name
    )

ax.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    color="gray",

    label="Perfect calibration"
)

ax.set_title("Test Probability Calibration")

ax.set_xlabel("Mean predicted probability")

ax.set_ylabel("Observed late delivery frequency")

ax.legend(fontsize=8)

ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR / "42_logistic_calibration.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 18. OPERATIONAL LIFT VISUALIZATION
# ============================================================

capacity_test = capacity_summary.loc[

    capacity_summary["dataset"] == "Test"

].sort_values("lift", ascending=False)

fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.barh(

    capacity_test["model"],

    capacity_test["lift"]
)

ax.invert_yaxis()

ax.bar_label(

    bars,

    fmt="%.2fx",

    padding=4
)

ax.axvline(

    1,

    linestyle="--",

    color="gray",

    label="Random prioritization benchmark"
)

ax.set_xlim(

    0,

    max(1, capacity_test["lift"].max()) * 1.2
)

ax.set_title(
    "Late Delivery Risk Lift at 20% Review Capacity"
)

ax.set_xlabel("Lift")

ax.legend()

ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR / "43_logistic_operational_lift.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 19. VERIFY SAVED LOGISTIC MODELS
# ============================================================

reload_records = []

for feature_set, parameters in (
    selected_parameters.items()
):

    model = joblib.load(

        BASE_DIR / parameters["model_file"]
    )

    reproduced = model.predict_proba(

        matrices[(feature_set, "validation")]

    )[:, 1]

    expected = probability_predictions[

        (
            f"Logistic Regression - "
            f"{feature_set.title()}",

            "validation"
        )
    ]

    maximum_difference = float(

        np.max(
            np.abs(reproduced - expected)
        )
    )

    reload_records.append({

        "feature_set": feature_set,

        "maximum_probability_difference": (
            maximum_difference
        ),

        "passed": maximum_difference <= 1e-10
    })

reload_validation = pd.DataFrame(
    reload_records
)

reload_validation.to_csv(

    REPORTS_DIR / "logistic_model_reload_validation.csv",

    index=False
)

if not reload_validation["passed"].all():

    raise RuntimeError(
        "Saved model verification failed."
    )


# ============================================================
# 20. SAVE MODEL REGISTRY
# ============================================================

model_registry = {

    "project": "Supply Chain Operations Control Tower",

    "module": "Late Delivery Risk Prediction",

    "stage": "Baseline and Logistic Regression",

    "target": TARGET,

    "random_state": RANDOM_STATE,

    "training_late_rate": training_late_rate,

    "majority_class": majority_class,

    "shipping_probability_map": (
        shipping_probability_map
    ),

    "unknown_shipping_mode_probability": (
        training_late_rate
    ),

    "selected_logistic_parameters": (
        selected_parameters
    ),

    "selected_thresholds": selected_thresholds,

    "review_capacity": REVIEW_CAPACITY,

    "model_selection_dataset": "Validation",

    "model_selection_metric": "Average Precision",

    "threshold_selection_metric": "F1 Score",

    "current_validation_champion": (
        selected_model["model"]
    ),

    "champion_validation_average_precision": float(

        selected_model["average_precision"]
    ),

    "champion_validation_roc_auc": float(

        selected_model["roc_auc"]
    ),

    "limitations": [

        "Models are trained on non-canceled orders.",

        "Shipping date is an outcome availability proxy.",

        "Shipping mode may contain dataset-specific artifacts.",

        "Financial feature availability is assumed.",

        "The test period is a retrospective stress test.",

        "The 20 percent review capacity is illustrative.",

        "Identified late orders are not necessarily preventable.",

        "Operational savings have not been established.",

        "Logistic coefficients represent associations, "
        "not causal effects.",

        "Only load trusted locally generated joblib files."
    ]
}

with open(

    MODELS_DIR / "baseline_logistic_registry.json",

    "w"

) as file:

    json.dump(

        model_registry,

        file,

        indent=4,

        allow_nan=False
    )


# ============================================================
# 21. FINAL EXECUTION SUMMARY
# ============================================================

print("\nFINAL MODEL DEVELOPMENT SUMMARY")
print("-" * 70)

print(
    f"Training orders: "
    f"{len(targets['train']):,}"
)

print(
    f"Validation orders: "
    f"{len(targets['validation']):,}"
)

print(
    f"Test orders: "
    f"{len(targets['test']):,}"
)

print(
    f"Baseline models: "
    f"{len(baseline_models)}"
)

print("Selected Logistic Regression models: 2")

print(
    f"Hyperparameter configurations: "
    f"{len(tuning_results)}"
)

print(
    f"Model evaluations: "
    f"{len(metrics)}"
)

print(
    f"Prediction records: "
    f"{len(predictions):,}"
)

print(
    f"Verified saved models: "
    f"{reload_validation['passed'].sum()}"
)

print(
    f"Current validation champion: "
    f"{selected_model['model']}"
)

print(
    f"Champion validation ROC-AUC: "
    f"{selected_model['roc_auc']:.5f}"
)

print(
    f"Champion validation average precision: "
    f"{selected_model['average_precision']:.5f}"
)

print("\n" + "=" * 70)

print(
    "BASELINE AND LOGISTIC REGRESSION COMPLETED"
)

print("=" * 70)
