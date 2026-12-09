
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Random Forest and XGBoost Classification
# ============================================================

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import sparse

from sklearn.ensemble import RandomForestClassifier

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
    roc_curve,
    precision_recall_curve
)

from xgboost import XGBClassifier


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

RANDOM_STATE = 42
REVIEW_CAPACITY = 0.20

# Limit parallel workers for MacBook memory and CPU usage.
N_JOBS = 2

SPLITS = ["train", "validation", "test"]

FEATURE_SETS = ["full", "restricted"]

print("=" * 70)
print("RANDOM FOREST AND XGBOOST CLASSIFICATION")
print("=" * 70)

start_time = time.perf_counter()


# ============================================================
# 2. LOAD EXISTING REGISTRIES
# ============================================================

with open(
    MODELS_DIR / "late_delivery_preprocessing_registry.json"
) as file:

    preprocessing_registry = json.load(file)

with open(
    MODELS_DIR / "baseline_logistic_registry.json"
) as file:

    baseline_registry = json.load(file)

TARGET = preprocessing_registry["target"]

baseline_metrics = pd.read_csv(
    REPORTS_DIR / "baseline_logistic_model_metrics.csv"
)

baseline_capacity = pd.read_csv(
    REPORTS_DIR / "baseline_logistic_review_capacity.csv"
)

baseline_predictions = pd.read_csv(
    PROCESSED_DIR / "baseline_logistic_predictions.csv",
    parse_dates=["order_date"]
)

print("\nPREVIOUS VALIDATION CHAMPION")

print(
    baseline_registry["current_validation_champion"]
)

print(
    "Average Precision:",
    round(
        baseline_registry[
            "champion_validation_average_precision"
        ],
        5
    )
)


# ============================================================
# 3. LOAD UN SCALED FEATURE MATRICES
# ============================================================

matrices = {}
targets = {}
metadata = {}

for split in SPLITS:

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

    eligible = pd.read_csv(

        PROCESSED_DIR
        / f"late_delivery_eligible_{split}.csv"
    )

    if not np.array_equal(
        eligible[TARGET].to_numpy(),
        targets[split]
    ):

        raise ValueError(
            f"Target alignment failed: {split}"
        )

    if not np.array_equal(
        eligible["order_id"].to_numpy(),
        metadata[split]["order_id"].to_numpy()
    ):

        raise ValueError(
            f"Metadata alignment failed: {split}"
        )

    for feature_set in FEATURE_SETS:

        matrix = sparse.load_npz(

            PROCESSED_DIR
            / (
                f"late_delivery_{feature_set}_"
                f"unscaled_{split}.npz"
            )

        ).tocsr().astype(np.float32)

        expected_features = (
            preprocessing_registry["pipelines"][
                f"{feature_set}_unscaled"
            ]["transformed_feature_count"]
        )

        if matrix.shape != (
            len(targets[split]),
            expected_features
        ):

            raise ValueError(
                f"Invalid matrix: {feature_set}, {split}"
            )

        if not np.isfinite(matrix.data).all():

            raise ValueError(
                "Non-finite feature values detected."
            )

        matrices[(feature_set, split)] = matrix

        print(
            f"{feature_set.title()} | "
            f"{split.title()} | "
            f"{matrix.shape}"
        )


# ============================================================
# 4. EVALUATION FUNCTIONS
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
            "Probabilities outside valid range."
        )

    predicted = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(

        y_true,

        predicted,

        labels=[0, 1]

    ).ravel()

    return {

        "observations": len(y_true),

        "threshold": float(threshold),

        "accuracy": accuracy_score(
            y_true, predicted
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, predicted
        ),

        "precision": precision_score(
            y_true, predicted, zero_division=0
        ),

        "recall": recall_score(
            y_true, predicted, zero_division=0
        ),

        "f1_score": f1_score(
            y_true, predicted, zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),

        "average_precision": average_precision_score(
            y_true, probabilities
        ),

        "brier_score": brier_score_loss(
            y_true, probabilities
        ),

        "log_loss": log_loss(
            y_true, probabilities, labels=[0, 1]
        ),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_positives": int(tp),

        "flagged_orders": int(predicted.sum()),

        "flagged_order_pct": (
            100 * predicted.mean()
        )
    }


# ============================================================
# 5. VALIDATION THRESHOLD OPTIMIZATION
# ============================================================

def select_threshold(y_true, probabilities):

    records = []

    thresholds = np.unique(
        np.concatenate([
            np.arange(0.05, 0.96, 0.01),
            [0.5]
        ])
    )

    for threshold in thresholds:

        predicted = (
            probabilities >= threshold
        ).astype(int)

        records.append({

            "threshold": float(threshold),

            "precision": precision_score(
                y_true,
                predicted,
                zero_division=0
            ),

            "recall": recall_score(
                y_true,
                predicted,
                zero_division=0
            ),

            "f1_score": f1_score(
                y_true,
                predicted,
                zero_division=0
            ),

            "flagged_order_pct": (
                100 * predicted.mean()
            ),

            "distance_from_default": (
                abs(threshold - 0.5)
            )
        })

    table = pd.DataFrame(records)

    best = table.sort_values(

        [
            "f1_score",
            "precision",
            "distance_from_default"
        ],

        ascending=[False, False, True]

    ).iloc[0]

    return float(best["threshold"]), table


# ============================================================
# 6. HYPERPARAMETER CONFIGURATIONS
# ============================================================

random_forest_configs = [

    {
        "n_estimators": 100,
        "max_depth": 6,
        "min_samples_leaf": 20
    },

    {
        "n_estimators": 150,
        "max_depth": 10,
        "min_samples_leaf": 10
    },

    {
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_leaf": 5
    }
]

xgboost_configs = [

    {
        "n_estimators": 100,
        "max_depth": 2,
        "learning_rate": 0.05
    },

    {
        "n_estimators": 150,
        "max_depth": 3,
        "learning_rate": 0.05
    },

    {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.03
    }
]

algorithm_configs = {

    "Random Forest": random_forest_configs,

    "XGBoost": xgboost_configs
}


# ============================================================
# 7. MODEL FACTORY
# ============================================================

def build_model(algorithm, parameters):

    if algorithm == "Random Forest":

        return RandomForestClassifier(

            **parameters,

            random_state=RANDOM_STATE,

            n_jobs=N_JOBS,

            max_features="sqrt",

            class_weight=None
        )

    if algorithm == "XGBoost":

        return XGBClassifier(

            **parameters,

            objective="binary:logistic",

            eval_metric="logloss",

            tree_method="hist",

            subsample=0.8,

            colsample_bytree=0.8,

            reg_lambda=1.0,

            min_child_weight=5,

            random_state=RANDOM_STATE,

            n_jobs=N_JOBS,

            verbosity=0
        )

    raise ValueError(
        f"Unsupported algorithm: {algorithm}"
    )


# ============================================================
# 8. TRAIN AND SELECT MODELS
# ============================================================

tuning_records = []
selected_models = {}
model_information = {}
probability_predictions = {}
feature_importance_records = []

for algorithm, configurations in (
    algorithm_configs.items()
):

    for feature_set in FEATURE_SETS:

        model_name = (
            f"{algorithm} - {feature_set.title()}"
        )

        print("\n" + "=" * 70)
        print(f"TRAINING {model_name.upper()}")
        print("=" * 70)

        X_train = matrices[
            (feature_set, "train")
        ]

        X_validation = matrices[
            (feature_set, "validation")
        ]

        # XGBoost treats absent sparse entries as missing.
        # Convert to dense so encoded zeros remain zeros.
        # The current matrices are small enough for this.

        if algorithm == "XGBoost":

            X_train = X_train.toarray()

            X_validation = X_validation.toarray()

        candidates = []

        for config_id, parameters in enumerate(
            configurations,
            start=1
        ):

            fit_start = time.perf_counter()

            model = build_model(
                algorithm,
                parameters
            )

            model.fit(
                X_train,
                targets["train"]
            )

            fit_seconds = (
                time.perf_counter() - fit_start
            )

            probabilities = model.predict_proba(
                X_validation
            )[:, 1]

            result = evaluate_model(

                targets["validation"],

                probabilities,

                threshold=0.5
            )

            record = {

                "model": model_name,

                "algorithm": algorithm,

                "feature_set": feature_set,

                "configuration_id": config_id,

                "parameters": json.dumps(parameters),

                "training_seconds": fit_seconds,

                **result
            }

            tuning_records.append(record)

            candidates.append(
                (record, model, parameters)
            )

            print(

                f"Configuration {config_id} | "

                f"AP={result['average_precision']:.5f} | "

                f"AUC={result['roc_auc']:.5f} | "

                f"Brier={result['brier_score']:.5f} | "

                f"Time={fit_seconds:.1f}s"
            )

        best_record, best_model, best_parameters = (
            sorted(

                candidates,

                key=lambda item: (

                    -item[0]["average_precision"],

                    -item[0]["roc_auc"],

                    item[0]["brier_score"],

                    item[0]["configuration_id"]
                )

            )[0]
        )

        algorithm_slug = (
            algorithm.lower().replace(" ", "_")
        )

        model_path = (

            MODELS_DIR
            / (
                f"late_delivery_{algorithm_slug}_"
                f"{feature_set}.joblib"
            )
        )

        joblib.dump(
            best_model,
            model_path
        )

        selected_models[model_name] = {

            "algorithm": algorithm,

            "feature_set": feature_set,

            "parameters": best_parameters,

            "model_file": str(
                model_path.relative_to(BASE_DIR)
            ),

            "preprocessing_pipeline": (
                f"{feature_set}_unscaled"
            ),

            "input_format": (
                "dense"
                if algorithm == "XGBoost"
                else "sparse"
            ),

            "validation_average_precision": float(
                best_record["average_precision"]
            ),

            "validation_roc_auc": float(
                best_record["roc_auc"]
            ),

            "validation_brier_score": float(
                best_record["brier_score"]
            )
        }

        model_information[model_name] = {

            "model_family": algorithm,

            "feature_set": feature_set
        }

        for split in ["validation", "test"]:

            X = matrices[
                (feature_set, split)
            ]

            if algorithm == "XGBoost":

                X = X.toarray()

            probability_predictions[
                (model_name, split)
            ] = best_model.predict_proba(X)[:, 1]

        feature_names = (
            preprocessing_registry["pipelines"][
                f"{feature_set}_unscaled"
            ]["transformed_features"]
        )

        importance = best_model.feature_importances_

        for feature, value in zip(
            feature_names,
            importance
        ):

            feature_importance_records.append({

                "model": model_name,

                "algorithm": algorithm,

                "feature_set": feature_set,

                "feature": feature,

                "importance": float(value),

                "importance_method": (
                    "Impurity reduction"
                    if algorithm == "Random Forest"
                    else "Gain"
                )
            })

        print(
            "Selected parameters:",
            best_parameters
        )

        del candidates, best_model, model
        del X_train, X_validation


# ============================================================
# 9. SAVE HYPERPARAMETER TUNING RESULTS
# ============================================================

tuning_results = pd.DataFrame(
    tuning_records
)

tuning_results.to_csv(

    REPORTS_DIR / "tree_model_hyperparameter_tuning.csv",

    index=False
)

feature_importance = pd.DataFrame(
    feature_importance_records
)

feature_importance["rank"] = (

    feature_importance.groupby("model")["importance"]

    .rank(
        method="min",
        ascending=False
    )

    .astype(int)
)

feature_importance = feature_importance.sort_values(
    ["model", "rank", "feature"]
)

feature_importance.to_csv(

    REPORTS_DIR / "tree_model_feature_importance.csv",

    index=False
)


# ============================================================
# 10. OPTIMIZE CLASSIFICATION THRESHOLDS
# ============================================================

selected_thresholds = {}
threshold_tables = []

for model_name in selected_models:

    threshold, table = select_threshold(

        targets["validation"],

        probability_predictions[
            (model_name, "validation")
        ]
    )

    selected_thresholds[model_name] = threshold

    selected_models[model_name][
        "selected_threshold"
    ] = threshold

    table.insert(
        0,
        "model",
        model_name
    )

    threshold_tables.append(table)

pd.concat(
    threshold_tables,
    ignore_index=True
).to_csv(

    REPORTS_DIR / "tree_model_threshold_tuning.csv",

    index=False
)

pd.DataFrame([

    {
        "model": model,

        "default_threshold": 0.5,

        "selected_threshold": threshold,

        "selection_dataset": "Validation",

        "selection_metric": "F1 Score"
    }

    for model, threshold in selected_thresholds.items()

]).to_csv(

    REPORTS_DIR / "tree_model_selected_thresholds.csv",

    index=False
)


# ============================================================
# 11. MODEL PERFORMANCE AND PREDICTIONS
# ============================================================

metric_records = []
prediction_frames = []

for model_name, information in (
    model_information.items()
):

    threshold = selected_thresholds[model_name]

    for split in ["validation", "test"]:

        probabilities = probability_predictions[
            (model_name, split)
        ]

        y_true = targets[split]

        for threshold_type, cutoff in [

            ("Default", 0.5),

            ("Validation Optimized", threshold)
        ]:

            result = evaluate_model(

                y_true,

                probabilities,

                cutoff
            )

            metric_records.append({

                "model": model_name,

                **information,

                "dataset": split.title(),

                "threshold_type": threshold_type,

                **result
            })

        frame = metadata[split].copy()

        frame["model"] = model_name

        frame["model_family"] = (
            information["model_family"]
        )

        frame["feature_set"] = (
            information["feature_set"]
        )

        frame["dataset"] = split.title()

        frame["actual_late_delivery"] = y_true

        frame["predicted_probability"] = probabilities

        frame["default_prediction"] = (

            probabilities >= 0.5

        ).astype(int)

        frame["selected_threshold"] = threshold

        frame["predicted_late_delivery"] = (

            probabilities >= threshold

        ).astype(int)

        prediction_frames.append(frame)

tree_metrics = pd.DataFrame(
    metric_records
)

tree_predictions = pd.concat(

    prediction_frames,

    ignore_index=True
)

tree_metrics.to_csv(

    REPORTS_DIR / "tree_model_metrics.csv",

    index=False
)

tree_predictions.to_csv(

    PROCESSED_DIR / "tree_model_predictions.csv",

    index=False
)


# ============================================================
# 12. OPERATIONAL REVIEW CAPACITY
# ============================================================

capacity_records = []

for model_name in selected_models:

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

        rng = np.random.default_rng(
            RANDOM_STATE
        )

        tie_breaker = rng.random(
            len(y_true)
        )

        ranked = np.lexsort(
            (tie_breaker, -probabilities)
        )

        reviewed = ranked[:review_count]

        captured = int(
            y_true[reviewed].sum()
        )

        total_late = int(
            y_true.sum()
        )

        review_precision = (
            captured / review_count
        )

        capacity_records.append({

            "model": model_name,

            "dataset": split.title(),

            "review_capacity_pct": (
                100 * REVIEW_CAPACITY
            ),

            "total_orders": len(y_true),

            "reviewed_orders": review_count,

            "captured_late_orders": captured,

            "total_late_orders": total_late,

            "review_precision_pct": (
                100 * review_precision
            ),

            "late_order_capture_pct": (
                100 * captured / total_late
            ),

            "lift": (
                review_precision / y_true.mean()
            )
        })

tree_capacity = pd.DataFrame(
    capacity_records
)

tree_capacity.to_csv(

    REPORTS_DIR / "tree_model_review_capacity.csv",

    index=False
)


# ============================================================
# 13. COMBINE ALL MODEL RESULTS
# ============================================================

all_metrics = pd.concat(

    [baseline_metrics, tree_metrics],

    ignore_index=True
)

all_predictions = pd.concat(

    [baseline_predictions, tree_predictions],

    ignore_index=True
)

all_capacity = pd.concat(

    [baseline_capacity, tree_capacity],

    ignore_index=True
)

if all_predictions.duplicated(
    ["model", "dataset", "order_id"]
).any():

    raise ValueError(
        "Duplicate model predictions detected."
    )

all_metrics.to_csv(

    REPORTS_DIR / "all_classification_model_metrics.csv",

    index=False
)

all_predictions.to_csv(

    PROCESSED_DIR / "all_classification_predictions.csv",

    index=False
)

all_capacity.to_csv(

    REPORTS_DIR / "all_classification_review_capacity.csv",

    index=False
)


# ============================================================
# 14. VALIDATION LEADERBOARD
# ============================================================

leaderboard = all_metrics.loc[

    (all_metrics["dataset"] == "Validation")

    & (
        all_metrics["threshold_type"]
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

leaderboard.to_csv(

    REPORTS_DIR / "classification_validation_leaderboard.csv",

    index=False
)

champion = leaderboard.iloc[0]

champion_name = champion["model"]

test_results = all_metrics.loc[

    (all_metrics["dataset"] == "Test")

    & (
        all_metrics["threshold_type"]
        == "Validation Optimized"
    )

].copy()

test_results = test_results.merge(

    leaderboard[["model", "validation_rank"]],

    on="model",

    validate="one_to_one"
).sort_values("validation_rank")

test_results.to_csv(

    REPORTS_DIR / "classification_test_performance.csv",

    index=False
)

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

    leaderboard[comparison_columns]

    .round(4)

    .to_string(index=False)
)

print("\nTEST MODEL PERFORMANCE")
print("-" * 70)

print(

    test_results[comparison_columns]

    .round(4)

    .to_string(index=False)
)


# ============================================================
# 15. SHIPPING FEATURE SENSITIVITY
# ============================================================

sensitivity_records = []

for dataset_name in ["Validation", "Test"]:

    current = all_metrics.loc[

        (all_metrics["dataset"] == dataset_name)

        & (
            all_metrics["threshold_type"]
            == "Validation Optimized"
        )
    ]

    for algorithm in [

        "Logistic Regression",

        "Random Forest",

        "XGBoost"
    ]:

        full = current.loc[

            current["model"]
            == f"{algorithm} - Full"

        ].iloc[0]

        restricted = current.loc[

            current["model"]
            == f"{algorithm} - Restricted"

        ].iloc[0]

        sensitivity_records.append({

            "algorithm": algorithm,

            "dataset": dataset_name,

            "full_roc_auc": full["roc_auc"],

            "restricted_roc_auc": (
                restricted["roc_auc"]
            ),

            "roc_auc_difference": (

                full["roc_auc"]
                - restricted["roc_auc"]
            ),

            "full_average_precision": (
                full["average_precision"]
            ),

            "restricted_average_precision": (
                restricted["average_precision"]
            ),

            "average_precision_difference": (

                full["average_precision"]

                - restricted["average_precision"]
            )
        })

sensitivity = pd.DataFrame(
    sensitivity_records
)

sensitivity.to_csv(

    REPORTS_DIR / "classification_shipping_sensitivity.csv",

    index=False
)

print("\nSHIPPING FEATURE SENSITIVITY")
print("-" * 70)

print(
    sensitivity.round(4).to_string(index=False)
)


# ============================================================
# 16. STRUCTURAL PERIOD PERFORMANCE
# ============================================================

structural_records = []

test_predictions = all_predictions.loc[

    all_predictions["dataset"] == "Test"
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

pd.DataFrame(
    structural_records
).to_csv(

    REPORTS_DIR
    / "classification_structural_performance.csv",

    index=False
)


# ============================================================
# 17. BASELINE IMPROVEMENT ANALYSIS
# ============================================================

improvement_records = []

for dataset_name in ["Validation", "Test"]:

    current = all_metrics.loc[

        (all_metrics["dataset"] == dataset_name)

        & (
            all_metrics["threshold_type"]
            == "Validation Optimized"
        )
    ]

    shipping_baseline = current.loc[

        current["model"] == "Shipping Mode Baseline"

    ].iloc[0]

    for _, row in current.iterrows():

        improvement_records.append({

            "model": row["model"],

            "dataset": dataset_name,

            "average_precision": (
                row["average_precision"]
            ),

            "shipping_baseline_average_precision": (
                shipping_baseline["average_precision"]
            ),

            "average_precision_gain_pp": (

                100 * (

                    row["average_precision"]

                    - shipping_baseline[
                        "average_precision"
                    ]
                )
            ),

            "roc_auc_gain_pp": (

                100 * (

                    row["roc_auc"]

                    - shipping_baseline["roc_auc"]
                )
            ),

            "brier_score_improvement": (

                shipping_baseline["brier_score"]

                - row["brier_score"]
            )
        })

improvement = pd.DataFrame(
    improvement_records
)

improvement.to_csv(

    REPORTS_DIR
    / "classification_shipping_baseline_improvement.csv",

    index=False
)


# ============================================================
# 18. LEADERBOARD VISUALIZATION
# ============================================================

plot_data = leaderboard.sort_values(
    "average_precision",
    ascending=True
)

fig, ax = plt.subplots(figsize=(12, 7))

bars = ax.barh(

    plot_data["model"],

    plot_data["average_precision"]
)

ax.bar_label(
    bars,
    fmt="%.3f",
    padding=4
)

ax.set_xlim(0, 1.1)

ax.set_title(
    "Validation Average Precision - All Classification Models"
)

ax.set_xlabel("Average Precision")

ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR / "44_classification_model_leaderboard.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 19. ROC CURVES
# ============================================================

fig, ax = plt.subplots(figsize=(11, 8))

for model_name, frame in (
    test_predictions.groupby("model")
):

    fpr, tpr, _ = roc_curve(

        frame["actual_late_delivery"],

        frame["predicted_probability"]
    )

    auc = roc_auc_score(

        frame["actual_late_delivery"],

        frame["predicted_probability"]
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

    color="gray"
)

ax.set_title(
    "Test ROC Curves - All Classification Models"
)

ax.set_xlabel("False positive rate")

ax.set_ylabel("True positive rate")

ax.legend(fontsize=8)

ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR / "45_all_classification_roc_curves.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 20. PRECISION RECALL CURVES
# ============================================================

fig, ax = plt.subplots(figsize=(11, 8))

for model_name, frame in (
    test_predictions.groupby("model")
):

    precision, recall, _ = precision_recall_curve(

        frame["actual_late_delivery"],

        frame["predicted_probability"]
    )

    ap = average_precision_score(

        frame["actual_late_delivery"],

        frame["predicted_probability"]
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
    "Test Precision Recall - All Classification Models"
)

ax.set_xlabel("Recall")

ax.set_ylabel("Precision")

ax.legend(fontsize=8)

ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR
    / "46_all_classification_precision_recall.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 21. SHIPPING FEATURE SENSITIVITY VISUALIZATION
# ============================================================

plot_data = sensitivity.loc[

    sensitivity["dataset"] == "Validation"
]

positions = np.arange(
    len(plot_data)
)

width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(

    positions - width / 2,

    plot_data["full_average_precision"],

    width,

    label="Full features"
)

ax.bar(

    positions + width / 2,

    plot_data["restricted_average_precision"],

    width,

    label="Without shipping features"
)

ax.set_xticks(
    positions,
    plot_data["algorithm"]
)

ax.set_ylim(0, 1)

ax.set_ylabel("Average Precision")

ax.set_title(
    "Validation Shipping Feature Sensitivity"
)

ax.legend()

ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR
    / "47_classification_shipping_sensitivity.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 22. TREE MODEL FEATURE IMPORTANCE
# ============================================================

for model_name, frame in (
    feature_importance.groupby("model")
):

    top_features = frame.nlargest(

        15,

        "importance"

    ).sort_values("importance")

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.barh(

        top_features["feature"],

        top_features["importance"]
    )

    ax.set_title(
        f"{model_name} - Feature Importance"
    )

    ax.set_xlabel(
        "Model-specific feature importance"
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    slug = (

        model_name.lower()

        .replace(" - ", "_")

        .replace(" ", "_")
    )

    fig.savefig(

        REPORTS_DIR
        / f"48_feature_importance_{slug}.png",

        dpi=150,

        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 23. OPERATIONAL REVIEW CAPACITY VISUALIZATION
# ============================================================

capacity_test = all_capacity.loc[

    all_capacity["dataset"] == "Test"

].sort_values("lift")

fig, ax = plt.subplots(figsize=(12, 7))

bars = ax.barh(

    capacity_test["model"],

    capacity_test["lift"]
)

ax.bar_label(

    bars,

    fmt="%.2fx",

    padding=4
)

ax.axvline(

    1,

    linestyle="--",

    color="gray",

    label="Random prioritization"
)

ax.set_xlim(

    0,

    max(1, capacity_test["lift"].max()) * 1.2
)

ax.set_title(
    "Operational Lift at 20% Review Capacity"
)

ax.set_xlabel("Lift")

ax.legend()

ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR / "49_classification_operational_lift.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 24. VERIFY SAVED TREE MODELS
# ============================================================

reload_records = []

for model_name, details in (
    selected_models.items()
):

    loaded = joblib.load(

        BASE_DIR / details["model_file"]
    )

    X = matrices[

        (details["feature_set"], "validation")
    ]

    if details["input_format"] == "dense":

        X = X.toarray()

    reproduced = loaded.predict_proba(X)[:, 1]

    expected = probability_predictions[

        (model_name, "validation")
    ]

    maximum_difference = float(

        np.max(
            np.abs(reproduced - expected)
        )
    )

    reload_records.append({

        "model": model_name,

        "maximum_probability_difference": (
            maximum_difference
        ),

        "passed": maximum_difference <= 1e-8
    })

reload_validation = pd.DataFrame(
    reload_records
)

reload_validation.to_csv(

    REPORTS_DIR / "tree_model_reload_validation.csv",

    index=False
)

if not reload_validation["passed"].all():

    raise RuntimeError(
        "Saved model verification failed."
    )


# ============================================================
# 25. EXPORT MODEL REGISTRY
# ============================================================

champion_test = test_results.loc[

    test_results["model"] == champion_name

].iloc[0]

registry = {

    "project": "Supply Chain Operations Control Tower",

    "module": "Late Delivery Risk Prediction",

    "stage": "Tree Based Classification",

    "target": TARGET,

    "random_state": RANDOM_STATE,

    "review_capacity": REVIEW_CAPACITY,

    "selected_models": selected_models,

    "selected_thresholds": selected_thresholds,

    "model_selection_dataset": "Validation",

    "model_selection_metric": "Average Precision",

    "threshold_selection_metric": "F1 Score",

    "current_validation_champion": champion_name,

    "champion_validation_average_precision": float(
        champion["average_precision"]
    ),

    "champion_validation_roc_auc": float(
        champion["roc_auc"]
    ),

    "champion_test_average_precision": float(
        champion_test["average_precision"]
    ),

    "champion_test_roc_auc": float(
        champion_test["roc_auc"]
    ),

    "limitations": [

        "Model selection uses validation data only.",

        "The test period is a retrospective stress test.",

        "Shipping date is an outcome availability proxy.",

        "Financial feature availability is assumed.",

        "Predictions are conditional on non-cancellation.",

        "Shipping features may reflect dataset artifacts.",

        "Feature importance does not establish causality.",

        "Random Forest and XGBoost importance values "
        "are not directly comparable.",

        "The review capacity is illustrative.",

        "Identified late deliveries are not necessarily "
        "preventable.",

        "XGBoost uses dense inputs to preserve encoded zeros.",

        "Only load trusted locally generated joblib files."
    ]
}

with open(

    MODELS_DIR / "tree_classification_registry.json",

    "w"

) as file:

    json.dump(

        registry,

        file,

        indent=4,

        allow_nan=False
    )


# ============================================================
# 26. FINAL EXECUTION SUMMARY
# ============================================================

elapsed = (
    time.perf_counter() - start_time
)

print("\n20% OPERATIONAL REVIEW CAPACITY")
print("-" * 70)

print(

    all_capacity.loc[
        all_capacity["dataset"] == "Test"
    ]

    .round(4)

    .to_string(index=False)
)

print("\nFINAL TREE MODEL DEVELOPMENT SUMMARY")
print("-" * 70)

print(
    f"Training orders: {len(targets['train']):,}"
)

print(
    f"Validation orders: {len(targets['validation']):,}"
)

print(
    f"Test orders: {len(targets['test']):,}"
)

print(
    f"Tree model configurations: {len(tuning_results)}"
)

print(
    f"Selected tree models: {len(selected_models)}"
)

print(
    f"Total classification models: "
    f"{all_metrics['model'].nunique()}"
)

print(
    f"Total model evaluations: {len(all_metrics)}"
)

print(
    f"Total prediction records: {len(all_predictions):,}"
)

print(
    f"Verified tree models: "
    f"{reload_validation['passed'].sum()}"
)

print(
    f"Validation champion: {champion_name}"
)

print(
    f"Champion validation AP: "
    f"{champion['average_precision']:.5f}"
)

print(
    f"Champion test AP: "
    f"{champion_test['average_precision']:.5f}"
)

print(
    f"Champion test ROC-AUC: "
    f"{champion_test['roc_auc']:.5f}"
)

print(
    f"Execution time: {elapsed / 60:.2f} minutes"
)

print("\n" + "=" * 70)
print("RANDOM FOREST AND XGBOOST COMPLETED")
print("=" * 70)
