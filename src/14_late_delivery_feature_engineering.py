
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Late Delivery Feature Engineering
# ============================================================

from pathlib import Path
import json

import numpy as np
import pandas as pd
import duckdb
import joblib

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from scipy import sparse

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import mutual_info_classif


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

PSI_WARNING = 0.10
PSI_CRITICAL = 0.25

EPSILON = 0.000001

print("=" * 70)
print("LATE DELIVERY FEATURE ENGINEERING")
print("=" * 70)


# ============================================================
# 2. LOAD DATA AND FEATURE CONFIGURATION
# ============================================================

with open(
    MODELS_DIR / "late_delivery_feature_config.json"
) as file:

    config = json.load(file)

TARGET = config["target"]

CATEGORICAL_FEATURES = config["categorical_features"]
NUMERIC_FEATURES = config["numeric_features"]
FEATURE_COLUMNS = config["feature_columns"]

train = pd.read_csv(
    PROCESSED_DIR / "late_delivery_train.csv",
    parse_dates=["order_date"]
)

validation = pd.read_csv(
    PROCESSED_DIR / "late_delivery_validation.csv",
    parse_dates=["order_date"]
)

test = pd.read_csv(
    PROCESSED_DIR / "late_delivery_test.csv",
    parse_dates=["order_date"]
)

datasets = {
    "Train": train,
    "Validation": validation,
    "Test": test
}

print("\nDATASET SUMMARY")
print("-" * 70)

for name, frame in datasets.items():

    print(
        f"{name}: {len(frame):,} orders | "
        f"Late rate: {100 * frame[TARGET].mean():.2f}%"
    )

    required = set(
        FEATURE_COLUMNS + [TARGET, "order_id", "order_date"]
    )

    missing = required.difference(frame.columns)

    if missing:

        raise ValueError(
            f"{name} missing columns: {missing}"
        )

    if not frame[TARGET].isin([0, 1]).all():

        raise ValueError(f"Invalid target in {name}")

    if not frame["order_id"].is_unique:

        raise ValueError(f"Duplicate orders in {name}")

    for column in NUMERIC_FEATURES:

        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    for column in CATEGORICAL_FEATURES:

        frame[column] = frame[column].astype(object)

        frame[column] = frame[column].where(
            frame[column].notna(),
            np.nan
        )

if not (
    train["order_date"].max()
    < validation["order_date"].min()
    and validation["order_date"].max()
    < test["order_date"].min()
):

    raise ValueError("Chronological overlap detected.")

all_ids = pd.concat([
    train["order_id"],
    validation["order_id"],
    test["order_id"]
])

if not all_ids.is_unique:

    raise ValueError("Order overlap between datasets.")


# ============================================================
# 3. OUTCOME AVAILABILITY CHECK
# ============================================================

# Shipping date is used only for retrospective auditing.
# It must never become a predictive feature.
#
# Shipping date is not independently verified as the
# final delivery outcome availability timestamp.

with duckdb.connect(
    str(PROCESSED_DIR / "supply_chain.duckdb"),
    read_only=True
) as connection:

    outcome_dates = connection.execute("""
        SELECT
            order_id,
            shipping_date
        FROM orders
        WHERE is_canceled = 0
    """).df()

outcome_dates["shipping_date"] = pd.to_datetime(
    outcome_dates["shipping_date"],
    errors="coerce"
)

availability_records = []

# Conservative proxy: exclude outcomes whose recorded
# shipping date is missing or not before the next split.

cutoffs = {
    "Train": pd.Timestamp("2017-07-01"),
    "Validation": pd.Timestamp("2017-10-01")
}

eligible_datasets = {}

for name, frame in datasets.items():

    if name not in cutoffs:

        eligible_datasets[name] = frame.copy()
        continue

    audit = frame[["order_id"]].merge(
        outcome_dates,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    cutoff = cutoffs[name]

    eligible = (
        audit["shipping_date"].notna()
        & (audit["shipping_date"] < cutoff)
    )

    eligible_ids = set(
        audit.loc[eligible, "order_id"]
    )

    eligible_datasets[name] = frame.loc[
        frame["order_id"].isin(eligible_ids)
    ].copy()

    availability_records.append({
        "dataset": name,
        "next_period_start": cutoff,
        "original_orders": len(frame),
        "eligible_orders": int(eligible.sum()),
        "excluded_orders": int((~eligible).sum()),
        "missing_shipping_dates": int(
            audit["shipping_date"].isna().sum()
        ),
        "shipping_date_on_or_after_cutoff": int(
            (audit["shipping_date"] >= cutoff).sum()
        ),
        "availability_method": "Shipping date proxy"
    })

availability_report = pd.DataFrame(
    availability_records
)

availability_report.to_csv(
    REPORTS_DIR / "late_delivery_outcome_availability.csv",
    index=False
)

print("\nOUTCOME AVAILABILITY AUDIT")
print("-" * 70)

print(
    availability_report.to_string(index=False)
)

# Use eligible observations for fitting and validation.
# Preserve the original datasets unchanged.

train = eligible_datasets["Train"]
validation = eligible_datasets["Validation"]
test = eligible_datasets["Test"]

datasets = {
    "Train": train,
    "Validation": validation,
    "Test": test
}

for name, frame in datasets.items():

    if frame.empty or frame[TARGET].nunique() != 2:

        raise ValueError(
            f"Invalid eligible dataset: {name}"
        )


# ============================================================
# 4. NUMERICAL FEATURE PROFILING
# ============================================================

numeric_records = []

for dataset_name, frame in datasets.items():

    for feature in NUMERIC_FEATURES:

        values = frame[feature].dropna()

        numeric_records.append({
            "dataset": dataset_name,
            "feature": feature,
            "observations": len(values),
            "missing_values": frame[feature].isna().sum(),
            "unique_values": values.nunique(),
            "mean": values.mean(),
            "std": values.std(),
            "minimum": values.min(),
            "p01": values.quantile(0.01),
            "p25": values.quantile(0.25),
            "median": values.median(),
            "p75": values.quantile(0.75),
            "p99": values.quantile(0.99),
            "maximum": values.max(),
            "skewness": values.skew()
        })

numeric_profile = pd.DataFrame(
    numeric_records
)

numeric_profile.to_csv(
    REPORTS_DIR / "late_delivery_numeric_profile.csv",
    index=False
)


# ============================================================
# 5. CONSTANT FEATURE DETECTION
# ============================================================

constant_features = [

    feature

    for feature in FEATURE_COLUMNS

    if train[feature].nunique(dropna=True) <= 1
]

active_features = [

    feature

    for feature in FEATURE_COLUMNS

    if feature not in constant_features
]

active_numeric = [

    feature

    for feature in NUMERIC_FEATURES

    if feature in active_features
]

active_categorical = [

    feature

    for feature in CATEGORICAL_FEATURES

    if feature in active_features
]

print("\nCONSTANT FEATURE DETECTION")
print("-" * 70)

print(f"Original features: {len(FEATURE_COLUMNS)}")

print(f"Constant features: {len(constant_features)}")

print(f"Active features: {len(active_features)}")

print("Removed:", constant_features)

pd.DataFrame(
    {"feature": constant_features}
).to_csv(
    REPORTS_DIR / "late_delivery_constant_features.csv",
    index=False
)


# ============================================================
# 6. CATEGORICAL FEATURE RISK ANALYSIS
# ============================================================

categorical_records = []

training_baseline = train[TARGET].mean()

# Use training outcomes for exploratory feature analysis.

for feature in active_categorical:

    temporary = train[[feature, TARGET]].copy()

    temporary[feature] = (
        temporary[feature]
        .fillna("__MISSING__")
        .astype(str)
    )

    summary = temporary.groupby(feature).agg(
        total_orders=(TARGET, "size"),
        late_orders=(TARGET, "sum"),
        late_rate=(TARGET, "mean")
    ).reset_index()

    for _, row in summary.iterrows():

        categorical_records.append({
            "feature": feature,
            "category": row[feature],
            "total_orders": row["total_orders"],
            "late_orders": row["late_orders"],
            "late_delivery_rate_pct": 100 * row["late_rate"],
            "risk_gap_pp": 100 * (
                row["late_rate"] - training_baseline
            ),
            "relative_risk_index": (
                row["late_rate"] / training_baseline
            ),
            "sample_size_flag": (
                "Small Sample"
                if row["total_orders"] < 100
                else "Adequate Sample"
            )
        })

categorical_risk = pd.DataFrame(
    categorical_records
)

categorical_risk.to_csv(
    REPORTS_DIR / "late_delivery_categorical_risk.csv",
    index=False
)


# ============================================================
# 7. NUMERICAL CORRELATION ANALYSIS
# ============================================================

correlation = train[
    active_numeric + [TARGET]
].corr(method="pearson")

correlation.to_csv(
    REPORTS_DIR / "late_delivery_correlation_matrix.csv"
)

target_correlation = (
    correlation[TARGET]
    .drop(TARGET)
    .rename("correlation")
    .reset_index()
    .rename(columns={"index": "feature"})
)

target_correlation["absolute_correlation"] = (
    target_correlation["correlation"].abs()
)

target_correlation = target_correlation.sort_values(
    "absolute_correlation",
    ascending=False
)

target_correlation.to_csv(
    REPORTS_DIR / "late_delivery_target_correlation.csv",
    index=False
)

print("\nTOP NUMERICAL TARGET CORRELATIONS")
print("-" * 70)

print(
    target_correlation.head(10)
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 8. HIGHLY CORRELATED FEATURES
# ============================================================

redundant_pairs = []

for i, first in enumerate(active_numeric):

    for second in active_numeric[i + 1:]:

        value = correlation.loc[first, second]

        if pd.notna(value) and abs(value) >= 0.90:

            redundant_pairs.append({
                "feature_1": first,
                "feature_2": second,
                "correlation": value,
                "absolute_correlation": abs(value)
            })

redundancy = pd.DataFrame(
    redundant_pairs,
    columns=[
        "feature_1",
        "feature_2",
        "correlation",
        "absolute_correlation"
    ]
).sort_values(
    "absolute_correlation",
    ascending=False
)

redundancy.to_csv(
    REPORTS_DIR / "late_delivery_feature_redundancy.csv",
    index=False
)

print("\nHIGHLY CORRELATED FEATURE PAIRS")
print("-" * 70)

print(
    redundancy.head(15)
    .round(4)
    .to_string(index=False)
)

# Correlation alone is not sufficient justification
# for automatically removing predictive features.


# ============================================================
# 9. MUTUAL INFORMATION ANALYSIS
# ============================================================

mi_data = pd.DataFrame(index=train.index)

discrete_mask = []

for feature in active_features:

    if feature in active_categorical:

        values = (
            train[feature]
            .fillna("__MISSING__")
            .astype(str)
        )

        codes, _ = pd.factorize(values)

        mi_data[feature] = codes

        discrete_mask.append(True)

    else:

        values = train[feature]

        mi_data[feature] = values.fillna(
            values.median()
        )

        discrete_mask.append(
            values.nunique() <= 20
        )

mi_scores = mutual_info_classif(
    mi_data,
    train[TARGET],
    discrete_features=discrete_mask,
    random_state=RANDOM_STATE
)

mutual_information = pd.DataFrame({
    "feature": active_features,
    "mutual_information": mi_scores
}).sort_values(
    "mutual_information",
    ascending=False
)

mutual_information["rank"] = np.arange(
    1,
    len(mutual_information) + 1
)

mutual_information.to_csv(
    REPORTS_DIR / "late_delivery_mutual_information.csv",
    index=False
)

print("\nTOP FEATURES BY MUTUAL INFORMATION")
print("-" * 70)

print(
    mutual_information.head(15)
    .round(5)
    .to_string(index=False)
)


# ============================================================
# 10. POPULATION STABILITY INDEX FUNCTIONS
# ============================================================

def calculate_psi(expected_counts, actual_counts):

    expected = np.asarray(
        expected_counts,
        dtype=float
    )

    actual = np.asarray(
        actual_counts,
        dtype=float
    )

    expected = expected / expected.sum()
    actual = actual / actual.sum()

    expected = np.maximum(expected, EPSILON)
    actual = np.maximum(actual, EPSILON)

    expected = expected / expected.sum()
    actual = actual / actual.sum()

    return float(
        np.sum(
            (actual - expected)
            * np.log(actual / expected)
        )
    )


def numeric_psi(reference, comparison):

    observed = reference.dropna()

    if observed.nunique() <= 10:

        return categorical_psi(
            reference,
            comparison
        )

    boundaries = np.unique(
        observed.quantile(
            np.linspace(0, 1, 11)
        ).to_numpy()
    )

    boundaries = np.concatenate([
        [-np.inf],
        boundaries[1:-1],
        [np.inf]
    ])

    reference_counts = np.histogram(
        reference.dropna(),
        bins=boundaries
    )[0]

    comparison_counts = np.histogram(
        comparison.dropna(),
        bins=boundaries
    )[0]

    reference_counts = np.append(
        reference_counts,
        reference.isna().sum()
    )

    comparison_counts = np.append(
        comparison_counts,
        comparison.isna().sum()
    )

    return calculate_psi(
        reference_counts,
        comparison_counts
    )


def categorical_psi(reference, comparison):

    reference = (
        reference.astype("string")
        .fillna("__MISSING__")
    )

    comparison = (
        comparison.astype("string")
        .fillna("__MISSING__")
    )

    categories = sorted(
        set(reference.unique())
        | set(comparison.unique())
    )

    expected = reference.value_counts().reindex(
        categories,
        fill_value=0
    )

    actual = comparison.value_counts().reindex(
        categories,
        fill_value=0
    )

    return calculate_psi(
        expected.to_numpy(),
        actual.to_numpy()
    )


# ============================================================
# 11. FEATURE DISTRIBUTION DRIFT
# ============================================================

drift_records = []

for dataset_name in ["Validation", "Test"]:

    comparison = datasets[dataset_name]

    for feature in active_features:

        if feature in active_numeric:

            psi = numeric_psi(
                train[feature],
                comparison[feature]
            )

        else:

            psi = categorical_psi(
                train[feature],
                comparison[feature]
            )

        if psi >= PSI_CRITICAL:

            status = "Significant Drift"

        elif psi >= PSI_WARNING:

            status = "Moderate Drift"

        else:

            status = "Stable"

        drift_records.append({
            "reference_dataset": "Train",
            "comparison_dataset": dataset_name,
            "feature": feature,
            "feature_type": (
                "Numerical"
                if feature in active_numeric
                else "Categorical"
            ),
            "psi": psi,
            "drift_status": status
        })

drift = pd.DataFrame(
    drift_records
).sort_values(
    ["comparison_dataset", "psi"],
    ascending=[True, False]
)

drift.to_csv(
    REPORTS_DIR / "late_delivery_feature_drift.csv",
    index=False
)

print("\nTOP TEST FEATURE DRIFT")
print("-" * 70)

print(
    drift.loc[
        drift["comparison_dataset"] == "Test"
    ].head(15).round(4).to_string(index=False)
)

drift_summary = drift.groupby([
    "comparison_dataset",
    "drift_status"
]).size().reset_index(
    name="feature_count"
)

drift_summary.to_csv(
    REPORTS_DIR / "late_delivery_drift_summary.csv",
    index=False
)

print("\nDRIFT SUMMARY")
print("-" * 70)

print(drift_summary.to_string(index=False))


# ============================================================
# 12. SHIPPING FEATURE SENSITIVITY
# ============================================================

shipping_relationship = pd.crosstab(
    train["shipping_mode"],
    train["scheduled_shipping_days"]
)

shipping_relationship.to_csv(
    REPORTS_DIR / "late_delivery_shipping_relationship.csv"
)

print("\nSHIPPING MODE VS SCHEDULED DAYS")
print("-" * 70)

print(shipping_relationship.to_string())

SENSITIVE_FEATURES = [
    "shipping_mode",
    "scheduled_shipping_days"
]

restricted_features = [

    feature

    for feature in active_features

    if feature not in SENSITIVE_FEATURES
]

feature_sets = {
    "full": active_features,
    "restricted": restricted_features
}

print("\nMODEL FEATURE SETS")
print("-" * 70)

for name, features in feature_sets.items():

    print(f"{name}: {len(features)} raw features")


# ============================================================
# 13. PREPROCESSING PIPELINE FUNCTION
# ============================================================

def build_preprocessor(features, scale_numeric=True):

    numeric = [

        feature

        for feature in features

        if feature in active_numeric
    ]

    categorical = [

        feature

        for feature in features

        if feature in active_categorical
    ]

    numeric_steps = [

        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]

    if scale_numeric:

        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(
        steps=numeric_steps
    )

    categorical_pipeline = Pipeline(
        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="__MISSING__"
                )
            ),

            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(

        transformers=[

            (
                "numeric",
                numeric_pipeline,
                numeric
            ),

            (
                "categorical",
                categorical_pipeline,
                categorical
            )
        ],

        remainder="drop",

        sparse_threshold=1.0
    )

    return preprocessor


# ============================================================
# 14. FIT AND EXPORT PREPROCESSING PIPELINES
# ============================================================

preprocessing_records = []

transformed_feature_records = []

pipeline_registry = {}

for feature_set_name, features in feature_sets.items():

    for preprocessing_type in ["scaled", "unscaled"]:

        pipeline_name = (
            f"{feature_set_name}_{preprocessing_type}"
        )

        preprocessor = build_preprocessor(

            features,

            scale_numeric=(
                preprocessing_type == "scaled"
            )
        )

        # Fit exclusively on eligible training data.

        preprocessor.fit(
            train[features]
        )

        transformed_names = (
            preprocessor.get_feature_names_out()
            .tolist()
        )

        pipeline_path = (
            MODELS_DIR
            / f"late_delivery_preprocessor_{pipeline_name}.joblib"
        )

        joblib.dump(
            preprocessor,
            pipeline_path
        )

        pipeline_registry[pipeline_name] = {

            "file": str(
                pipeline_path.relative_to(BASE_DIR)
            ),

            "raw_features": features,

            "transformed_features": transformed_names,

            "raw_feature_count": len(features),

            "transformed_feature_count": len(
                transformed_names
            ),

            "training_rows": len(train)
        }

        for position, feature in enumerate(
            transformed_names
        ):

            transformed_feature_records.append({
                "pipeline": pipeline_name,
                "position": position,
                "feature": feature
            })

        for dataset_name, frame in datasets.items():

            transformed = preprocessor.transform(
                frame[features]
            )

            transformed = sparse.csr_matrix(
                transformed
            )

            if not np.isfinite(
                transformed.data
            ).all():

                raise ValueError(
                    f"Invalid transformed values: "
                    f"{pipeline_name} {dataset_name}"
                )

            if transformed.shape[0] != len(frame):

                raise ValueError(
                    "Transformed row count mismatch."
                )

            if transformed.shape[1] != len(
                transformed_names
            ):

                raise ValueError(
                    "Transformed feature count mismatch."
                )

            filename = (
                f"late_delivery_{pipeline_name}_"
                f"{dataset_name.lower()}.npz"
            )

            sparse.save_npz(
                PROCESSED_DIR / filename,
                transformed
            )

            density = (
                transformed.nnz
                / (
                    transformed.shape[0]
                    * transformed.shape[1]
                )
            )

            preprocessing_records.append({
                "pipeline": pipeline_name,
                "dataset": dataset_name,
                "rows": transformed.shape[0],
                "columns": transformed.shape[1],
                "nonzero_values": transformed.nnz,
                "density_pct": 100 * density,
                "file": filename
            })

preprocessing_summary = pd.DataFrame(
    preprocessing_records
)

preprocessing_summary.to_csv(
    REPORTS_DIR / "late_delivery_preprocessing_summary.csv",
    index=False
)

pd.DataFrame(
    transformed_feature_records
).to_csv(
    REPORTS_DIR / "late_delivery_transformed_features.csv",
    index=False
)

print("\nPREPROCESSING SUMMARY")
print("-" * 70)

print(
    preprocessing_summary.round(3)
    .to_string(index=False)
)


# ============================================================
# 15. SAVE ALIGNED TARGETS AND METADATA
# ============================================================

for dataset_name, frame in datasets.items():

    name = dataset_name.lower()

    # Preserve the exact row order used by the matrices.

    frame.to_csv(
        PROCESSED_DIR
        / f"late_delivery_eligible_{name}.csv",
        index=False
    )

    np.save(

        PROCESSED_DIR
        / f"late_delivery_y_{name}.npy",

        frame[TARGET].to_numpy(dtype=np.int64)
    )

    frame[[
        "order_id",
        "order_date",
        "structural_period",
        "dataset_split"
    ]].to_csv(

        PROCESSED_DIR
        / f"late_delivery_metadata_{name}.csv",

        index=False
    )


# ============================================================
# 16. VERIFY SAVED PREPROCESSORS
# ============================================================

reload_records = []

for name, details in pipeline_registry.items():

    loaded = joblib.load(
        BASE_DIR / details["file"]
    )

    reproduced = sparse.csr_matrix(
        loaded.transform(
            validation[details["raw_features"]]
        )
    )

    expected = sparse.load_npz(

        PROCESSED_DIR
        / f"late_delivery_{name}_validation.npz"
    )

    shape_match = (
        reproduced.shape == expected.shape
    )

    if shape_match:

        difference = reproduced - expected

        maximum_difference = (

            float(np.max(np.abs(difference.data)))

            if difference.nnz > 0

            else 0.0
        )

    else:

        maximum_difference = np.inf

    feature_match = (

        loaded.get_feature_names_out().tolist()

        == details["transformed_features"]
    )

    reload_records.append({
        "pipeline": name,
        "shape_match": shape_match,
        "feature_names_match": feature_match,
        "maximum_absolute_difference": maximum_difference,
        "passed": (
            shape_match
            and feature_match
            and maximum_difference <= 1e-8
        )
    })

reload_validation = pd.DataFrame(
    reload_records
)

reload_validation.to_csv(
    REPORTS_DIR / "late_delivery_preprocessor_validation.csv",
    index=False
)

if not reload_validation["passed"].all():

    raise RuntimeError(
        "Preprocessing reload validation failed."
    )

print("\nPREPROCESSOR RELOAD VALIDATION")
print("-" * 70)

print(
    reload_validation.to_string(index=False)
)


# ============================================================
# 17. CORRELATION HEATMAP
# ============================================================

fig, ax = plt.subplots(figsize=(17, 14))

sns.heatmap(

    correlation,

    cmap="coolwarm",

    center=0,

    vmin=-1,

    vmax=1,

    ax=ax,

    square=True
)

ax.set_title(
    "Training Feature Correlation Matrix"
)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "34_late_delivery_correlation_heatmap.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 18. MUTUAL INFORMATION VISUALIZATION
# ============================================================

top_mi = mutual_information.head(20)

fig, ax = plt.subplots(figsize=(12, 8))

ax.barh(
    top_mi["feature"],
    top_mi["mutual_information"]
)

ax.invert_yaxis()

ax.set_title(
    "Training Feature Relevance - Mutual Information"
)

ax.set_xlabel("Mutual information score")

ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "35_late_delivery_mutual_information.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 19. FEATURE DRIFT VISUALIZATION
# ============================================================

test_drift = drift.loc[
    drift["comparison_dataset"] == "Test"
].head(20)

fig, ax = plt.subplots(figsize=(12, 8))

colors = [

    "#DC2626" if value >= PSI_CRITICAL

    else "#D97706" if value >= PSI_WARNING

    else "#059669"

    for value in test_drift["psi"]
]

ax.barh(
    test_drift["feature"],
    test_drift["psi"],
    color=colors
)

ax.invert_yaxis()

ax.axvline(
    PSI_WARNING,
    linestyle="--",
    color="#D97706",
    label="Moderate drift threshold"
)

ax.axvline(
    PSI_CRITICAL,
    linestyle="--",
    color="#DC2626",
    label="Significant drift threshold"
)

ax.set_title(
    "Feature Distribution Drift - Train vs Test"
)

ax.set_xlabel("Population Stability Index")

ax.legend()

ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "36_late_delivery_feature_drift.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 20. ORDER QUANTITY DISTRIBUTION SHIFT
# ============================================================

fig, ax = plt.subplots(figsize=(12, 6))

for dataset_name, frame in datasets.items():

    counts = frame["total_units"].value_counts(
        normalize=True
    ).sort_index()

    ax.plot(
        counts.index,
        100 * counts.values,
        marker="o",
        markersize=3,
        label=dataset_name
    )

ax.set_title(
    "Order Quantity Distribution Across Dataset Splits"
)

ax.set_xlabel("Units per order")

ax.set_ylabel("Percentage of orders")

ax.legend()

ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "37_order_quantity_distribution_shift.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 21. SHIPPING RISK VISUALIZATION
# ============================================================

shipping_risk = categorical_risk.loc[
    categorical_risk["feature"] == "shipping_mode"
].sort_values(
    "late_delivery_rate_pct",
    ascending=False
)

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    shipping_risk["category"],
    shipping_risk["late_delivery_rate_pct"]
)

ax.bar_label(
    bars,
    labels=[

        f"{value:.1f}%"

        for value in shipping_risk[
            "late_delivery_rate_pct"
        ]
    ],
    padding=4
)

ax.axhline(
    100 * training_baseline,
    linestyle="--",
    color="gray",
    label="Training baseline"
)

ax.set_title(
    "Training Late Delivery Risk by Shipping Mode"
)

ax.set_ylabel("Late delivery rate (%)")

ax.set_ylim(0, 115)

ax.legend()

ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS_DIR / "38_training_shipping_mode_risk.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 22. SAVE FEATURE ENGINEERING REGISTRY
# ============================================================

registry = {

    "project": "Supply Chain Operations Control Tower",

    "module": "Late Delivery Risk Prediction",

    "target": TARGET,

    "random_state": RANDOM_STATE,

    "original_feature_count": len(FEATURE_COLUMNS),

    "constant_features_removed": constant_features,

    "active_features": active_features,

    "active_numeric_features": active_numeric,

    "active_categorical_features": active_categorical,

    "shipping_sensitivity_features": SENSITIVE_FEATURES,

    "feature_sets": feature_sets,

    "pipelines": pipeline_registry,

    "dataset_rows": {

        name: len(frame)

        for name, frame in datasets.items()
    },

    "outcome_availability_method": (
        "Recorded shipping date used as a conservative proxy"
    ),

    "psi_thresholds": {

        "moderate": PSI_WARNING,

        "significant": PSI_CRITICAL
    },

    "limitations": [

        "Preprocessors are fitted only on eligible training data.",

        "Shipping date is an outcome availability proxy, "
        "not a verified delivery outcome timestamp.",

        "Test feature drift is descriptive and must not "
        "drive model or threshold selection.",

        "PSI thresholds are illustrative heuristics.",

        "Mutual information does not establish causation.",

        "Calendar feature drift may reflect normal time progression.",

        "Shipping features may contain dataset-specific artifacts.",

        "Restricted models exclude shipping mode and scheduled days.",

        "Correlated features are documented rather than "
        "automatically removed.",

        "Only load locally generated trusted joblib files."
    ]
}

with open(

    MODELS_DIR / "late_delivery_preprocessing_registry.json",

    "w"

) as file:

    json.dump(
        registry,
        file,
        indent=4,
        allow_nan=False
    )


# ============================================================
# 23. FINAL EXECUTION SUMMARY
# ============================================================

print("\nFINAL FEATURE ENGINEERING SUMMARY")
print("-" * 70)

print(f"Original features: {len(FEATURE_COLUMNS)}")

print(f"Constant features removed: {len(constant_features)}")

print(f"Full feature count: {len(active_features)}")

print(f"Restricted feature count: {len(restricted_features)}")

print(f"Eligible training orders: {len(train):,}")

print(f"Eligible validation orders: {len(validation):,}")

print(f"Test orders: {len(test):,}")

print(f"Highly correlated feature pairs: {len(redundancy)}")

print(f"Preprocessing pipelines: {len(pipeline_registry)}")

print(
    f"Verified pipelines: "
    f"{reload_validation['passed'].sum()}"
)

print(
    f"Transformed datasets: "
    f"{len(preprocessing_summary)}"
)

print("\nGENERATED MODEL REGISTRY")

print(
    "models/late_delivery_preprocessing_registry.json"
)

print("\n" + "=" * 70)
print("LATE DELIVERY FEATURE ENGINEERING COMPLETED")
print("=" * 70)
