
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Late Delivery Risk Data Preparation
# ============================================================

from pathlib import Path
import json

import duckdb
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

DB_PATH = PROCESSED_DIR / "supply_chain.duckdb"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END = pd.Timestamp("2017-06-30")
VALIDATION_END = pd.Timestamp("2017-09-30")

TARGET = "is_late_delivery"

print("=" * 70)
print("LATE DELIVERY RISK DATA PREPARATION")
print("=" * 70)


# ============================================================
# 2. EXTRACT ORDER-LEVEL DATA FROM DUCKDB
# ============================================================

query = """
WITH item_attributes AS (

    SELECT

        order_id,

        CASE
            WHEN COUNT(DISTINCT market) = 1
            AND COUNT(market) = COUNT(*)
            THEN MIN(market)
            ELSE NULL
        END AS market,

        CASE
            WHEN COUNT(DISTINCT order_region) = 1
            AND COUNT(order_region) = COUNT(*)
            THEN MIN(order_region)
            ELSE NULL
        END AS order_region,

        CASE
            WHEN COUNT(DISTINCT order_country) = 1
            AND COUNT(order_country) = COUNT(*)
            THEN MIN(order_country)
            ELSE NULL
        END AS order_country,

        CASE
            WHEN COUNT(DISTINCT customer_segment) = 1
            AND COUNT(customer_segment) = COUNT(*)
            THEN MIN(customer_segment)
            ELSE NULL
        END AS customer_segment,

        CASE
            WHEN COUNT(
                DISTINCT days_for_shipment_scheduled
            ) = 1
            AND COUNT(days_for_shipment_scheduled) = COUNT(*)
            THEN MIN(days_for_shipment_scheduled)
            ELSE NULL
        END AS scheduled_shipping_days,

        COUNT(DISTINCT product_card_id)
            AS unique_products,

        COUNT(DISTINCT category_id)
            AS unique_categories,

        COUNT(DISTINCT department_id)
            AS unique_departments,

        SUM(sales)
            AS gross_order_value,

        SUM(order_item_discount)
            AS total_discount,

        SUM(order_item_total)
            AS net_order_value,

        COUNT(DISTINCT late_delivery_risk)
            AS source_target_distinct_count,

        COUNT(late_delivery_risk)
            AS source_target_nonnull_count,

        MIN(late_delivery_risk)
            AS source_late_delivery_risk,

        COUNT(*) AS source_item_count,

        SUM(order_item_quantity)
            AS source_total_units

    FROM order_items

    GROUP BY order_id

)

SELECT

    o.order_id,
    o.order_date,
    o.shipping_mode,
    o.total_order_items,
    o.total_units,
    o.is_late_delivery,

    a.market,
    a.order_region,
    a.order_country,
    a.customer_segment,
    a.scheduled_shipping_days,

    a.unique_products,
    a.unique_categories,
    a.unique_departments,

    a.gross_order_value,
    a.total_discount,
    a.net_order_value,

    a.source_target_distinct_count,
    a.source_target_nonnull_count,
    a.source_late_delivery_risk,
    a.source_item_count,
    a.source_total_units

FROM orders o

LEFT JOIN item_attributes a
    ON o.order_id = a.order_id

WHERE o.is_canceled = 0

ORDER BY o.order_date, o.order_id
"""

with duckdb.connect(
    str(DB_PATH),
    read_only=True
) as connection:

    df = connection.execute(query).df()

    expected_orders = connection.execute("""
        SELECT COUNT(*)
        FROM orders
        WHERE is_canceled = 0
    """).fetchone()[0]

    expected_late_orders = connection.execute("""
        SELECT SUM(is_late_delivery)
        FROM orders
        WHERE is_canceled = 0
    """).fetchone()[0]

print("\nDATA EXTRACTION SUMMARY")
print("-" * 70)

print(f"Extracted orders: {len(df):,}")
print(f"Extracted columns: {len(df.columns)}")
print(f"Expected non-canceled orders: {expected_orders:,}")


# ============================================================
# 3. STANDARDIZE DATA TYPES
# ============================================================

df["order_date"] = pd.to_datetime(
    df["order_date"],
    errors="coerce"
)

numeric_columns = [
    "total_order_items",
    "total_units",
    "scheduled_shipping_days",
    "unique_products",
    "unique_categories",
    "unique_departments",
    "gross_order_value",
    "total_discount",
    "net_order_value",
    "source_target_distinct_count",
    "source_target_nonnull_count",
    "source_late_delivery_risk",
    "source_item_count",
    "source_total_units",
    TARGET
]

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

categorical_columns = [
    "shipping_mode",
    "market",
    "order_region",
    "order_country",
    "customer_segment"
]

for column in categorical_columns:

    df[column] = (
        df[column]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )


# ============================================================
# 4. DATA QUALITY VALIDATION
# ============================================================

quality_records = []


def add_check(name, passed, details):

    quality_records.append({
        "check": name,
        "passed": bool(passed),
        "details": str(details)
    })


add_check(
    "Expected order count",
    len(df) == expected_orders,
    len(df)
)

add_check(
    "Unique order identifiers",
    df["order_id"].is_unique
    and df["order_id"].notna().all(),
    df["order_id"].nunique()
)

add_check(
    "Valid order dates",
    df["order_date"].notna().all(),
    df["order_date"].isna().sum()
)

add_check(
    "Valid binary target",
    df[TARGET].isin([0, 1]).all(),
    df[TARGET].value_counts().to_dict()
)

add_check(
    "Expected late delivery count",
    df[TARGET].sum() == expected_late_orders,
    df[TARGET].sum()
)

add_check(
    "Order item count reconciliation",
    (
        df["total_order_items"]
        == df["source_item_count"]
    ).all(),
    "Order table versus item aggregation"
)

add_check(
    "Order quantity reconciliation",
    (
        df["total_units"]
        == df["source_total_units"]
    ).all(),
    "Order table versus item aggregation"
)

add_check(
    "Positive order quantities",
    (df["total_units"] > 0).all(),
    (df["total_units"] <= 0).sum()
)

add_check(
    "Positive order item counts",
    (df["total_order_items"] > 0).all(),
    (df["total_order_items"] <= 0).sum()
)

add_check(
    "Source target consistency",
    (
        df["source_target_distinct_count"] == 1
    ).all()
    and (
        df["source_target_nonnull_count"]
        == df["source_item_count"]
    ).all(),
    "Source target must be consistent within each order"
)

add_check(
    "Source target reconciliation",
    (
        df[TARGET]
        == df["source_late_delivery_risk"]
    ).all(),
    "Derived target versus original dataset label"
)

add_check(
    "Valid product complexity",
    (df["unique_products"] > 0).all()
    and (
        df["unique_products"]
        <= df["total_order_items"]
    ).all(),
    "Unique products cannot exceed order items"
)

financial_columns = [
    "gross_order_value",
    "total_discount",
    "net_order_value"
]

add_check(
    "Valid financial values",
    np.isfinite(
        df[financial_columns].to_numpy(dtype=float)
    ).all()
    and (df[financial_columns] >= 0).all().all(),
    "Finite and nonnegative order values"
)

quality = pd.DataFrame(quality_records)

quality.to_csv(
    REPORTS_DIR / "late_delivery_data_quality_checks.csv",
    index=False
)

print("\nDATA QUALITY CHECKS")
print("-" * 70)

print(quality.to_string(index=False))

if not quality["passed"].all():

    raise ValueError(
        "Data quality validation failed. "
        "Review late_delivery_data_quality_checks.csv."
    )


# ============================================================
# 5. REMOVE TARGET VALIDATION FIELDS
# ============================================================

validation_only_columns = [
    "source_target_distinct_count",
    "source_target_nonnull_count",
    "source_late_delivery_risk",
    "source_item_count",
    "source_total_units"
]

df = df.drop(
    columns=validation_only_columns
)

df[TARGET] = df[TARGET].astype(int)


# ============================================================
# 6. CALENDAR FEATURE ENGINEERING
# ============================================================

df["order_year"] = df["order_date"].dt.year

df["order_month"] = df["order_date"].dt.month

df["order_quarter"] = df["order_date"].dt.quarter

df["order_day_of_week"] = (
    df["order_date"].dt.dayofweek
)

df["order_day_of_month"] = (
    df["order_date"].dt.day
)

df["order_hour"] = df["order_date"].dt.hour

df["order_week_of_year"] = (
    df["order_date"]
    .dt.isocalendar()
    .week
    .astype(int)
)

df["is_weekend"] = (
    df["order_day_of_week"] >= 5
).astype(int)

df["is_month_start"] = (
    df["order_date"].dt.is_month_start
).astype(int)

df["is_month_end"] = (
    df["order_date"].dt.is_month_end
).astype(int)

df["order_month_sin"] = np.sin(
    2 * np.pi * (df["order_month"] - 1) / 12
)

df["order_month_cos"] = np.cos(
    2 * np.pi * (df["order_month"] - 1) / 12
)

df["weekday_sin"] = np.sin(
    2 * np.pi * df["order_day_of_week"] / 7
)

df["weekday_cos"] = np.cos(
    2 * np.pi * df["order_day_of_week"] / 7
)

df["order_hour_sin"] = np.sin(
    2 * np.pi * df["order_hour"] / 24
)

df["order_hour_cos"] = np.cos(
    2 * np.pi * df["order_hour"] / 24
)


# ============================================================
# 7. ORDER COMPLEXITY FEATURES
# ============================================================

df["average_units_per_item"] = (
    df["total_units"]
    / df["total_order_items"]
)

df["is_single_unit_order"] = (
    df["total_units"] == 1
).astype(int)

df["is_single_item_order"] = (
    df["total_order_items"] == 1
).astype(int)

df["is_multi_product_order"] = (
    df["unique_products"] > 1
).astype(int)

df["is_multi_category_order"] = (
    df["unique_categories"] > 1
).astype(int)

df["is_multi_department_order"] = (
    df["unique_departments"] > 1
).astype(int)

df["order_size_band"] = pd.cut(

    df["total_units"],

    bins=[0, 1, 3, 5, 10, np.inf],

    labels=[
        "Single Unit",
        "2-3 Units",
        "4-5 Units",
        "6-10 Units",
        "More Than 10 Units"
    ]

).astype("string")


# ============================================================
# 8. FINANCIAL FEATURES
# ============================================================

df["effective_discount_rate"] = np.where(

    df["gross_order_value"] > 0,

    df["total_discount"]
    / df["gross_order_value"].replace(0, np.nan),

    np.nan
)

df["average_value_per_unit"] = (
    df["net_order_value"]
    / df["total_units"]
)

df["average_value_per_item"] = (
    df["net_order_value"]
    / df["total_order_items"]
)

df["has_discount"] = (
    df["total_discount"] > 0
).astype(int)


# ============================================================
# 9. STRUCTURAL CHANGE METADATA
# ============================================================

# Retrospective diagnostic label only.
# Do not use this column as a model input.

df["structural_period"] = np.select(

    [
        df["order_date"] < pd.Timestamp("2017-10-01"),

        df["order_date"] < pd.Timestamp("2017-11-01")
    ],

    [
        "Before October 2017",
        "October 2017 Transition"
    ],

    default="November 2017 Onward"
)


# ============================================================
# 10. EXPLICIT FEATURE ALLOWLIST
# ============================================================

# Only these columns may be used as model inputs.

CATEGORICAL_FEATURES = [

    "shipping_mode",
    "market",
    "order_region",
    "order_country",
    "customer_segment",
    "order_size_band"
]

NUMERIC_FEATURES = [

    "scheduled_shipping_days",

    "total_order_items",
    "total_units",

    "unique_products",
    "unique_categories",
    "unique_departments",

    "gross_order_value",
    "total_discount",
    "net_order_value",

    "order_year",
    "order_month",
    "order_quarter",
    "order_day_of_week",
    "order_day_of_month",
    "order_hour",
    "order_week_of_year",

    "is_weekend",
    "is_month_start",
    "is_month_end",

    "order_month_sin",
    "order_month_cos",

    "weekday_sin",
    "weekday_cos",

    "order_hour_sin",
    "order_hour_cos",

    "average_units_per_item",

    "is_single_unit_order",
    "is_single_item_order",
    "is_multi_product_order",
    "is_multi_category_order",
    "is_multi_department_order",

    "effective_discount_rate",
    "average_value_per_unit",
    "average_value_per_item",
    "has_discount"
]

FEATURE_COLUMNS = (
    CATEGORICAL_FEATURES + NUMERIC_FEATURES
)

METADATA_COLUMNS = [

    "order_id",
    "order_date",
    "structural_period",
    "dataset_split"
]

FORBIDDEN_FEATURES = [

    "order_id",
    "order_date",
    "shipping_date",

    "days_for_shipping_real",
    "shipping_delay_days",

    "delivery_status",
    "late_delivery_risk",
    "source_late_delivery_risk",

    "is_late_delivery",
    "is_on_time_or_early",
    "is_canceled",

    "order_status",
    "order_profit_per_order",
    "benefit_per_order",
    "order_item_profit_ratio",

    "structural_period",
    "dataset_split"
]

leaked_features = set(
    FEATURE_COLUMNS
).intersection(FORBIDDEN_FEATURES)

if leaked_features:

    raise ValueError(
        f"Forbidden features detected: {leaked_features}"
    )

if len(FEATURE_COLUMNS) != len(set(FEATURE_COLUMNS)):

    raise ValueError("Duplicate feature names.")

missing_features = set(
    FEATURE_COLUMNS
).difference(df.columns)

if missing_features:

    raise ValueError(
        f"Missing features: {missing_features}"
    )

print("\nFEATURE CONFIGURATION")
print("-" * 70)

print(f"Categorical features: {len(CATEGORICAL_FEATURES)}")
print(f"Numerical features: {len(NUMERIC_FEATURES)}")
print(f"Total candidate features: {len(FEATURE_COLUMNS)}")
print("Forbidden feature check: PASSED")


# ============================================================
# 11. CHRONOLOGICAL DATA SPLITTING
# ============================================================

# Normalize timestamps so that the complete final day
# of each period is included.

order_days = df["order_date"].dt.normalize()

df["dataset_split"] = np.select(

    [
        order_days <= TRAIN_END,
        order_days <= VALIDATION_END
    ],

    [
        "Train",
        "Validation"
    ],

    default="Test"
)

df = df.sort_values([
    "order_date",
    "order_id"
]).reset_index(drop=True)

model_data = df[
    METADATA_COLUMNS
    + FEATURE_COLUMNS
    + [TARGET]
].copy()

train = model_data.loc[
    model_data["dataset_split"] == "Train"
].copy()

validation = model_data.loc[
    model_data["dataset_split"] == "Validation"
].copy()

test = model_data.loc[
    model_data["dataset_split"] == "Test"
].copy()

splits = {

    "Train": train,
    "Validation": validation,
    "Test": test
}

if any(frame.empty for frame in splits.values()):

    raise ValueError("An empty dataset split was detected.")

if not (
    train["order_date"].max()
    < validation["order_date"].min()
    and validation["order_date"].max()
    < test["order_date"].min()
):

    raise ValueError("Chronological split overlap detected.")

if (
    len(train) + len(validation) + len(test)
    != len(model_data)
):

    raise ValueError("Dataset split reconciliation failed.")

for split_name, frame in splits.items():

    if frame[TARGET].nunique() != 2:

        raise ValueError(
            f"{split_name} does not contain both classes."
        )


# ============================================================
# 12. DATASET SPLIT SUMMARY
# ============================================================

split_records = []

for split_name, frame in splits.items():

    late_orders = int(frame[TARGET].sum())

    split_records.append({

        "dataset": split_name,

        "start_date": frame["order_date"].min(),

        "end_date": frame["order_date"].max(),

        "total_orders": len(frame),

        "late_orders": late_orders,

        "on_time_or_early_orders": (
            len(frame) - late_orders
        ),

        "late_delivery_rate_pct": (
            100 * frame[TARGET].mean()
        ),

        "dataset_share_pct": (
            100 * len(frame) / len(model_data)
        )
    })

split_summary = pd.DataFrame(split_records)

print("\nCHRONOLOGICAL DATASET SPLITS")
print("-" * 70)

print(
    split_summary.round(3).to_string(index=False)
)


# ============================================================
# 13. TARGET DISTRIBUTION
# ============================================================

target_distribution = (

    model_data.groupby([
        "dataset_split",
        TARGET
    ])

    .size()

    .reset_index(name="orders")
)

target_distribution["target_label"] = (
    target_distribution[TARGET].map({

        0: "On-time or Early",
        1: "Late Delivery"
    })
)

target_distribution["percentage"] = (

    100 * target_distribution["orders"]

    / target_distribution.groupby(
        "dataset_split"
    )["orders"].transform("sum")
)

print("\nTARGET DISTRIBUTION")
print("-" * 70)

print(
    target_distribution.round(3).to_string(index=False)
)


# ============================================================
# 14. FEATURE MISSING VALUE ANALYSIS
# ============================================================

missing_records = []

for split_name, frame in splits.items():

    for column in FEATURE_COLUMNS:

        missing_count = int(
            frame[column].isna().sum()
        )

        missing_records.append({

            "dataset": split_name,

            "feature": column,

            "feature_type": (
                "Categorical"
                if column in CATEGORICAL_FEATURES
                else "Numerical"
            ),

            "missing_values": missing_count,

            "missing_pct": (
                100 * missing_count / len(frame)
            )
        })

missing_summary = pd.DataFrame(missing_records)

print("\nFEATURE MISSING VALUES")
print("-" * 70)

missing_only = missing_summary.loc[
    missing_summary["missing_values"] > 0
]

if missing_only.empty:

    print("No missing feature values detected.")

else:

    print(
        missing_only.round(3).to_string(index=False)
    )

# Missing values are intentionally retained.
# Imputation will be fitted on training data only.


# ============================================================
# 15. SHIPPING MODE TARGET ASSOCIATION
# ============================================================

shipping_risk = (

    model_data.groupby(
        ["dataset_split", "shipping_mode"],
        dropna=False
    )

    .agg(

        total_orders=(TARGET, "size"),

        late_orders=(TARGET, "sum"),

        late_delivery_rate=(TARGET, "mean")
    )

    .reset_index()
)

shipping_risk["late_delivery_rate_pct"] = (
    shipping_risk["late_delivery_rate"] * 100
)

shipping_risk["deterministic_target_flag"] = (
    shipping_risk["late_delivery_rate"].isin([0, 1])
)

shipping_risk = shipping_risk.drop(
    columns="late_delivery_rate"
)

print("\nSHIPPING MODE TARGET ASSOCIATION")
print("-" * 70)

print(
    shipping_risk.round(3).to_string(index=False)
)


# ============================================================
# 16. SCHEDULED SHIPPING DAYS ASSOCIATION
# ============================================================

scheduled_risk = (

    model_data.groupby(
        ["dataset_split", "scheduled_shipping_days"],
        dropna=False
    )

    .agg(

        total_orders=(TARGET, "size"),

        late_orders=(TARGET, "sum"),

        late_delivery_rate=(TARGET, "mean")
    )

    .reset_index()
)

scheduled_risk["late_delivery_rate_pct"] = (
    scheduled_risk["late_delivery_rate"] * 100
)

scheduled_risk["deterministic_target_flag"] = (
    scheduled_risk["late_delivery_rate"].isin([0, 1])
)

scheduled_risk = scheduled_risk.drop(
    columns="late_delivery_rate"
)

print("\nSCHEDULED SHIPPING DAYS ASSOCIATION")
print("-" * 70)

print(
    scheduled_risk.round(3).to_string(index=False)
)


# ============================================================
# 17. STRUCTURAL PERIOD ANALYSIS
# ============================================================

structural_summary = (

    model_data.groupby("structural_period")

    .agg(

        total_orders=(TARGET, "size"),

        late_orders=(TARGET, "sum"),

        late_delivery_rate=(TARGET, "mean"),

        average_units=("total_units", "mean"),

        average_order_value=("net_order_value", "mean"),

        single_unit_order_rate=(
            "is_single_unit_order",
            "mean"
        )
    )

    .reset_index()
)

structural_summary["late_delivery_rate_pct"] = (
    structural_summary["late_delivery_rate"] * 100
)

structural_summary["single_unit_order_pct"] = (
    structural_summary["single_unit_order_rate"] * 100
)

structural_summary = structural_summary.drop(
    columns=[
        "late_delivery_rate",
        "single_unit_order_rate"
    ]
)

print("\nSTRUCTURAL PERIOD ANALYSIS")
print("-" * 70)

print(
    structural_summary.round(3).to_string(index=False)
)


# ============================================================
# 18. UNSEEN CATEGORICAL VALUES
# ============================================================

category_records = []

for column in CATEGORICAL_FEATURES:

    training_categories = set(
        train[column].dropna().unique()
    )

    for split_name in ["Validation", "Test"]:

        frame = splits[split_name]

        observed = frame[column].dropna()

        unseen = set(
            observed.unique()
        ).difference(training_categories)

        unseen_rows = int(
            observed.isin(unseen).sum()
        )

        category_records.append({

            "feature": column,

            "dataset": split_name,

            "training_categories": len(training_categories),

            "unseen_categories": len(unseen),

            "orders_with_unseen_categories": unseen_rows,

            "unseen_order_pct": (
                100 * unseen_rows / len(frame)
            ),

            "unseen_values": " | ".join(
                sorted(map(str, unseen))
            )
        })

unseen_categories = pd.DataFrame(category_records)

print("\nUNSEEN CATEGORICAL VALUES")
print("-" * 70)

print(
    unseen_categories[
        unseen_categories["unseen_categories"] > 0
    ].round(3).to_string(index=False)
)


# ============================================================
# 19. FEATURE DICTIONARY
# ============================================================

feature_records = []

for column in FEATURE_COLUMNS:

    if column in CATEGORICAL_FEATURES:

        feature_type = "Categorical"

    else:

        feature_type = "Numerical"

    if column in [
        "shipping_mode",
        "scheduled_shipping_days"
    ]:

        feature_group = "Shipping"

    elif column in [
        "market",
        "order_region",
        "order_country"
    ]:

        feature_group = "Geography"

    elif column == "customer_segment":

        feature_group = "Customer"

    elif column in [

        "gross_order_value",
        "total_discount",
        "net_order_value",
        "effective_discount_rate",
        "average_value_per_unit",
        "average_value_per_item",
        "has_discount"

    ]:

        feature_group = "Financial"

    elif column in [

        "total_order_items",
        "total_units",
        "unique_products",
        "unique_categories",
        "unique_departments",
        "average_units_per_item",
        "is_single_unit_order",
        "is_single_item_order",
        "is_multi_product_order",
        "is_multi_category_order",
        "is_multi_department_order",
        "order_size_band"

    ]:

        feature_group = "Order Complexity"

    else:

        feature_group = "Calendar"

    feature_records.append({

        "feature": column,

        "feature_type": feature_type,

        "feature_group": feature_group,

        "assumed_available_at": "Order placement",

        "training_missing_values": int(
            train[column].isna().sum()
        ),

        "training_unique_values": int(
            train[column].nunique()
        )
    })

feature_dictionary = pd.DataFrame(feature_records)


# ============================================================
# 20. TARGET DISTRIBUTION VISUALIZATION
# ============================================================

counts = model_data[TARGET].value_counts().reindex([0, 1])

fig, ax = plt.subplots(figsize=(8, 6))

bars = ax.bar(

    ["On-time or Early", "Late Delivery"],

    counts.values,

    color=["#059669", "#DC2626"]
)

ax.bar_label(

    bars,

    labels=[
        f"{value:,.0f}"
        for value in counts.values
    ],

    padding=4
)

ax.set_title("Late Delivery Classification Target")

ax.set_ylabel("Number of orders")

ax.set_ylim(0, counts.max() * 1.15)

ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR / "30_late_delivery_target_distribution.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 21. CHRONOLOGICAL SPLIT VISUALIZATION
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(

    split_summary["dataset"],

    split_summary["on_time_or_early_orders"],

    label="On-time or Early",

    color="#059669"
)

ax.bar(

    split_summary["dataset"],

    split_summary["late_orders"],

    bottom=split_summary["on_time_or_early_orders"],

    label="Late Delivery",

    color="#DC2626"
)

ax.set_title("Chronological Classification Dataset Splits")

ax.set_ylabel("Number of orders")

ax.legend()

ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR / "31_classification_dataset_splits.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 22. SHIPPING MODE RISK VISUALIZATION
# ============================================================

shipping_pivot = shipping_risk.pivot(

    index="shipping_mode",

    columns="dataset_split",

    values="late_delivery_rate_pct"
)

shipping_pivot = shipping_pivot.reindex(

    columns=["Train", "Validation", "Test"]
)

ax = shipping_pivot.plot(

    kind="bar",

    figsize=(12, 6)
)

ax.set_title("Late Delivery Rate by Shipping Mode and Split")

ax.set_xlabel("Shipping mode")

ax.set_ylabel("Late delivery rate (%)")

ax.set_ylim(0, 110)

ax.tick_params(axis="x", rotation=0)

ax.grid(axis="y", alpha=0.2)

fig = ax.get_figure()

fig.tight_layout()

fig.savefig(

    REPORTS_DIR / "32_shipping_mode_risk_by_split.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 23. MONTHLY LATE DELIVERY TREND
# ============================================================

monthly_risk = (

    model_data.set_index("order_date")

    .resample("MS")[TARGET]

    .agg(["size", "sum", "mean"])

    .rename(columns={

        "size": "total_orders",

        "sum": "late_orders",

        "mean": "late_delivery_rate"
    })

    .reset_index()
)

monthly_risk["late_delivery_rate_pct"] = (
    monthly_risk["late_delivery_rate"] * 100
)

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(

    monthly_risk["order_date"],

    monthly_risk["late_delivery_rate_pct"],

    marker="o",

    markersize=3,

    color="#2563EB"
)

ax.axvline(

    pd.Timestamp("2017-07-01"),

    linestyle="--",

    label="Validation begins"
)

ax.axvline(

    pd.Timestamp("2017-10-01"),

    linestyle="--",

    color="#DC2626",

    label="Test begins / structural change"
)

ax.set_title("Monthly Late Delivery Risk Trend")

ax.set_xlabel("Month")

ax.set_ylabel("Late delivery rate (%)")

ax.legend()

ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(

    REPORTS_DIR / "33_monthly_late_delivery_risk.png",

    dpi=150,

    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 24. SAVE CLASSIFICATION DATASETS
# ============================================================

model_data.to_csv(

    PROCESSED_DIR / "late_delivery_model_data.csv",

    index=False
)

train.to_csv(

    PROCESSED_DIR / "late_delivery_train.csv",

    index=False
)

validation.to_csv(

    PROCESSED_DIR / "late_delivery_validation.csv",

    index=False
)

test.to_csv(

    PROCESSED_DIR / "late_delivery_test.csv",

    index=False
)


# ============================================================
# 25. SAVE ANALYTICAL REPORTS
# ============================================================

reports = {

    "late_delivery_split_summary.csv":
        split_summary,

    "late_delivery_target_distribution.csv":
        target_distribution,

    "late_delivery_missing_values.csv":
        missing_summary,

    "late_delivery_shipping_mode_risk.csv":
        shipping_risk,

    "late_delivery_scheduled_days_risk.csv":
        scheduled_risk,

    "late_delivery_structural_summary.csv":
        structural_summary,

    "late_delivery_unseen_categories.csv":
        unseen_categories,

    "late_delivery_feature_dictionary.csv":
        feature_dictionary,

    "late_delivery_monthly_risk.csv":
        monthly_risk
}

for filename, frame in reports.items():

    frame.to_csv(

        REPORTS_DIR / filename,

        index=False
    )


# ============================================================
# 26. SAVE MODEL FEATURE CONFIGURATION
# ============================================================

feature_config = {

    "project": "Supply Chain Operations Control Tower",

    "module": "Late Delivery Risk Prediction",

    "prediction_grain": "Order",

    "prediction_time": "Assumed order placement",

    "target": TARGET,

    "target_mapping": {

        "0": "On-time or Early",

        "1": "Late Delivery"
    },

    "categorical_features": CATEGORICAL_FEATURES,

    "numeric_features": NUMERIC_FEATURES,

    "feature_columns": FEATURE_COLUMNS,

    "metadata_columns": METADATA_COLUMNS,

    "forbidden_features": FORBIDDEN_FEATURES,

    "feature_count": len(FEATURE_COLUMNS),

    "training_end": str(TRAIN_END.date()),

    "validation_end": str(VALIDATION_END.date()),

    "sensitivity_analysis_features": [

        "shipping_mode",

        "scheduled_shipping_days"
    ],

    "limitations": [

        "Canceled orders are excluded retrospectively.",

        "The target is conditional on non-canceled orders.",

        "Feature availability at order placement is assumed.",

        "Actual shipping and delivery outcomes are excluded.",

        "Shipping mode may contain dataset-specific artifacts.",

        "Financial features require availability verification.",

        "October 2017 contains a structural demand change.",

        "Missing-value imputation and encoding must be fitted "
        "on training data only.",

        "The test period is a retrospective stress test.",

        "Outcome availability timestamps are not independently "
        "verified.",

        "The dataset is historical and not production-ready."
    ]
}

with open(

    MODELS_DIR / "late_delivery_feature_config.json",

    "w"

) as file:

    json.dump(

        feature_config,

        file,

        indent=4,

        allow_nan=False
    )


# ============================================================
# 27. FINAL EXECUTION SUMMARY
# ============================================================

print("\nFINAL EXECUTION SUMMARY")
print("-" * 70)

print(f"Total modeling orders: {len(model_data):,}")

print(f"Late orders: {model_data[TARGET].sum():,}")

print(
    f"On-time or early orders: "
    f"{(model_data[TARGET] == 0).sum():,}"
)

print(
    f"Overall late delivery rate: "
    f"{100 * model_data[TARGET].mean():.2f}%"
)

print(f"Training orders: {len(train):,}")

print(f"Validation orders: {len(validation):,}")

print(f"Test orders: {len(test):,}")

print(f"Categorical features: {len(CATEGORICAL_FEATURES)}")

print(f"Numerical features: {len(NUMERIC_FEATURES)}")

print(f"Total candidate features: {len(FEATURE_COLUMNS)}")

print(
    f"Quality checks passed: "
    f"{quality['passed'].sum()}/{len(quality)}"
)

print("\nGENERATED MODELING DATASETS")
print("-" * 70)

print("data/processed/late_delivery_model_data.csv")
print("data/processed/late_delivery_train.csv")
print("data/processed/late_delivery_validation.csv")
print("data/processed/late_delivery_test.csv")

print("\nFEATURE CONFIGURATION")

print("models/late_delivery_feature_config.json")

print("\n" + "=" * 70)
print("LATE DELIVERY DATA PREPARATION COMPLETED")
print("=" * 70)
