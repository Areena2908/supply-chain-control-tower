
"""
Supply Chain Operations Control Tower
Data Cleaning and Transformation

Objective:
Prepare a clean, privacy-conscious dataset
for supply chain analytics and predictive modeling.
"""

from pathlib import Path
import re
import pandas as pd

# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = (
    PROJECT_ROOT / "data" / "raw"
    / "DataCoSupplyChainDataset.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "supply_chain_cleaned.csv"
)


def load_data():
    """Load the original dataset."""

    try:
        df = pd.read_csv(RAW_FILE, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(RAW_FILE, encoding="latin-1")

    print(f"Original records: {len(df):,}")
    print(f"Original columns: {df.shape[1]}")

    return df


def standardize_columns(df):
    """Convert column names to snake_case."""

    df.columns = [
        re.sub(r"[^a-z0-9]+", "_", col.lower()).strip("_")
        for col in df.columns
    ]

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    print("\nColumn names standardized.")

    return df


def remove_sensitive_columns(df):
    """Remove customer identifiers and sensitive information."""

    sensitive_columns = [
        "customer_email",
        "customer_fname",
        "customer_lname",
        "customer_password",
        "customer_street",
        "customer_zipcode",
        "customer_id",
        "order_customer_id",
        "customer_city",
        "customer_state",
        "latitude",
        "longitude",
        "order_zipcode",
        "order_city",
        "order_state",
        "product_image",
        "product_description"
    ]

    existing_columns = [
        col for col in sensitive_columns
        if col in df.columns
    ]

    df = df.drop(columns=existing_columns)

    print("\nRemoved sensitive and unnecessary columns:")
    for col in existing_columns:
        print(f" - {col}")

    print(f"Total columns removed: {len(existing_columns)}")

    return df


def clean_dates(df):
    """Convert and validate order and shipping dates."""

    df = df.rename(columns={
        "order_date_dateorders": "order_date",
        "shipping_date_dateorders": "shipping_date"
    })

    for col in ["order_date", "shipping_date"]:
        df[col] = pd.to_datetime(
            df[col],
            format="%m/%d/%Y %H:%M",
            errors="coerce"
        )

        print(
            f"Invalid or missing {col}: "
            f"{df[col].isna().sum():,}"
        )

    return df


def clean_records(df):
    """Remove exact duplicates and validate order items."""

    before = len(df)

    df = df.drop_duplicates().copy()

    print(f"\nDuplicate rows removed: {before - len(df):,}")

    duplicate_items = df["order_item_id"].duplicated().sum()

    print(f"Duplicate order item IDs: {duplicate_items:,}")

    if duplicate_items > 0:
        raise ValueError(
            "Duplicate order item IDs require investigation."
        )

    return df


def engineer_features(df):
    """Create analytical features."""

    # Calendar features
    df["order_year"] = df["order_date"].dt.year
    df["order_month"] = df["order_date"].dt.month
    df["order_quarter"] = df["order_date"].dt.quarter
    df["order_day_of_week"] = df["order_date"].dt.day_name()

    df["order_year_month"] = (
        df["order_date"].dt.to_period("M").astype("string")
    )

    # Shipping performance
    df["shipping_delay_days"] = (
        df["days_for_shipping_real"]
        - df["days_for_shipment_scheduled"]
    )

    # Delivery indicators
    status = df["delivery_status"]

    df["is_canceled"] = (
        status.eq("Shipping canceled").astype("Int64")
    )

    df["is_late_delivery"] = (
        status.eq("Late delivery").astype("Int64")
    )

    df["is_on_time_or_early"] = (
        status.isin([
            "Shipping on time",
            "Advance shipping"
        ]).astype("Int64")
    )

    # Exclude canceled shipments from delivery KPIs
    canceled = status.eq("Shipping canceled")

    df.loc[
        canceled,
        ["is_late_delivery", "is_on_time_or_early"]
    ] = pd.NA

    print("\nAnalytical features created.")

    return df


def validate_data(df):
    """Perform final data quality checks."""

    print("\n" + "=" * 60)
    print("CLEANED DATA VALIDATION")
    print("=" * 60)

    print(f"Total records: {len(df):,}")
    print(f"Total columns: {df.shape[1]}")
    print(f"Unique orders: {df['order_id'].nunique():,}")
    print(f"Unique order items: {df['order_item_id'].nunique():,}")

    print("\nRemaining missing values:")

    missing = df.isna().sum()
    print(missing[missing > 0].to_string())

    print("\nDate validation:")

    invalid_sequence = (
        df["shipping_date"] < df["order_date"]
    ).sum()

    print(f"Shipping before order date: {invalid_sequence:,}")

    print("\nQuantity validation:")

    invalid_quantity = (
        df["order_item_quantity"] <= 0
    ).sum()

    print(f"Non-positive quantities: {invalid_quantity:,}")

    print("\nDelivery status distribution:")
    print(df["delivery_status"].value_counts(dropna=False))

    # Check consistency across items in each order
    print("\nOrder-level consistency checks:")

    for col in [
        "delivery_status",
        "shipping_mode",
        "order_date",
        "shipping_date"
    ]:
        inconsistent = (
            df.groupby("order_id")[col]
            .nunique(dropna=False)
            .gt(1)
            .sum()
        )

        print(f"Orders with inconsistent {col}: {inconsistent:,}")

    # Calculate order-item-level delivery performance
    print("\nInitial delivery KPIs (order-item level):")

    late_rate = df["is_late_delivery"].mean() * 100
    on_time_rate = df["is_on_time_or_early"].mean() * 100

    print(f"Late delivery rate: {late_rate:.2f}%")
    print(f"On-time or early rate: {on_time_rate:.2f}%")


def save_data(df):
    """Save the cleaned dataset locally."""

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nCleaned dataset saved successfully!")
    print(f"Location: {OUTPUT_FILE}")


def main():
    print("=" * 60)
    print("SUPPLY CHAIN DATA CLEANING PIPELINE")
    print("=" * 60)

    df = load_data()
    df = standardize_columns(df)
    df = remove_sensitive_columns(df)
    df = clean_dates(df)
    df = clean_records(df)
    df = engineer_features(df)

    validate_data(df)
    save_data(df)

    print("\nDATA CLEANING PIPELINE COMPLETED")


if __name__ == "__main__":
    main()
