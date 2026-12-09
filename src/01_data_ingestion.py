
"""
Supply Chain Operations Control Tower
Phase 1: Data Ingestion and Quality Assessment

Objective:
Load the DataCo dataset and evaluate its structure,
completeness, consistency, and operational coverage.
"""

from pathlib import Path
import pandas as pd

# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"

DATA_FILE = RAW_DATA_PATH / "DataCoSupplyChainDataset.csv"


def load_data():
    """Load the original supply chain dataset."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    try:
        df = pd.read_csv(DATA_FILE, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(DATA_FILE, encoding="latin-1")

    print("\nDataset loaded successfully!")
    return df


def assess_data_quality(df):
    """Perform initial data quality checks."""

    print("\n" + "=" * 60)
    print("SUPPLY CHAIN DATA QUALITY REPORT")
    print("=" * 60)

    # Dataset dimensions
    print("\n1. DATASET OVERVIEW")
    print(f"Total records: {len(df):,}")
    print(f"Total columns: {df.shape[1]}")

    # Column names and data types
    print("\n2. COLUMN NAMES AND DATA TYPES")
    print(df.dtypes.to_string())

    # Missing values
    print("\n3. MISSING VALUES")
    missing = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (
            df.isnull().mean() * 100
        ).round(2)
    })

    missing = missing[missing["Missing Count"] > 0]
    print(missing.sort_values(
        "Missing Count", ascending=False
    ).to_string())

    # Duplicate records
    print("\n4. DUPLICATE RECORDS")
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    # Order-level information
    print("\n5. ORDER INFORMATION")
    print(f"Unique orders: {df['Order Id'].nunique():,}")
    print(f"Unique order items: {df['Order Item Id'].nunique():,}")

    # Date coverage
    print("\n6. DATE COVERAGE")
    order_dates = pd.to_datetime(
        df["order date (DateOrders)"],
        format="%m/%d/%Y %H:%M",
        errors="coerce"
    )

    print(f"Earliest order: {order_dates.min()}")
    print(f"Latest order: {order_dates.max()}")
    print(f"Invalid or missing dates: {order_dates.isna().sum():,}")

    # Delivery performance
    print("\n7. DELIVERY STATUS (ORDER-ITEM ROWS)")
    print(df["Delivery Status"].value_counts(dropna=False))

    # Shipping modes
    print("\n8. SHIPPING MODES (ORDER-ITEM ROWS)")
    print(df["Shipping Mode"].value_counts(dropna=False))

    print("\n" + "=" * 60)
    print("DATA QUALITY ASSESSMENT COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    data = load_data()
    assess_data_quality(data)
