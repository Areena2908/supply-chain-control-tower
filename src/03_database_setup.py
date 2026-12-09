
"""
Supply Chain Operations Control Tower
DuckDB Database Setup

Objective:
Create a local analytical database with
order-item and order-level tables.
"""

from pathlib import Path
import duckdb

# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEANED_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "supply_chain_cleaned.csv"
)

DATABASE_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "supply_chain.duckdb"
)


def create_database():

    if not CLEANED_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {CLEANED_FILE}"
        )

    print("=" * 60)
    print("SUPPLY CHAIN DATABASE SETUP")
    print("=" * 60)

    con = duckdb.connect(str(DATABASE_FILE))

    try:
        # Create order-item-level table
        con.execute("""
            CREATE OR REPLACE TABLE order_items AS
            SELECT *
            FROM read_csv_auto(?, header = true)
        """, [str(CLEANED_FILE)])

        print("\nOrder items table created successfully.")

        # Validate order-level consistency
        inconsistent_orders = con.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT order_id
                FROM order_items
                GROUP BY order_id
                HAVING COUNT(DISTINCT delivery_status) > 1
                    OR COUNT(DISTINCT shipping_mode) > 1
                    OR COUNT(DISTINCT order_date) > 1
                    OR COUNT(DISTINCT shipping_date) > 1
            ) AS inconsistent
        """).fetchone()[0]

        if inconsistent_orders > 0:
            raise ValueError(
                "Inconsistent orders require investigation."
            )

        # Create unique-order-level table
        con.execute("""
            CREATE OR REPLACE TABLE orders AS
            SELECT
                order_id,
                MIN(order_date) AS order_date,
                MIN(shipping_date) AS shipping_date,
                MIN(delivery_status) AS delivery_status,
                MIN(shipping_mode) AS shipping_mode,
                MAX(is_canceled) AS is_canceled,
                MAX(is_late_delivery) AS is_late_delivery,
                MAX(is_on_time_or_early) AS is_on_time_or_early,
                COUNT(*) AS total_order_items,
                SUM(order_item_quantity) AS total_units
            FROM order_items
            GROUP BY order_id
        """)

        print("Orders table created successfully.")

        # Validate database records
        print("\n1. TABLE VALIDATION")

        item_count = con.execute("""
            SELECT COUNT(*) FROM order_items
        """).fetchone()[0]

        order_count = con.execute("""
            SELECT COUNT(*) FROM orders
        """).fetchone()[0]

        unique_items = con.execute("""
            SELECT COUNT(DISTINCT order_item_id)
            FROM order_items
        """).fetchone()[0]

        print(f"Order-item records: {item_count:,}")
        print(f"Unique orders: {order_count:,}")
        print(f"Unique order items: {unique_items:,}")

        # Display available tables
        print("\n2. AVAILABLE DATABASE TABLES")
        print(con.execute("SHOW TABLES").df().to_string(index=False))

        # Display table schema
        print("\n3. ORDER ITEMS TABLE SCHEMA")
        print(
            con.execute("DESCRIBE order_items")
            .df().to_string(index=False)
        )

        print("\n4. ORDERS TABLE SCHEMA")
        print(
            con.execute("DESCRIBE orders")
            .df().to_string(index=False)
        )

        # Calculate unique-order-level delivery KPIs
        print("\n5. ORDER-LEVEL DELIVERY PERFORMANCE")

        results = con.execute("""
            SELECT
                COUNT(*) AS total_orders,

                SUM(is_canceled) AS canceled_orders,

                COUNT(*) FILTER (
                    WHERE is_canceled = 0
                ) AS non_canceled_orders,

                SUM(is_late_delivery) AS late_orders,

                SUM(is_on_time_or_early) AS on_time_or_early_orders,

                ROUND(
                    AVG(is_late_delivery) * 100, 2
                ) AS late_delivery_rate,

                ROUND(
                    AVG(is_on_time_or_early) * 100, 2
                ) AS on_time_or_early_rate

            FROM orders
        """).df()

        print(results.to_string(index=False))

        print("\nDatabase saved successfully!")
        print(f"Location: {DATABASE_FILE}")

    finally:
        con.close()

    print("\nDATABASE SETUP COMPLETED")


if __name__ == "__main__":
    create_database()
