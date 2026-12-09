
"""
Supply Chain Operations Control Tower
Reusable SQL Query Executor
"""

from pathlib import Path
import sys
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASE_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "supply_chain.duckdb"
)

SQL_FOLDER = PROJECT_ROOT / "sql"


def run_query(filename):

    sql_file = SQL_FOLDER / filename

    if not sql_file.exists():
        raise FileNotFoundError(
            f"SQL file not found: {sql_file}"
        )

    query = sql_file.read_text(encoding="utf-8")

    con = duckdb.connect(
        str(DATABASE_FILE),
        read_only=True
    )

    try:
        print("\n" + "=" * 60)
        print(f"EXECUTING: {filename}")
        print("=" * 60)

        results = con.execute(query).df()

        print("\nQUERY RESULTS\n")

        print(results.to_string(index=False))

        print("\nQUERY EXECUTED SUCCESSFULLY")

    finally:
        con.close()


if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("Usage: python src/04_run_sql.py filename.sql")
        sys.exit(1)

    run_query(sys.argv[1])
