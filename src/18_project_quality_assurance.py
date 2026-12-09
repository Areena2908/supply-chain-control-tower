
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Automated Project Quality Assurance
# ============================================================

from pathlib import Path
from datetime import datetime, timezone
import json
import math

import duckdb
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
DASHBOARD_DIR = DATA_DIR / "dashboard"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

DB_PATH = DATA_DIR / "supply_chain.duckdb"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHECKS = []


# ============================================================
# QUALITY ASSURANCE HELPERS
# ============================================================

def record_check(
    category,
    check_name,
    expected,
    actual,
    passed,
    severity="Critical"
):

    status = "PASS" if passed else "FAIL"

    CHECKS.append({
        "category": category,
        "check_name": check_name,
        "expected": str(expected),
        "actual": str(actual),
        "status": status,
        "severity": severity
    })

    print(f"[{status}] {check_name}")
    print(f"       Expected: {expected}")
    print(f"       Actual:   {actual}")


def check_equal(category, name, expected, actual):

    record_check(
        category,
        name,
        expected,
        actual,
        expected == actual
    )


def check_numeric(
    category,
    name,
    expected,
    actual,
    tolerance=0.01
):

    passed = math.isclose(
        float(expected),
        float(actual),
        rel_tol=0,
        abs_tol=tolerance
    )

    record_check(
        category,
        name,
        expected,
        actual,
        passed
    )


def read_csv(filename):

    path = DASHBOARD_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(path)


def print_section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


# ============================================================
# 1. PROJECT STRUCTURE VALIDATION
# ============================================================

def validate_project_structure():

    print_section("1. PROJECT STRUCTURE VALIDATION")

    required_folders = [
        "src",
        "sql",
        "dashboard",
        "dashboard/views",
        "data/raw",
        "data/processed",
        "data/processed/dashboard",
        "models",
        "reports",
        ".streamlit"
    ]

    for folder in required_folders:

        exists = (ROOT / folder).is_dir()

        record_check(
            "Project Structure",
            f"Directory: {folder}",
            True,
            exists,
            exists
        )

    required_modules = [
        "executive.py",
        "logistics.py",
        "regional.py",
        "product_demand.py",
        "financial.py",
        "demand_forecasting.py",
        "predictive_risk.py"
    ]

    for module in required_modules:

        path = ROOT / "dashboard" / "views" / module

        valid = (
            path.exists()
            and path.stat().st_size > 0
        )

        record_check(
            "Project Structure",
            f"Dashboard module: {module}",
            "Non-empty file",
            valid,
            valid
        )

    sql_files = list(
        (ROOT / "sql").glob("*.sql")
    )

    check_equal(
        "Project Structure",
        "SQL analysis files",
        13,
        len(sql_files)
    )

    source_files = list(
        (ROOT / "src").glob("[0-9][0-9]_*.py")
    )

    check_equal(
        "Project Structure",
        "Numbered Python scripts",
        18,
        len(source_files)
    )

    for filename in [
        "dashboard/app.py",
        "dashboard/data_loader.py",
        "dashboard/styles.py",
        ".streamlit/config.toml",
        ".gitignore",
        "data/processed/supply_chain.duckdb"
    ]:

        path = ROOT / filename

        valid = (
            path.exists()
            and path.stat().st_size > 0
        )

        record_check(
            "Project Structure",
            filename,
            "Non-empty file",
            valid,
            valid
        )


# ============================================================
# 2. PYTHON SYNTAX VALIDATION
# ============================================================

def validate_python_code():

    print_section("2. PYTHON SYNTAX VALIDATION")

    files = (
        list((ROOT / "src").rglob("*.py"))
        + list((ROOT / "dashboard").rglob("*.py"))
    )

    for path in sorted(files):

        try:

            compile(
                path.read_text(encoding="utf-8"),
                str(path),
                "exec"
            )

            record_check(
                "Python Syntax",
                str(path.relative_to(ROOT)),
                "Valid syntax",
                "Valid syntax",
                True
            )

        except Exception as error:

            record_check(
                "Python Syntax",
                str(path.relative_to(ROOT)),
                "Valid syntax",
                str(error),
                False
            )


# ============================================================
# 3. DATABASE INTEGRITY
# ============================================================

def validate_database():

    print_section("3. DATABASE INTEGRITY")

    con = duckdb.connect(
        str(DB_PATH),
        read_only=True
    )

    try:

        item_count = con.execute("""
            SELECT COUNT(*)
            FROM order_items
        """).fetchone()[0]

        check_equal(
            "Database Integrity",
            "Order item records",
            180519,
            item_count
        )

        order_count = con.execute("""
            SELECT COUNT(*)
            FROM orders
        """).fetchone()[0]

        check_equal(
            "Database Integrity",
            "Unique order records",
            65752,
            order_count
        )

        duplicate_orders = con.execute("""
            SELECT COUNT(*) - COUNT(DISTINCT order_id)
            FROM orders
        """).fetchone()[0]

        check_equal(
            "Database Integrity",
            "Duplicate order IDs",
            0,
            duplicate_orders
        )

        duplicate_items = con.execute("""
            SELECT
                COUNT(*) - COUNT(DISTINCT order_item_id)
            FROM order_items
        """).fetchone()[0]

        check_equal(
            "Database Integrity",
            "Duplicate order item IDs",
            0,
            duplicate_items
        )

        orphan_items = con.execute("""
            SELECT COUNT(*)
            FROM order_items i
            LEFT JOIN orders o
                ON i.order_id = o.order_id
            WHERE o.order_id IS NULL
        """).fetchone()[0]

        check_equal(
            "Database Integrity",
            "Orphan order items",
            0,
            orphan_items
        )

        invalid_dates = con.execute("""
            SELECT COUNT(*)
            FROM orders
            WHERE shipping_date < order_date
        """).fetchone()[0]

        check_equal(
            "Database Integrity",
            "Invalid shipping dates",
            0,
            invalid_dates
        )

        invalid_quantity = con.execute("""
            SELECT COUNT(*)
            FROM order_items
            WHERE order_item_quantity <= 0
               OR order_item_quantity IS NULL
        """).fetchone()[0]

        check_equal(
            "Database Integrity",
            "Invalid order quantities",
            0,
            invalid_quantity
        )

        inconsistent_units = con.execute("""
            WITH item_totals AS (
                SELECT
                    order_id,
                    SUM(order_item_quantity) AS units
                FROM order_items
                GROUP BY order_id
            )
            SELECT COUNT(*)
            FROM orders o
            JOIN item_totals i
                ON o.order_id = i.order_id
            WHERE o.total_units <> i.units
        """).fetchone()[0]

        check_equal(
            "Database Integrity",
            "Order and item quantity mismatches",
            0,
            inconsistent_units
        )

    finally:

        con.close()


# ============================================================
# 4. EXECUTIVE KPI RECONCILIATION
# ============================================================

def validate_executive_kpis():

    print_section("4. EXECUTIVE KPI RECONCILIATION")

    con = duckdb.connect(
        str(DB_PATH),
        read_only=True
    )

    try:

        result = con.execute("""
            SELECT
                COUNT(*) AS total_orders,
                SUM(total_units) AS total_units,
                SUM(is_canceled) AS canceled_orders,
                COUNT(*) FILTER (
                    WHERE is_canceled = 0
                ) AS non_canceled_orders,
                SUM(is_late_delivery) FILTER (
                    WHERE is_canceled = 0
                ) AS late_orders,
                SUM(is_on_time_or_early) FILTER (
                    WHERE is_canceled = 0
                ) AS on_time_orders
            FROM orders
        """).df().iloc[0]

        expected = {
            "total_orders": 65752,
            "total_units": 384079,
            "canceled_orders": 2855,
            "non_canceled_orders": 62897,
            "late_orders": 36048,
            "on_time_orders": 26849
        }

        for metric, value in expected.items():

            check_equal(
                "Executive KPIs",
                metric,
                value,
                int(result[metric])
            )

        late_rate = (
            result["late_orders"]
            / result["non_canceled_orders"] * 100
        )

        on_time_rate = (
            result["on_time_orders"]
            / result["non_canceled_orders"] * 100
        )

        cancellation_rate = (
            result["canceled_orders"]
            / result["total_orders"] * 100
        )

        check_numeric(
            "Executive KPIs",
            "Late delivery rate",
            57.31,
            late_rate
        )

        check_numeric(
            "Executive KPIs",
            "On-time or early delivery rate",
            42.69,
            on_time_rate
        )

        check_numeric(
            "Executive KPIs",
            "Cancellation rate",
            4.34,
            cancellation_rate
        )

        check_numeric(
            "Executive KPIs",
            "Delivery rate reconciliation",
            100,
            late_rate + on_time_rate
        )

    finally:

        con.close()


# ============================================================
# 5. FINANCIAL RECONCILIATION
# ============================================================

def validate_financial_metrics():

    print_section("5. FINANCIAL RECONCILIATION")

    con = duckdb.connect(
        str(DB_PATH),
        read_only=True
    )

    try:

        financial = con.execute("""
            SELECT
                SUM(sales) AS gross_sales,
                SUM(order_item_discount) AS discounts,
                SUM(order_item_total) AS net_sales,
                SUM(order_profit_per_order) AS profit,
                SUM(order_item_quantity) AS demand_units
            FROM order_items
            WHERE is_canceled = 0
        """).df().iloc[0]

        expected = {
            "gross_sales": 35214429.65,
            "discounts": 3569808.32,
            "net_sales": 31644665.08,
            "profit": 3806420.63,
            "demand_units": 367591
        }

        for metric, value in expected.items():

            check_numeric(
                "Financial Integrity",
                metric,
                value,
                financial[metric],
                tolerance=0.10
            )

        margin = (
            financial["profit"]
            / financial["net_sales"] * 100
        )

        discount_rate = (
            financial["discounts"]
            / financial["gross_sales"] * 100
        )

        check_numeric(
            "Financial Integrity",
            "Recorded profit margin",
            12.03,
            margin
        )

        check_numeric(
            "Financial Integrity",
            "Effective discount rate",
            10.14,
            discount_rate
        )

        rounding_difference = (
            financial["net_sales"]
            - (
                financial["gross_sales"]
                - financial["discounts"]
            )
        )

        check_numeric(
            "Financial Integrity",
            "Previously documented reconciliation difference",
            43.75,
            rounding_difference,
            tolerance=0.10
        )

    finally:

        con.close()


# ============================================================
# 6. FORECASTING VALIDATION
# ============================================================

def validate_forecasting():

    print_section("6. FORECASTING VALIDATION")

    history = read_csv(
        "historical_daily_demand.csv"
    )

    metrics = read_csv(
        "forecast_model_metrics.csv"
    )

    champions = read_csv(
        "forecast_champion_models.csv"
    )

    predictions = read_csv(
        "historical_forecast_predictions.csv"
    )

    future = read_csv(
        "selected_demand_forecasts.csv"
    )

    monitoring = read_csv(
        "forecast_monitoring.csv"
    )

    recommended = read_csv(
        "recommended_demand_forecast.csv"
    )

    check_equal(
        "Forecasting",
        "Historical daily observations",
        1127,
        len(history)
    )

    check_equal(
        "Forecasting",
        "Unique forecasting models",
        16,
        metrics["model"].nunique()
    )

    check_equal(
        "Forecasting",
        "Successful model evaluations",
        63,
        len(metrics)
    )

    check_equal(
        "Forecasting",
        "Historical forecast predictions",
        6757,
        len(predictions)
    )

    check_equal(
        "Forecasting",
        "Forecast monitoring records",
        246,
        len(monitoring)
    )

    check_equal(
        "Forecasting",
        "Selected future forecast records",
        51,
        len(future)
    )

    check_equal(
        "Forecasting",
        "Recommended planning horizons",
        3,
        len(recommended)
    )

    check_numeric(
        "Forecasting",
        "Historical demand reconciliation",
        367591,
        history["demand_units"].sum()
    )

    check_equal(
        "Forecasting",
        "Duplicate historical dates",
        0,
        int(history["demand_date"].duplicated().sum())
    )

    check_equal(
        "Forecasting",
        "Negative historical predictions",
        0,
        int((predictions["predicted_demand"] < 0).sum())
    )

    check_equal(
        "Forecasting",
        "Negative future predictions",
        0,
        int((future["predicted_demand"] < 0).sum())
    )

    dates = pd.to_datetime(
        history["demand_date"]
    )

    check_equal(
        "Forecasting",
        "Historical start date",
        "2015-01-01",
        str(dates.min().date())
    )

    check_equal(
        "Forecasting",
        "Historical end date",
        "2018-01-31",
        str(dates.max().date())
    )

    walk_forward = champions[
        (champions["strategy"] == "Walk Forward")
        & (champions["role"] == "Champion")
    ].iloc[0]

    check_equal(
        "Forecasting",
        "Walk-forward champion",
        "ARIMA (1,1,1)",
        walk_forward["model"]
    )

    check_numeric(
        "Forecasting",
        "Walk-forward validation WAPE",
        7.86154,
        walk_forward["validation_wape_pct"]
    )

    check_numeric(
        "Forecasting",
        "Walk-forward test WAPE",
        28.63552,
        walk_forward["test_wape_pct"]
    )

    # Recalculate WAPE independently.

    reconciliation_failures = 0

    for _, row in metrics.iterrows():

        subset = predictions[
            (predictions["model"] == row["model"])
            & (predictions["dataset"] == row["dataset"])
            & (predictions["strategy"] == row["strategy"])
        ]

        if subset.empty:

            reconciliation_failures += 1
            continue

        denominator = (
            subset["actual_demand"].abs().sum()
        )

        if denominator == 0:

            reconciliation_failures += 1
            continue

        calculated_wape = (
            (
                subset["actual_demand"]
                - subset["predicted_demand"]
            ).abs().sum()
            / denominator * 100
        )

        if not math.isclose(
            calculated_wape,
            row["wape_pct"],
            abs_tol=0.001,
            rel_tol=0
        ):

            reconciliation_failures += 1

    check_equal(
        "Forecasting",
        "WAPE reconciliation failures",
        0,
        reconciliation_failures
    )

    # Verify planning horizons.

    horizon_values = pd.to_numeric(
        future["planning_horizon"]
        .astype(str)
        .str.extract(r"(\d+)", expand=False),
        errors="coerce"
    )

    for horizon in [7, 14, 30]:

        subset = future[
            horizon_values == horizon
        ]

        check_equal(
            "Forecasting",
            f"{horizon}-day forecast records",
            horizon,
            len(subset)
        )

        rec = recommended[
            recommended["horizon_days"] == horizon
        ]

        if not rec.empty:

            check_numeric(
                "Forecasting",
                f"{horizon}-day forecast total reconciliation",
                rec.iloc[0]["forecast_total_units"],
                subset["predicted_demand"].sum(),
                tolerance=0.10
            )


# ============================================================
# 7. PREDICTIVE RISK VALIDATION
# ============================================================

def validate_predictive_risk():

    print_section("7. PREDICTIVE RISK VALIDATION")

    orders = read_csv(
        "order_risk_scores.csv"
    )

    test = read_csv(
        "classification_test_performance.csv"
    )

    validation = read_csv(
        "classification_validation_leaderboard.csv"
    )

    risk_summary = read_csv(
        "risk_level_summary.csv"
    )

    global_shap = read_csv(
        "risk_global_explanations.csv"
    )

    local_shap = read_csv(
        "risk_local_explanations.csv"
    )

    check_equal(
        "Predictive Risk",
        "Risk-scored orders",
        8043,
        len(orders)
    )

    check_equal(
        "Predictive Risk",
        "Classification models",
        9,
        test["model"].nunique()
    )

    check_equal(
        "Predictive Risk",
        "Duplicate risk-scored order IDs",
        0,
        int(orders["order_id"].duplicated().sum())
    )

    invalid_probabilities = (
        orders["late_delivery_probability"].isna()
        | ~orders["late_delivery_probability"].between(0, 1)
    ).sum()

    check_equal(
        "Predictive Risk",
        "Invalid prediction probabilities",
        0,
        int(invalid_probabilities)
    )

    invalid_scores = (
        orders["risk_score"].isna()
        | ~orders["risk_score"].between(0, 100)
    ).sum()

    check_equal(
        "Predictive Risk",
        "Invalid risk scores",
        0,
        int(invalid_scores)
    )

    champion = validation.sort_values(
        "validation_rank"
    ).iloc[0]

    check_equal(
        "Predictive Risk",
        "Validation champion",
        "XGBoost - Full",
        champion["model"]
    )

    champion_test = test[
        test["model"] == "XGBoost - Full"
    ].iloc[0]

    check_numeric(
        "Predictive Risk",
        "Champion test ROC-AUC",
        0.77823,
        champion_test["roc_auc"],
        tolerance=0.0001
    )

    check_numeric(
        "Predictive Risk",
        "Champion test average precision",
        0.85934,
        champion_test["average_precision"],
        tolerance=0.0001
    )

    check_numeric(
        "Predictive Risk",
        "Champion test F1 score",
        0.74366,
        champion_test["f1_score"],
        tolerance=0.0001
    )

    selected = (
        orders["selected_for_review"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0", "yes"])
    )

    prioritized = orders[selected]

    captured = int(
        prioritized["actual_late_delivery"].sum()
    )

    total_late = int(
        orders["actual_late_delivery"].sum()
    )

    check_equal(
        "Predictive Risk",
        "Total actual late orders",
        4636,
        total_late
    )

    check_equal(
        "Predictive Risk",
        "Prioritized orders",
        1609,
        len(prioritized)
    )

    check_equal(
        "Predictive Risk",
        "Captured late orders",
        1579,
        captured
    )

    precision = (
        captured / len(prioritized) * 100
    )

    lift = (
        (captured / len(prioritized))
        / (total_late / len(orders))
    )

    check_numeric(
        "Predictive Risk",
        "Operational review precision",
        98.1355,
        precision
    )

    check_numeric(
        "Predictive Risk",
        "Operational lift",
        1.7026,
        lift,
        tolerance=0.001
    )

    check_equal(
        "Predictive Risk",
        "Risk distribution reconciliation",
        len(orders),
        int(risk_summary["total_orders"].sum())
    )

    expected_risk_counts = {
        "Critical": 1233,
        "High": 1813,
        "Medium": 2336,
        "Low": 2661
    }

    for level, expected in expected_risk_counts.items():

        actual = int(
            (orders["risk_level"] == level).sum()
        )

        check_equal(
            "Predictive Risk",
            f"{level} risk orders",
            expected,
            actual
        )

    check_equal(
        "Predictive Risk",
        "Global SHAP feature records",
        239,
        len(global_shap)
    )

    check_equal(
        "Predictive Risk",
        "Local SHAP explanation records",
        1500,
        len(local_shap)
    )

    unknown_shap_orders = (
        ~local_shap["order_id"].isin(
            orders["order_id"]
        )
    ).sum()

    check_equal(
        "Predictive Risk",
        "Unmatched SHAP order IDs",
        0,
        int(unknown_shap_orders)
    )


# ============================================================
# 8. DASHBOARD ROUTING VALIDATION
# ============================================================

def validate_dashboard_routing():

    print_section("8. DASHBOARD ROUTING VALIDATION")

    app_text = (
        ROOT / "dashboard" / "app.py"
    ).read_text(encoding="utf-8")

    routes = {
        "Executive Overview": "render_executive",
        "Logistics Performance": "render_logistics",
        "Regional Analysis": "render_regional",
        "Product & Demand": "render_product_demand",
        "Financial Analysis": "render_financial",
        "Demand Forecasting": "render_demand_forecasting",
        "Predictive Risk Intelligence": "render_predictive_risk"
    }

    for page, function in routes.items():

        valid = (
            f'page == "{page}"' in app_text
            and f"{function}()" in app_text
        )

        record_check(
            "Dashboard Integration",
            f"Route: {page}",
            True,
            valid,
            valid
        )


# ============================================================
# 9. DATA PRIVACY SCHEMA CHECK
# ============================================================

def validate_privacy_schema():

    print_section("9. DATA PRIVACY SCHEMA CHECK")

    sensitive_columns = {
        "customer_email",
        "customer_password",
        "customer_fname",
        "customer_lname",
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
        "order_state"
    }

    con = duckdb.connect(
        str(DB_PATH),
        read_only=True
    )

    try:

        for table in ["orders", "order_items"]:

            schema = con.execute(
                f"DESCRIBE {table}"
            ).df()

            columns = set(
                schema["column_name"]
                .astype(str)
                .str.lower()
            )

            found = sorted(
                columns.intersection(
                    sensitive_columns
                )
            )

            record_check(
                "Privacy Schema",
                f"Known sensitive columns in {table}",
                "None",
                found if found else "None",
                len(found) == 0
            )

    finally:

        con.close()

    for path in sorted(
        DASHBOARD_DIR.glob("*.csv")
    ):

        columns = set(
            pd.read_csv(path, nrows=0)
            .columns.str.lower()
        )

        found = sorted(
            columns.intersection(
                sensitive_columns
            )
        )

        record_check(
            "Privacy Schema",
            f"Known sensitive columns: {path.name}",
            "None",
            found if found else "None",
            len(found) == 0
        )


# ============================================================
# 10. GENERATE QUALITY ASSURANCE REPORTS
# ============================================================

def generate_reports():

    print_section("FINAL QUALITY ASSURANCE SUMMARY")

    results = pd.DataFrame(CHECKS)

    total = len(results)

    passed = int(
        (results["status"] == "PASS").sum()
    )

    failed = int(
        (results["status"] == "FAIL").sum()
    )

    pass_rate = (
        passed / total * 100
        if total else 0
    )

    category_summary = (
        results.groupby(
            ["category", "status"]
        )
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    for column in ["PASS", "FAIL"]:

        if column not in category_summary:

            category_summary[column] = 0

    category_summary["total_checks"] = (
        category_summary["PASS"]
        + category_summary["FAIL"]
    )

    category_summary["pass_rate_pct"] = (
        category_summary["PASS"]
        / category_summary["total_checks"] * 100
    ).round(2)

    results.to_csv(
        REPORT_DIR / "project_qa_results.csv",
        index=False
    )

    category_summary.to_csv(
        REPORT_DIR / "project_qa_category_summary.csv",
        index=False
    )

    failed_checks = results[
        results["status"] == "FAIL"
    ]

    failed_checks.to_csv(
        REPORT_DIR / "project_qa_failed_checks.csv",
        index=False
    )

    summary = {
        "project": "Supply Chain Operations Control Tower",
        "execution_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_checks": total,
        "passed_checks": passed,
        "failed_checks": failed,
        "pass_rate_pct": round(pass_rate, 2),
        "automated_qa_status": (
            "PASS" if failed == 0 else "FAIL"
        ),
        "manual_runtime_testing": "Pending",
        "publication_privacy_review": "Pending",
        "deployment_readiness": "Not yet verified"
    }

    with open(
        REPORT_DIR / "project_qa_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    report = [
        "# Supply Chain Operations Control Tower",
        "## Automated Quality Assurance Report",
        "",
        f"Total checks: {total}",
        f"Passed checks: {passed}",
        f"Failed checks: {failed}",
        f"Pass rate: {pass_rate:.2f}%",
        "",
        "## Automated QA Status",
        summary["automated_qa_status"],
        "",
        "## Category Results",
        ""
    ]

    for _, row in category_summary.iterrows():

        report.append(
            f"- {row['category']}: "
            f"{row['PASS']}/{row['total_checks']} passed"
        )

    report.extend([
        "",
        "## Failed Checks",
        ""
    ])

    if failed_checks.empty:

        report.append(
            "No failed automated checks."
        )

    else:

        for _, row in failed_checks.iterrows():

            report.append(
                f"- {row['check_name']}: "
                f"expected {row['expected']}; "
                f"actual {row['actual']}"
            )

    report.extend([
        "",
        "## Remaining Validation",
        "",
        "- Interactive dashboard runtime testing.",
        "- Git repository privacy and security review.",
        "- Dependency reproducibility testing.",
        "- Deployment environment validation.",
        "",
        "## Limitations",
        "",
        "- Automated checks do not guarantee that every "
        "dashboard interaction works.",
        "- Schema checks do not establish full anonymization.",
        "- Historical model performance does not guarantee "
        "production performance.",
        "- Passing QA does not independently establish "
        "deployment readiness."
    ])

    (
        REPORT_DIR / "project_qa_report.md"
    ).write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print(
        category_summary.to_string(index=False)
    )

    print("\n" + "-" * 75)

    print(f"Total checks:  {total}")
    print(f"Passed checks: {passed}")
    print(f"Failed checks: {failed}")
    print(f"Pass rate:     {pass_rate:.2f}%")

    if failed:

        print("\nFAILED CHECKS")
        print("-" * 75)

        print(
            failed_checks[[
                "category",
                "check_name",
                "expected",
                "actual"
            ]].to_string(index=False)
        )

    print("\nGenerated QA reports:")

    for filename in [
        "project_qa_results.csv",
        "project_qa_category_summary.csv",
        "project_qa_failed_checks.csv",
        "project_qa_summary.json",
        "project_qa_report.md"
    ]:

        print(f"  reports/{filename}")

    print("\n" + "=" * 75)
    print("AUTOMATED PROJECT QUALITY ASSURANCE COMPLETED")
    print("=" * 75)

    return failed


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 75)
    print("SUPPLY CHAIN OPERATIONS CONTROL TOWER")
    print("AUTOMATED PROJECT QUALITY ASSURANCE")
    print("=" * 75)

    validators = [
        validate_project_structure,
        validate_python_code,
        validate_database,
        validate_executive_kpis,
        validate_financial_metrics,
        validate_forecasting,
        validate_predictive_risk,
        validate_dashboard_routing,
        validate_privacy_schema
    ]

    for validator in validators:

        try:

            validator()

        except Exception as error:

            record_check(
                "Execution",
                validator.__name__,
                "Successful execution",
                str(error),
                False
            )

    failed = generate_reports()

    if failed:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
