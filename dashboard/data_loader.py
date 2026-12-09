
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Dashboard Data Access Layer
# ============================================================

from pathlib import Path
import json

import duckdb
import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
DASHBOARD_DIR = PROCESSED_DIR / "dashboard"

REPORTS_DIR = BASE_DIR / "reports"
SQL_DIR = BASE_DIR / "sql"
MODELS_DIR = BASE_DIR / "models"

DATABASE_PATH = PROCESSED_DIR / "supply_chain.duckdb"


# ============================================================
# DATABASE QUERY FUNCTION
# ============================================================

@st.cache_data(show_spinner=False, ttl=3600)
def run_query(query, parameters=None):

    if not DATABASE_PATH.exists():

        raise FileNotFoundError(
            f"Database not found: {DATABASE_PATH}"
        )

    connection = duckdb.connect(
        str(DATABASE_PATH),
        read_only=True
    )

    try:

        if parameters is None:

            result = connection.execute(query).df()

        else:

            result = connection.execute(
                query,
                parameters
            ).df()

        return result

    finally:

        connection.close()


# ============================================================
# LOAD EXISTING SQL ANALYTICS
# ============================================================

@st.cache_data(show_spinner=False, ttl=3600)
def load_sql_report(filename):

    path = SQL_DIR / Path(filename).name

    if not path.exists():

        raise FileNotFoundError(
            f"SQL report not found: {path}"
        )

    query = path.read_text(
        encoding="utf-8"
    )

    return run_query(query)


# ============================================================
# CSV AND JSON LOADERS
# ============================================================

@st.cache_data(show_spinner=False, ttl=3600)
def load_dashboard_csv(filename):

    path = DASHBOARD_DIR / Path(filename).name

    if not path.exists():

        raise FileNotFoundError(
            f"Dashboard data not found: {path}"
        )

    return pd.read_csv(path)


@st.cache_data(show_spinner=False, ttl=3600)
def load_report_csv(filename):

    path = REPORTS_DIR / Path(filename).name

    if not path.exists():

        raise FileNotFoundError(
            f"Report not found: {path}"
        )

    return pd.read_csv(path)


@st.cache_data(show_spinner=False, ttl=3600)
def load_dashboard_metadata(filename):

    path = DASHBOARD_DIR / Path(filename).name

    if not path.exists():

        raise FileNotFoundError(
            f"Metadata not found: {path}"
        )

    with open(path, encoding="utf-8") as file:

        return json.load(file)


# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================

def load_executive_kpis():

    return load_sql_report(
        "01_executive_kpis.sql"
    )


def load_shipping_performance():

    return load_sql_report(
        "02_shipping_performance.sql"
    )


def load_shipping_delay_analysis():

    return load_sql_report(
        "03_shipping_delay_analysis.sql"
    )


def load_regional_performance():

    return load_sql_report(
        "04_regional_performance.sql"
    )


def load_monthly_trends():

    return load_sql_report(
        "05_monthly_trends.sql"
    )


# ============================================================
# PRODUCT AND DEMAND ANALYTICS
# ============================================================

def load_order_quantity_analysis():

    return load_sql_report(
        "06_order_quantity_analysis.sql"
    )


def load_product_performance():

    return load_sql_report(
        "07_product_category_analysis.sql"
    )


def load_abc_classification():

    return load_sql_report(
        "08_abc_classification.sql"
    )


def load_category_department_performance():

    return load_sql_report(
        "09_category_department_analysis.sql"
    )


# ============================================================
# FINANCIAL AND OPERATIONAL ANALYTICS
# ============================================================

def load_financial_performance():

    return load_sql_report(
        "12_financial_profitability_analysis.sql"
    )


def load_operational_risk_factors():

    return load_sql_report(
        "13_operational_root_cause_analysis.sql"
    )


# ============================================================
# DEMAND FORECASTING
# ============================================================

def load_historical_demand():

    frame = load_dashboard_csv(
        "historical_daily_demand.csv"
    )

    frame["demand_date"] = pd.to_datetime(
        frame["demand_date"]
    )

    return frame


def load_forecast_kpis():

    return load_dashboard_csv(
        "forecast_kpis.csv"
    )


def load_forecast_models():

    return load_dashboard_csv(
        "forecast_model_metrics.csv"
    )


def load_forecast_champions():

    return load_dashboard_csv(
        "forecast_champion_models.csv"
    )


def load_future_forecasts():

    frame = load_dashboard_csv(
        "selected_demand_forecasts.csv"
    )

    frame["forecast_date"] = pd.to_datetime(
        frame["forecast_date"]
    )

    return frame


def load_forecast_monitoring():

    return load_dashboard_csv(
        "forecast_monitoring.csv"
    )


def load_recommended_forecast():

    return load_dashboard_csv(
        "recommended_demand_forecast.csv"
    )


# ============================================================
# PREDICTIVE RISK INTELLIGENCE
# ============================================================

def load_predictive_risk_kpis():

    return load_dashboard_csv(
        "predictive_risk_kpis.csv"
    )


def load_classification_leaderboard():

    return load_dashboard_csv(
        "classification_validation_leaderboard.csv"
    )


def load_classification_test_performance():

    return load_dashboard_csv(
        "classification_test_performance.csv"
    )


def load_order_risk_scores():

    frame = load_dashboard_csv(
        "order_risk_scores.csv"
    )

    frame["order_date"] = pd.to_datetime(
        frame["order_date"]
    )

    return frame


def load_risk_level_summary():

    return load_dashboard_csv(
        "risk_level_summary.csv"
    )


def load_risk_capacity_simulation():

    return load_dashboard_csv(
        "risk_review_capacity_simulation.csv"
    )


def load_global_explanations():

    return load_dashboard_csv(
        "risk_global_explanations.csv"
    )


def load_local_explanations():

    return load_dashboard_csv(
        "risk_local_explanations.csv"
    )


def load_shipping_risk_summary():

    return load_dashboard_csv(
        "shipping_risk_summary.csv"
    )


def load_monthly_risk_monitoring():

    return load_dashboard_csv(
        "monthly_risk_monitoring.csv"
    )


def load_shipping_sensitivity():

    return load_dashboard_csv(
        "classification_shipping_sensitivity.csv"
    )


# ============================================================
# DATASET INFORMATION
# ============================================================

def load_dataset_information():

    query = """
        SELECT
            COUNT(*) AS total_orders,
            MIN(order_date) AS start_date,
            MAX(order_date) AS end_date,
            SUM(total_order_items) AS total_order_items,
            SUM(total_units) AS total_units
        FROM orders
    """

    return run_query(query)


# ============================================================
# DASHBOARD READINESS VALIDATION
# ============================================================

def validate_dashboard_data():

    checks = []

    def add_check(name, path):

        checks.append({

            "resource": name,

            "available": (
                path.is_file()
                and path.stat().st_size > 0
            ),

            "path": str(
                path.relative_to(BASE_DIR)
            )
        })

    add_check(
        "DuckDB database",
        DATABASE_PATH
    )

    required_sql = [

        "01_executive_kpis.sql",
        "02_shipping_performance.sql",
        "03_shipping_delay_analysis.sql",
        "04_regional_performance.sql",
        "05_monthly_trends.sql",
        "06_order_quantity_analysis.sql",
        "07_product_category_analysis.sql",
        "08_abc_classification.sql",
        "09_category_department_analysis.sql",
        "12_financial_profitability_analysis.sql",
        "13_operational_root_cause_analysis.sql"
    ]

    for filename in required_sql:

        add_check(
            filename,
            SQL_DIR / filename
        )

    required_forecast_files = [

        "historical_daily_demand.csv",
        "forecast_kpis.csv",
        "forecast_model_metrics.csv",
        "forecast_champion_models.csv",
        "selected_demand_forecasts.csv",
        "forecast_monitoring.csv",
        "recommended_demand_forecast.csv",
        "forecast_dashboard_metadata.json"
    ]

    for filename in required_forecast_files:

        add_check(
            filename,
            DASHBOARD_DIR / filename
        )

    required_risk_files = [

        "predictive_risk_kpis.csv",
        "classification_validation_leaderboard.csv",
        "classification_test_performance.csv",
        "order_risk_scores.csv",
        "risk_level_summary.csv",
        "risk_review_capacity_simulation.csv",
        "risk_global_explanations.csv",
        "risk_local_explanations.csv",
        "shipping_risk_summary.csv",
        "monthly_risk_monitoring.csv",
        "classification_shipping_sensitivity.csv",
        "risk_dashboard_metadata.json"
    ]

    for filename in required_risk_files:

        add_check(
            filename,
            DASHBOARD_DIR / filename
        )

    return pd.DataFrame(checks)
