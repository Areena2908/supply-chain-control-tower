
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Automated Dashboard Runtime Testing
# ============================================================

from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import sys
import json
import traceback

import pandas as pd

from streamlit.testing.v1 import AppTest


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DASHBOARD_DIR = ROOT / "dashboard"
APP_PATH = DASHBOARD_DIR / "app.py"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DASHBOARD_DIR))

TIMEOUT = 180

PAGES = [
    "Executive Overview",
    "Logistics Performance",
    "Regional Analysis",
    "Product & Demand",
    "Financial Analysis",
    "Demand Forecasting",
    "Predictive Risk Intelligence"
]

RESULTS = []


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def find_navigation(app):

    widgets = (
        list(app.sidebar.radio)
        + list(app.sidebar.selectbox)
    )

    for widget in widgets:

        options = list(widget.options)

        if all(page in options for page in PAGES):

            return widget

    raise RuntimeError(
        "Dashboard navigation widget not found."
    )


def collect_messages(elements):

    messages = []

    for element in elements:

        value = getattr(
            element,
            "message",
            getattr(element, "value", str(element))
        )

        messages.append(str(value))

    return messages


def count_elements(app, element_type):

    try:

        return len(app.get(element_type))

    except Exception:

        return 0


# ============================================================
# TEST INDIVIDUAL DASHBOARD PAGE
# ============================================================

def test_dashboard_page(page):

    print_section(f"TESTING: {page}")

    start = perf_counter()

    result = {
        "dashboard_page": page,
        "status": "FAIL",
        "execution_seconds": 0,
        "metric_cards": 0,
        "plotly_charts": 0,
        "dataframes": 0,
        "tabs": 0,
        "download_buttons": 0,
        "exceptions": 0,
        "error_messages": 0,
        "warning_messages": 0,
        "details": ""
    }

    try:

        app = AppTest.from_file(
            str(APP_PATH),
            default_timeout=TIMEOUT
        )

        # Initial application execution.

        app.run(timeout=TIMEOUT)

        initial_exceptions = collect_messages(
            app.exception
        )

        if initial_exceptions:

            raise RuntimeError(
                "Initial application execution failed: "
                + " | ".join(initial_exceptions)
            )

        # Locate the sidebar navigation widget.

        navigation = find_navigation(app)

        # Select the requested dashboard module.

        if navigation.value != page:

            navigation.set_value(page)

            app.run(timeout=TIMEOUT)

        # Verify the selected page.

        selected_page = find_navigation(app).value

        if selected_page != page:

            raise RuntimeError(
                f"Expected page {page}, "
                f"but selected {selected_page}"
            )

        # Collect runtime errors and warnings.

        exceptions = collect_messages(
            app.exception
        )

        errors = collect_messages(
            app.error
        )

        warnings = collect_messages(
            app.warning
        )

        # Count rendered application components.

        result["metric_cards"] = len(app.metric)

        result["plotly_charts"] = count_elements(
            app,
            "plotly_chart"
        )

        result["dataframes"] = count_elements(
            app,
            "arrow_data_frame"
        )

        result["tabs"] = len(app.tabs)

        result["download_buttons"] = count_elements(
            app,
            "download_button"
        )

        result["exceptions"] = len(exceptions)

        result["error_messages"] = len(errors)

        result["warning_messages"] = len(warnings)

        # Verify that the page produced content.

        if exceptions or errors:

            result["details"] = " | ".join(
                exceptions + errors
            )

        elif result["metric_cards"] == 0:

            result["details"] = (
                "No KPI metric cards were rendered."
            )

        else:

            result["status"] = "PASS"

            result["details"] = (
                "Page executed successfully."
            )

        if warnings:

            print("\nDashboard warnings:")

            for warning in warnings:

                print(f"  - {warning}")

    except Exception as error:

        result["status"] = "FAIL"

        result["details"] = str(error)

        print("\nException details:")

        traceback.print_exc()

    finally:

        result["execution_seconds"] = round(
            perf_counter() - start,
            2
        )

        RESULTS.append(result)

        print(f"\nStatus:           {result['status']}")
        print(f"Execution time:   {result['execution_seconds']} sec")
        print(f"Metric cards:     {result['metric_cards']}")
        print(f"Plotly charts:    {result['plotly_charts']}")
        print(f"Dataframes:       {result['dataframes']}")
        print(f"Tabs:             {result['tabs']}")
        print(f"Download buttons: {result['download_buttons']}")
        print(f"Exceptions:       {result['exceptions']}")
        print(f"Error messages:   {result['error_messages']}")
        print(f"Warning messages: {result['warning_messages']}")
        print(f"Details:          {result['details']}")


# ============================================================
# GENERATE RUNTIME TEST REPORTS
# ============================================================

def generate_reports():

    print_section(
        "FINAL DASHBOARD RUNTIME TEST SUMMARY"
    )

    results = pd.DataFrame(RESULTS)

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

    total_execution_time = float(
        results["execution_seconds"].sum()
    )

    failed_pages = results[
        results["status"] == "FAIL"
    ]

    # Export detailed runtime results.

    results.to_csv(
        REPORT_DIR / "dashboard_runtime_test_results.csv",
        index=False
    )

    failed_pages.to_csv(
        REPORT_DIR / "dashboard_runtime_failed_tests.csv",
        index=False
    )

    summary = {
        "project": "Supply Chain Operations Control Tower",
        "test_framework": "Streamlit AppTest",
        "execution_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_dashboard_pages": total,
        "passed_pages": passed,
        "failed_pages": failed,
        "pass_rate_pct": round(pass_rate, 2),
        "total_execution_seconds": round(
            total_execution_time, 2
        ),
        "runtime_test_status": (
            "PASS" if failed == 0 else "FAIL"
        ),
        "manual_visual_testing": "Pending",
        "manual_download_testing": "Pending",
        "publication_privacy_review": "Pending"
    }

    with open(
        REPORT_DIR / "dashboard_runtime_test_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # Generate Markdown documentation.

    report = [
        "# Dashboard Runtime Testing Report",
        "",
        "## Supply Chain Operations Control Tower",
        "",
        f"- Total dashboard pages: {total}",
        f"- Passed pages: {passed}",
        f"- Failed pages: {failed}",
        f"- Pass rate: {pass_rate:.2f}%",
        f"- Total execution time: {total_execution_time:.2f} seconds",
        "",
        "## Individual Dashboard Results",
        ""
    ]

    for _, row in results.iterrows():

        report.extend([
            f"### {row['dashboard_page']}",
            "",
            f"- Status: {row['status']}",
            f"- Execution time: {row['execution_seconds']} seconds",
            f"- Metric cards: {row['metric_cards']}",
            f"- Plotly charts: {row['plotly_charts']}",
            f"- Dataframes: {row['dataframes']}",
            f"- Tabs: {row['tabs']}",
            f"- Exceptions: {row['exceptions']}",
            f"- Error messages: {row['error_messages']}",
            f"- Details: {row['details']}",
            ""
        ])

    report.extend([
        "## Testing Limitations",
        "",
        "- AppTest validates server-side application execution.",
        "- Default dashboard states are tested.",
        "- Browser-level chart rendering requires manual review.",
        "- Individual filter combinations require further testing.",
        "- Download buttons require manual verification.",
        "- Component counts are informational.",
        "- Runtime success does not establish production readiness."
    ])

    (
        REPORT_DIR / "dashboard_runtime_test_report.md"
    ).write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print(
        results[[
            "dashboard_page",
            "status",
            "execution_seconds",
            "metric_cards",
            "plotly_charts",
            "exceptions",
            "error_messages"
        ]].to_string(index=False)
    )

    print("\n" + "-" * 75)

    print(f"Total pages:     {total}")
    print(f"Passed pages:    {passed}")
    print(f"Failed pages:    {failed}")
    print(f"Pass rate:       {pass_rate:.2f}%")
    print(f"Execution time:  {total_execution_time:.2f} seconds")

    if failed:

        print("\nFAILED DASHBOARD PAGES")

        print(
            failed_pages[[
                "dashboard_page",
                "details"
            ]].to_string(index=False)
        )

    print("\nGenerated reports:")

    for filename in [
        "dashboard_runtime_test_results.csv",
        "dashboard_runtime_failed_tests.csv",
        "dashboard_runtime_test_summary.json",
        "dashboard_runtime_test_report.md"
    ]:

        print(f"  reports/{filename}")

    print("\n" + "=" * 75)
    print("DASHBOARD RUNTIME TESTING COMPLETED")
    print("=" * 75)

    return failed


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print_section(
        "SUPPLY CHAIN CONTROL TOWER - RUNTIME TESTING"
    )

    if not APP_PATH.exists():

        raise FileNotFoundError(APP_PATH)

    print(f"Application: {APP_PATH}")
    print(f"Dashboard pages: {len(PAGES)}")
    print(f"Timeout per run: {TIMEOUT} seconds")

    for page in PAGES:

        test_dashboard_page(page)

    failed = generate_reports()

    if failed:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
