
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Predictive Risk Intelligence
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from styles import COLORS, style_chart


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "dashboard"

RISK_ORDER = [
    "Critical",
    "High",
    "Medium",
    "Low"
]

RISK_COLORS = {
    "Critical": "#EF4444",
    "High": "#F97316",
    "Medium": "#EAB308",
    "Low": "#22C55E"
}

CHAMPION = "XGBoost - Full"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_data(show_spinner=False)
def load_risk_data(filename):

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Missing risk dashboard file: {path}"
        )

    return pd.read_csv(path)


def show_chart(fig, height=400):

    st.plotly_chart(
        style_chart(fig, height=height),
        width="stretch"
    )


def download_csv(df, filename, label):

    st.download_button(
        label=label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=f"download_{filename}"
    )


def safe_percentage(numerator, denominator):

    if denominator == 0:
        return 0.0

    return numerator / denominator * 100


def format_number(value, decimals=2):

    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}"


# ============================================================
# MAIN DASHBOARD
# ============================================================

def render_predictive_risk():

    st.header("Predictive Risk Intelligence")

    st.caption(
        "Machine Learning | Delivery Risk | "
        "Operational Prioritization | Explainable AI"
    )

    st.info(
        "Historical test-period risk scores from October 2017 "
        "through January 2018. This is a retrospective "
        "decision-support simulation, not a live shipment "
        "monitoring system."
    )

    # ========================================================
    # LOAD DATA
    # ========================================================

    try:

        orders = load_risk_data(
            "order_risk_scores.csv"
        )

        risk_summary = load_risk_data(
            "risk_level_summary.csv"
        )

        validation = load_risk_data(
            "classification_validation_leaderboard.csv"
        )

        test = load_risk_data(
            "classification_test_performance.csv"
        )

        all_metrics = load_risk_data(
            "classification_model_metrics.csv"
        )

        capacity = load_risk_data(
            "risk_review_capacity_simulation.csv"
        )

        model_capacity = load_risk_data(
            "classification_review_capacity.csv"
        )

        sensitivity = load_risk_data(
            "classification_shipping_sensitivity.csv"
        )

        global_explanations = load_risk_data(
            "risk_global_explanations.csv"
        )

        local_explanations = load_risk_data(
            "risk_local_explanations.csv"
        )

        monthly = load_risk_data(
            "monthly_risk_monitoring.csv"
        )

        shipping = load_risk_data(
            "shipping_risk_summary.csv"
        )

        structural = load_risk_data(
            "classification_structural_performance.csv"
        )

        improvement = load_risk_data(
            "classification_baseline_improvement.csv"
        )

        verification = load_risk_data(
            "champion_model_verification.csv"
        )

    except Exception as error:

        st.error(
            f"Unable to load predictive risk data: {error}"
        )

        return

    orders["order_date"] = pd.to_datetime(
        orders["order_date"]
    )

    orders["order_id"] = orders["order_id"].astype(str)

    local_explanations["order_id"] = (
        local_explanations["order_id"].astype(str)
    )

    orders["actual_late_delivery"] = pd.to_numeric(
        orders["actual_late_delivery"],
        errors="coerce"
    )

    orders["risk_score"] = pd.to_numeric(
        orders["risk_score"],
        errors="coerce"
    )

    orders["risk_rank"] = pd.to_numeric(
        orders["risk_rank"],
        errors="coerce"
    )

    orders["selected_for_review"] = (
        orders["selected_for_review"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0", "yes"])
    )

    orders = orders.sort_values(
        "risk_rank"
    ).reset_index(drop=True)

    champion_test = test[
        test["model"] == CHAMPION
    ]

    champion_validation = validation[
        validation["model"] == CHAMPION
    ]

    if (
        champion_test.empty
        or champion_validation.empty
    ):

        st.error("Champion model metrics are unavailable.")
        return

    champion_test = champion_test.iloc[0]

    champion_validation = champion_validation.iloc[0]

    prioritized = orders[
        orders["selected_for_review"]
    ].copy()

    total_orders = len(orders)

    total_late = int(
        orders["actual_late_delivery"].sum()
    )

    captured_late = int(
        prioritized["actual_late_delivery"].sum()
    )

    review_precision = safe_percentage(
        captured_late,
        len(prioritized)
    )

    capture_rate = safe_percentage(
        captured_late,
        total_late
    )

    baseline_late_rate = (
        total_late / total_orders
        if total_orders else 0
    )

    operational_lift = (
        review_precision / 100 / baseline_late_rate
        if baseline_late_rate else 0
    )

    # ========================================================
    # EXECUTIVE KPIs
    # ========================================================

    st.subheader("Predictive Risk Executive KPIs")

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
    "Champion Model",
    "XGBoost",
    help="Champion model: XGBoost - Full feature set"
    )

    k2.metric(
        "Models Compared",
        test["model"].nunique()
    )

    k3.metric(
        "Risk-Scored Orders",
        f"{total_orders:,}"
    )

    k4.metric(
        "Test ROC-AUC",
        f"{champion_test['roc_auc']:.4f}"
    )

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Average Precision",
        f"{champion_test['average_precision'] * 100:.2f}%"
    )

    k2.metric(
        "Test F1 Score",
        f"{champion_test['f1_score'] * 100:.2f}%"
    )

    k3.metric(
        "Review Precision",
        f"{review_precision:.2f}%"
    )

    k4.metric(
        "Operational Lift",
        f"{operational_lift:.3f}x"
    )

    st.caption(
        "Review precision and lift refer to the exported "
        "20% historical review-capacity scenario. "
        "Average precision is a ranking metric, not accuracy."
    )

    st.divider()

    # ========================================================
    # DASHBOARD TABS
    # ========================================================

    (
        overview_tab,
        orders_tab,
        capacity_tab,
        performance_tab,
        explanation_tab,
        monitoring_tab,
        governance_tab
    ) = st.tabs([
        "Risk Overview",
        "Order Intelligence",
        "Operational Prioritization",
        "Model Performance",
        "SHAP Explainability",
        "Risk Monitoring",
        "Model Governance"
    ])

    # ========================================================
    # TAB 1: RISK OVERVIEW
    # ========================================================

    with overview_tab:

        st.subheader("Order Risk Distribution")

        summary = risk_summary.sort_values(
            "sort_order"
        )

        c1, c2, c3, c4 = st.columns(4)

        for column, level in zip(
            [c1, c2, c3, c4],
            RISK_ORDER
        ):

            row = summary[
                summary["risk_level"] == level
            ]

            count = (
                int(row.iloc[0]["total_orders"])
                if not row.empty else 0
            )

            column.metric(
                f"{level} Risk Orders",
                f"{count:,}"
            )

        left, right = st.columns(2)

        with left:

            fig = px.pie(
                summary,
                names="risk_level",
                values="total_orders",
                color="risk_level",
                color_discrete_map=RISK_COLORS,
                hole=0.60,
                title="Risk Level Distribution",
                category_orders={
                    "risk_level": RISK_ORDER
                }
            )

            fig.update_traces(
                textinfo="label+percent"
            )

            show_chart(fig, 430)

        with right:

            fig = px.bar(
                summary,
                x="risk_level",
                y="actual_late_rate_pct",
                color="risk_level",
                color_discrete_map=RISK_COLORS,
                category_orders={
                    "risk_level": RISK_ORDER
                },
                text_auto=".2f",
                title="Observed Late Rate by Risk Level"
            )

            fig.update_layout(showlegend=False)

            fig.update_yaxes(
                range=[0, 110],
                ticksuffix="%"
            )

            show_chart(fig, 430)

        fig = px.histogram(
            orders,
            x="risk_score",
            color="risk_level",
            nbins=40,
            color_discrete_map=RISK_COLORS,
            title="Distribution of Predicted Risk Scores",
            labels={
                "risk_score": "Risk Score (0–100)"
            }
        )

        show_chart(fig)

        st.subheader("Shipping Mode Risk Analysis")

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=shipping["shipping_mode"],
            y=shipping["actual_late_rate_pct"],
            name="Observed Late Rate",
            marker_color=COLORS["danger"]
        ))

        fig.add_trace(go.Bar(
            x=shipping["shipping_mode"],
            y=shipping["average_predicted_risk"],
            name="Average Predicted Risk",
            marker_color=COLORS["primary"]
        ))

        fig.update_layout(
            title="Observed vs Predicted Shipping Risk",
            barmode="group",
            yaxis_title="Percentage / Risk Score"
        )

        show_chart(fig, 430)

        st.subheader("Regional Risk Concentration")

        regional = (
            orders.groupby(
                ["market", "order_region"],
                dropna=False
            )
            .agg(
                total_orders=("order_id", "count"),
                average_risk=("risk_score", "mean"),
                actual_late_orders=(
                    "actual_late_delivery", "sum"
                ),
                prioritized_orders=(
                    "selected_for_review", "sum"
                )
            )
            .reset_index()
        )

        regional["actual_late_rate_pct"] = (
            regional["actual_late_orders"]
            / regional["total_orders"] * 100
        )

        regional["region_label"] = (
            regional["market"].astype(str)
            + " | "
            + regional["order_region"].astype(str)
        )

        fig = px.scatter(
            regional,
            x="total_orders",
            y="average_risk",
            size="actual_late_orders",
            color="market",
            hover_name="region_label",
            hover_data=[
                "actual_late_rate_pct",
                "prioritized_orders"
            ],
            title="Regional Risk and Order Volume",
            labels={
                "total_orders": "Order Volume",
                "average_risk": "Average Risk Score"
            }
        )

        show_chart(fig, 450)

        st.dataframe(
            summary.round(3),
            width="stretch",
            hide_index=True
        )

        download_csv(
            summary,
            "risk_level_summary_export.csv",
            "Download Risk Summary"
        )

    # ========================================================
    # TAB 2: ORDER RISK INTELLIGENCE
    # ========================================================

    with orders_tab:

        st.subheader("Order-Level Risk Intelligence")

        st.caption(
            "Filter historical orders and identify "
            "high-priority cases for operational review."
        )

        f1, f2 = st.columns(2)

        with f1:

            risk_filter = st.multiselect(
                "Risk level",
                options=RISK_ORDER,
                default=RISK_ORDER,
                key="risk_level_filter"
            )

            market_options = sorted(
                orders["market"].dropna().unique()
            )

            market_filter = st.multiselect(
                "Market",
                options=market_options,
                default=market_options,
                key="risk_market_filter"
            )

        with f2:

            shipping_options = sorted(
                orders["shipping_mode"].dropna().unique()
            )

            shipping_filter = st.multiselect(
                "Shipping mode",
                options=shipping_options,
                default=shipping_options,
                key="risk_shipping_filter"
            )

            score_range = st.slider(
                "Risk score range",
                min_value=0,
                max_value=100,
                value=(0, 100),
                key="risk_score_range"
            )

        order_search = st.text_input(
            "Search order ID",
            placeholder="Enter an order ID",
            key="risk_order_search"
        )

        review_only = st.checkbox(
            "Show prioritized orders only",
            key="risk_review_only"
        )

        filtered = orders[
            orders["risk_level"].isin(risk_filter)
            & orders["market"].isin(market_filter)
            & orders["shipping_mode"].isin(shipping_filter)
            & orders["risk_score"].between(
                score_range[0],
                score_range[1]
            )
        ].copy()

        if order_search.strip():

            filtered = filtered[
                filtered["order_id"].str.contains(
                    order_search.strip(),
                    regex=False,
                    na=False
                )
            ]

        if review_only:

            filtered = filtered[
                filtered["selected_for_review"]
            ]

        filtered = filtered.sort_values(
            "risk_rank"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Matching Orders",
            f"{len(filtered):,}"
        )

        c2.metric(
            "Average Risk Score",
            format_number(
                filtered["risk_score"].mean()
            )
        )

        c3.metric(
            "Prioritized Orders",
            f"{filtered['selected_for_review'].sum():,}"
        )

        c4.metric(
            "Recorded Net Order Value",
            f"{filtered['net_order_value'].sum():,.2f}"
        )

        if filtered.empty:

            st.warning(
                "No orders match the selected filters."
            )

        else:

            display_columns = [
                "risk_rank",
                "order_id",
                "order_date",
                "shipping_mode",
                "market",
                "order_region",
                "total_units",
                "net_order_value",
                "risk_score",
                "risk_level",
                "selected_for_review",
                "recommended_action"
            ]

            st.dataframe(
                filtered[display_columns],
                width="stretch",
                hide_index=True,
                column_config={
                    "risk_score": st.column_config.ProgressColumn(
                        "Risk Score",
                        min_value=0,
                        max_value=100,
                        format="%.2f"
                    ),
                    "selected_for_review":
                        st.column_config.CheckboxColumn(
                            "Prioritized"
                        )
                }
            )

            st.caption(
                "Recorded order value is financial "
                "exposure, not verified financial loss."
            )

            st.subheader("Recommended Operational Actions")

            action_summary = (
                filtered.groupby(
                    "recommended_action",
                    dropna=False
                )
                .size()
                .reset_index(name="orders")
                .sort_values(
                    "orders",
                    ascending=False
                )
            )

            st.dataframe(
                action_summary,
                width="stretch",
                hide_index=True
            )

            download_csv(
                filtered[display_columns],
                "prioritized_order_risk_export.csv",
                "Download Filtered Risk Orders"
            )

            with st.expander(
                "Retrospective Outcome Verification"
            ):

                st.dataframe(
                    filtered[[
                        "order_id",
                        "risk_score",
                        "risk_level",
                        "actual_late_delivery",
                        "predicted_late_delivery"
                    ]],
                    width="stretch",
                    hide_index=True
                )

                st.caption(
                    "Actual outcomes are shown for historical "
                    "evaluation only. They are not available "
                    "when scoring a new order."
                )

    # ========================================================
    # TAB 3: OPERATIONAL PRIORITIZATION
    # ========================================================

    with capacity_tab:

        st.subheader("Operational Review Capacity Simulator")

        st.write(
            "Estimate how many historical late orders "
            "could be identified when review capacity "
            "is limited."
        )

        review_capacity = st.slider(
            "Percentage of orders available for review",
            min_value=5,
            max_value=100,
            value=20,
            step=5,
            key="operational_review_capacity"
        )

        review_count = min(
            total_orders,
            int(np.ceil(
                total_orders * review_capacity / 100
            ))
        )

        simulated_review = orders.head(
            review_count
        ).copy()

        simulated_captured = int(
            simulated_review[
                "actual_late_delivery"
            ].sum()
        )

        simulated_precision = safe_percentage(
            simulated_captured,
            review_count
        )

        simulated_capture = safe_percentage(
            simulated_captured,
            total_late
        )

        expected_random = (
            review_count * baseline_late_rate
        )

        additional_identified = (
            simulated_captured - expected_random
        )

        simulated_lift = (
            simulated_captured / expected_random
            if expected_random else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Orders to Review",
            f"{review_count:,}"
        )

        c2.metric(
            "Late Orders Identified",
            f"{simulated_captured:,}"
        )

        c3.metric(
            "Review Precision",
            f"{simulated_precision:.2f}%"
        )

        c4.metric(
            "Late Order Capture",
            f"{simulated_capture:.2f}%"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Expected Random Capture",
            f"{expected_random:,.1f}"
        )

        c2.metric(
            "Additional Late Orders Identified",
            f"{additional_identified:,.1f}"
        )

        c3.metric(
            "Operational Lift",
            f"{simulated_lift:.3f}x"
        )

        c4.metric(
            "Reviewed Net Order Value",
            f"{simulated_review['net_order_value'].sum():,.2f}"
        )

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=[
                "Risk-Based Review",
                "Random Review Expectation"
            ],
            y=[
                simulated_captured,
                expected_random
            ],
            marker_color=[
                COLORS["success"],
                COLORS["muted"]
            ],
            text=[
                f"{simulated_captured:,}",
                f"{expected_random:,.1f}"
            ],
            textposition="outside"
        ))

        fig.update_layout(
            title="Risk-Based vs Random Review",
            yaxis_title="Late Orders Identified"
        )

        show_chart(fig, 420)

        st.subheader("Review Capacity Trade-Off")

        capacity_data = capacity.sort_values(
            "review_capacity_pct"
        )

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=capacity_data["review_capacity_pct"],
            y=capacity_data["review_precision_pct"],
            name="Review Precision",
            mode="lines+markers",
            line=dict(
                color=COLORS["success"],
                width=3
            )
        ))

        fig.add_trace(go.Scatter(
            x=capacity_data["review_capacity_pct"],
            y=capacity_data["late_order_capture_pct"],
            name="Late Order Capture",
            mode="lines+markers",
            line=dict(
                color=COLORS["primary"],
                width=3
            )
        ))

        fig.add_vline(
            x=review_capacity,
            line_dash="dash",
            line_color=COLORS["warning"]
        )

        fig.update_layout(
            title="Precision vs Capture Trade-Off",
            xaxis_title="Review Capacity (%)",
            yaxis_title="Percentage"
        )

        show_chart(fig, 440)

        fig = px.line(
            capacity_data,
            x="review_capacity_pct",
            y="lift",
            markers=True,
            title="Operational Lift by Review Capacity"
        )

        fig.add_hline(
            y=1,
            line_dash="dash",
            line_color=COLORS["muted"]
        )

        show_chart(fig)

        st.subheader("Model Comparison at Exported Review Capacity")

        test_capacity = model_capacity[
            model_capacity["dataset"] == "Test"
        ].sort_values(
            "captured_late_orders",
            ascending=False
        )

        fig = px.bar(
            test_capacity,
            x="captured_late_orders",
            y="model",
            orientation="h",
            color="review_precision_pct",
            color_continuous_scale="Viridis",
            text_auto=True,
            title="Late Orders Identified by Model",
            hover_data=[
                "reviewed_orders",
                "review_capacity_pct",
                "review_precision_pct",
                "lift"
            ]
        )

        fig.update_yaxes(autorange="reversed")

        show_chart(fig, 550)

        st.dataframe(
            test_capacity.round(3),
            width="stretch",
            hide_index=True
        )

        st.warning(
            "Identified late orders are not prevented "
            "late deliveries. Actual intervention "
            "effectiveness would require a prospective "
            "operational pilot."
        )

        download_csv(
            simulated_review[[
                "order_id",
                "order_date",
                "risk_rank",
                "risk_score",
                "risk_level",
                "shipping_mode",
                "market",
                "order_region",
                "recommended_action"
            ]],
            f"review_queue_{review_capacity}_pct.csv",
            "Download Simulated Review Queue"
        )

    # ========================================================
    # TAB 4: MODEL PERFORMANCE
    # ========================================================

    with performance_tab:

        st.subheader("Classification Model Performance")

        evaluation_dataset = st.radio(
            "Evaluation dataset",
            ["Validation", "Test"],
            horizontal=True,
            key="classification_evaluation_dataset"
        )

        leaderboard = (
            validation.copy()
            if evaluation_dataset == "Validation"
            else test.copy()
        )

        selected_metric = st.selectbox(
            "Performance metric",
            [
                "average_precision",
                "roc_auc",
                "f1_score",
                "precision",
                "recall",
                "accuracy",
                "balanced_accuracy",
                "brier_score",
                "log_loss"
            ],
            format_func=lambda x: (
                x.replace("_", " ").title()
            ),
            key="classification_metric"
        )

        ascending = selected_metric in [
            "brier_score",
            "log_loss"
        ]

        leaderboard = leaderboard.sort_values(
            selected_metric,
            ascending=ascending
        )

        fig = px.bar(
            leaderboard,
            x=selected_metric,
            y="model",
            color="model_family",
            orientation="h",
            text_auto=".4f",
            title=(
                f"{evaluation_dataset} "
                f"{selected_metric.replace('_', ' ').title()}"
            )
        )

        fig.update_yaxes(autorange="reversed")

        show_chart(fig, 550)

        st.dataframe(
            leaderboard[[
                "model",
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1_score",
                "roc_auc",
                "average_precision",
                "brier_score"
            ]].round(4),
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Higher values are generally preferred, "
            "except Brier score and log loss, where "
            "lower values indicate better performance."
        )

        st.subheader("Confusion Matrix")

        model_options = leaderboard[
            "model"
        ].tolist()

        selected_model = st.selectbox(
            "Classification model",
            options=model_options,
            index=(
                model_options.index(CHAMPION)
                if CHAMPION in model_options
                else 0
            ),
            key="classification_confusion_model"
        )

        threshold_options = all_metrics[
            (
                all_metrics["model"] == selected_model
            )
            & (
                all_metrics["dataset"]
                == evaluation_dataset
            )
        ].copy()

        threshold_types = (
            threshold_options["threshold_type"]
            .dropna()
            .unique()
            .tolist()
        )

        if threshold_types:

            threshold_type = st.selectbox(
                "Classification threshold",
                options=threshold_types,
                index=(
                    threshold_types.index(
                        "Validation Optimized"
                    )
                    if "Validation Optimized"
                    in threshold_types else 0
                ),
                key="classification_threshold_type"
            )

            row = threshold_options[
                threshold_options["threshold_type"]
                == threshold_type
            ].iloc[0]

            matrix = np.array([
                [
                    row["true_negatives"],
                    row["false_positives"]
                ],
                [
                    row["false_negatives"],
                    row["true_positives"]
                ]
            ]).astype(int)

            fig = px.imshow(
                matrix,
                x=["Predicted On Time", "Predicted Late"],
                y=["Actual On Time", "Actual Late"],
                text_auto=True,
                color_continuous_scale="Blues",
                aspect="auto",
                title=f"{selected_model} Confusion Matrix"
            )

            show_chart(fig, 430)

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Threshold",
                f"{row['threshold']:.2f}"
            )

            c2.metric(
                "Precision",
                f"{row['precision'] * 100:.2f}%"
            )

            c3.metric(
                "Recall",
                f"{row['recall'] * 100:.2f}%"
            )

            c4.metric(
                "Flagged Orders",
                f"{row['flagged_order_pct']:.2f}%"
            )

            st.caption(
                "Classification threshold decisions "
                "are different from capacity-based "
                "risk ranking. High recall may require "
                "flagging a large proportion of orders."
            )

        st.subheader("Improvement Over Shipping Mode Baseline")

        baseline_comparison = improvement[
            improvement["dataset"]
            == evaluation_dataset
        ]

        fig = px.bar(
            baseline_comparison.sort_values(
                "average_precision_gain_pp",
                ascending=False
            ),
            x="average_precision_gain_pp",
            y="model",
            orientation="h",
            title="Average Precision Gain Over Baseline",
            labels={
                "average_precision_gain_pp":
                    "Average Precision Gain (Percentage Points)"
            }
        )

        fig.update_yaxes(autorange="reversed")

        show_chart(fig, 500)

        download_csv(
            leaderboard,
            "classification_leaderboard_export.csv",
            "Download Classification Model Comparison"
        )

    # ========================================================
    # TAB 5: SHAP EXPLAINABILITY
    # ========================================================

    with explanation_tab:

        st.subheader("Global Model Explainability")

        st.write(
            "Understand which transformed features "
            "contribute most strongly to the "
            "champion model's predictions."
        )

        top_n = st.slider(
            "Number of global features",
            min_value=5,
            max_value=30,
            value=15,
            key="risk_global_feature_count"
        )

        global_top = (
            global_explanations.sort_values(
                "mean_absolute_contribution",
                ascending=False
            )
            .head(top_n)
        )

        fig = px.bar(
            global_top,
            x="mean_absolute_contribution",
            y="feature",
            orientation="h",
            color_discrete_sequence=[
                COLORS["primary"]
            ],
            title="Global SHAP Feature Importance",
            labels={
                "mean_absolute_contribution":
                    "Mean Absolute Contribution"
            }
        )

        fig.update_yaxes(autorange="reversed")

        show_chart(fig, 600)

        if not global_top.empty:

            st.caption(
                f"Explanation method: "
                f"{global_top.iloc[0]['method']} | "
                f"Scale: "
                f"{global_top.iloc[0]['scale']} | "
                f"Sample size: "
                f"{global_top.iloc[0]['sample_size']}"
            )

        st.subheader("Individual Order Explainability")

        explainable_ids = set(
            local_explanations["order_id"]
        )

        explainable_orders = orders[
            orders["order_id"].isin(explainable_ids)
        ].sort_values("risk_rank")

        available_ids = (
            explainable_orders["order_id"]
            .drop_duplicates()
            .tolist()
        )

        if not available_ids:

            st.warning(
                "No individual order explanations available."
            )

        else:

            selected_order = st.selectbox(
                "Select an order with SHAP explanations",
                options=available_ids,
                key="shap_order_id"
            )

            order_row = explainable_orders[
                explainable_orders["order_id"]
                == selected_order
            ].iloc[0]

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Order ID",
                selected_order
            )

            c2.metric(
                "Risk Score",
                f"{order_row['risk_score']:.2f}"
            )

            c3.metric(
                "Risk Level",
                order_row["risk_level"]
            )

            c4.metric(
                "Risk Rank",
                f"{int(order_row['risk_rank']):,}"
            )

            local = local_explanations[
                local_explanations["order_id"]
                == selected_order
            ].copy()

            local["absolute_contribution"] = (
                local["contribution"].abs()
            )

            local["impact_direction"] = np.where(
                local["contribution"] >= 0,
                "Increases Model Output",
                "Decreases Model Output"
            )

            local = local.sort_values(
                "absolute_contribution",
                ascending=False
            )

            fig = px.bar(
                local,
                x="contribution",
                y="feature",
                color="impact_direction",
                orientation="h",
                color_discrete_map={
                    "Increases Model Output":
                        COLORS["danger"],
                    "Decreases Model Output":
                        COLORS["success"]
                },
                title=f"SHAP Contributions: Order {selected_order}"
            )

            fig.update_yaxes(
                autorange="reversed"
            )

            fig.add_vline(
                x=0,
                line_color=COLORS["muted"]
            )

            show_chart(fig, 500)

            st.write(
                "**Recommended action:** "
                f"{order_row['recommended_action']}"
            )

            st.dataframe(
                local[[
                    "feature",
                    "contribution",
                    "direction",
                    "contribution_rank",
                    "scale"
                ]].round(5),
                width="stretch",
                hide_index=True
            )

            st.caption(
                "Only orders included in the exported "
                "local explanation sample are available. "
                "SHAP values explain model output on the "
                "reported scale, not percentage-point "
                "changes in probability or causal effects."
            )

            download_csv(
                local,
                f"order_{selected_order}_explanation.csv",
                "Download Individual Order Explanation"
            )

        download_csv(
            global_explanations,
            "global_shap_importance.csv",
            "Download Global SHAP Explanations"
        )

    # ========================================================
    # TAB 6: RISK MONITORING
    # ========================================================

    with monitoring_tab:

        st.subheader("Monthly Risk Performance Monitoring")

        monthly_data = monthly.copy()

        monthly_data["month"] = pd.to_datetime(
            monthly_data["month"],
            errors="coerce"
        )

        monthly_data = monthly_data.sort_values(
            "month"
        )

        if not monthly_data.empty:

            latest = monthly_data.iloc[-1]

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Latest Monthly ROC-AUC",
                format_number(
                    latest["roc_auc"], 4
                )
            )

            c2.metric(
                "Latest Average Precision",
                format_number(
                    latest["average_precision"], 4
                )
            )

            c3.metric(
                "Calibration Gap",
                f"{latest['calibration_gap_pp']:.2f} pp"
            )

            c4.metric(
                "Monitoring Status",
                str(latest["monitoring_status"])
            )

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=monthly_data["month"],
            y=monthly_data["actual_late_rate_pct"],
            name="Observed Late Rate",
            mode="lines+markers",
            line=dict(
                color=COLORS["danger"],
                width=3
            )
        ))

        fig.add_trace(go.Scatter(
            x=monthly_data["month"],
            y=monthly_data["average_predicted_risk_pct"],
            name="Average Predicted Risk",
            mode="lines+markers",
            line=dict(
                color=COLORS["primary"],
                width=3
            )
        ))

        fig.update_layout(
            title="Observed vs Predicted Monthly Risk",
            yaxis_title="Percentage"
        )

        show_chart(fig, 430)

        left, right = st.columns(2)

        with left:

            fig = px.line(
                monthly_data,
                x="month",
                y=[
                    "roc_auc",
                    "average_precision"
                ],
                markers=True,
                title="Monthly Discrimination Performance"
            )

            show_chart(fig)

        with right:

            fig = px.bar(
                monthly_data,
                x="month",
                y="calibration_gap_pp",
                title="Monthly Calibration Gap",
                labels={
                    "calibration_gap_pp":
                        "Calibration Gap (pp)"
                }
            )

            fig.add_hline(
                y=0,
                line_dash="dash"
            )

            show_chart(fig)

        fig = px.line(
            monthly_data,
            x="month",
            y="brier_score",
            markers=True,
            title="Monthly Brier Score",
            color_discrete_sequence=[
                COLORS["warning"]
            ]
        )

        show_chart(fig)

        st.subheader("Structural Change Performance")

        structural_champion = structural[
            structural["model"] == CHAMPION
        ].copy()

        fig = px.bar(
            structural_champion,
            x="structural_period",
            y=[
                "roc_auc",
                "average_precision"
            ],
            barmode="group",
            title="Champion Performance Across Demand Regimes"
        )

        show_chart(fig)

        st.dataframe(
            monthly_data.round(4),
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Monitoring is based on four historical test "
            "months. Aggregate calibration gaps do not "
            "establish calibration across all risk levels."
        )

        download_csv(
            monthly_data,
            "monthly_risk_monitoring_export.csv",
            "Download Risk Monitoring Report"
        )

    # ========================================================
    # TAB 7: MODEL GOVERNANCE
    # ========================================================

    with governance_tab:

        st.subheader("Shipping Feature Sensitivity")

        st.write(
            "Compare models trained with shipping-related "
            "features against restricted models that "
            "exclude those features."
        )

        sensitivity_dataset = st.radio(
            "Sensitivity evaluation period",
            ["Validation", "Test"],
            horizontal=True,
            key="shipping_sensitivity_dataset"
        )

        sensitivity_data = sensitivity[
            sensitivity["dataset"]
            == sensitivity_dataset
        ].copy()

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=sensitivity_data["algorithm"],
            y=sensitivity_data["full_roc_auc"],
            name="Full Feature Set",
            marker_color=COLORS["primary"]
        ))

        fig.add_trace(go.Bar(
            x=sensitivity_data["algorithm"],
            y=sensitivity_data["restricted_roc_auc"],
            name="Restricted Feature Set",
            marker_color=COLORS["warning"]
        ))

        fig.add_hline(
            y=0.5,
            line_dash="dash",
            line_color=COLORS["muted"]
        )

        fig.update_layout(
            title="Shipping Feature Dependency: ROC-AUC",
            barmode="group",
            yaxis_title="ROC-AUC"
        )

        show_chart(fig, 430)

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=sensitivity_data["algorithm"],
            y=sensitivity_data["full_average_precision"],
            name="Full Feature Set",
            marker_color=COLORS["success"]
        ))

        fig.add_trace(go.Bar(
            x=sensitivity_data["algorithm"],
            y=sensitivity_data[
                "restricted_average_precision"
            ],
            name="Restricted Feature Set",
            marker_color=COLORS["warning"]
        ))

        fig.update_layout(
            title="Shipping Feature Dependency: Average Precision",
            barmode="group",
            yaxis_title="Average Precision"
        )

        show_chart(fig, 430)

        st.dataframe(
            sensitivity_data.round(4),
            width="stretch",
            hide_index=True
        )

        st.warning(
            "Model performance declines substantially "
            "when shipping-related features are removed. "
            "The strong shipping-mode relationship may "
            "reflect dataset-specific scheduling or "
            "data-generation patterns. Validate feature "
            "availability and label construction before "
            "real-world deployment."
        )

        st.subheader("Champion Model Verification")

        st.dataframe(
            verification,
            width="stretch",
            hide_index=True
        )

        st.subheader("Model Development Methodology")

        st.markdown("""
        - **Champion:** XGBoost — Full feature set.
        - **Selection metric:** Validation average precision.
        - **Model families:** Baseline, Logistic Regression,
          Random Forest and XGBoost.
        - **Training:** January 2015 – June 2017.
        - **Validation:** July – September 2017.
        - **Testing:** October 2017 – January 2018.
        - **Data splitting:** Chronological rather than random.
        - **Preprocessing:** Fitted on training observations.
        - **Explainability:** Tree SHAP.
        - **Operational prioritization:** Ranked risk scores.
        """)

        st.subheader("Operational Recommendations")

        st.markdown("""
        1. Prioritize high-risk orders within available
           operational review capacity.
        2. Investigate shipping commitments and scheduling
           rules before changing shipping policies.
        3. Compare the champion against the simpler
           shipping-mode baseline.
        4. Monitor discrimination, calibration and
           feature stability as new data becomes available.
        5. Conduct a prospective pilot to measure actual
           intervention effectiveness.
        """)

        st.subheader("Model Limitations")

        st.markdown("""
        - Predictions are conditional on orders that
          were ultimately non-canceled.
        - Shipping date is an imperfect proxy for
          historical outcome availability.
        - Order-time availability of some features
          requires business validation.
        - Historical test performance does not guarantee
          future performance.
        - Risk scores are not independently validated
          real-world probabilities.
        - SHAP explanations do not establish causality.
        - Carrier costs, GPS information and intervention
          outcomes are unavailable.
        - The dashboard is an offline portfolio prototype,
          not a production deployment.
        """)

        download_csv(
            sensitivity,
            "shipping_feature_sensitivity.csv",
            "Download Model Sensitivity Analysis"
        )

    st.divider()

    st.caption(
        "Supply Chain Operations Control Tower | "
        "Predictive Risk Intelligence"
    )
