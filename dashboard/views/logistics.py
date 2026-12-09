
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Logistics Performance Dashboard
# ============================================================

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from data_loader import run_query
from styles import COLORS, style_chart


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_logistics_data():

    query = """
        WITH shipping_attributes AS (

            SELECT
                order_id,

                CASE
                    WHEN COUNT(DISTINCT market) = 1
                    AND COUNT(market) = COUNT(*)
                    THEN MIN(market)
                    ELSE 'Unknown or inconsistent'
                END AS market,

                CASE
                    WHEN COUNT(DISTINCT order_region) = 1
                    AND COUNT(order_region) = COUNT(*)
                    THEN MIN(order_region)
                    ELSE 'Unknown or inconsistent'
                END AS order_region,

                CASE
                    WHEN COUNT(DISTINCT days_for_shipping_real) = 1
                    AND COUNT(days_for_shipping_real) = COUNT(*)
                    THEN MIN(days_for_shipping_real)
                END AS actual_shipping_days,

                CASE
                    WHEN COUNT(DISTINCT days_for_shipment_scheduled) = 1
                    AND COUNT(days_for_shipment_scheduled) = COUNT(*)
                    THEN MIN(days_for_shipment_scheduled)
                END AS scheduled_shipping_days,

                CASE
                    WHEN COUNT(DISTINCT shipping_delay_days) = 1
                    AND COUNT(shipping_delay_days) = COUNT(*)
                    THEN MIN(shipping_delay_days)
                END AS shipping_delay_days

            FROM order_items

            GROUP BY order_id
        )

        SELECT
            o.*,
            s.market,
            s.order_region,
            s.actual_shipping_days,
            s.scheduled_shipping_days,
            s.shipping_delay_days

        FROM orders o

        LEFT JOIN shipping_attributes s
            ON o.order_id = s.order_id
    """

    df = run_query(query)

    df["order_date"] = pd.to_datetime(
        df["order_date"]
    )

    df["market"] = df["market"].fillna(
        "Unknown or inconsistent"
    )

    df["order_region"] = df["order_region"].fillna(
        "Unknown or inconsistent"
    )

    return df


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def percentage(numerator, denominator):

    if denominator == 0:
        return 0.0

    return numerator / denominator * 100


def format_days(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:.2f} days"


# ============================================================
# LOGISTICS PERFORMANCE PAGE
# ============================================================

def render_logistics():

    st.header("Logistics Performance")

    st.caption(
        "Transportation analytics, shipping efficiency, "
        "delivery reliability and operational risk."
    )

    df = load_logistics_data()

    # ========================================================
    # INTERACTIVE FILTERS
    # ========================================================

    st.subheader("Analysis Filters")

    f1, f2, f3 = st.columns(3)

    minimum_date = df["order_date"].min().date()
    maximum_date = df["order_date"].max().date()

    with f1:

        date_range = st.date_input(
            "Order Date Range",
            value=(minimum_date, maximum_date),
            min_value=minimum_date,
            max_value=maximum_date,
            key="logistics_dates"
        )

    with f2:

        modes = sorted(
            df["shipping_mode"].dropna().unique()
        )

        selected_modes = st.multiselect(
            "Shipping Mode",
            options=modes,
            default=modes,
            key="logistics_modes"
        )

    with f3:

        markets = sorted(
            df["market"].unique()
        )

        selected_markets = st.multiselect(
            "Market",
            options=markets,
            default=markets,
            key="logistics_markets"
        )

    if len(date_range) != 2:

        st.info("Please select a complete date range.")
        return

    start_date, end_date = date_range

    filtered = df.loc[
        (df["order_date"] >= pd.Timestamp(start_date))
        & (
            df["order_date"]
            < pd.Timestamp(end_date) + pd.Timedelta(days=1)
        )
        & df["shipping_mode"].isin(selected_modes)
        & df["market"].isin(selected_markets)
    ].copy()

    if filtered.empty:

        st.warning("No orders match the selected filters.")
        return

    valid = filtered.loc[
        filtered["is_canceled"] == 0
    ].copy()

    if valid.empty:

        st.warning(
            "No non-canceled orders are available "
            "for the selected filters."
        )

        return

    late = valid.loc[
        valid["is_late_delivery"] == 1
    ].copy()

    # ========================================================
    # KPI CALCULATIONS
    # ========================================================

    total_orders = len(valid)

    late_orders = len(late)

    on_time_orders = int(
        valid["is_on_time_or_early"].sum()
    )

    late_rate = percentage(
        late_orders,
        total_orders
    )

    on_time_rate = percentage(
        on_time_orders,
        total_orders
    )

    average_actual_days = valid[
        "actual_shipping_days"
    ].mean()

    average_scheduled_days = valid[
        "scheduled_shipping_days"
    ].mean()

    average_late_delay = late[
        "shipping_delay_days"
    ].mean()

    maximum_delay = valid[
        "shipping_delay_days"
    ].max()

    st.divider()

    st.subheader("Transportation KPIs")

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Non-Canceled Orders",
        f"{total_orders:,}"
    )

    k2.metric(
        "Late Orders",
        f"{late_orders:,}"
    )

    k3.metric(
        "Late Delivery Rate",
        f"{late_rate:.2f}%"
    )

    k4.metric(
        "On-Time / Early Rate",
        f"{on_time_rate:.2f}%"
    )

    k5, k6, k7, k8 = st.columns(4)

    k5.metric(
        "Average Actual Shipping",
        format_days(average_actual_days)
    )

    k6.metric(
        "Average Scheduled Shipping",
        format_days(average_scheduled_days)
    )

    k7.metric(
        "Average Delay — Late Orders",
        format_days(average_late_delay)
    )

    k8.metric(
        "Maximum Recorded Delay",
        format_days(maximum_delay)
    )

    st.caption(
        "Canceled orders are excluded. Shipping delay "
        "is calculated from recorded actual and scheduled "
        "shipping durations, not GPS or carrier tracking data."
    )

    # ========================================================
    # SHIPPING MODE PERFORMANCE
    # ========================================================

    shipping = (
        valid.groupby("shipping_mode")
        .agg(
            total_orders=("order_id", "count"),
            late_orders=("is_late_delivery", "sum"),
            on_time_orders=("is_on_time_or_early", "sum"),
            average_actual_days=("actual_shipping_days", "mean"),
            average_scheduled_days=("scheduled_shipping_days", "mean"),
            average_delay=("shipping_delay_days", "mean"),
            maximum_delay=("shipping_delay_days", "max")
        )
        .reset_index()
    )

    late_summary = (
        late.groupby("shipping_mode")
        ["shipping_delay_days"]
        .mean()
        .rename("average_late_delay")
        .reset_index()
    )

    shipping = shipping.merge(
        late_summary,
        on="shipping_mode",
        how="left"
    )

    shipping["late_rate_pct"] = (
        shipping["late_orders"]
        / shipping["total_orders"]
        * 100
    )

    shipping["on_time_rate_pct"] = (
        shipping["on_time_orders"]
        / shipping["total_orders"]
        * 100
    )

    shipping["late_order_share_pct"] = (
        shipping["late_orders"]
        / late_orders
        * 100
        if late_orders
        else 0.0
    )

    shipping["order_volume_share_pct"] = (
        shipping["total_orders"]
        / total_orders
        * 100
    )

    shipping["risk_rank"] = (
        shipping["late_rate_pct"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )

    shipping["impact_rank"] = (
        shipping["late_orders"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )

    st.divider()

    st.subheader("Shipping Mode Performance")

    left, right = st.columns(2)

    with left:

        chart_data = shipping.sort_values(
            "late_rate_pct"
        )

        fig = px.bar(
            chart_data,
            x="late_rate_pct",
            y="shipping_mode",
            orientation="h",
            color="late_rate_pct",
            color_continuous_scale=[
                "#34D399",
                "#FBBF24",
                "#F87171"
            ],
            range_color=[0, 100],
            text="late_rate_pct",
            title="Late Delivery Rate by Shipping Mode",
            hover_data=[
                "total_orders",
                "late_orders"
            ],
            labels={
                "late_rate_pct": "Late Delivery Rate (%)",
                "shipping_mode": "Shipping Mode"
            }
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="auto"
        )

        fig.update_layout(
            coloraxis_showscale=False
        )

        fig.update_xaxes(
            range=[0, 110],
            ticksuffix="%"
        )

        st.plotly_chart(
            style_chart(fig, 400),
            width="stretch"
        )

    with right:

        if late_orders:

            fig = px.pie(
                shipping,
                names="shipping_mode",
                values="late_orders",
                hole=0.60,
                title="Contribution to Total Late Orders",
                color_discrete_sequence=[
                    "#38BDF8",
                    "#818CF8",
                    "#F87171",
                    "#FBBF24"
                ]
            )

            fig.update_traces(
                textinfo="percent+label"
            )

            fig.add_annotation(
                text=f"{late_orders:,}<br>Late Orders",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=15)
            )

            st.plotly_chart(
                style_chart(fig, 400),
                width="stretch"
            )

        else:

            st.info("No late orders in this selection.")

    # ========================================================
    # ACTUAL VS SCHEDULED SHIPPING
    # ========================================================

    st.divider()

    st.subheader("Shipping Duration Analysis")

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=shipping["shipping_mode"],
            y=shipping["average_scheduled_days"],
            name="Scheduled Shipping Days",
            marker_color=COLORS["primary"]
        )
    )

    fig.add_trace(
        go.Bar(
            x=shipping["shipping_mode"],
            y=shipping["average_actual_days"],
            name="Actual Shipping Days",
            marker_color=COLORS["warning"]
        )
    )

    fig.update_layout(
        title="Actual vs. Scheduled Shipping Duration",
        barmode="group",
        xaxis_title="Shipping Mode",
        yaxis_title="Average Days"
    )

    st.plotly_chart(
        style_chart(fig, 420),
        width="stretch"
    )

    # ========================================================
    # SHIPPING DELAY SEVERITY
    # ========================================================

    left, right = st.columns(2)

    with left:

        severity = (
            shipping.dropna(
                subset=["average_late_delay"]
            )
            .sort_values("average_late_delay")
        )

        if not severity.empty:

            fig = px.bar(
                severity,
                x="average_late_delay",
                y="shipping_mode",
                orientation="h",
                text="average_late_delay",
                title="Average Delay Among Late Orders",
                color_discrete_sequence=[
                    COLORS["warning"]
                ],
                labels={
                    "average_late_delay": "Average Delay (Days)",
                    "shipping_mode": "Shipping Mode"
                }
            )

            fig.update_traces(
                texttemplate="%{text:.2f}",
                textposition="auto"
            )

            st.plotly_chart(
                style_chart(fig, 400),
                width="stretch"
            )

        else:

            st.info("No valid late-order delay data.")

    with right:

        delay_distribution = (
            valid["shipping_delay_days"]
            .dropna()
            .value_counts()
            .sort_index()
            .rename_axis("delay_days")
            .reset_index(name="orders")
        )

        delay_distribution["status"] = (
            delay_distribution["delay_days"]
            .apply(
                lambda x:
                "Early" if x < 0
                else "On Time" if x == 0
                else "Late"
            )
        )

        fig = px.bar(
            delay_distribution,
            x="delay_days",
            y="orders",
            color="status",
            title="Shipping Delay Distribution",
            color_discrete_map={
                "Early": COLORS["success"],
                "On Time": COLORS["primary"],
                "Late": COLORS["danger"]
            },
            labels={
                "delay_days": "Delay in Days",
                "orders": "Orders",
                "status": "Delivery Status"
            }
        )

        fig.update_xaxes(dtick=1)

        st.plotly_chart(
            style_chart(fig, 400),
            width="stretch"
        )

    # ========================================================
    # MONTHLY DELIVERY RELIABILITY
    # ========================================================

    st.divider()

    st.subheader("Delivery Reliability Trends")

    valid["month"] = (
        valid["order_date"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    monthly = (
        valid.groupby(
            ["month", "shipping_mode"]
        )
        .agg(
            total_orders=("order_id", "count"),
            late_orders=("is_late_delivery", "sum"),
            average_delay=("shipping_delay_days", "mean")
        )
        .reset_index()
    )

    monthly["late_rate_pct"] = (
        monthly["late_orders"]
        / monthly["total_orders"]
        * 100
    )

    fig = px.line(
        monthly,
        x="month",
        y="late_rate_pct",
        color="shipping_mode",
        markers=True,
        title="Monthly Late Delivery Rate by Shipping Mode",
        labels={
            "month": "Month",
            "late_rate_pct": "Late Delivery Rate (%)",
            "shipping_mode": "Shipping Mode"
        }
    )

    fig.update_yaxes(
        range=[0, 105],
        ticksuffix="%"
    )

    st.plotly_chart(
        style_chart(fig, 440),
        width="stretch"
    )

    # ========================================================
    # RISK AND IMPACT ANALYSIS
    # ========================================================

    st.divider()

    st.subheader("Operational Risk and Impact Matrix")

    fig = px.scatter(
        shipping,
        x="total_orders",
        y="late_rate_pct",
        size="total_orders",
        color="shipping_mode",
        text="shipping_mode",
        hover_data=[
            "late_orders",
            "average_late_delay",
            "late_order_share_pct"
        ],
        size_max=65,
        title="Shipping Volume vs. Delivery Risk",
        labels={
            "total_orders": "Non-Canceled Orders",
            "late_rate_pct": "Late Delivery Rate (%)",
            "shipping_mode": "Shipping Mode"
        }
    )

    fig.add_hline(
        y=late_rate,
        line_dash="dash",
        line_color=COLORS["warning"],
        annotation_text="Selected Overall Late Rate"
    )

    fig.update_traces(
        textposition="top center"
    )

    fig.update_yaxes(
        range=[0, 115],
        ticksuffix="%"
    )

    st.plotly_chart(
        style_chart(fig, 460),
        width="stretch"
    )

    st.caption(
        "Shipping modes with high volume and high late "
        "delivery rates may deserve greater investigation "
        "priority. This is descriptive, not causal analysis."
    )

    # ========================================================
    # OPERATIONAL RISK FACTORS
    # ========================================================

    st.divider()

    st.subheader("Operational Risk Factor Analysis")

    valid["order_size_band"] = pd.cut(
        valid["total_units"],
        bins=[0, 1, 3, 5, 10, float("inf")],
        labels=[
            "Single Unit",
            "2-3 Units",
            "4-5 Units",
            "6-10 Units",
            "More Than 10 Units"
        ]
    )

    valid["order_day"] = (
        valid["order_date"].dt.day_name()
    )

    valid["order_hour"] = (
        valid["order_date"].dt.hour
    )

    valid["structural_period"] = "Before October 2017"

    valid.loc[
        valid["order_date"] >= "2017-10-01",
        "structural_period"
    ] = "October 2017 Transition"

    valid.loc[
        valid["order_date"] >= "2017-11-01",
        "structural_period"
    ] = "November 2017 Onward"

    factor_options = {
        "Shipping Mode": "shipping_mode",
        "Market": "market",
        "Order Region": "order_region",
        "Order Size": "order_size_band",
        "Order Day": "order_day",
        "Order Hour": "order_hour",
        "Scheduled Shipping Days": "scheduled_shipping_days",
        "Structural Period": "structural_period"
    }

    c1, c2 = st.columns(2)

    with c1:

        selected_factor = st.selectbox(
            "Analyze Risk By",
            options=list(factor_options.keys()),
            key="logistics_risk_factor"
        )

    with c2:

        minimum_orders = st.number_input(
            "Minimum Orders per Group",
            min_value=1,
            max_value=10000,
            value=100,
            step=50,
            key="logistics_minimum_orders"
        )

    factor_column = factor_options[selected_factor]

    factor_data = (
        valid.groupby(
            factor_column,
            observed=True,
            dropna=False
        )
        .agg(
            total_orders=("order_id", "count"),
            late_orders=("is_late_delivery", "sum")
        )
        .reset_index()
    )

    factor_data["late_rate_pct"] = (
        factor_data["late_orders"]
        / factor_data["total_orders"]
        * 100
    )

    factor_data["risk_gap_pp"] = (
        factor_data["late_rate_pct"]
        - late_rate
    )

    factor_data["relative_risk"] = (
        factor_data["late_rate_pct"] / late_rate
        if late_rate
        else float("nan")
    )

    factor_data = factor_data.loc[
        factor_data["total_orders"] >= minimum_orders
    ].copy()

    factor_data = factor_data.sort_values(
        "late_rate_pct",
        ascending=False
    )

    factor_data["group"] = (
        factor_data[factor_column]
        .astype("string")
        .fillna("Unknown")
    )

    if not factor_data.empty:

        fig = px.bar(
            factor_data.head(20).sort_values(
                "late_rate_pct"
            ),
            x="late_rate_pct",
            y="group",
            orientation="h",
            color="risk_gap_pp",
            color_continuous_scale="RdYlGn_r",
            color_continuous_midpoint=0,
            title=f"Late Delivery Risk by {selected_factor}",
            hover_data=[
                "total_orders",
                "late_orders",
                "relative_risk"
            ],
            labels={
                "group": selected_factor,
                "late_rate_pct": "Late Delivery Rate (%)",
                "risk_gap_pp": "Risk Gap (pp)"
            }
        )

        fig.add_vline(
            x=late_rate,
            line_dash="dash",
            line_color=COLORS["warning"]
        )

        fig.update_xaxes(
            range=[0, 105],
            ticksuffix="%"
        )

        st.plotly_chart(
            style_chart(fig, 480),
            width="stretch"
        )

        st.dataframe(
            factor_data[
                [
                    "group",
                    "total_orders",
                    "late_orders",
                    "late_rate_pct",
                    "risk_gap_pp",
                    "relative_risk"
                ]
            ].round(2),
            width="stretch",
            hide_index=True
        )

    else:

        st.info(
            "No groups meet the minimum order threshold. "
            "Try reducing the threshold."
        )

    st.caption(
        "The minimum group size reduces emphasis on "
        "very small samples. Risk gaps and relative risk "
        "are associations, not evidence of causation."
    )

    # ========================================================
    # DYNAMIC BUSINESS RECOMMENDATIONS
    # ========================================================

    st.divider()

    st.subheader("Operational Investigation Priorities")

    highest_risk = shipping.loc[
        shipping["late_rate_pct"].idxmax()
    ]

    highest_impact = shipping.loc[
        shipping["late_orders"].idxmax()
    ]

    with st.container(border=True):

        st.markdown("**1. Delivery Reliability**")

        st.markdown(
            f"{highest_risk['shipping_mode']} has the "
            f"highest recorded late delivery rate at "
            f"{highest_risk['late_rate_pct']:.2f}%."
        )

        st.caption(
            "Recommended action: Review scheduled "
            "shipping commitments and validate service "
            "level definitions."
        )

    if late_orders:

        with st.container(border=True):

            st.markdown("**2. Operational Impact**")

            st.markdown(
                f"{highest_impact['shipping_mode']} "
                f"contributes "
                f"{int(highest_impact['late_orders']):,} "
                f"late orders, representing "
                f"{highest_impact['late_order_share_pct']:.2f}% "
                f"of selected late orders."
            )

            st.caption(
                "Recommended action: Prioritize process "
                "investigation where late-order volume "
                "is greatest."
            )

    severity_data = shipping.dropna(
        subset=["average_late_delay"]
    )

    if not severity_data.empty:

        highest_severity = severity_data.loc[
            severity_data["average_late_delay"].idxmax()
        ]

        with st.container(border=True):

            st.markdown("**3. Delay Severity**")

            st.markdown(
                f"{highest_severity['shipping_mode']} "
                f"has the highest average delay among "
                f"late orders at "
                f"{highest_severity['average_late_delay']:.2f} days."
            )

            st.caption(
                "Recommended action: Investigate "
                "fulfillment timing, dispatch processes "
                "and scheduling assumptions."
            )

    if not factor_data.empty:

        top_factor = factor_data.iloc[0]

        with st.container(border=True):

            st.markdown("**4. Risk Segment Investigation**")

            st.markdown(
                f"{top_factor['group']} records a "
                f"late delivery rate of "
                f"{top_factor['late_rate_pct']:.2f}% "
                f"across "
                f"{int(top_factor['total_orders']):,} orders."
            )

            st.caption(
                "Recommended action: Investigate this "
                "segment while controlling for shipping "
                "mode and other relevant variables."
            )

    st.info(
        "Data limitation: The historical dataset contains "
        "an unusually consistent late-delivery pattern for "
        "First Class shipping. Validate this pattern before "
        "using it for real operational decisions."
    )

    # ========================================================
    # DETAILED SHIPPING PERFORMANCE TABLE
    # ========================================================

    st.divider()

    st.subheader("Detailed Shipping Performance")

    report = shipping.sort_values(
        "impact_rank"
    ).copy()

    st.dataframe(
        report.round(2),
        width="stretch",
        hide_index=True
    )

    # ========================================================
    # DOWNLOAD REPORT
    # ========================================================

    report["analysis_start_date"] = start_date
    report["analysis_end_date"] = end_date
    report["selected_markets"] = ", ".join(selected_markets)

    st.download_button(
        label="Download Logistics Performance Report",
        data=report.to_csv(index=False).encode("utf-8"),
        file_name="logistics_performance_report.csv",
        mime="text/csv"
    )

    missing_delays = int(
        valid["shipping_delay_days"].isna().sum()
    )

    st.caption(
        f"Data quality: {missing_delays:,} selected "
        "non-canceled orders have missing or inconsistent "
        "shipping delay values."
    )
