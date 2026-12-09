
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Executive Overview
# ============================================================

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from data_loader import (
    run_query,
    load_dataset_information,
    load_predictive_risk_kpis
)

from styles import COLORS, style_chart


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_executive_data():

    query = """
        WITH item_summary AS (
            SELECT
                order_id,
                MIN(market) AS market,
                MIN(order_region) AS order_region,
                SUM(order_item_total) AS net_sales,
                SUM(order_profit_per_order) AS profit
            FROM order_items
            GROUP BY order_id
        )

        SELECT
            o.*,
            i.market,
            i.order_region,
            i.net_sales,
            i.profit
        FROM orders o
        LEFT JOIN item_summary i
            ON o.order_id = i.order_id
    """

    df = run_query(query)

    df["order_date"] = pd.to_datetime(
        df["order_date"]
    )

    return df


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def percentage(numerator, denominator):

    if denominator == 0:
        return 0.0

    return numerator / denominator * 100


def format_number(value):

    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:,.2f}M"

    if abs(value) >= 1_000:
        return f"{value / 1_000:,.2f}K"

    return f"{value:,.2f}"


# ============================================================
# EXECUTIVE OVERVIEW PAGE
# ============================================================

def render_executive():

    st.header("Executive Overview")

    st.caption(
        "Monitor historical supply chain performance, "
        "delivery reliability and financial outcomes."
    )

    df = load_executive_data()

    # ========================================================
    # INTERACTIVE FILTERS
    # ========================================================

    st.subheader("Analysis Filters")

    filter1, filter2, filter3 = st.columns(3)

    minimum_date = df["order_date"].min().date()
    maximum_date = df["order_date"].max().date()

    with filter1:

        date_range = st.date_input(
            "Order Date Range",
            value=(minimum_date, maximum_date),
            min_value=minimum_date,
            max_value=maximum_date,
            key="executive_dates"
        )

    with filter2:

        shipping_modes = sorted(
            df["shipping_mode"].dropna().unique()
        )

        selected_modes = st.multiselect(
            "Shipping Mode",
            options=shipping_modes,
            default=shipping_modes,
            key="executive_modes"
        )

    with filter3:

        markets = sorted(
            df["market"].dropna().unique()
        )

        selected_markets = st.multiselect(
            "Market",
            options=markets,
            default=markets,
            key="executive_markets"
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

        st.warning(
            "No orders match the selected filters."
        )

        return

    valid = filtered.loc[
        filtered["is_canceled"] == 0
    ].copy()

    # ========================================================
    # EXECUTIVE KPI CALCULATIONS
    # ========================================================

    total_orders = len(filtered)

    total_items = filtered["total_order_items"].sum()

    total_units = filtered["total_units"].sum()

    canceled_orders = int(
        filtered["is_canceled"].sum()
    )

    valid_orders = len(valid)

    late_orders = int(
        valid["is_late_delivery"].sum()
    )

    on_time_orders = int(
        valid["is_on_time_or_early"].sum()
    )

    late_rate = percentage(
        late_orders,
        valid_orders
    )

    on_time_rate = percentage(
        on_time_orders,
        valid_orders
    )

    cancellation_rate = percentage(
        canceled_orders,
        total_orders
    )

    net_sales = valid["net_sales"].sum()

    profit = valid["profit"].sum()

    profit_margin = percentage(
        profit,
        net_sales
    )

    st.divider()

    # ========================================================
    # KPI CARDS
    # ========================================================

    st.subheader("Key Performance Indicators")

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Total Orders",
        f"{total_orders:,}"
    )

    k2.metric(
        "Ordered Units",
        f"{int(total_units):,}"
    )

    k3.metric(
        "Late Delivery Rate",
        f"{late_rate:.2f}%" if valid_orders else "N/A"
    )

    k4.metric(
        "On-Time / Early Rate",
        f"{on_time_rate:.2f}%" if valid_orders else "N/A"
    )

    k5, k6, k7, k8 = st.columns(4)

    k5.metric(
        "Canceled Orders",
        f"{canceled_orders:,}"
    )

    k6.metric(
        "Cancellation Rate",
        f"{cancellation_rate:.2f}%"
    )

    k7.metric(
        "Recorded Net Sales",
        format_number(net_sales)
    )

    k8.metric(
        "Recorded Profit Margin",
        f"{profit_margin:.2f}%" if net_sales else "N/A"
    )

    st.caption(
        "Order volume includes canceled orders. "
        "Delivery rates and financial KPIs exclude "
        "canceled orders. Financial values are shown "
        "in source monetary units."
    )

    # ========================================================
    # MONTHLY ORDER TRENDS
    # ========================================================

    st.divider()

    st.subheader("Monthly Operational Trends")

    filtered["month"] = (
        filtered["order_date"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    monthly = (
        filtered.groupby("month")
        .agg(
            total_orders=("order_id", "count"),
            total_units=("total_units", "sum"),
            canceled_orders=("is_canceled", "sum"),
            late_orders=("is_late_delivery", "sum"),
            on_time_orders=("is_on_time_or_early", "sum")
        )
        .reset_index()
    )

    monthly["non_canceled_orders"] = (
        monthly["total_orders"]
        - monthly["canceled_orders"]
    )

    monthly["late_delivery_rate"] = (
        monthly["late_orders"]
        / monthly["non_canceled_orders"].replace(0, float("nan"))
        * 100
    )

    left, right = st.columns(2)

    with left:

        fig = px.line(
            monthly,
            x="month",
            y="total_orders",
            markers=True,
            title="Monthly Order Volume",
            color_discrete_sequence=[
                COLORS["primary"]
            ],
            labels={
                "month": "Month",
                "total_orders": "Orders"
            }
        )

        st.plotly_chart(
            style_chart(fig, 380),
            width="stretch"
        )

    with right:

        fig = px.line(
            monthly,
            x="month",
            y="late_delivery_rate",
            markers=True,
            title="Monthly Late Delivery Rate",
            color_discrete_sequence=[
                COLORS["danger"]
            ],
            labels={
                "month": "Month",
                "late_delivery_rate": "Late Delivery Rate (%)"
            }
        )

        fig.update_yaxes(
            ticksuffix="%",
            range=[0, 105]
        )

        st.plotly_chart(
            style_chart(fig, 380),
            width="stretch"
        )

    # ========================================================
    # ORDER VOLUME AND UNIT DEMAND
    # ========================================================

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=monthly["month"],
            y=monthly["total_units"],
            name="Ordered Units",
            marker_color=COLORS["primary"]
        )
    )

    fig.add_trace(
        go.Scatter(
            x=monthly["month"],
            y=monthly["total_orders"],
            name="Orders",
            mode="lines+markers",
            yaxis="y2",
            line=dict(
                color=COLORS["warning"],
                width=3
            )
        )
    )

    fig.update_layout(
        title="Order Volume vs. Unit Demand",
        yaxis=dict(
            title="Ordered Units"
        ),
        yaxis2=dict(
            title="Orders",
            overlaying="y",
            side="right",
            showgrid=False
        ),
        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    st.plotly_chart(
        style_chart(fig, 420),
        width="stretch"
    )

    st.caption(
        "The full historical dataset shows a substantial "
        "change in order size beginning in October 2017. "
        "The cause of this structural change is unverified."
    )

    # ========================================================
    # DELIVERY PERFORMANCE
    # ========================================================

    st.divider()

    st.subheader("Delivery Performance")

    left, right = st.columns(2)

    with left:

        if valid_orders:

            delivery = pd.DataFrame({
                "Status": [
                    "Late",
                    "On-Time / Early"
                ],
                "Orders": [
                    late_orders,
                    on_time_orders
                ]
            })

            fig = px.pie(
                delivery,
                names="Status",
                values="Orders",
                hole=0.65,
                title="Delivery Status Distribution",
                color="Status",
                color_discrete_map={
                    "Late": COLORS["danger"],
                    "On-Time / Early": COLORS["success"]
                }
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )

            fig.add_annotation(
                text=f"{valid_orders:,}<br>Orders",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=16)
            )

            st.plotly_chart(
                style_chart(fig, 400),
                width="stretch"
            )

        else:

            st.info("No non-canceled orders available.")

    shipping = (
        valid.groupby("shipping_mode")
        .agg(
            orders=("order_id", "count"),
            late_orders=("is_late_delivery", "sum")
        )
        .reset_index()
    )

    shipping["late_rate"] = (
        shipping["late_orders"]
        / shipping["orders"]
        * 100
    )

    shipping = shipping.sort_values(
        "late_rate",
        ascending=True
    )

    with right:

        if not shipping.empty:

            fig = px.bar(
                shipping,
                x="late_rate",
                y="shipping_mode",
                orientation="h",
                color="late_rate",
                color_continuous_scale=[
                    "#34D399",
                    "#FBBF24",
                    "#F87171"
                ],
                range_color=[0, 100],
                title="Late Delivery Rate by Shipping Mode",
                text="late_rate",
                labels={
                    "shipping_mode": "Shipping Mode",
                    "late_rate": "Late Rate (%)"
                }
            )

            fig.update_traces(
                texttemplate="%{text:.1f}%",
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

        else:

            st.info("No shipping performance data.")

    # ========================================================
    # REGIONAL PERFORMANCE
    # ========================================================

    st.divider()

    st.subheader("Regional Performance")

    regional = (
        valid.groupby(
            ["market", "order_region"],
            dropna=False
        )
        .agg(
            orders=("order_id", "count"),
            late_orders=("is_late_delivery", "sum"),
            net_sales=("net_sales", "sum")
        )
        .reset_index()
    )

    regional["late_rate"] = (
        regional["late_orders"]
        / regional["orders"]
        * 100
    )

    regional["region_label"] = (
        regional["order_region"].fillna("Unknown")
        + " | "
        + regional["market"].fillna("Unknown")
    )

    top_regions = (
        regional.nlargest(10, "late_orders")
        .sort_values("late_orders")
    )

    if not top_regions.empty:

        fig = px.bar(
            top_regions,
            x="late_orders",
            y="region_label",
            orientation="h",
            color="late_rate",
            color_continuous_scale="OrRd",
            text="late_orders",
            title="Top 10 Regions by Late Order Volume",
            hover_data=[
                "orders",
                "late_rate",
                "net_sales"
            ],
            labels={
                "region_label": "Region",
                "late_orders": "Late Orders",
                "late_rate": "Late Rate (%)"
            }
        )

        fig.update_traces(
            texttemplate="%{text:,}",
            textposition="auto"
        )

        st.plotly_chart(
            style_chart(fig, 480),
            width="stretch"
        )

    # ========================================================
    # DYNAMIC BUSINESS INSIGHTS
    # ========================================================

    st.divider()

    st.subheader("Executive Business Insights")

    if not shipping.empty:

        highest_risk = shipping.loc[
            shipping["late_rate"].idxmax()
        ]

        highest_impact = shipping.loc[
            shipping["late_orders"].idxmax()
        ]

        st.markdown(
            f"**Shipping reliability:** "
            f"{highest_risk['shipping_mode']} has "
            f"the highest late delivery rate "
            f"({highest_risk['late_rate']:.2f}%). "
            f"Review its scheduling and service assumptions."
        )

        st.markdown(
            f"**Operational impact:** "
            f"{highest_impact['shipping_mode']} accounts "
            f"for {int(highest_impact['late_orders']):,} "
            f"late orders. Prioritize investigation based "
            f"on both volume and delivery risk."
        )

    if not regional.empty:

        highest_region = regional.loc[
            regional["late_orders"].idxmax()
        ]

        st.markdown(
            f"**Regional priority:** "
            f"{highest_region['order_region']} records "
            f"{int(highest_region['late_orders']):,} "
            f"late orders within the selected filters."
        )

    if valid_orders:

        st.markdown(
            f"**Financial performance:** "
            f"Non-canceled orders generated recorded "
            f"net sales of {format_number(net_sales)} "
            f"with a recorded profit margin of "
            f"{profit_margin:.2f}%."
        )

    st.caption(
        "These insights identify historical patterns "
        "and investigation priorities, not proven "
        "operational root causes."
    )

    # ========================================================
    # PREDICTIVE RISK HIGHLIGHTS
    # ========================================================

    st.divider()

    st.subheader("Predictive Risk Intelligence")

    st.caption(
        "Historical model evaluation on the fixed test "
        "dataset. These results do not change with "
        "the operational filters above."
    )

    risk_kpis = load_predictive_risk_kpis()

    st.dataframe(
        risk_kpis,
        width="stretch",
        hide_index=True
    )

    # ========================================================
    # FILTERED KPI DOWNLOAD
    # ========================================================

    st.divider()

    st.subheader("Export Executive Report")

    export = pd.DataFrame([{
        "start_date": start_date,
        "end_date": end_date,
        "shipping_modes": ", ".join(selected_modes),
        "markets": ", ".join(selected_markets),
        "total_orders": total_orders,
        "total_order_items": int(total_items),
        "total_units": int(total_units),
        "canceled_orders": canceled_orders,
        "non_canceled_orders": valid_orders,
        "late_orders": late_orders,
        "on_time_or_early_orders": on_time_orders,
        "late_delivery_rate_pct": (
            round(late_rate, 2) if valid_orders else None
        ),
        "on_time_or_early_rate_pct": (
            round(on_time_rate, 2) if valid_orders else None
        ),
        "cancellation_rate_pct": round(cancellation_rate, 2),
        "recorded_net_sales": round(net_sales, 2),
        "recorded_profit": round(profit, 2),
        "profit_margin_pct": (
            round(profit_margin, 2) if net_sales else None
        )
    }])

    st.download_button(
        label="Download Executive KPI Report",
        data=export.to_csv(index=False).encode("utf-8"),
        file_name="executive_supply_chain_report.csv",
        mime="text/csv"
    )
