
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Regional Analysis Dashboard
# ============================================================

import pandas as pd
import streamlit as st
import plotly.express as px

from data_loader import run_query
from styles import COLORS, style_chart


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_regional_data():

    query = """
        WITH regional_attributes AS (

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
                    WHEN COUNT(DISTINCT order_country) = 1
                    AND COUNT(order_country) = COUNT(*)
                    THEN MIN(order_country)
                    ELSE 'Unknown or inconsistent'
                END AS order_country,

                SUM(order_item_total) AS net_sales,

                SUM(order_profit_per_order) AS profit

            FROM order_items

            GROUP BY order_id
        )

        SELECT
            o.*,
            r.market,
            r.order_region,
            r.order_country,
            r.net_sales,
            r.profit

        FROM orders o

        LEFT JOIN regional_attributes r
            ON o.order_id = r.order_id
    """

    df = run_query(query)

    df["order_date"] = pd.to_datetime(
        df["order_date"]
    )

    for column in [
        "market",
        "order_region",
        "order_country"
    ]:

        df[column] = df[column].fillna(
            "Unknown or inconsistent"
        )

    return df


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def percentage(numerator, denominator):

    if denominator == 0:
        return float("nan")

    return numerator / denominator * 100


def format_number(value):

    if pd.isna(value):
        return "N/A"

    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:,.2f}M"

    if abs(value) >= 1_000:
        return f"{value / 1_000:,.2f}K"

    return f"{value:,.2f}"


def summarize_geography(df, group_columns):

    summary = (
        df.groupby(
            group_columns,
            dropna=False
        )
        .agg(
            total_orders=("order_id", "count"),
            canceled_orders=("is_canceled", "sum"),
            total_units=("total_units", "sum")
        )
        .reset_index()
    )

    valid = df.loc[
        df["is_canceled"] == 0
    ].copy()

    performance = (
        valid.groupby(
            group_columns,
            dropna=False
        )
        .agg(
            non_canceled_orders=("order_id", "count"),
            late_orders=("is_late_delivery", "sum"),
            on_time_orders=("is_on_time_or_early", "sum"),
            net_sales=("net_sales", "sum"),
            profit=("profit", "sum")
        )
        .reset_index()
    )

    summary = summary.merge(
        performance,
        on=group_columns,
        how="left"
    )

    numeric_columns = [
        "non_canceled_orders",
        "late_orders",
        "on_time_orders",
        "net_sales",
        "profit"
    ]

    summary[numeric_columns] = (
        summary[numeric_columns].fillna(0)
    )

    summary["late_rate_pct"] = (
        summary["late_orders"]
        / summary["non_canceled_orders"].replace(
            0, float("nan")
        )
        * 100
    )

    summary["on_time_rate_pct"] = (
        summary["on_time_orders"]
        / summary["non_canceled_orders"].replace(
            0, float("nan")
        )
        * 100
    )

    summary["cancellation_rate_pct"] = (
        summary["canceled_orders"]
        / summary["total_orders"]
        * 100
    )

    summary["profit_margin_pct"] = (
        summary["profit"]
        / summary["net_sales"].replace(
            0, float("nan")
        )
        * 100
    )

    summary["order_share_pct"] = (
        summary["total_orders"]
        / summary["total_orders"].sum()
        * 100
    )

    total_late = summary["late_orders"].sum()

    summary["late_order_share_pct"] = (
        summary["late_orders"]
        / total_late
        * 100
        if total_late
        else 0.0
    )

    summary["risk_rank"] = (
        summary["late_rate_pct"]
        .rank(method="dense", ascending=False)
    )

    summary["impact_rank"] = (
        summary["late_orders"]
        .rank(method="dense", ascending=False)
    )

    return summary


# ============================================================
# REGIONAL ANALYSIS PAGE
# ============================================================

def render_regional():

    st.header("Regional Analysis")

    st.caption(
        "Geographic supply chain performance, "
        "regional delivery reliability and "
        "financial intelligence."
    )

    df = load_regional_data()

    # ========================================================
    # INTERACTIVE FILTERS
    # ========================================================

    st.subheader("Analysis Filters")

    f1, f2 = st.columns(2)
    f3, f4 = st.columns(2)

    minimum_date = df["order_date"].min().date()
    maximum_date = df["order_date"].max().date()

    with f1:

        date_range = st.date_input(
            "Order Date Range",
            value=(minimum_date, maximum_date),
            min_value=minimum_date,
            max_value=maximum_date,
            key="regional_dates"
        )

    with f2:

        markets = sorted(df["market"].unique())

        selected_markets = st.multiselect(
            "Market",
            options=markets,
            default=markets,
            key="regional_markets"
        )

    with f3:

        regions = sorted(
            df.loc[
                df["market"].isin(selected_markets),
                "order_region"
            ].unique()
        )

        selected_regions = st.multiselect(
            "Order Region",
            options=regions,
            default=regions,
            key="regional_regions_" + "|".join(
                selected_markets
            )
        )

    with f4:

        modes = sorted(
            df["shipping_mode"].dropna().unique()
        )

        selected_modes = st.multiselect(
            "Shipping Mode",
            options=modes,
            default=modes,
            key="regional_modes"
        )

    if len(date_range) != 2:

        st.info("Please select a complete date range.")
        return

    start_date, end_date = date_range

    filtered = df.loc[
        (df["order_date"] >= pd.Timestamp(start_date))
        & (
            df["order_date"]
            < pd.Timestamp(end_date)
            + pd.Timedelta(days=1)
        )
        & df["market"].isin(selected_markets)
        & df["order_region"].isin(selected_regions)
        & df["shipping_mode"].isin(selected_modes)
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
    # KPI CALCULATIONS
    # ========================================================

    total_orders = len(filtered)

    non_canceled_orders = len(valid)

    late_orders = int(
        valid["is_late_delivery"].sum()
    )

    on_time_orders = int(
        valid["is_on_time_or_early"].sum()
    )

    late_rate = percentage(
        late_orders,
        non_canceled_orders
    )

    on_time_rate = percentage(
        on_time_orders,
        non_canceled_orders
    )

    net_sales = valid["net_sales"].sum()

    profit = valid["profit"].sum()

    margin = percentage(profit, net_sales)

    st.divider()

    st.subheader("Geographic Performance KPIs")

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Markets",
        filtered["market"].nunique()
    )

    k2.metric(
        "Market-Region Groups",
        filtered[
            ["market", "order_region"]
        ].drop_duplicates().shape[0]
    )

    k3.metric(
        "Total Orders",
        f"{total_orders:,}"
    )

    k4.metric(
        "Late Orders",
        f"{late_orders:,}"
    )

    k5, k6, k7, k8 = st.columns(4)

    k5.metric(
        "Late Delivery Rate",
        f"{late_rate:.2f}%"
        if pd.notna(late_rate)
        else "N/A"
    )

    k6.metric(
        "On-Time / Early Rate",
        f"{on_time_rate:.2f}%"
        if pd.notna(on_time_rate)
        else "N/A"
    )

    k7.metric(
        "Recorded Net Sales",
        format_number(net_sales)
    )

    k8.metric(
        "Recorded Profit Margin",
        f"{margin:.2f}%"
        if pd.notna(margin)
        else "N/A"
    )

    st.caption(
        "Total orders include cancellations. "
        "Delivery rates and financial results "
        "exclude canceled orders."
    )

    # ========================================================
    # GEOGRAPHIC SUMMARIES
    # ========================================================

    market_summary = summarize_geography(
        filtered,
        ["market"]
    )

    regional_summary = summarize_geography(
        filtered,
        ["market", "order_region"]
    )

    regional_summary["region_label"] = (
        regional_summary["order_region"]
        + " | "
        + regional_summary["market"]
    )

    # ========================================================
    # MARKET PERFORMANCE
    # ========================================================

    st.divider()

    st.subheader("Global Market Performance")

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            market_summary.sort_values(
                "total_orders"
            ),
            x="total_orders",
            y="market",
            orientation="h",
            text="total_orders",
            title="Order Volume by Market",
            color_discrete_sequence=[
                COLORS["primary"]
            ],
            labels={
                "total_orders": "Orders",
                "market": "Market"
            }
        )

        fig.update_traces(
            texttemplate="%{text:,}",
            textposition="auto"
        )

        st.plotly_chart(
            style_chart(fig, 400),
            width="stretch"
        )

    with right:

        fig = px.bar(
            market_summary.dropna(
                subset=["late_rate_pct"]
            ).sort_values("late_rate_pct"),
            x="late_rate_pct",
            y="market",
            orientation="h",
            color="late_rate_pct",
            color_continuous_scale="RdYlGn_r",
            range_color=[0, 100],
            text="late_rate_pct",
            title="Late Delivery Rate by Market",
            hover_data=[
                "non_canceled_orders",
                "late_orders"
            ],
            labels={
                "late_rate_pct": "Late Rate (%)",
                "market": "Market"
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

    # ========================================================
    # REGIONAL RISK AND IMPACT RANKINGS
    # ========================================================

    st.divider()

    st.subheader("Regional Risk and Impact Rankings")

    f1, f2 = st.columns(2)

    with f1:

        top_n = st.slider(
            "Number of Regions to Display",
            min_value=5,
            max_value=25,
            value=10,
            key="regional_top_n"
        )

    with f2:

        minimum_orders = st.number_input(
            "Minimum Non-Canceled Orders for Risk Ranking",
            min_value=1,
            max_value=10000,
            value=100,
            step=50,
            key="regional_minimum_orders"
        )

    eligible_regions = regional_summary.loc[
        regional_summary["non_canceled_orders"]
        >= minimum_orders
    ].copy()

    left, right = st.columns(2)

    with left:

        top_impact = (
            regional_summary.nlargest(
                top_n,
                "late_orders"
            )
            .sort_values("late_orders")
        )

        fig = px.bar(
            top_impact,
            x="late_orders",
            y="region_label",
            orientation="h",
            text="late_orders",
            color_discrete_sequence=[
                COLORS["primary"]
            ],
            title="Regions by Late Order Volume",
            hover_data=[
                "total_orders",
                "late_rate_pct",
                "late_order_share_pct"
            ],
            labels={
                "region_label": "Region",
                "late_orders": "Late Orders"
            }
        )

        fig.update_traces(
            texttemplate="%{text:,}",
            textposition="auto"
        )

        st.plotly_chart(
            style_chart(fig, 500),
            width="stretch"
        )

    with right:

        if not eligible_regions.empty:

            top_risk = (
                eligible_regions.nlargest(
                    top_n,
                    "late_rate_pct"
                )
                .sort_values("late_rate_pct")
            )

            fig = px.bar(
                top_risk,
                x="late_rate_pct",
                y="region_label",
                orientation="h",
                text="late_rate_pct",
                color_discrete_sequence=[
                    COLORS["danger"]
                ],
                title="Regions by Late Delivery Rate",
                hover_data=[
                    "non_canceled_orders",
                    "late_orders"
                ],
                labels={
                    "region_label": "Region",
                    "late_rate_pct": "Late Rate (%)"
                }
            )

            fig.update_traces(
                texttemplate="%{text:.2f}%",
                textposition="auto"
            )

            fig.update_xaxes(
                range=[0, 110],
                ticksuffix="%"
            )

            st.plotly_chart(
                style_chart(fig, 500),
                width="stretch"
            )

        else:

            st.info(
                "No regions meet the minimum "
                "order threshold."
            )

    st.caption(
        "Risk rankings measure the frequency of late "
        "orders. Impact rankings measure the number "
        "of late orders. The minimum sample threshold "
        "applies only to risk rankings."
    )

    # ========================================================
    # MARKET AND SHIPPING MODE HEATMAP
    # ========================================================

    st.divider()

    st.subheader("Market and Shipping Mode Heatmap")

    if not valid.empty:

        heatmap_data = (
            valid.groupby(
                ["market", "shipping_mode"]
            )
            .agg(
                orders=("order_id", "count"),
                late_orders=("is_late_delivery", "sum")
            )
            .reset_index()
        )

        heatmap_data["late_rate_pct"] = (
            heatmap_data["late_orders"]
            / heatmap_data["orders"]
            * 100
        )

        heatmap = heatmap_data.pivot(
            index="market",
            columns="shipping_mode",
            values="late_rate_pct"
        )

        heatmap_counts = heatmap_data.pivot(
            index="market",
            columns="shipping_mode",
            values="orders"
        ).reindex(
            index=heatmap.index,
            columns=heatmap.columns
        )

        fig = px.imshow(
            heatmap,
            text_auto=".1f",
            color_continuous_scale="RdYlGn_r",
            zmin=0,
            zmax=100,
            aspect="auto",
            title="Late Delivery Rate (%) by Market and Mode",
            labels={
                "x": "Shipping Mode",
                "y": "Market",
                "color": "Late Rate (%)"
            }
        )

        fig.update_traces(
            customdata=heatmap_counts.to_numpy(),
            hovertemplate=(
                "Market: %{y}<br>"
                "Shipping Mode: %{x}<br>"
                "Late Rate: %{z:.2f}%<br>"
                "Orders: %{customdata:,}"
                "<extra></extra>"
            )
        )

        st.plotly_chart(
            style_chart(fig, 420),
            width="stretch"
        )

        st.caption(
            "Blank cells indicate unavailable "
            "market and shipping-mode combinations."
        )

    else:

        st.info("No non-canceled orders available.")

    # ========================================================
    # REGIONAL RISK AND IMPACT MATRIX
    # ========================================================

    st.divider()

    st.subheader("Regional Risk and Impact Matrix")

    if not eligible_regions.empty:

        fig = px.scatter(
            eligible_regions,
            x="non_canceled_orders",
            y="late_rate_pct",
            size="non_canceled_orders",
            color="market",
            hover_name="region_label",
            hover_data=[
                "late_orders",
                "late_order_share_pct",
                "net_sales"
            ],
            size_max=65,
            title="Regional Order Volume vs. Delivery Risk",
            labels={
                "non_canceled_orders": "Non-Canceled Orders",
                "late_rate_pct": "Late Delivery Rate (%)",
                "market": "Market"
            }
        )

        fig.add_hline(
            y=late_rate,
            line_dash="dash",
            line_color=COLORS["warning"],
            annotation_text="Selected Overall Late Rate"
        )

        fig.add_vline(
            x=eligible_regions[
                "non_canceled_orders"
            ].median(),
            line_dash="dot",
            line_color=COLORS["muted"],
            annotation_text="Median Regional Volume"
        )

        fig.update_yaxes(
            ticksuffix="%"
        )

        st.plotly_chart(
            style_chart(fig, 480),
            width="stretch"
        )

    else:

        st.info(
            "Reduce the minimum order threshold "
            "to display the risk matrix."
        )

    # ========================================================
    # REGIONAL DELIVERY TRENDS
    # ========================================================

    st.divider()

    st.subheader("Market Delivery Reliability Trends")

    if not valid.empty:

        valid["month"] = (
            valid["order_date"]
            .dt.to_period("M")
            .dt.to_timestamp()
        )

        monthly = (
            valid.groupby(
                ["month", "market"]
            )
            .agg(
                orders=("order_id", "count"),
                late_orders=("is_late_delivery", "sum")
            )
            .reset_index()
        )

        monthly["late_rate_pct"] = (
            monthly["late_orders"]
            / monthly["orders"]
            * 100
        )

        fig = px.line(
            monthly,
            x="month",
            y="late_rate_pct",
            color="market",
            markers=True,
            title="Monthly Late Delivery Rate by Market",
            hover_data=["orders", "late_orders"],
            labels={
                "month": "Month",
                "late_rate_pct": "Late Delivery Rate (%)",
                "market": "Market"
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
    # REGIONAL FINANCIAL PERFORMANCE
    # ========================================================

    st.divider()

    st.subheader("Regional Financial Performance")

    left, right = st.columns(2)

    with left:

        top_sales = (
            regional_summary.nlargest(
                top_n,
                "net_sales"
            )
            .sort_values("net_sales")
        )

        fig = px.bar(
            top_sales,
            x="net_sales",
            y="region_label",
            orientation="h",
            color="market",
            title="Top Regions by Recorded Net Sales",
            hover_data=[
                "profit",
                "profit_margin_pct"
            ],
            labels={
                "region_label": "Region",
                "net_sales": "Recorded Net Sales",
                "market": "Market"
            }
        )

        st.plotly_chart(
            style_chart(fig, 500),
            width="stretch"
        )

    with right:

        top_profit = (
            regional_summary.nlargest(
                top_n,
                "profit"
            )
            .sort_values("profit")
        )

        fig = px.bar(
            top_profit,
            x="profit",
            y="region_label",
            orientation="h",
            color="profit_margin_pct",
            color_continuous_scale="RdYlGn",
            title="Top Regions by Recorded Profit",
            hover_data=[
                "net_sales",
                "late_rate_pct"
            ],
            labels={
                "region_label": "Region",
                "profit": "Recorded Profit",
                "profit_margin_pct": "Margin (%)"
            }
        )

        st.plotly_chart(
            style_chart(fig, 500),
            width="stretch"
        )

    st.caption(
        "Financial values exclude canceled orders "
        "and use source monetary units. Recorded "
        "profit is not independently audited."
    )

    # ========================================================
    # COUNTRY-LEVEL DRILLDOWN
    # ========================================================

    st.divider()

    st.subheader("Country-Level Performance")

    country_summary = summarize_geography(
        filtered,
        ["order_country"]
    )

    country_metric = st.selectbox(
        "Rank Countries By",
        options=[
            "Total Orders",
            "Late Orders",
            "Late Delivery Rate",
            "Recorded Net Sales",
            "Recorded Profit"
        ],
        key="regional_country_metric"
    )

    metric_mapping = {
        "Total Orders": "total_orders",
        "Late Orders": "late_orders",
        "Late Delivery Rate": "late_rate_pct",
        "Recorded Net Sales": "net_sales",
        "Recorded Profit": "profit"
    }

    selected_metric = metric_mapping[
        country_metric
    ]

    country_display = country_summary.copy()

    if selected_metric == "late_rate_pct":

        country_display = country_display.loc[
            country_display["non_canceled_orders"]
            >= minimum_orders
        ]

    country_display = (
        country_display.dropna(
            subset=[selected_metric]
        )
        .nlargest(top_n, selected_metric)
        .sort_values(selected_metric)
    )

    if not country_display.empty:

        fig = px.bar(
            country_display,
            x=selected_metric,
            y="order_country",
            orientation="h",
            title=f"Top Countries by {country_metric}",
            color_discrete_sequence=[
                COLORS["secondary"]
            ],
            hover_data=[
                "total_orders",
                "late_orders",
                "late_rate_pct",
                "profit_margin_pct"
            ],
            labels={
                "order_country": "Country",
                selected_metric: country_metric
            }
        )

        st.plotly_chart(
            style_chart(fig, 500),
            width="stretch"
        )

    else:

        st.info(
            "No countries meet the selected criteria."
        )

    # ========================================================
    # DYNAMIC BUSINESS INSIGHTS
    # ========================================================

    st.divider()

    st.subheader("Regional Investigation Priorities")

    if late_orders:

        highest_impact = regional_summary.loc[
            regional_summary["late_orders"].idxmax()
        ]

        with st.container(border=True):

            st.markdown(
                "**1. Highest Operational Impact**"
            )

            st.markdown(
                f"{highest_impact['order_region']} "
                f"({highest_impact['market']}) "
                f"accounts for "
                f"{int(highest_impact['late_orders']):,} "
                f"late orders, representing "
                f"{highest_impact['late_order_share_pct']:.2f}% "
                f"of selected late orders."
            )

            st.caption(
                "Recommended action: Prioritize "
                "investigation in high-volume regions."
            )

    if not eligible_regions.empty:

        highest_risk = eligible_regions.loc[
            eligible_regions["late_rate_pct"].idxmax()
        ]

        risk_gap = (
            highest_risk["late_rate_pct"]
            - late_rate
        )

        with st.container(border=True):

            st.markdown(
                "**2. Highest Delivery Risk**"
            )

            st.markdown(
                f"{highest_risk['order_region']} "
                f"({highest_risk['market']}) "
                f"has a late delivery rate of "
                f"{highest_risk['late_rate_pct']:.2f}% "
                f"across "
                f"{int(highest_risk['non_canceled_orders']):,} "
                f"non-canceled orders."
            )

            st.markdown(
                f"Difference from selected overall "
                f"late rate: {risk_gap:+.2f} "
                f"percentage points."
            )

            st.caption(
                "Recommended action: Investigate "
                "regional service levels while "
                "controlling for shipping-mode mix."
            )

    if late_orders:

        top_two = regional_summary.nlargest(
            2,
            "late_orders"
        )

        combined_share = (
            top_two["late_orders"].sum()
            / late_orders
            * 100
        )

        region_names = " and ".join(
            top_two["region_label"].tolist()
        )

        with st.container(border=True):

            st.markdown(
                "**3. Concentration of Delivery Issues**"
            )

            st.markdown(
                f"{region_names} together represent "
                f"{combined_share:.2f}% of selected "
                f"late orders."
            )

            st.caption(
                "Recommended action: Assess whether "
                "focused regional process reviews "
                "could address a substantial share "
                "of recorded delivery issues."
            )

    if not valid.empty:

        highest_sales = regional_summary.loc[
            regional_summary["net_sales"].idxmax()
        ]

        with st.container(border=True):

            st.markdown(
                "**4. Financial Exposure**"
            )

            st.markdown(
                f"{highest_sales['order_region']} "
                f"({highest_sales['market']}) "
                f"has recorded net sales of "
                f"{format_number(highest_sales['net_sales'])}."
            )

            st.caption(
                "Recommended action: Consider both "
                "financial importance and service "
                "reliability when prioritizing regions."
            )

    st.info(
        "Regional differences are descriptive "
        "associations. This dataset does not contain "
        "carrier-level costs, route distances, GPS "
        "tracking or verified operational root causes."
    )

    # ========================================================
    # DETAILED REGIONAL PERFORMANCE TABLE
    # ========================================================

    st.divider()

    st.subheader("Detailed Geographic Performance")

    report_level = st.radio(
        "Report Level",
        options=[
            "Market",
            "Region",
            "Country"
        ],
        horizontal=True,
        key="regional_report_level"
    )

    reports = {
        "Market": market_summary,
        "Region": regional_summary,
        "Country": country_summary
    }

    report = reports[report_level].copy()

    report = report.sort_values(
        "late_orders",
        ascending=False
    )

    st.dataframe(
        report.round(2),
        width="stretch",
        hide_index=True
    )

    st.caption(
        "The detailed report includes all selected "
        "groups. Risk ranks in this table are not "
        "restricted by the minimum sample threshold."
    )

    # ========================================================
    # DOWNLOAD REGIONAL REPORT
    # ========================================================

    report["analysis_start_date"] = start_date
    report["analysis_end_date"] = end_date

    report["selected_shipping_modes"] = ", ".join(
        selected_modes
    )

    st.download_button(
        label="Download Geographic Performance Report",
        data=report.to_csv(index=False).encode("utf-8"),
        file_name=(
            f"{report_level.lower()}_performance_report.csv"
        ),
        mime="text/csv"
    )
