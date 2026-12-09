
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Financial Performance Intelligence
# ============================================================

import numpy as np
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
def load_financial_data():

    query = """
        SELECT
            order_id,
            order_item_id,
            order_date,
            market,
            order_region,
            department_name,
            category_id,
            category_name,
            product_card_id,
            product_name,
            shipping_mode,
            delivery_status,
            order_item_quantity,
            sales AS gross_sales,
            order_item_discount AS discount,
            order_item_total AS net_sales,
            order_profit_per_order AS profit,
            order_item_discount_rate AS stored_discount_rate,
            order_item_profit_ratio AS stored_profit_ratio,
            is_canceled,
            is_late_delivery
        FROM order_items
    """

    df = run_query(query)

    df["order_date"] = pd.to_datetime(
        df["order_date"]
    )

    categorical_columns = [
        "market",
        "order_region",
        "department_name",
        "category_name",
        "product_name",
        "shipping_mode",
        "delivery_status"
    ]

    for column in categorical_columns:

        df[column] = df[column].fillna("Unknown")

    df["product_label"] = (
        df["product_name"]
        + " ["
        + df["product_card_id"].astype(str)
        + "]"
    )

    df["category_label"] = (
        df["department_name"]
        + " | "
        + df["category_name"]
        + " ["
        + df["category_id"].astype(str)
        + "]"
    )

    df["effective_discount_pct"] = (
        df["discount"]
        / df["gross_sales"].replace(0, np.nan)
        * 100
    )

    df["profit_status"] = np.select(
        [
            df["profit"] > 0,
            df["profit"] < 0
        ],
        [
            "Profitable",
            "Loss-making"
        ],
        default="Break-even"
    )

    df["discount_band"] = pd.cut(
        df["effective_discount_pct"],
        bins=[-np.inf, 0, 5, 10, 15, 20, np.inf],
        labels=[
            "0%",
            "0-5%",
            "5-10%",
            "10-15%",
            "15-20%",
            "Above 20%"
        ]
    )

    df["late_net_sales"] = df["net_sales"].where(
        df["is_late_delivery"].fillna(0).eq(1),
        0
    )

    df["negative_profit"] = df["profit"].clip(
        upper=0
    )

    return df


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def percentage(numerator, denominator):

    if denominator == 0:
        return np.nan

    return numerator / denominator * 100


def format_number(value):

    if pd.isna(value):
        return "N/A"

    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:,.2f}M"

    if abs(value) >= 1_000:
        return f"{value / 1_000:,.2f}K"

    return f"{value:,.2f}"


def format_percentage(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:.2f}%"


def summarize_financials(df, group_columns):

    summary = (
        df.groupby(
            group_columns,
            observed=True,
            dropna=False
        )
        .agg(
            total_orders=("order_id", "nunique"),
            order_items=("order_item_id", "count"),
            ordered_units=("order_item_quantity", "sum"),
            gross_sales=("gross_sales", "sum"),
            discounts=("discount", "sum"),
            net_sales=("net_sales", "sum"),
            profit=("profit", "sum"),
            negative_profit=("negative_profit", "sum"),
            late_net_sales=("late_net_sales", "sum"),
            loss_making_items=(
                "profit",
                lambda x: (x < 0).sum()
            )
        )
        .reset_index()
    )

    summary["profit_margin_pct"] = (
        summary["profit"]
        / summary["net_sales"].replace(0, np.nan)
        * 100
    )

    summary["effective_discount_pct"] = (
        summary["discounts"]
        / summary["gross_sales"].replace(0, np.nan)
        * 100
    )

    summary["average_sales_per_order"] = (
        summary["net_sales"]
        / summary["total_orders"]
    )

    summary["average_profit_per_order"] = (
        summary["profit"]
        / summary["total_orders"]
    )

    summary["loss_making_item_pct"] = (
        summary["loss_making_items"]
        / summary["order_items"]
        * 100
    )

    summary["late_sales_share_pct"] = (
        summary["late_net_sales"]
        / summary["net_sales"].replace(0, np.nan)
        * 100
    )

    return summary


# ============================================================
# FINANCIAL DASHBOARD
# ============================================================

def render_financial():

    st.header("Financial Analysis")

    st.caption(
        "Supply chain profitability, recorded sales, "
        "discount performance and financial exposure."
    )

    df = load_financial_data()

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
            key="financial_dates"
        )

    with f2:

        markets = sorted(df["market"].unique())

        selected_markets = st.multiselect(
            "Market",
            options=markets,
            default=markets,
            key="financial_markets"
        )

    with f3:

        departments = sorted(
            df["department_name"].unique()
        )

        selected_departments = st.multiselect(
            "Department",
            options=departments,
            default=departments,
            key="financial_departments"
        )

    with f4:

        modes = sorted(
            df["shipping_mode"].unique()
        )

        selected_modes = st.multiselect(
            "Shipping Mode",
            options=modes,
            default=modes,
            key="financial_modes"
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
        & df["department_name"].isin(selected_departments)
        & df["shipping_mode"].isin(selected_modes)
    ].copy()

    if filtered.empty:

        st.warning("No records match the selected filters.")
        return

    valid = filtered.loc[
        filtered["is_canceled"] == 0
    ].copy()

    canceled = filtered.loc[
        filtered["is_canceled"] == 1
    ].copy()

    if valid.empty:

        st.warning(
            "No non-canceled records are available "
            "for the selected filters."
        )

        return

    # ========================================================
    # EXECUTIVE FINANCIAL KPIs
    # ========================================================

    total_orders = valid["order_id"].nunique()

    gross_sales = valid["gross_sales"].sum()

    discounts = valid["discount"].sum()

    net_sales = valid["net_sales"].sum()

    profit = valid["profit"].sum()

    profit_margin = percentage(profit, net_sales)

    effective_discount = percentage(
        discounts,
        gross_sales
    )

    average_sales = net_sales / total_orders

    average_profit = profit / total_orders

    st.divider()

    st.subheader("Executive Financial KPIs")

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Recorded Gross Sales",
        format_number(gross_sales)
    )

    k2.metric(
        "Recorded Net Sales",
        format_number(net_sales)
    )

    k3.metric(
        "Recorded Profit",
        format_number(profit)
    )

    k4.metric(
        "Profit Margin",
        format_percentage(profit_margin)
    )

    k5, k6, k7, k8 = st.columns(4)

    k5.metric(
        "Total Discounts",
        format_number(discounts)
    )

    k6.metric(
        "Effective Discount Rate",
        format_percentage(effective_discount)
    )

    k7.metric(
        "Average Sales per Order",
        f"{average_sales:,.2f}"
    )

    k8.metric(
        "Average Profit per Order",
        f"{average_profit:,.2f}"
    )

    st.caption(
        "Primary financial metrics exclude canceled orders. "
        "Monetary values use source monetary units. "
        "Recorded sales are not independently verified "
        "realized revenue."
    )

    # ========================================================
    # FINANCIAL RECONCILIATION
    # ========================================================

    st.divider()

    st.subheader("Gross-to-Net Sales Reconciliation")

    reconciliation_adjustment = (
        net_sales - (gross_sales - discounts)
    )

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=[
                "absolute",
                "relative",
                "relative",
                "total"
            ],
            x=[
                "Gross Sales",
                "Discounts",
                "Source Reconciliation",
                "Recorded Net Sales"
            ],
            y=[
                gross_sales,
                -discounts,
                reconciliation_adjustment,
                0
            ],
            connector={
                "line": {
                    "color": COLORS["muted"]
                }
            },
            increasing={
                "marker": {
                    "color": COLORS["success"]
                }
            },
            decreasing={
                "marker": {
                    "color": COLORS["danger"]
                }
            },
            totals={
                "marker": {
                    "color": COLORS["primary"]
                }
            }
        )
    )

    fig.update_layout(
        title="Gross-to-Net Sales Bridge",
        yaxis_title="Source Monetary Units"
    )

    st.plotly_chart(
        style_chart(fig, 420),
        width="stretch"
    )

    st.caption(
        f"Recorded net sales minus gross sales "
        f"less discounts: "
        f"{reconciliation_adjustment:,.2f}. "
        "The adjustment preserves the original "
        "recorded financial totals."
    )

    # ========================================================
    # MONTHLY FINANCIAL PERFORMANCE
    # ========================================================

    st.divider()

    st.subheader("Monthly Financial Performance")

    valid["month"] = (
        valid["order_date"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    monthly = summarize_financials(
        valid,
        ["month"]
    ).sort_values("month")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=monthly["month"],
            y=monthly["gross_sales"],
            name="Gross Sales",
            mode="lines",
            line=dict(
                color=COLORS["muted"],
                width=2
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=monthly["month"],
            y=monthly["net_sales"],
            name="Net Sales",
            mode="lines+markers",
            line=dict(
                color=COLORS["primary"],
                width=3
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=monthly["month"],
            y=monthly["profit"],
            name="Recorded Profit",
            mode="lines+markers",
            line=dict(
                color=COLORS["success"],
                width=2
            )
        )
    )

    fig.update_layout(
        title="Monthly Sales and Profit Trends",
        xaxis_title="Month",
        yaxis_title="Source Monetary Units"
    )

    st.plotly_chart(
        style_chart(fig, 450),
        width="stretch"
    )

    left, right = st.columns(2)

    with left:

        fig = px.line(
            monthly,
            x="month",
            y="profit_margin_pct",
            markers=True,
            title="Monthly Profit Margin",
            color_discrete_sequence=[
                COLORS["success"]
            ],
            labels={
                "month": "Month",
                "profit_margin_pct": "Profit Margin (%)"
            }
        )

        if pd.notna(profit_margin):

            fig.add_hline(
                y=profit_margin,
                line_dash="dash",
                line_color=COLORS["warning"]
            )

        fig.update_yaxes(ticksuffix="%")

        st.plotly_chart(
            style_chart(fig, 400),
            width="stretch"
        )

    with right:

        fig = px.line(
            monthly,
            x="month",
            y="average_sales_per_order",
            markers=True,
            title="Average Sales per Order",
            color_discrete_sequence=[
                COLORS["primary"]
            ],
            labels={
                "month": "Month",
                "average_sales_per_order":
                    "Average Sales per Order"
            }
        )

        st.plotly_chart(
            style_chart(fig, 400),
            width="stretch"
        )

    # ========================================================
    # DEPARTMENT AND CATEGORY PROFITABILITY
    # ========================================================

    st.divider()

    st.subheader("Department and Category Profitability")

    department_summary = summarize_financials(
        valid,
        ["department_name"]
    )

    category_summary = summarize_financials(
        valid,
        ["category_label"]
    )

    top_n = st.slider(
        "Number of Categories or Products to Display",
        min_value=5,
        max_value=30,
        value=10,
        key="financial_top_n"
    )

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            department_summary.sort_values("profit"),
            x="profit",
            y="department_name",
            orientation="h",
            color="profit_margin_pct",
            color_continuous_scale="RdYlGn",
            title="Recorded Profit by Department",
            hover_data=[
                "net_sales",
                "profit_margin_pct",
                "loss_making_item_pct"
            ],
            labels={
                "department_name": "Department",
                "profit": "Recorded Profit",
                "profit_margin_pct": "Margin (%)"
            }
        )

        st.plotly_chart(
            style_chart(fig, 500),
            width="stretch"
        )

    with right:

        top_categories = (
            category_summary.nlargest(
                top_n,
                "profit"
            )
            .sort_values("profit")
        )

        fig = px.bar(
            top_categories,
            x="profit",
            y="category_label",
            orientation="h",
            color="profit_margin_pct",
            color_continuous_scale="RdYlGn",
            title="Top Categories by Recorded Profit",
            hover_data=[
                "net_sales",
                "ordered_units"
            ],
            labels={
                "category_label": "Category",
                "profit": "Recorded Profit",
                "profit_margin_pct": "Margin (%)"
            }
        )

        st.plotly_chart(
            style_chart(fig, 500),
            width="stretch"
        )

    # ========================================================
    # SHIPPING MODE FINANCIAL PERFORMANCE
    # ========================================================

    st.divider()

    st.subheader("Shipping Mode Financial Performance")

    shipping_summary = summarize_financials(
        valid,
        ["shipping_mode"]
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=shipping_summary["shipping_mode"],
            y=shipping_summary["net_sales"],
            name="Net Sales",
            marker_color=COLORS["primary"]
        )
    )

    fig.add_trace(
        go.Bar(
            x=shipping_summary["shipping_mode"],
            y=shipping_summary["profit"],
            name="Recorded Profit",
            marker_color=COLORS["success"]
        )
    )

    fig.update_layout(
        title="Sales and Profit by Shipping Mode",
        barmode="group",
        xaxis_title="Shipping Mode",
        yaxis_title="Source Monetary Units"
    )

    st.plotly_chart(
        style_chart(fig, 420),
        width="stretch"
    )

    fig = px.bar(
        shipping_summary,
        x="shipping_mode",
        y="profit_margin_pct",
        color="late_sales_share_pct",
        text="profit_margin_pct",
        color_continuous_scale="RdYlGn_r",
        range_color=[0, 100],
        title="Shipping Mode Margin and Late Sales Exposure",
        hover_data=[
            "net_sales",
            "profit",
            "late_net_sales"
        ],
        labels={
            "shipping_mode": "Shipping Mode",
            "profit_margin_pct": "Profit Margin (%)",
            "late_sales_share_pct": "Late Sales Share (%)"
        }
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    st.plotly_chart(
        style_chart(fig, 420),
        width="stretch"
    )

    st.caption(
        "Carrier costs and transportation expenses "
        "are unavailable. Recorded profit margin "
        "does not measure shipping cost efficiency."
    )

    # ========================================================
    # ORDER ITEM PROFITABILITY
    # ========================================================

    st.divider()

    st.subheader("Order Item Profitability")

    profit_distribution = (
        valid.groupby("profit_status")
        .agg(
            order_items=("order_item_id", "count"),
            recorded_profit=("profit", "sum")
        )
        .reset_index()
    )

    loss_items = valid.loc[
        valid["profit"] < 0
    ].copy()

    profitable_items = valid.loc[
        valid["profit"] > 0
    ].copy()

    loss_rate = percentage(
        len(loss_items),
        len(valid)
    )

    negative_profit = loss_items["profit"].sum()

    positive_profit = profitable_items["profit"].sum()

    p1, p2, p3 = st.columns(3)

    p1.metric(
        "Loss-Making Order Items",
        f"{len(loss_items):,}"
    )

    p2.metric(
        "Loss-Making Item Rate",
        format_percentage(loss_rate)
    )

    p3.metric(
        "Recorded Negative Profit",
        format_number(negative_profit)
    )

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            profit_distribution,
            names="profit_status",
            values="order_items",
            color="profit_status",
            hole=0.60,
            color_discrete_map={
                "Profitable": COLORS["success"],
                "Loss-making": COLORS["danger"],
                "Break-even": COLORS["warning"]
            },
            title="Order Item Profitability Distribution"
        )

        fig.update_traces(
            textinfo="percent+label"
        )

        st.plotly_chart(
            style_chart(fig, 420),
            width="stretch"
        )

    with right:

        fig = go.Figure(
            go.Waterfall(
                measure=[
                    "absolute",
                    "relative",
                    "total"
                ],
                x=[
                    "Positive Profit",
                    "Negative Profit",
                    "Net Recorded Profit"
                ],
                y=[
                    positive_profit,
                    negative_profit,
                    0
                ],
                increasing={
                    "marker": {
                        "color": COLORS["success"]
                    }
                },
                decreasing={
                    "marker": {
                        "color": COLORS["danger"]
                    }
                },
                totals={
                    "marker": {
                        "color": COLORS["primary"]
                    }
                }
            )
        )

        fig.update_layout(
            title="Recorded Profit Contribution Bridge"
        )

        st.plotly_chart(
            style_chart(fig, 420),
            width="stretch"
        )

    # ========================================================
    # LOSS-MAKING PRODUCT ANALYSIS
    # ========================================================

    product_summary = summarize_financials(
        valid,
        ["product_label"]
    )

    loss_products = (
        product_summary.loc[
            product_summary["negative_profit"] < 0
        ]
        .nsmallest(top_n, "negative_profit")
        .copy()
    )

    if not loss_products.empty:

        loss_products["absolute_negative_profit"] = (
            -loss_products["negative_profit"]
        )

        fig = px.bar(
            loss_products.sort_values(
                "absolute_negative_profit"
            ),
            x="absolute_negative_profit",
            y="product_label",
            orientation="h",
            color_discrete_sequence=[
                COLORS["danger"]
            ],
            title="Products by Recorded Negative Item Profit",
            hover_data=[
                "profit",
                "loss_making_items",
                "loss_making_item_pct"
            ],
            labels={
                "product_label": "Product",
                "absolute_negative_profit":
                    "Magnitude of Negative Item Profit"
            }
        )

        st.plotly_chart(
            style_chart(fig, 500),
            width="stretch"
        )

    st.caption(
        "A product with negative-profit items may "
        "still generate positive total recorded profit."
    )

    # ========================================================
    # DISCOUNT EFFECTIVENESS
    # ========================================================

    st.divider()

    st.subheader("Discount and Profitability Analysis")

    discount_summary = summarize_financials(
        valid,
        ["discount_band"]
    )

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            discount_summary,
            x="discount_band",
            y="profit_margin_pct",
            text="profit_margin_pct",
            color_discrete_sequence=[
                COLORS["primary"]
            ],
            title="Profit Margin by Discount Band",
            hover_data=[
                "order_items",
                "net_sales",
                "profit"
            ],
            labels={
                "discount_band": "Effective Discount Band",
                "profit_margin_pct": "Profit Margin (%)"
            }
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="auto"
        )

        st.plotly_chart(
            style_chart(fig, 420),
            width="stretch"
        )

    with right:

        fig = px.bar(
            discount_summary,
            x="discount_band",
            y="loss_making_item_pct",
            color_discrete_sequence=[
                COLORS["warning"]
            ],
            title="Loss-Making Item Rate by Discount Band",
            hover_data=[
                "order_items",
                "loss_making_items"
            ],
            labels={
                "discount_band": "Effective Discount Band",
                "loss_making_item_pct": "Loss-Making Rate (%)"
            }
        )

        st.plotly_chart(
            style_chart(fig, 420),
            width="stretch"
        )

    st.caption(
        "Discount bands are calculated from recorded "
        "discount divided by gross sales. "
        "Observed margin differences do not establish "
        "the causal effect of discounts."
    )

    # ========================================================
    # DELIVERY STATUS FINANCIAL ANALYSIS
    # ========================================================

    st.divider()

    st.subheader("Delivery Reliability and Profitability")

    delivery_summary = summarize_financials(
        valid,
        ["delivery_status"]
    )

    fig = px.bar(
        delivery_summary.sort_values(
            "profit_margin_pct"
        ),
        x="profit_margin_pct",
        y="delivery_status",
        orientation="h",
        text="profit_margin_pct",
        color="delivery_status",
        color_discrete_map={
            "Late delivery": COLORS["danger"],
            "Advance shipping": COLORS["success"],
            "Shipping on time": COLORS["primary"]
        },
        title="Recorded Profit Margin by Delivery Status",
        hover_data=[
            "net_sales",
            "profit",
            "total_orders"
        ],
        labels={
            "delivery_status": "Delivery Status",
            "profit_margin_pct": "Profit Margin (%)"
        }
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="auto"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        style_chart(fig, 400),
        width="stretch"
    )

    # ========================================================
    # FINANCIAL EXPOSURE
    # ========================================================

    st.divider()

    st.subheader("Financial Exposure Monitoring")

    late_sales = valid["late_net_sales"].sum()

    late_sales_share = percentage(
        late_sales,
        net_sales
    )

    canceled_sales = canceled["net_sales"].sum()

    canceled_orders = canceled["order_id"].nunique()

    e1, e2, e3, e4 = st.columns(4)

    e1.metric(
        "Late-Order Net Sales",
        format_number(late_sales)
    )

    e2.metric(
        "Late-Order Sales Share",
        format_percentage(late_sales_share)
    )

    e3.metric(
        "Canceled Order Net Value",
        format_number(canceled_sales)
    )

    e4.metric(
        "Canceled Orders",
        f"{canceled_orders:,}"
    )

    st.info(
        "Late-order sales and canceled order values "
        "represent recorded financial exposure. "
        "They are not verified financial losses."
    )

    # ========================================================
    # STRUCTURAL FINANCIAL CHANGE
    # ========================================================

    st.divider()

    st.subheader("Structural Financial Change")

    if len(monthly) >= 2:

        monthly["net_sales_mom_pct"] = (
            monthly["net_sales"].pct_change(
                fill_method=None
            ) * 100
        )

        monthly["profit_mom_pct"] = (
            monthly["profit"].pct_change(
                fill_method=None
            ) * 100
        )

        # Only compare adjacent calendar months.
        month_number = (
            monthly["month"].dt.year * 12
            + monthly["month"].dt.month
        )

        non_adjacent = month_number.diff() != 1

        monthly.loc[
            non_adjacent,
            [
                "net_sales_mom_pct",
                "profit_mom_pct"
            ]
        ] = np.nan

        fig = px.bar(
            monthly,
            x="month",
            y=[
                "net_sales_mom_pct",
                "profit_mom_pct"
            ],
            barmode="group",
            title="Month-over-Month Financial Change",
            labels={
                "month": "Month",
                "value": "Monthly Change (%)",
                "variable": "Metric"
            }
        )

        st.plotly_chart(
            style_chart(fig, 440),
            width="stretch"
        )

        september = monthly.loc[
            monthly["month"] == "2017-09-01"
        ]

        january = monthly.loc[
            monthly["month"] == "2018-01-01"
        ]

        complete_period = (
            pd.Timestamp(start_date)
            <= pd.Timestamp("2017-09-01")
            and pd.Timestamp(end_date)
            >= pd.Timestamp("2018-01-31")
        )

        if (
            complete_period
            and not september.empty
            and not january.empty
        ):

            comparison_metrics = {
                "Order Volume": "total_orders",
                "Ordered Units": "ordered_units",
                "Net Sales": "net_sales",
                "Recorded Profit": "profit",
                "Average Sales per Order":
                    "average_sales_per_order"
            }

            comparison = []

            for label, column in comparison_metrics.items():

                old = september.iloc[0][column]
                new = january.iloc[0][column]

                change = (
                    (new - old) / old * 100
                    if old != 0
                    else np.nan
                )

                comparison.append({
                    "Metric": label,
                    "September 2017": old,
                    "January 2018": new,
                    "Change (%)": change
                })

            st.markdown(
                "**September 2017 vs. January 2018**"
            )

            st.dataframe(
                pd.DataFrame(comparison).round(2),
                width="stretch",
                hide_index=True
            )

    st.caption(
        "The historical dataset exhibits a structural "
        "demand change beginning in October 2017. "
        "Its financial implications are observable, "
        "but the underlying cause is not verified. "
        "Partial selected months may affect trend comparisons."
    )

    # ========================================================
    # FINANCIAL DATA QUALITY
    # ========================================================

    st.divider()

    st.subheader("Financial Reconciliation and Data Quality")

    with st.expander("View Financial Validation Checks"):

        tolerance = 0.02

        net_difference = (
            valid["net_sales"]
            - (
                valid["gross_sales"]
                - valid["discount"]
            )
        ).abs()

        discount_difference = (
            valid["discount"]
            - (
                valid["gross_sales"]
                * valid["stored_discount_rate"]
            )
        ).abs()

        profit_difference = (
            valid["profit"]
            - (
                valid["net_sales"]
                * valid["stored_profit_ratio"]
            )
        ).abs()

        discount_rounding_compatible = (
            (
                valid["stored_discount_rate"]
                - valid["stored_discount_rate"].round(2)
            ).abs() <= 0.000001
        ) & (
            discount_difference
            <= valid["gross_sales"].abs() * 0.005
            + tolerance
        )

        profit_rounding_compatible = (
            (
                valid["stored_profit_ratio"]
                - valid["stored_profit_ratio"].round(2)
            ).abs() <= 0.000001
        ) & (
            profit_difference
            <= valid["net_sales"].abs() * 0.005
            + tolerance
        )

        quality = pd.DataFrame([
            {
                "Validation Check": "Missing financial values",
                "Affected Items": int(
                    valid[
                        [
                            "gross_sales",
                            "discount",
                            "net_sales",
                            "profit"
                        ]
                    ].isna().any(axis=1).sum()
                )
            },
            {
                "Validation Check":
                    "Gross-to-net mismatch above tolerance",
                "Affected Items": int(
                    (net_difference > tolerance).sum()
                )
            },
            {
                "Validation Check":
                    "Discount formula mismatch",
                "Affected Items": int(
                    (discount_difference > tolerance).sum()
                )
            },
            {
                "Validation Check":
                    "Discount mismatch outside rounding bounds",
                "Affected Items": int(
                    (
                        (discount_difference > tolerance)
                        & ~discount_rounding_compatible
                    ).sum()
                )
            },
            {
                "Validation Check":
                    "Profit formula mismatch",
                "Affected Items": int(
                    (profit_difference > tolerance).sum()
                )
            },
            {
                "Validation Check":
                    "Profit mismatch outside rounding bounds",
                "Affected Items": int(
                    (
                        (profit_difference > tolerance)
                        & ~profit_rounding_compatible
                    ).sum()
                )
            }
        ])

        st.dataframe(
            quality,
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Tolerance: 0.02 source monetary units. "
            "Rate rounding compatibility is not proof "
            "of the original calculation methodology. "
            "Financial KPIs use recorded monetary fields."
        )

    # ========================================================
    # DYNAMIC BUSINESS RECOMMENDATIONS
    # ========================================================

    st.divider()

    st.subheader("Financial Investigation Priorities")

    top_department = department_summary.loc[
        department_summary["profit"].idxmax()
    ]

    with st.container(border=True):

        st.markdown("**1. Profit Contribution**")

        st.write(
            f"{top_department['department_name']} "
            f"has the highest recorded department "
            f"profit at "
            f"{format_number(top_department['profit'])}."
        )

        st.caption(
            "Recommended action: Monitor demand, "
            "service reliability and profitability "
            "for financially important departments."
        )

    if not loss_items.empty:

        with st.container(border=True):

            st.markdown("**2. Negative Profit Review**")

            st.write(
                f"{loss_rate:.2f}% of selected order "
                f"items have negative recorded profit."
            )

            st.caption(
                "Recommended action: Review product "
                "pricing, discount policies and "
                "available cost records."
            )

    with st.container(border=True):

        st.markdown("**3. Delivery-Related Exposure**")

        st.write(
            f"{format_percentage(late_sales_share)} "
            "of selected net sales is associated "
            "with late orders."
        )

        st.caption(
            "Recommended action: Prioritize service "
            "investigations using both order volume "
            "and financial importance."
        )

    if canceled_orders:

        with st.container(border=True):

            st.markdown("**4. Cancellation Exposure**")

            st.write(
                f"{canceled_orders:,} canceled orders "
                f"have recorded net value of "
                f"{format_number(canceled_sales)}."
            )

            st.caption(
                "Recommended action: Investigate "
                "cancellation reasons and determine "
                "whether any financial impact occurred."
            )

    # ========================================================
    # DETAILED REPORTS
    # ========================================================

    st.divider()

    st.subheader("Detailed Financial Reports")

    market_summary = summarize_financials(
        valid,
        ["market"]
    )

    report_options = {
        "Department Performance": department_summary,
        "Category Performance": category_summary,
        "Product Performance": product_summary,
        "Shipping Mode Performance": shipping_summary,
        "Delivery Status Performance": delivery_summary,
        "Discount Analysis": discount_summary,
        "Market Performance": market_summary,
        "Monthly Performance": monthly
    }

    if not canceled.empty:

        report_options["Cancellation Exposure"] = (
            summarize_financials(
                canceled,
                ["shipping_mode"]
            )
        )

    report_type = st.selectbox(
        "Select Financial Report",
        options=list(report_options.keys()),
        key="financial_report_type"
    )

    report = report_options[report_type].copy()

    if report_type != "Monthly Performance":

        report = report.sort_values(
            "net_sales",
            ascending=False
        )

    st.dataframe(
        report.round(2),
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Distinct order counts across departments, "
        "products and categories are not additive. "
        "An order may contain multiple product groups."
    )

    report["analysis_start_date"] = start_date
    report["analysis_end_date"] = end_date

    report["selected_markets"] = ", ".join(
        selected_markets
    )

    report["selected_departments"] = ", ".join(
        selected_departments
    )

    report["selected_shipping_modes"] = ", ".join(
        selected_modes
    )

    st.download_button(
        label="Download Financial Performance Report",
        data=report.to_csv(index=False).encode("utf-8"),
        file_name=(
            report_type.lower().replace(" ", "_")
            + ".csv"
        ),
        mime="text/csv"
    )
