
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Product and Demand Intelligence
# ============================================================

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from data_loader import run_query
from styles import COLORS, style_chart


ABC_COLORS = {
    "A": "#34D399",
    "B": "#38BDF8",
    "C": "#FBBF24",
    "Inactive": "#64748B"
}


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_product_data():

    query = """
        SELECT
            order_id,
            order_date,
            product_card_id,
            product_name,
            category_id,
            category_name,
            department_name,
            order_item_quantity,
            order_item_total,
            order_profit_per_order,
            is_late_delivery,
            is_canceled
        FROM order_items
        WHERE is_canceled = 0
    """

    df = run_query(query)

    df["order_date"] = pd.to_datetime(
        df["order_date"]
    )

    df["product_label"] = (
        df["product_name"].fillna("Unknown Product")
        + " ["
        + df["product_card_id"].astype(str)
        + "]"
    )

    df["category_label"] = (
        df["category_name"].fillna("Unknown Category")
        + " ["
        + df["category_id"].astype(str)
        + "]"
    )

    df["department_name"] = (
        df["department_name"].fillna("Unknown")
    )

    return df


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def format_number(value):

    if pd.isna(value):
        return "N/A"

    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:,.2f}M"

    if abs(value) >= 1_000:
        return f"{value / 1_000:,.2f}K"

    return f"{value:,.2f}"


def calculate_abc(df, units_column, prefix):

    result = df[
        ["product_card_id", units_column]
    ].copy()

    result = result.sort_values(
        [units_column, "product_card_id"],
        ascending=[False, True]
    )

    total_units = result[units_column].sum()

    if total_units > 0:

        result[f"{prefix}_share_pct"] = (
            result[units_column]
            / total_units
            * 100
        )

        result[f"{prefix}_cumulative_pct"] = (
            result[f"{prefix}_share_pct"].cumsum()
        )

        previous_share = (
            result[f"{prefix}_cumulative_pct"]
            - result[f"{prefix}_share_pct"]
        )

        result[f"{prefix}_abc"] = np.select(
            [
                result[units_column] == 0,
                previous_share < 80,
                previous_share < 95
            ],
            [
                "Inactive",
                "A",
                "B"
            ],
            default="C"
        )

    else:

        result[f"{prefix}_share_pct"] = 0.0
        result[f"{prefix}_cumulative_pct"] = 0.0
        result[f"{prefix}_abc"] = "Inactive"

    return result


def summarize_products(df, group_columns):

    summary = (
        df.groupby(
            group_columns,
            dropna=False
        )
        .agg(
            total_orders=("order_id", "nunique"),
            order_items=("order_id", "size"),
            ordered_units=("order_item_quantity", "sum"),
            net_sales=("order_item_total", "sum"),
            profit=("order_profit_per_order", "sum"),
            unique_products=("product_card_id", "nunique")
        )
        .reset_index()
    )

    late = (
        df.loc[df["is_late_delivery"] == 1]
        .groupby(group_columns, dropna=False)
        ["order_id"]
        .nunique()
        .rename("late_orders")
        .reset_index()
    )

    summary = summary.merge(
        late,
        on=group_columns,
        how="left"
    )

    summary["late_orders"] = (
        summary["late_orders"]
        .fillna(0)
        .astype(int)
    )

    summary["late_rate_pct"] = (
        summary["late_orders"]
        / summary["total_orders"]
        * 100
    )

    summary["profit_margin_pct"] = (
        summary["profit"]
        / summary["net_sales"].replace(0, np.nan)
        * 100
    )

    total_units = summary["ordered_units"].sum()

    summary["unit_share_pct"] = (
        summary["ordered_units"]
        / total_units
        * 100
        if total_units
        else 0.0
    )

    return summary


# ============================================================
# PRODUCT AND DEMAND DASHBOARD
# ============================================================

def render_product_demand():

    st.header("Product & Demand Analysis")

    st.caption(
        "Product portfolio intelligence, demand "
        "concentration, ABC classification and "
        "inventory planning priorities."
    )

    df = load_product_data()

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
            key="product_dates"
        )

    with f2:

        departments = sorted(
            df["department_name"].unique()
        )

        selected_departments = st.multiselect(
            "Department",
            options=departments,
            default=departments,
            key="product_departments"
        )

    department_data = df.loc[
        df["department_name"].isin(
            selected_departments
        )
    ]

    with f3:

        categories = sorted(
            department_data["category_label"].unique()
        )

        selected_categories = st.multiselect(
            "Category",
            options=categories,
            default=categories,
            key="product_categories_" + "|".join(
                selected_departments
            )
        )

    category_data = department_data.loc[
        department_data["category_label"].isin(
            selected_categories
        )
    ]

    with f4:

        products = sorted(
            category_data["product_label"].unique()
        )

        selected_products = st.multiselect(
            "Products (empty means all)",
            options=products,
            default=[],
            key="product_selection"
        )

    if len(date_range) != 2:

        st.info("Please select a complete date range.")
        return

    start_date, end_date = date_range

    portfolio = category_data.copy()

    if selected_products:

        portfolio = portfolio.loc[
            portfolio["product_label"].isin(
                selected_products
            )
        ]

    filtered = portfolio.loc[
        (portfolio["order_date"] >= pd.Timestamp(start_date))
        & (
            portfolio["order_date"]
            < pd.Timestamp(end_date)
            + pd.Timedelta(days=1)
        )
    ].copy()

    if filtered.empty:

        st.warning("No products match the selected filters.")
        return

    # ========================================================
    # FIXED HISTORICAL AND RECENT ABC ANALYSIS
    # ========================================================

    recent_start = pd.Timestamp("2017-10-01")

    product_master = (
        portfolio.groupby("product_card_id")
        .agg(
            product_name=("product_name", "first"),
            category_name=("category_name", "first"),
            department_name=("department_name", "first"),
            historical_units=("order_item_quantity", "sum"),
            first_order_date=("order_date", "min"),
            last_order_date=("order_date", "max")
        )
        .reset_index()
    )

    recent_units = (
        portfolio.loc[
            portfolio["order_date"] >= recent_start
        ]
        .groupby("product_card_id")
        ["order_item_quantity"]
        .sum()
        .rename("recent_units")
        .reset_index()
    )

    product_master = product_master.merge(
        recent_units,
        on="product_card_id",
        how="left"
    )

    product_master["recent_units"] = (
        product_master["recent_units"]
        .fillna(0)
        .astype(int)
    )

    historical_abc = calculate_abc(
        product_master,
        "historical_units",
        "historical"
    )

    recent_abc = calculate_abc(
        product_master,
        "recent_units",
        "recent"
    )

    abc = product_master.merge(
        historical_abc.drop(columns="historical_units"),
        on="product_card_id"
    )

    abc = abc.merge(
        recent_abc.drop(columns="recent_units"),
        on="product_card_id"
    )

    abc["product_label"] = (
        abc["product_name"].fillna("Unknown")
        + " ["
        + abc["product_card_id"].astype(str)
        + "]"
    )

    abc["priority_migration"] = (
        abc["historical_abc"]
        + " → "
        + abc["recent_abc"]
    )

    # ========================================================
    # PRODUCT PORTFOLIO KPIs
    # ========================================================

    st.divider()

    st.subheader("Product Portfolio KPIs")

    total_units = filtered[
        "order_item_quantity"
    ].sum()

    total_orders = filtered["order_id"].nunique()

    net_sales = filtered["order_item_total"].sum()

    profit = filtered["order_profit_per_order"].sum()

    margin = (
        profit / net_sales * 100
        if net_sales
        else np.nan
    )

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Products",
        filtered["product_card_id"].nunique()
    )

    k2.metric(
        "Product Categories",
        filtered[
            ["department_name", "category_id"]
        ].drop_duplicates().shape[0]
    )

    k3.metric(
        "Departments",
        filtered["department_name"].nunique()
    )

    k4.metric(
        "Non-Canceled Ordered Units",
        f"{int(total_units):,}"
    )

    k5, k6, k7, k8 = st.columns(4)

    k5.metric(
        "Unique Orders",
        f"{total_orders:,}"
    )

    k6.metric(
        "Recorded Net Sales",
        format_number(net_sales)
    )

    k7.metric(
        "Recorded Profit",
        format_number(profit)
    )

    k8.metric(
        "Recorded Profit Margin",
        f"{margin:.2f}%" if pd.notna(margin) else "N/A"
    )

    st.caption(
        "All metrics exclude canceled orders. "
        "Financial values use source monetary units."
    )

    # ========================================================
    # PRODUCT DEMAND CONCENTRATION
    # ========================================================

    st.divider()

    st.subheader("Product Demand Concentration")

    product_summary = summarize_products(
        filtered,
        ["product_card_id", "product_label"]
    )

    product_summary = product_summary.sort_values(
        "ordered_units",
        ascending=False
    )

    top_n = st.slider(
        "Number of Products to Display",
        min_value=5,
        max_value=30,
        value=10,
        key="product_top_n"
    )

    top_products = (
        product_summary.head(top_n)
        .sort_values("ordered_units")
    )

    fig = px.bar(
        top_products,
        x="ordered_units",
        y="product_label",
        orientation="h",
        text="ordered_units",
        title="Top Products by Ordered Units",
        color_discrete_sequence=[
            COLORS["primary"]
        ],
        hover_data=[
            "total_orders",
            "net_sales",
            "profit_margin_pct",
            "late_rate_pct"
        ],
        labels={
            "product_label": "Product",
            "ordered_units": "Ordered Units"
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

    top_three_share = (
        product_summary.head(3)
        ["unit_share_pct"].sum()
    )

    top_ten_share = (
        product_summary.head(10)
        ["unit_share_pct"].sum()
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Top 3 Product Demand Share",
        f"{top_three_share:.2f}%"
    )

    c2.metric(
        "Top 10 Product Demand Share",
        f"{top_ten_share:.2f}%"
    )

    # ========================================================
    # PARETO ANALYSIS
    # ========================================================

    pareto = product_summary.copy()

    pareto["cumulative_share_pct"] = (
        pareto["unit_share_pct"].cumsum()
    )

    pareto["product_rank"] = np.arange(
        1, len(pareto) + 1
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=pareto["product_rank"],
            y=pareto["ordered_units"],
            name="Ordered Units",
            marker_color=COLORS["primary"],
            customdata=pareto["product_label"],
            hovertemplate=(
                "%{customdata}<br>"
                "Units: %{y:,}<extra></extra>"
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=pareto["product_rank"],
            y=pareto["cumulative_share_pct"],
            name="Cumulative Demand Share",
            mode="lines",
            yaxis="y2",
            line=dict(
                color=COLORS["warning"],
                width=3
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[1, len(pareto)],
            y=[80, 80],
            name="80% Threshold",
            mode="lines",
            yaxis="y2",
            line=dict(
                color=COLORS["success"],
                dash="dash"
            )
        )
    )

    fig.update_layout(
        title="Product Demand Pareto Analysis",
        xaxis_title="Product Rank",
        yaxis=dict(title="Ordered Units"),
        yaxis2=dict(
            title="Cumulative Demand Share (%)",
            overlaying="y",
            side="right",
            range=[0, 105],
            showgrid=False
        )
    )

    st.plotly_chart(
        style_chart(fig, 450),
        width="stretch"
    )

    # ========================================================
    # ABC CLASSIFICATION
    # ========================================================

    st.divider()

    st.subheader("Historical vs. Recent ABC Classification")

    st.caption(
        "Historical period: January 2015 – January 2018. "
        "Recent period: October 2017 – January 2018. "
        "ABC comparisons use these fixed periods and "
        "respond to portfolio filters, not the date filter."
    )

    active_products = int(
        (abc["recent_units"] > 0).sum()
    )

    inactive_products = int(
        (abc["recent_units"] == 0).sum()
    )

    inactive_pct = (
        inactive_products / len(abc) * 100
    )

    recent_a = int(
        (abc["recent_abc"] == "A").sum()
    )

    a1, a2, a3, a4 = st.columns(4)

    a1.metric(
        "Historical Products",
        len(abc)
    )

    a2.metric(
        "Recent Active Products",
        active_products
    )

    a3.metric(
        "Recently Inactive",
        inactive_products
    )

    a4.metric(
        "Recent Class A Products",
        recent_a
    )

    abc_counts = pd.concat(
        [
            abc["historical_abc"]
            .value_counts()
            .rename_axis("abc_class")
            .reset_index(name="products")
            .assign(period="Historical"),

            abc["recent_abc"]
            .value_counts()
            .rename_axis("abc_class")
            .reset_index(name="products")
            .assign(period="Recent")
        ],
        ignore_index=True
    )

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            abc_counts,
            x="period",
            y="products",
            color="abc_class",
            barmode="stack",
            text="products",
            title="ABC Product Distribution",
            color_discrete_map=ABC_COLORS,
            category_orders={
                "abc_class": [
                    "A", "B", "C", "Inactive"
                ]
            },
            labels={
                "period": "Period",
                "products": "Products",
                "abc_class": "ABC Class"
            }
        )

        st.plotly_chart(
            style_chart(fig, 420),
            width="stretch"
        )

    with right:

        recent_distribution = (
            abc.groupby("recent_abc")
            ["recent_units"]
            .sum()
            .reset_index()
        )

        recent_distribution = recent_distribution.loc[
            recent_distribution["recent_units"] > 0
        ]

        if not recent_distribution.empty:

            fig = px.pie(
                recent_distribution,
                names="recent_abc",
                values="recent_units",
                hole=0.60,
                color="recent_abc",
                color_discrete_map=ABC_COLORS,
                title="Recent Demand Share by ABC Class"
            )

            fig.update_traces(
                textinfo="percent+label"
            )

            st.plotly_chart(
                style_chart(fig, 420),
                width="stretch"
            )

        else:

            st.info("No recent demand in this portfolio.")

    st.caption(
        "Class A covers approximately the first 80% "
        "of cumulative ordered units, Class B the next "
        "15%, and Class C the remainder. Products crossing "
        "a threshold remain in the preceding class. "
        "This is volume-based, not inventory-value ABC."
    )

    # ========================================================
    # ABC PRIORITY MIGRATION
    # ========================================================

    st.divider()

    st.subheader("ABC Priority Migration")

    migration = pd.crosstab(
        abc["historical_abc"],
        abc["recent_abc"]
    ).reindex(
        index=["A", "B", "C"],
        columns=["A", "B", "C", "Inactive"],
        fill_value=0
    )

    fig = px.imshow(
        migration,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
        title="Historical to Recent ABC Migration",
        labels={
            "x": "Recent ABC Class",
            "y": "Historical ABC Class",
            "color": "Products"
        }
    )

    st.plotly_chart(
        style_chart(fig, 400),
        width="stretch"
    )

    recent_leaders = (
        abc.loc[abc["recent_units"] > 0]
        .nlargest(top_n, "recent_units")
        .sort_values("recent_units")
    )

    if not recent_leaders.empty:

        fig = px.bar(
            recent_leaders,
            x="recent_units",
            y="product_label",
            orientation="h",
            color="recent_abc",
            color_discrete_map=ABC_COLORS,
            text="recent_units",
            title="Recent Product Demand Leaders",
            hover_data=[
                "historical_units",
                "historical_abc",
                "priority_migration"
            ],
            labels={
                "product_label": "Product",
                "recent_units": "Recent Ordered Units",
                "recent_abc": "Recent ABC Class"
            }
        )

        st.plotly_chart(
            style_chart(fig, 500),
            width="stretch"
        )

    # ========================================================
    # DEPARTMENT AND CATEGORY PERFORMANCE
    # ========================================================

    st.divider()

    st.subheader("Department and Category Performance")

    department_summary = summarize_products(
        filtered,
        ["department_name"]
    )

    category_summary = summarize_products(
        filtered,
        ["department_name", "category_label"]
    )

    category_summary["display_label"] = (
        category_summary["category_label"]
        + " | "
        + category_summary["department_name"]
    )

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            department_summary.sort_values(
                "ordered_units"
            ),
            x="ordered_units",
            y="department_name",
            orientation="h",
            color_discrete_sequence=[
                COLORS["primary"]
            ],
            title="Ordered Units by Department",
            hover_data=[
                "net_sales",
                "profit",
                "unique_products"
            ],
            labels={
                "department_name": "Department",
                "ordered_units": "Ordered Units"
            }
        )

        st.plotly_chart(
            style_chart(fig, 500),
            width="stretch"
        )

    with right:

        top_categories = (
            category_summary.nlargest(
                top_n, "ordered_units"
            )
            .sort_values("ordered_units")
        )

        fig = px.bar(
            top_categories,
            x="ordered_units",
            y="display_label",
            orientation="h",
            color="department_name",
            title="Top Categories by Ordered Units",
            labels={
                "display_label": "Category",
                "ordered_units": "Ordered Units",
                "department_name": "Department"
            }
        )

        st.plotly_chart(
            style_chart(fig, 500),
            width="stretch"
        )

    # ========================================================
    # PRODUCT PROFITABILITY AND DELIVERY RISK
    # ========================================================

    st.divider()

    st.subheader("Product Profitability and Delivery Risk")

    minimum_orders = st.number_input(
        "Minimum Orders per Product",
        min_value=1,
        max_value=10000,
        value=100,
        step=50,
        key="product_minimum_orders"
    )

    risk_products = product_summary.loc[
        product_summary["total_orders"] >= minimum_orders
    ].copy()

    if not risk_products.empty:

        fig = px.scatter(
            risk_products,
            x="profit_margin_pct",
            y="late_rate_pct",
            size="ordered_units",
            color="net_sales",
            hover_name="product_label",
            hover_data=[
                "total_orders",
                "late_orders",
                "profit"
            ],
            size_max=55,
            color_continuous_scale="Blues",
            title="Product Profitability vs. Delivery Risk",
            labels={
                "profit_margin_pct": "Profit Margin (%)",
                "late_rate_pct": "Late Delivery Rate (%)",
                "net_sales": "Recorded Net Sales"
            }
        )

        fig.update_xaxes(ticksuffix="%")
        fig.update_yaxes(ticksuffix="%")

        st.plotly_chart(
            style_chart(fig, 500),
            width="stretch"
        )

    else:

        st.info(
            "No products meet the minimum order threshold."
        )

    st.caption(
        "Product-level order counts are not additive "
        "because a single order may contain multiple "
        "products. Delivery risk is measured using "
        "distinct orders containing each product."
    )

    # ========================================================
    # STRUCTURAL DEMAND CHANGE
    # ========================================================

    st.divider()

    st.subheader("Structural Demand Change Analysis")

    trend = filtered.copy()

    trend["month"] = (
        trend["order_date"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    monthly = (
        trend.groupby("month")
        .agg(
            ordered_units=("order_item_quantity", "sum"),
            total_orders=("order_id", "nunique"),
            active_products=("product_card_id", "nunique")
        )
        .reset_index()
    )

    monthly["average_units_per_order"] = (
        monthly["ordered_units"]
        / monthly["total_orders"]
    )

    left, right = st.columns(2)

    with left:

        fig = px.line(
            monthly,
            x="month",
            y="average_units_per_order",
            markers=True,
            title="Average Ordered Units per Order",
            color_discrete_sequence=[
                COLORS["primary"]
            ],
            labels={
                "month": "Month",
                "average_units_per_order": "Units per Order"
            }
        )

        if (
            monthly["month"].min()
            <= recent_start
            <= monthly["month"].max()
        ):

            fig.add_vline(
                x=recent_start.timestamp() * 1000,
                line_dash="dash",
                line_color=COLORS["warning"]
            )

        st.plotly_chart(
            style_chart(fig, 400),
            width="stretch"
        )

    with right:

        fig = px.line(
            monthly,
            x="month",
            y="active_products",
            markers=True,
            title="Monthly Active Product Assortment",
            color_discrete_sequence=[
                COLORS["secondary"]
            ],
            labels={
                "month": "Month",
                "active_products": "Active Products"
            }
        )

        st.plotly_chart(
            style_chart(fig, 400),
            width="stretch"
        )

    st.info(
        "A major structural change is visible in the "
        "full dataset beginning in October 2017. "
        "Possible explanations include assortment changes "
        "or changes in data coverage. The actual cause "
        "has not been established."
    )

    # ========================================================
    # INVENTORY PLANNING RECOMMENDATIONS
    # ========================================================

    st.divider()

    st.subheader("Inventory Planning Recommendations")

    recommendations = {
        "A": "Frequent demand review and replenishment planning",
        "B": "Regular demand and replenishment review",
        "C": "Review replenishment frequency and demand variability",
        "Inactive": "Validate assortment status and data coverage"
    }

    abc["planning_recommendation"] = (
        abc["recent_abc"].map(recommendations)
    )

    for abc_class in ["A", "B", "C", "Inactive"]:

        group = abc.loc[
            abc["recent_abc"] == abc_class
        ]

        with st.container(border=True):

            st.markdown(
                f"**{abc_class} — "
                f"{len(group):,} Products**"
            )

            st.write(recommendations[abc_class])

            st.caption(
                f"Recorded recent ordered units: "
                f"{int(group['recent_units'].sum()):,}"
            )

    st.markdown(
        f"**Portfolio review:** {inactive_pct:.2f}% "
        "of historical products have no recorded "
        "demand during the recent period."
    )

    st.caption(
        "Inactive does not necessarily mean discontinued. "
        "Actual inventory balances, supplier lead times, "
        "holding costs and stockout records are unavailable. "
        "These recommendations are planning priorities, "
        "not calculated replenishment quantities."
    )

    # ========================================================
    # PRODUCT DRILLDOWN
    # ========================================================

    st.divider()

    st.subheader("Product-Level Demand Drilldown")

    selected_product = st.selectbox(
        "Select a Product",
        options=sorted(
            filtered["product_label"].unique()
        ),
        key="product_drilldown"
    )

    product_detail = filtered.loc[
        filtered["product_label"] == selected_product
    ].copy()

    product_detail["month"] = (
        product_detail["order_date"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    product_monthly = (
        product_detail.groupby("month")
        .agg(
            ordered_units=("order_item_quantity", "sum"),
            net_sales=("order_item_total", "sum"),
            profit=("order_profit_per_order", "sum")
        )
        .reset_index()
    )

    fig = px.line(
        product_monthly,
        x="month",
        y="ordered_units",
        markers=True,
        title=f"Monthly Recorded Demand — {selected_product}",
        color_discrete_sequence=[
            COLORS["success"]
        ],
        labels={
            "month": "Month",
            "ordered_units": "Ordered Units"
        }
    )

    st.plotly_chart(
        style_chart(fig, 420),
        width="stretch"
    )

    st.caption(
        "Only months with recorded selected-product "
        "orders are plotted."
    )

    # ========================================================
    # DETAILED REPORTS AND DOWNLOADS
    # ========================================================

    st.divider()

    st.subheader("Detailed Product Intelligence Reports")

    report_type = st.radio(
        "Select Report",
        options=[
            "Product Performance",
            "ABC Classification",
            "Department Performance",
            "Category Performance"
        ],
        horizontal=True,
        key="product_report_type"
    )

    reports = {
        "Product Performance": product_summary,
        "ABC Classification": abc.sort_values(
            "recent_units",
            ascending=False
        ),
        "Department Performance": department_summary,
        "Category Performance": category_summary
    }

    report = reports[report_type].copy()

    st.dataframe(
        report.round(2),
        width="stretch",
        hide_index=True
    )

    if report_type == "ABC Classification":

        report["historical_period"] = (
            "2015-01-01 to 2018-01-31"
        )

        report["recent_period"] = (
            "2017-10-01 to 2018-01-31"
        )

    else:

        report["analysis_start_date"] = start_date
        report["analysis_end_date"] = end_date

    st.download_button(
        label="Download Product Intelligence Report",
        data=report.to_csv(index=False).encode("utf-8"),
        file_name=(
            report_type.lower().replace(" ", "_")
            + ".csv"
        ),
        mime="text/csv"
    )
