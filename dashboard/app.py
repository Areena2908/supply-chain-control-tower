
# ============================================================
# SUPPLY CHAIN OPERATIONS CONTROL TOWER
# Main Streamlit Application
# ============================================================

import streamlit as st

from data_loader import (
    validate_dashboard_data,
    load_dataset_information,
    load_executive_kpis,
    load_predictive_risk_kpis
)

from styles import (
    apply_custom_styles,
    dashboard_header
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(

    page_title="Supply Chain Control Tower",

    page_icon="📦",

    layout="wide",

    initial_sidebar_state="expanded"
)

apply_custom_styles()


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.title("Control Tower")

    st.caption(
        "Supply Chain Analytics Platform"
    )

    st.divider()

    page = st.radio(

        "NAVIGATION",

        [

            "Executive Overview",

            "Logistics Performance",

            "Regional Analysis",

            "Product & Demand",

            "Financial Analysis",

            "Demand Forecasting",

            "Predictive Risk Intelligence"
        ]
    )

    st.divider()

    st.caption(
        "Historical Data: 2015–2018"
    )

    st.caption(
        "Independent Portfolio Project"
    )

    if st.button(
        "Refresh Dashboard Data"
    ):

        st.cache_data.clear()

        st.rerun()


# ============================================================
# DASHBOARD HEADER
# ============================================================

dashboard_header()


# ============================================================
# DATA READINESS CHECK
# ============================================================

readiness = validate_dashboard_data()

missing = readiness.loc[
    ~readiness["available"]
]

if not missing.empty:

    st.error(
        "Some required dashboard resources are missing."
    )

    st.dataframe(
        missing,
        hide_index=True
    )

    st.stop()


# ============================================================
# DATASET SUMMARY
# ============================================================

information = load_dataset_information().iloc[0]

st.caption(

    f"Historical coverage: "

    f"{information['start_date']:%b %d, %Y}"

    f" — "

    f"{information['end_date']:%b %d, %Y}"
)


# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================

if page == "Executive Overview":

    from views.executive import render_executive

    render_executive()

elif page == "Logistics Performance":

    from views.logistics import render_logistics

    render_logistics()

elif page == "Regional Analysis":

    from views.regional import render_regional

    render_regional()

elif page == "Product & Demand":

    from views.product_demand import render_product_demand

    render_product_demand()

elif page == "Financial Analysis":

    from views.financial import render_financial

    render_financial()

elif page == "Demand Forecasting":

    from views.demand_forecasting import render_demand_forecasting

    render_demand_forecasting()

elif page == "Predictive Risk Intelligence":

    from views.predictive_risk import render_predictive_risk

    render_predictive_risk()

else:

    st.header(page)

    st.info(
        "This analytics module will be implemented "
        "in the next dashboard development step."
    )


# ============================================================
# SYSTEM STATUS
# ============================================================

with st.expander(
    "Dashboard Data Readiness"
):

    st.success(

        f"{int(readiness['available'].sum())} "
        f"of {len(readiness)} required resources "
        "are available."
    )

    st.dataframe(

        readiness,

        width="stretch",

        hide_index=True
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(

    "Supply Chain Operations Control Tower | "

    "Historical portfolio demonstration | "

    "Not a live production monitoring system"
)
