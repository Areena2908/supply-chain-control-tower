import streamlit as st

COLORS = {
    "background": "#0B1120",
    "surface": "#162033",
    "primary": "#38BDF8",
    "secondary": "#818CF8",
    "success": "#34D399",
    "warning": "#FBBF24",
    "danger": "#F87171",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
    "border": "#293548"
}

RISK_COLORS = {
    "Critical": "#EF4444",
    "High": "#F97316",
    "Medium": "#EAB308",
    "Low": "#22C55E"
}


def apply_custom_styles():
    css = """
    <style>

    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 2rem;
        max-width: 1600px;
    }

    [data-testid="stSidebar"] {
        background-color: #101827;
    }

    [data-testid="stMetric"] {
        background-color: #162033;
        border: 1px solid #293548;
        border-radius: 12px;
        padding: 16px;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.5rem;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] > div {
        white-space: normal;
        overflow-wrap: anywhere;
        text-overflow: clip;
    }

    [data-testid="stMetricLabel"] {
        white-space: normal;
    }

    [data-testid="stMetricLabel"] p {
        font-size: 0.85rem;
        line-height: 1.4;
        white-space: normal;
    }

    </style>
    """

    st.markdown(css, unsafe_allow_html=True)


def dashboard_header():
    with st.container(border=True):
        st.caption("SUPPLY CHAIN INTELLIGENCE")
        st.title("Supply Chain Operations Control Tower")
        st.caption(
            "Operational Analytics | "
            "Demand Forecasting | "
            "Predictive Risk Intelligence"
        )


def style_chart(fig, height=400):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Arial",
            color=COLORS["text"],
            size=12
        ),
        title=dict(
            font=dict(size=16),
            x=0.02,
            xanchor="left"
        ),
        margin=dict(
            l=30,
            r=30,
            t=80,
            b=40
        )
    )

    fig.update_xaxes(
        gridcolor="rgba(148,163,184,0.10)",
        zeroline=False,
        automargin=True
    )

    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.10)",
        zeroline=False,
        automargin=True
    )

    return fig
