
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from styles import COLORS, style_chart


# ============================================================
# DATA CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "dashboard"


@st.cache_data(show_spinner=False)
def load_forecast_data(filename):
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing dashboard file: {path}")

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


def format_number(value, decimals=2):
    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}"


# ============================================================
# MAIN DASHBOARD
# ============================================================

def render_demand_forecasting():

    st.header("Demand Forecasting Intelligence")

    st.caption(
        "Demand planning | Time series forecasting | "
        "Machine learning | Model monitoring"
    )

    st.info(
        "Historical case study: January 2015 to January 2018. "
        "Planning forecasts represent February–March 2018 "
        "scenarios, not current demand."
    )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    try:
        history = load_forecast_data(
            "historical_daily_demand.csv"
        )

        metrics = load_forecast_data(
            "forecast_model_metrics.csv"
        )

        champions = load_forecast_data(
            "forecast_champion_models.csv"
        )

        predictions = load_forecast_data(
            "historical_forecast_predictions.csv"
        )

        future = load_forecast_data(
            "selected_demand_forecasts.csv"
        )

        recommended = load_forecast_data(
            "recommended_demand_forecast.csv"
        )

        monitoring = load_forecast_data(
            "forecast_monitoring.csv"
        )

        structural = load_forecast_data(
            "forecast_structural_performance.csv"
        )

        importance = load_forecast_data(
            "xgboost_feature_importance.csv"
        )

        improvement = load_forecast_data(
            "champion_baseline_improvement.csv"
        )

        backtest = load_forecast_data(
            "future_forecast_backtest_metrics.csv"
        )

        reload_checks = load_forecast_data(
            "forecast_model_reload_validation.csv"
        )

    except Exception as error:
        st.error(f"Unable to load forecasting data: {error}")
        return

    history["demand_date"] = pd.to_datetime(
        history["demand_date"]
    )

    predictions["demand_date"] = pd.to_datetime(
        predictions["demand_date"]
    )

    monitoring["demand_date"] = pd.to_datetime(
        monitoring["demand_date"]
    )

    future["forecast_date"] = pd.to_datetime(
        future["forecast_date"]
    )

    # --------------------------------------------------------
    # FORECAST STRATEGY FILTER
    # --------------------------------------------------------

    strategy = st.selectbox(
        "Forecasting strategy",
        ["Walk Forward", "Fixed Origin"],
        key="forecast_strategy"
    )

    champion_rows = champions[
        (champions["strategy"] == strategy)
        & (champions["role"] == "Champion")
    ]

    if champion_rows.empty:
        st.warning("No champion available for this strategy.")
        return

    champion = champion_rows.iloc[0]
    champion_model = champion["model"]

    # --------------------------------------------------------
    # EXECUTIVE KPI CARDS
    # --------------------------------------------------------

    st.subheader("Forecasting Executive KPIs")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Models Compared",
        metrics["model"].nunique()
    )

    c2.metric(
        "Historical Days",
        f"{len(history):,}"
    )

    c3.metric(
        "Historical Demand",
        f"{history['demand_units'].sum():,.0f} units"
    )

    c4.metric(
        "Model Evaluations",
        len(metrics)
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Champion Model",
        champion_model
    )

    c2.metric(
        "Validation WAPE",
        f"{format_number(champion['validation_wape_pct'])}%"
    )

    c3.metric(
        "Test WAPE",
        f"{format_number(champion['test_wape_pct'])}%"
    )

    c4.metric(
        "Test MAE",
        f"{format_number(champion['test_mae'])} units"
    )

    st.caption(
        "Champion selection is based on validation WAPE. "
        "Lower WAPE and MAE indicate better forecast accuracy."
    )

    st.divider()

    # --------------------------------------------------------
    # DASHBOARD TABS
    # --------------------------------------------------------

    (
        historical_tab,
        comparison_tab,
        prediction_tab,
        planning_tab,
        monitoring_tab,
        explainability_tab
    ) = st.tabs([
        "Historical Demand",
        "Model Comparison",
        "Actual vs Forecast",
        "Demand Planning",
        "Forecast Monitoring",
        "Model Explainability"
    ])

    # ========================================================
    # TAB 1: HISTORICAL DEMAND
    # ========================================================

    with historical_tab:

        st.subheader("Historical Demand Analysis")

        frequency = st.radio(
            "Demand aggregation",
            ["Daily", "Weekly", "Monthly"],
            horizontal=True,
            key="forecast_frequency"
        )

        date_range = st.date_input(
            "Historical date range",
            value=(
                history["demand_date"].min().date(),
                history["demand_date"].max().date()
            ),
            min_value=history["demand_date"].min().date(),
            max_value=history["demand_date"].max().date(),
            key="forecast_history_dates"
        )

        filtered = history.copy()

        if len(date_range) == 2:
            start, end = date_range

            filtered = filtered[
                filtered["demand_date"].between(
                    pd.Timestamp(start),
                    pd.Timestamp(end)
                )
            ].copy()

        if filtered.empty:
            st.warning("No observations in the selected period.")

        else:

            frequency_map = {
                "Daily": "D",
                "Weekly": "W-SUN",
                "Monthly": "MS"
            }

            trend = (
                filtered.set_index("demand_date")
                .resample(frequency_map[frequency])[
                    "demand_units"
                ]
                .sum(min_count=1)
                .reset_index()
            )

            fig = px.line(
                trend,
                x="demand_date",
                y="demand_units",
                title=f"{frequency} Demand Trend",
                labels={
                    "demand_date": "Date",
                    "demand_units": "Demand Units"
                }
            )

            fig.update_traces(
                line_color=COLORS["primary"]
            )

            fig.add_vline(
                x=pd.Timestamp("2017-10-01").timestamp() * 1000,
                line_dash="dash",
                line_color=COLORS["warning"]
            )

            show_chart(fig, 450)

            st.caption(
                "Dashed line: October 2017 structural "
                "demand transition. Boundary periods may "
                "contain partial weeks or months."
            )

            c1, c2 = st.columns(2)

            split_summary = (
                history.groupby(
                    "dataset_split",
                    as_index=False
                )
                .agg(
                    average_daily_demand=("demand_units", "mean"),
                    total_demand=("demand_units", "sum"),
                    observations=("demand_date", "count")
                )
            )

            with c1:

                fig = px.bar(
                    split_summary,
                    x="dataset_split",
                    y="average_daily_demand",
                    color="dataset_split",
                    title="Demand by Modeling Period",
                    text_auto=".1f",
                    category_orders={
                        "dataset_split": [
                            "Train", "Validation", "Test"
                        ]
                    }
                )

                fig.update_layout(showlegend=False)

                show_chart(fig)

            with c2:

                period_summary = (
                    history.groupby(
                        "structural_period",
                        as_index=False
                    )
                    .agg(
                        average_daily_demand=(
                            "demand_units", "mean"
                        )
                    )
                )

                fig = px.bar(
                    period_summary,
                    x="structural_period",
                    y="average_daily_demand",
                    title="Structural Demand Change",
                    text_auto=".1f",
                    color_discrete_sequence=[
                        COLORS["warning"]
                    ]
                )

                show_chart(fig)

            weekday_data = filtered.copy()

            weekday_data["weekday"] = (
                weekday_data["demand_date"]
                .dt.day_name()
            )

            weekday_summary = (
                weekday_data.groupby(
                    "weekday",
                    as_index=False
                )["demand_units"].mean()
            )

            fig = px.bar(
                weekday_summary,
                x="weekday",
                y="demand_units",
                title="Average Demand by Day of Week",
                category_orders={
                    "weekday": [
                        "Monday", "Tuesday", "Wednesday",
                        "Thursday", "Friday",
                        "Saturday", "Sunday"
                    ]
                },
                color_discrete_sequence=[
                    COLORS["secondary"]
                ]
            )

            show_chart(fig)

            st.subheader("Historical Demand Summary")

            st.dataframe(
                split_summary.round(2),
                width="stretch",
                hide_index=True
            )

            download_csv(
                filtered,
                "historical_demand_export.csv",
                "Download Historical Demand"
            )

    # ========================================================
    # TAB 2: MODEL COMPARISON
    # ========================================================

    with comparison_tab:

        st.subheader("Forecasting Model Leaderboard")

        evaluation_period = st.radio(
            "Evaluation dataset",
            ["Validation", "Test"],
            horizontal=True,
            key="forecast_evaluation_dataset"
        )

        selected_metric = st.selectbox(
            "Comparison metric",
            ["wape_pct", "mae", "rmse", "bias_pct"],
            format_func=lambda x: {
                "wape_pct": "WAPE (%)",
                "mae": "MAE (units)",
                "rmse": "RMSE (units)",
                "bias_pct": "Forecast Bias (%)"
            }[x]
        )

        leaderboard = metrics[
            (metrics["strategy"] == strategy)
            & (metrics["dataset"] == evaluation_period)
        ].copy()

        leaderboard["absolute_bias"] = (
            leaderboard["bias_pct"].abs()
        )

        sort_column = (
            "absolute_bias"
            if selected_metric == "bias_pct"
            else selected_metric
        )

        leaderboard = leaderboard.sort_values(sort_column)

        fig = px.bar(
            leaderboard,
            x=selected_metric,
            y="model",
            color="model_family",
            orientation="h",
            title=f"{evaluation_period} Model Comparison",
            text_auto=".2f"
        )

        fig.update_yaxes(autorange="reversed")

        show_chart(fig, 650)

        st.caption(
            "For bias, values closer to zero are preferred. "
            "Positive bias indicates overforecasting."
        )

        st.dataframe(
            leaderboard[[
                "model",
                "model_family",
                "observations",
                "wape_pct",
                "mae",
                "rmse",
                "bias_pct"
            ]].round(3),
            width="stretch",
            hide_index=True
        )

        st.subheader("Champion and Baseline Fallback")

        st.dataframe(
            champions[
                champions["strategy"] == strategy
            ].round(3),
            width="stretch",
            hide_index=True
        )

        st.subheader("Champion Improvement")

        comparison = improvement[
            improvement["strategy"] == strategy
        ].copy()

        for _, row in comparison.iterrows():

            reduction = row[
                "relative_error_reduction_pct"
            ]

            st.metric(
                f"{row['dataset']} Relative Error Reduction",
                f"{reduction:.2f}%"
            )

        st.dataframe(
            comparison.round(3),
            width="stretch",
            hide_index=True
        )

        download_csv(
            leaderboard,
            "forecast_model_leaderboard.csv",
            "Download Model Comparison"
        )

    # ========================================================
    # TAB 3: ACTUAL VS FORECAST
    # ========================================================

    with prediction_tab:

        st.subheader("Actual vs Predicted Demand")

        dataset = st.radio(
            "Prediction period",
            ["Validation", "Test"],
            horizontal=True,
            key="forecast_prediction_period"
        )

        available = predictions[
            (predictions["strategy"] == strategy)
            & (predictions["dataset"] == dataset)
        ].copy()

        available_models = sorted(
            available["model"].dropna().unique().tolist()
        )

        default_models = (
            [champion_model]
            if champion_model in available_models
            else available_models[:1]
        )

        selected_models = st.multiselect(
            "Select forecasting models",
            available_models,
            default=default_models,
            key=f"forecast_models_{strategy}_{dataset}"
        )

        selected_predictions = available[
            available["model"].isin(selected_models)
        ].sort_values("demand_date")

        if selected_predictions.empty:

            st.warning("Select at least one forecasting model.")

        else:

            actual = (
                selected_predictions[[
                    "demand_date",
                    "actual_demand"
                ]]
                .drop_duplicates("demand_date")
                .sort_values("demand_date")
            )

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=actual["demand_date"],
                y=actual["actual_demand"],
                name="Actual Demand",
                mode="lines",
                line=dict(
                    color=COLORS["success"],
                    width=3
                )
            ))

            for model in selected_models:

                model_data = selected_predictions[
                    selected_predictions["model"] == model
                ]

                fig.add_trace(go.Scatter(
                    x=model_data["demand_date"],
                    y=model_data["predicted_demand"],
                    name=model,
                    mode="lines",
                    line=dict(width=2)
                ))

            fig.update_layout(
                title="Actual vs Forecasted Demand",
                yaxis_title="Demand Units",
                xaxis_title="Date",
                hovermode="x unified"
            )

            show_chart(fig, 480)

            fig = px.line(
                selected_predictions,
                x="demand_date",
                y="forecast_error",
                color="model",
                title="Forecast Error Over Time"
            )

            fig.add_hline(
                y=0,
                line_dash="dash",
                line_color=COLORS["muted"]
            )

            show_chart(fig)

            download_csv(
                selected_predictions,
                "historical_forecast_comparison.csv",
                "Download Forecast Predictions"
            )

    # ========================================================
    # TAB 4: FUTURE DEMAND PLANNING
    # ========================================================

    with planning_tab:

        st.subheader("Demand Planning and Forecast Horizons")

        horizon = st.radio(
            "Planning horizon",
            [7, 14, 30],
            format_func=lambda x: f"{x} Days",
            horizontal=True,
            key="future_planning_horizon"
        )

        horizon_values = pd.to_numeric(
            recommended["horizon_days"],
            errors="coerce"
        )

        recommendation = recommended[
            horizon_values == horizon
        ]

        # Supports numeric or descriptive horizon labels.
        future_horizons = pd.to_numeric(
            future["planning_horizon"]
            .astype(str)
            .str.extract(r"(\d+)", expand=False),
            errors="coerce"
        )

        plan = future[
            future_horizons == horizon
        ].sort_values("forecast_date").copy()

        if recommendation.empty or plan.empty:

            st.warning(
                "No recommended forecast for this horizon."
            )

        else:

            rec = recommendation.iloc[0]

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Forecast Demand",
                f"{rec['forecast_total_units']:,.0f} units"
            )

            c2.metric(
                "Average Daily Demand",
                f"{rec['average_daily_units']:,.1f}"
            )

            c3.metric(
                "Backtest WAPE",
                f"{rec['backtest_wape_pct']:.2f}%"
            )

            c4.metric(
                "Planning Horizon",
                f"{horizon} days"
            )

            st.write(
                f"**Recommended model:** {rec['model']}"
            )

            st.write(
                f"**Training history:** "
                f"{rec['training_history']}"
            )

            st.write(
                f"**Forecast period:** "
                f"{rec['forecast_start']} to "
                f"{rec['forecast_end']}"
            )

            st.caption(
                f"Deployment status: "
                f"{rec['deployment_status']}"
            )

            fig = go.Figure()

            recent_history = history.sort_values(
                "demand_date"
            ).tail(30)

            fig.add_trace(go.Scatter(
                x=recent_history["demand_date"],
                y=recent_history["demand_units"],
                name="Recent Actual Demand",
                mode="lines",
                line=dict(
                    color=COLORS["success"],
                    width=2
                )
            ))

            # Draw prediction intervals only when available.
            for level, fill_color in [
                (95, "rgba(56,189,248,0.10)"),
                (80, "rgba(56,189,248,0.22)")
            ]:

                lower = f"lower_{level}"
                upper = f"upper_{level}"

                interval = plan.dropna(
                    subset=[lower, upper]
                )

                if not interval.empty:

                    fig.add_trace(go.Scatter(
                        x=interval["forecast_date"],
                        y=interval[upper],
                        mode="lines",
                        line=dict(width=0),
                        showlegend=False,
                        hoverinfo="skip"
                    ))

                    fig.add_trace(go.Scatter(
                        x=interval["forecast_date"],
                        y=interval[lower],
                        mode="lines",
                        line=dict(width=0),
                        fill="tonexty",
                        fillcolor=fill_color,
                        name=f"{level}% Prediction Interval"
                    ))

            fig.add_trace(go.Scatter(
                x=plan["forecast_date"],
                y=plan["predicted_demand"],
                name="Recommended Forecast",
                mode="lines+markers",
                line=dict(
                    color=COLORS["primary"],
                    width=3
                )
            ))

            fig.update_layout(
                title=f"{horizon}-Day Demand Forecast",
                yaxis_title="Demand Units",
                hovermode="x unified"
            )

            show_chart(fig, 480)

            st.caption(
                "Prediction intervals are model-based "
                "uncertainty estimates, not guaranteed "
                "minimum or maximum demand."
            )

            fig = px.line(
                plan,
                x="forecast_date",
                y="cumulative_predicted_demand",
                title="Cumulative Planning Demand",
                markers=True
            )

            show_chart(fig)

            st.subheader("Planning Model Backtest")

            horizon_backtest = backtest[
                backtest["horizon_days"] == horizon
            ].copy()

            fig = px.bar(
                horizon_backtest.sort_values("wape_pct"),
                x="wape_pct",
                y="model",
                orientation="h",
                color="model_family",
                text_auto=".2f",
                title="Recent-Regime Backtest Performance"
            )

            fig.update_yaxes(autorange="reversed")

            show_chart(fig)

            st.dataframe(
                horizon_backtest.round(3),
                width="stretch",
                hide_index=True
            )

            st.subheader("Daily Demand Planning Schedule")

            st.dataframe(
                plan[[
                    "forecast_date",
                    "predicted_demand",
                    "lower_80",
                    "upper_80",
                    "lower_95",
                    "upper_95",
                    "cumulative_predicted_demand"
                ]].round(2),
                width="stretch",
                hide_index=True
            )

            st.subheader("Demand Planning Recommendations")

            st.success(
                f"Use approximately "
                f"{rec['forecast_total_units']:,.0f} "
                f"ordered units as the model-based demand "
                f"estimate for this {horizon}-day scenario."
            )

            st.write(
                "Review recent demand before committing "
                "procurement or warehouse capacity. "
                "Update forecasts as new observations arrive."
            )

            st.warning(
                "Different horizons may select different "
                "models. Their cumulative forecasts may "
                "therefore not be directly additive. "
                "Recent-regime backtests have limited history "
                "and overlapping evaluation windows."
            )

            download_csv(
                plan,
                f"demand_plan_{horizon}_days.csv",
                "Download Demand Planning Forecast"
            )

    # ========================================================
    # TAB 5: FORECAST MONITORING
    # ========================================================

    with monitoring_tab:

        st.subheader("Forecast Performance Monitoring")

        monitor = monitoring[
            monitoring["strategy"] == strategy
        ].sort_values("demand_date").copy()

        if monitor.empty:

            st.warning("No monitoring records available.")

        else:

            latest = monitor.iloc[-1]

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "7-Day Rolling WAPE",
                f"{format_number(latest['rolling_wape_7'])}%"
            )

            c2.metric(
                "28-Day Rolling WAPE",
                f"{format_number(latest['rolling_wape_28'])}%"
            )

            c3.metric(
                "28-Day Rolling Bias",
                f"{format_number(latest['rolling_bias_28'])}%"
            )

            c4.metric(
                "Monitoring Status",
                str(latest["monitoring_status"])
            )

            st.caption(
                f"Last historical monitoring date: "
                f"{latest['demand_date'].date()}"
            )

            fig = go.Figure()

            for column, label, color in [
                (
                    "rolling_wape_7",
                    "7-Day WAPE",
                    COLORS["primary"]
                ),
                (
                    "rolling_wape_28",
                    "28-Day WAPE",
                    COLORS["warning"]
                )
            ]:

                fig.add_trace(go.Scatter(
                    x=monitor["demand_date"],
                    y=monitor[column],
                    name=label,
                    mode="lines",
                    line=dict(color=color)
                ))

            fig.update_layout(
                title="Rolling Forecast Accuracy",
                yaxis_title="WAPE (%)"
            )

            show_chart(fig)

            fig = go.Figure()

            for column, label in [
                ("rolling_bias_7", "7-Day Bias"),
                ("rolling_bias_28", "28-Day Bias")
            ]:

                fig.add_trace(go.Scatter(
                    x=monitor["demand_date"],
                    y=monitor[column],
                    name=label,
                    mode="lines"
                ))

            fig.add_hline(
                y=0,
                line_dash="dash"
            )

            fig.update_layout(
                title="Rolling Forecast Bias",
                yaxis_title="Bias (%)"
            )

            show_chart(fig)

            status_summary = (
                monitor.groupby(
                    "monitoring_status",
                    dropna=False
                )
                .size()
                .reset_index(name="observations")
            )

            fig = px.pie(
                status_summary,
                names="monitoring_status",
                values="observations",
                hole=0.6,
                title="Forecast Monitoring Status"
            )

            show_chart(fig)

            st.subheader("Structural Change Performance")

            structural_data = structural[
                (structural["strategy"] == strategy)
                & (structural["model"] == champion_model)
            ].copy()

            fig = px.bar(
                structural_data,
                x="structural_period",
                y="wape_pct",
                color="structural_period",
                text_auto=".2f",
                title="Champion Accuracy Across Demand Regimes"
            )

            fig.update_layout(showlegend=False)

            show_chart(fig)

            st.dataframe(
                structural_data.round(3),
                width="stretch",
                hide_index=True
            )

            st.warning(
                "The October 2017 structural change caused "
                "substantial forecast degradation. "
                "Monitor demand shifts and reassess model "
                "assumptions when historical patterns change."
            )

            download_csv(
                monitor,
                "forecast_monitoring_export.csv",
                "Download Monitoring Report"
            )

    # ========================================================
    # TAB 6: MODEL EXPLAINABILITY
    # ========================================================

    with explainability_tab:

        st.subheader("XGBoost Forecast Feature Importance")

        top_n = st.slider(
            "Number of features",
            min_value=5,
            max_value=30,
            value=15,
            key="forecast_feature_count"
        )

        feature_data = (
            importance[
                importance["strategy"] == strategy
            ]
            .sort_values("importance", ascending=False)
            .head(top_n)
        )

        fig = px.bar(
            feature_data,
            x="importance",
            y="feature",
            orientation="h",
            title="Most Important Forecasting Features",
            color_discrete_sequence=[
                COLORS["primary"]
            ]
        )

        fig.update_yaxes(autorange="reversed")

        show_chart(fig, 550)

        st.caption(
            "Feature importance describes the fitted XGBoost "
            "model. It does not establish causal relationships "
            "and does not explain the ARIMA or SES champion."
        )

        st.dataframe(
            feature_data,
            width="stretch",
            hide_index=True
        )

        st.subheader("Model Governance and Reload Validation")

        st.dataframe(
            reload_checks,
            width="stretch",
            hide_index=True
        )

        st.subheader("Forecasting Methodology")

        st.markdown("""
        - **Target:** Daily non-canceled ordered units.
        - **Training:** January 2015 – June 2017.
        - **Validation:** July – September 2017.
        - **Test:** October 2017 – January 2018.
        - **Selection metric:** Validation WAPE.
        - **Fixed origin:** Multi-step forecasts without
          subsequent actual observations.
        - **Walk forward:** Forecasts updated using newly
          available historical observations.
        - **Model families:** Baseline, statistical and XGBoost.
        - **Leakage prevention:** Lag and rolling features
          use prior observations.
        """)

        st.subheader("Business Limitations")

        st.markdown("""
        - Ordered units are a demand proxy, not verified
          fulfilled demand or unconstrained market demand.
        - Historical structural changes limit generalization.
        - The test period is a retrospective stress test.
        - Inventory balances, supplier lead times and
          replenishment costs are unavailable.
        - Forecasts cannot independently determine purchase
          quantities, reorder points or safety stock.
        """)

        download_csv(
            feature_data,
            "forecast_feature_importance.csv",
            "Download Feature Importance"
        )

    st.divider()

    st.caption(
        "Supply Chain Operations Control Tower | "
        "Demand Forecasting and Planning Intelligence"
    )
