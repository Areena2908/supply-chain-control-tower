-- ============================================================
-- SUPPLY CHAIN OPERATIONS CONTROL TOWER
-- Monthly Trends and Seasonality Analysis
-- ============================================================

WITH monthly_metrics AS (

    SELECT
        DATE_TRUNC('month', order_date)::DATE AS order_month,

        COUNT(*) AS total_orders,

        SUM(is_canceled) AS canceled_orders,

        COUNT(*) - SUM(is_canceled) AS non_canceled_orders,

        SUM(is_late_delivery) AS late_orders,

        SUM(is_on_time_or_early) AS on_time_or_early_orders,

        SUM(total_units) AS total_units,

        ROUND(
            100.0 * SUM(is_canceled) /
            NULLIF(COUNT(*), 0),
            2
        ) AS cancellation_rate_pct,

        ROUND(
            100.0 * SUM(is_late_delivery) /
            NULLIF(COUNT(*) - SUM(is_canceled), 0),
            2
        ) AS late_delivery_rate_pct,

        ROUND(
            100.0 * SUM(is_on_time_or_early) /
            NULLIF(COUNT(*) - SUM(is_canceled), 0),
            2
        ) AS on_time_delivery_rate_pct

    FROM orders

    GROUP BY 1

),

trend_analysis AS (

    SELECT
        *,

        LAG(total_orders) OVER (
            ORDER BY order_month
        ) AS previous_month_orders,

        LAG(total_orders, 12) OVER (
            ORDER BY order_month
        ) AS previous_year_orders,

        LAG(late_delivery_rate_pct) OVER (
            ORDER BY order_month
        ) AS previous_month_late_rate,

        ROUND(
            AVG(total_orders) OVER (
                ORDER BY order_month
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ),
            2
        ) AS rolling_3_month_avg_orders,

        ROUND(
            100.0 * SUM(late_orders) OVER (
                ORDER BY order_month
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) /
            NULLIF(
                SUM(non_canceled_orders) OVER (
                    ORDER BY order_month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ),
                0
            ),
            2
        ) AS rolling_3_month_late_rate_pct

    FROM monthly_metrics

)

SELECT

    order_month,

    YEAR(order_month) AS order_year,

    MONTH(order_month) AS month_number,

    MONTHNAME(order_month) AS month_name,

    total_orders,

    canceled_orders,

    non_canceled_orders,

    late_orders,

    on_time_or_early_orders,

    total_units,

    cancellation_rate_pct,

    late_delivery_rate_pct,

    on_time_delivery_rate_pct,

    previous_month_orders,

    ROUND(
        100.0 * (total_orders - previous_month_orders) /
        NULLIF(previous_month_orders, 0),
        2
    ) AS mom_order_growth_pct,

    ROUND(
        100.0 * (total_orders - previous_year_orders) /
        NULLIF(previous_year_orders, 0),
        2
    ) AS yoy_order_growth_pct,

    ROUND(
        late_delivery_rate_pct - previous_month_late_rate,
        2
    ) AS mom_late_rate_change_pp,

    rolling_3_month_avg_orders,

    rolling_3_month_late_rate_pct,

    DENSE_RANK() OVER (
        ORDER BY total_orders DESC
    ) AS demand_volume_rank,

    DENSE_RANK() OVER (
        ORDER BY late_delivery_rate_pct DESC
    ) AS delivery_risk_rank

FROM trend_analysis

ORDER BY order_month;