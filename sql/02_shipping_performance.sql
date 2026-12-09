
-- Supply Chain Operations Control Tower
-- Shipping Mode Performance Analysis
-- Granularity: Unique order level

WITH shipping_summary AS (
    SELECT
        shipping_mode,

        COUNT(*) AS total_orders,

        SUM(is_canceled) AS canceled_orders,

        COUNT(*) FILTER (
            WHERE is_canceled = 0
        ) AS non_canceled_orders,

        SUM(is_late_delivery) AS late_orders,

        SUM(is_on_time_or_early) AS on_time_or_early_orders

    FROM orders
    GROUP BY shipping_mode
),

shipping_metrics AS (
    SELECT
        *,

        ROUND(
            100.0 * total_orders
            / NULLIF(SUM(total_orders) OVER (), 0), 2
        ) AS order_volume_share_pct,

        ROUND(
            100.0 * canceled_orders
            / NULLIF(total_orders, 0), 2
        ) AS cancellation_rate_pct,

        ROUND(
            100.0 * late_orders
            / NULLIF(non_canceled_orders, 0), 2
        ) AS late_delivery_rate_pct,

        ROUND(
            100.0 * on_time_or_early_orders
            / NULLIF(non_canceled_orders, 0), 2
        ) AS on_time_delivery_rate_pct,

        ROUND(
            100.0 * late_orders
            / NULLIF(SUM(late_orders) OVER (), 0), 2
        ) AS share_of_late_orders_pct

    FROM shipping_summary
)

SELECT
    *,

    DENSE_RANK() OVER (
        ORDER BY late_delivery_rate_pct DESC NULLS LAST
    ) AS delivery_risk_rank,

    DENSE_RANK() OVER (
        ORDER BY late_orders DESC NULLS LAST
    ) AS delay_impact_rank

FROM shipping_metrics

ORDER BY delivery_risk_rank;
