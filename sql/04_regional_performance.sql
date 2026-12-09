
-- Supply Chain Operations Control Tower
-- Regional and Market Performance Analysis
-- Granularity: Unique order level

WITH order_geography AS (
    SELECT
        order_id,
        MIN(market) AS market,
        MIN(order_region) AS order_region,

        CASE
            WHEN COUNT(DISTINCT market) = 1
                AND COUNT(DISTINCT order_region) = 1
                AND COUNT(market) = COUNT(*)
                AND COUNT(order_region) = COUNT(*)
            THEN 1
            ELSE 0
        END AS valid_geography

    FROM order_items
    GROUP BY order_id
),

regional_summary AS (
    SELECT
        CASE
            WHEN g.valid_geography = 1 THEN g.market
            ELSE 'Unknown or inconsistent'
        END AS market,

        CASE
            WHEN g.valid_geography = 1 THEN g.order_region
            ELSE 'Unknown or inconsistent'
        END AS order_region,

        COUNT(*) AS total_orders,

        SUM(o.is_canceled) AS canceled_orders,

        COUNT(*) FILTER (
            WHERE o.is_canceled = 0
        ) AS non_canceled_orders,

        SUM(o.is_late_delivery) AS late_orders,

        SUM(o.is_on_time_or_early) AS on_time_orders,

        SUM(o.total_units) AS total_units

    FROM orders o

    LEFT JOIN order_geography g
        ON o.order_id = g.order_id

    GROUP BY 1, 2
),

regional_metrics AS (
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
            100.0 * on_time_orders
            / NULLIF(non_canceled_orders, 0), 2
        ) AS on_time_delivery_rate_pct,

        ROUND(
            100.0 * late_orders
            / NULLIF(SUM(late_orders) OVER (), 0), 2
        ) AS share_of_late_orders_pct

    FROM regional_summary
)

SELECT
    *,

    DENSE_RANK() OVER (
        ORDER BY late_delivery_rate_pct DESC NULLS LAST
    ) AS global_risk_rank,

    DENSE_RANK() OVER (
        ORDER BY late_orders DESC NULLS LAST
    ) AS global_impact_rank,

    DENSE_RANK() OVER (
        PARTITION BY market
        ORDER BY late_delivery_rate_pct DESC NULLS LAST
    ) AS risk_rank_within_market

FROM regional_metrics

ORDER BY global_impact_rank;
