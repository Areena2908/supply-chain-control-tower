
-- Supply Chain Operations Control Tower
-- Executive KPI Analysis
-- Granularity: Unique order level

WITH order_summary AS (
    SELECT
        COUNT(*) AS total_orders,

        SUM(total_order_items) AS total_order_items,

        SUM(total_units) AS total_units,

        SUM(is_canceled) AS canceled_orders,

        COUNT(*) FILTER (
            WHERE is_canceled = 0
        ) AS non_canceled_orders,

        SUM(is_late_delivery) AS late_orders,

        SUM(is_on_time_or_early) AS on_time_or_early_orders

    FROM orders
)

SELECT
    total_orders,
    total_order_items,
    total_units,
    canceled_orders,
    non_canceled_orders,
    late_orders,
    on_time_or_early_orders,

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
        1.0 * total_units
        / NULLIF(total_orders, 0), 2
    ) AS average_units_per_order

FROM order_summary;
