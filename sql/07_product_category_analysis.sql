
-- ============================================================
-- SUPPLY CHAIN OPERATIONS CONTROL TOWER
-- Product and Category Performance Analysis
-- ============================================================

WITH product_metrics AS (

    SELECT
        product_card_id,
        product_name,
        category_id,
        category_name,
        department_name,

        COUNT(DISTINCT order_id) AS total_orders,

        COUNT(*) AS total_order_items,

        SUM(order_item_quantity) AS total_units,

        SUM(
            CASE WHEN is_canceled = 0
                THEN order_item_quantity
                ELSE 0
            END
        ) AS non_canceled_units,

        COUNT(DISTINCT CASE
            WHEN is_canceled = 1 THEN order_id
        END) AS canceled_orders,

        COUNT(DISTINCT CASE
            WHEN is_canceled = 0 THEN order_id
        END) AS non_canceled_orders,

        COUNT(DISTINCT CASE
            WHEN is_late_delivery = 1 THEN order_id
        END) AS late_orders,

        COUNT(DISTINCT CASE
            WHEN is_on_time_or_early = 1 THEN order_id
        END) AS on_time_orders,

        ROUND(AVG(order_item_quantity), 2)
            AS avg_quantity_per_line_item,

        SUM(CASE
            WHEN order_date < DATE '2017-10-01'
            THEN order_item_quantity
            ELSE 0
        END) AS units_before_oct_2017,

        SUM(CASE
            WHEN order_date >= DATE '2017-10-01'
            THEN order_item_quantity
            ELSE 0
        END) AS units_from_oct_2017

    FROM order_items

    GROUP BY
        product_card_id,
        product_name,
        category_id,
        category_name,
        department_name
),

performance_metrics AS (

    SELECT
        *,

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
            100.0 * total_units
            / NULLIF(SUM(total_units) OVER (), 0), 2
        ) AS global_unit_share_pct,

        ROUND(
            100.0 * total_units
            / NULLIF(
                SUM(total_units) OVER (
                    PARTITION BY category_id
                ), 0
            ), 2
        ) AS category_unit_share_pct,

        ROUND(
            units_before_oct_2017 / 33.0, 2
        ) AS avg_monthly_units_before,

        ROUND(
            units_from_oct_2017 / 4.0, 2
        ) AS avg_monthly_units_after

    FROM product_metrics
)

SELECT
    *,

    ROUND(
        100.0 * (
            avg_monthly_units_after
            - avg_monthly_units_before
        ) / NULLIF(avg_monthly_units_before, 0), 2
    ) AS monthly_demand_change_pct,

    DENSE_RANK() OVER (
        ORDER BY total_units DESC
    ) AS global_demand_rank,

    DENSE_RANK() OVER (
        PARTITION BY category_id
        ORDER BY total_units DESC
    ) AS category_demand_rank,

    DENSE_RANK() OVER (
        ORDER BY late_delivery_rate_pct DESC NULLS LAST
    ) AS delivery_risk_rank,

    DENSE_RANK() OVER (
        ORDER BY late_orders DESC
    ) AS late_order_impact_rank

FROM performance_metrics

ORDER BY global_demand_rank;
