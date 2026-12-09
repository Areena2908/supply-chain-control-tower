
-- ============================================================
-- SUPPLY CHAIN OPERATIONS CONTROL TOWER
-- Category and Department Performance Analysis
-- ============================================================

WITH product_demand AS (

    SELECT
        product_card_id,
        category_id,
        category_name,
        department_name,

        SUM(order_item_quantity) AS historical_units,

        SUM(
            CASE
                WHEN order_date >= DATE '2017-10-01'
                THEN order_item_quantity
                ELSE 0
            END
        ) AS recent_units

    FROM order_items

    WHERE is_canceled = 0

    GROUP BY
        product_card_id,
        category_id,
        category_name,
        department_name
),

product_distribution AS (

    SELECT
        *,

        SUM(recent_units) OVER ()
            AS total_recent_units,

        SUM(recent_units) OVER (
            ORDER BY recent_units DESC, product_card_id
            ROWS BETWEEN UNBOUNDED PRECEDING
            AND CURRENT ROW
        ) AS cumulative_recent_units

    FROM product_demand
),

product_abc AS (

    SELECT
        *,

        CASE
            WHEN recent_units = 0 THEN 'Inactive'

            WHEN 100.0 *
                (cumulative_recent_units - recent_units)
                / NULLIF(total_recent_units, 0) < 80
                THEN 'A'

            WHEN 100.0 *
                (cumulative_recent_units - recent_units)
                / NULLIF(total_recent_units, 0) < 95
                THEN 'B'

            ELSE 'C'

        END AS recent_abc_class

    FROM product_distribution
),

abc_summary AS (

    SELECT

        CASE
            WHEN GROUPING(category_id) = 1
                THEN 'Department'
            ELSE 'Category'
        END AS analysis_level,

        department_name,
        category_id,
        category_name,

        COUNT(DISTINCT product_card_id)
            AS non_canceled_product_count,

        COUNT(DISTINCT CASE
            WHEN recent_abc_class = 'A'
            THEN product_card_id
        END) AS class_a_products,

        COUNT(DISTINCT CASE
            WHEN recent_abc_class = 'B'
            THEN product_card_id
        END) AS class_b_products,

        COUNT(DISTINCT CASE
            WHEN recent_abc_class = 'C'
            THEN product_card_id
        END) AS class_c_products,

        COUNT(DISTINCT CASE
            WHEN recent_abc_class = 'Inactive'
            THEN product_card_id
        END) AS inactive_products

    FROM product_abc

    GROUP BY GROUPING SETS (
        (department_name),
        (department_name, category_id, category_name)
    )
),

performance_summary AS (

    SELECT

        CASE
            WHEN GROUPING(category_id) = 1
                THEN 'Department'
            ELSE 'Category'
        END AS analysis_level,

        department_name,
        category_id,
        category_name,

        COUNT(DISTINCT product_card_id)
            AS total_products,

        COUNT(DISTINCT order_id)
            AS total_orders,

        COUNT(*) AS total_order_items,

        SUM(order_item_quantity)
            AS total_units,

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
        END) AS on_time_or_early_orders,

        SUM(CASE
            WHEN is_canceled = 0
            THEN order_item_quantity
            ELSE 0
        END) AS non_canceled_units,

        SUM(CASE
            WHEN is_canceled = 0
                AND order_date < DATE '2017-10-01'
            THEN order_item_quantity
            ELSE 0
        END) AS units_before_oct_2017,

        SUM(CASE
            WHEN is_canceled = 0
                AND order_date >= DATE '2017-10-01'
            THEN order_item_quantity
            ELSE 0
        END) AS units_from_oct_2017

    FROM order_items

    GROUP BY GROUPING SETS (
        (department_name),
        (department_name, category_id, category_name)
    )
),

performance_metrics AS (

    SELECT
        p.*,

        COALESCE(a.non_canceled_product_count, 0)
            AS non_canceled_product_count,

        COALESCE(a.class_a_products, 0)
            AS class_a_products,

        COALESCE(a.class_b_products, 0)
            AS class_b_products,

        COALESCE(a.class_c_products, 0)
            AS class_c_products,

        COALESCE(a.inactive_products, 0)
            AS inactive_products,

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
            100.0 * non_canceled_units
            / NULLIF(
                SUM(non_canceled_units) OVER (
                    PARTITION BY p.analysis_level
                ), 0
            ), 2
        ) AS historical_demand_share_pct,

        ROUND(
            100.0 * units_from_oct_2017
            / NULLIF(
                SUM(units_from_oct_2017) OVER (
                    PARTITION BY p.analysis_level
                ), 0
            ), 2
        ) AS recent_demand_share_pct,

        ROUND(
            units_before_oct_2017 / 33.0, 2
        ) AS avg_monthly_units_before,

        ROUND(
            units_from_oct_2017 / 4.0, 2
        ) AS avg_monthly_units_after,

        ROUND(
            100.0 * (
                (units_from_oct_2017 / 4.0)
                - (units_before_oct_2017 / 33.0)
            ) / NULLIF(
                units_before_oct_2017 / 33.0, 0
            ), 2
        ) AS monthly_demand_change_pct

    FROM performance_summary p

    LEFT JOIN abc_summary a
        ON p.analysis_level = a.analysis_level
        AND p.department_name
            IS NOT DISTINCT FROM a.department_name
        AND p.category_id
            IS NOT DISTINCT FROM a.category_id
        AND p.category_name
            IS NOT DISTINCT FROM a.category_name
)

SELECT
    analysis_level,
    department_name,
    category_id,

    COALESCE(category_name, 'All Categories')
        AS category_name,

    total_products,
    non_canceled_product_count,
    total_orders,
    total_order_items,
    total_units,
    non_canceled_units,
    canceled_orders,
    non_canceled_orders,
    late_orders,
    on_time_or_early_orders,

    cancellation_rate_pct,
    late_delivery_rate_pct,
    on_time_delivery_rate_pct,

    historical_demand_share_pct,
    recent_demand_share_pct,

    units_before_oct_2017,
    units_from_oct_2017,

    avg_monthly_units_before,
    avg_monthly_units_after,
    monthly_demand_change_pct,

    class_a_products,
    class_b_products,
    class_c_products,
    inactive_products,

    DENSE_RANK() OVER (
        PARTITION BY analysis_level
        ORDER BY non_canceled_units DESC
    ) AS historical_demand_rank,

    DENSE_RANK() OVER (
        PARTITION BY analysis_level
        ORDER BY units_from_oct_2017 DESC
    ) AS recent_demand_rank,

    DENSE_RANK() OVER (
        PARTITION BY analysis_level
        ORDER BY late_orders DESC
    ) AS late_order_impact_rank,

    DENSE_RANK() OVER (
        PARTITION BY analysis_level
        ORDER BY late_delivery_rate_pct DESC NULLS LAST
    ) AS delivery_risk_rank,

    CASE
        WHEN non_canceled_units = 0
            THEN 'No non-canceled demand'

        WHEN units_from_oct_2017 = 0
            THEN 'Review assortment and data coverage'

        WHEN units_before_oct_2017 = 0
            THEN 'Newly observed demand - monitor closely'

        WHEN class_a_products > 0
            THEN 'High priority demand monitoring'

        WHEN monthly_demand_change_pct <= -50
            THEN 'Investigate demand decline'

        ELSE 'Routine performance monitoring'

    END AS planning_recommendation

FROM performance_metrics

ORDER BY
    CASE
        WHEN analysis_level = 'Department' THEN 1
        ELSE 2
    END,
    non_canceled_units DESC;
