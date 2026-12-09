
-- Supply Chain Operations Control Tower
-- Order Quantity and Structural Break Analysis

WITH monthly_orders AS (

    SELECT
        DATE_TRUNC('month', order_date)::DATE AS order_month,

        COUNT(*) AS total_orders,

        SUM(total_units) AS total_units,

        SUM(total_order_items) AS total_order_items,

        ROUND(AVG(total_units), 2)
            AS avg_units_per_order,

        ROUND(AVG(total_order_items), 2)
            AS avg_items_per_order,

        MIN(total_units) AS min_units_per_order,

        MAX(total_units) AS max_units_per_order,

        COUNT(*) FILTER (
            WHERE total_units = 1
        ) AS single_unit_orders,

        COUNT(*) FILTER (
            WHERE total_units > 1
        ) AS multi_unit_orders,

        ROUND(
            100.0 * COUNT(*) FILTER (
                WHERE total_units = 1
            ) / NULLIF(COUNT(*), 0), 2
        ) AS single_unit_order_pct,

        ROUND(
            100.0 * SUM(is_late_delivery)
            / NULLIF(
                COUNT(*) FILTER (
                    WHERE is_canceled = 0
                ), 0
            ), 2
        ) AS late_delivery_rate_pct

    FROM orders

    GROUP BY 1
),

monthly_products AS (

    SELECT
        DATE_TRUNC('month', order_date)::DATE AS order_month,

        COUNT(DISTINCT product_card_id)
            AS unique_products,

        COUNT(DISTINCT category_id)
            AS unique_categories,

        COUNT(DISTINCT department_id)
            AS unique_departments

    FROM order_items

    GROUP BY 1
),

combined_metrics AS (

    SELECT
        o.*,

        p.unique_products,
        p.unique_categories,
        p.unique_departments,

        LAG(o.total_units) OVER (
            ORDER BY o.order_month
        ) AS previous_month_units,

        LAG(o.avg_units_per_order) OVER (
            ORDER BY o.order_month
        ) AS previous_avg_units

    FROM monthly_orders o

    LEFT JOIN monthly_products p
        ON o.order_month = p.order_month
)

SELECT
    *,

    ROUND(
        100.0 * (total_units - previous_month_units)
        / NULLIF(previous_month_units, 0), 2
    ) AS mom_unit_growth_pct,

    ROUND(
        100.0 * (avg_units_per_order - previous_avg_units)
        / NULLIF(previous_avg_units, 0), 2
    ) AS avg_order_size_change_pct,

    ROUND(
        CORR(total_orders, late_delivery_rate_pct)
        OVER (), 4
    ) AS overall_volume_delay_correlation,

    CASE
        WHEN order_month < DATE '2017-10-01'
            THEN 'Before structural break'
        ELSE 'Potential structural break period'
    END AS analysis_period

FROM combined_metrics

ORDER BY order_month;
