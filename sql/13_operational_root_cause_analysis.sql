
-- ============================================================
-- SUPPLY CHAIN OPERATIONS CONTROL TOWER
-- Operational Root Cause Exploration
-- ============================================================

WITH order_attributes AS (

    SELECT
        order_id,

        CASE
            WHEN COUNT(DISTINCT market) = 1
                AND COUNT(market) = COUNT(*)
            THEN MIN(market)
            ELSE 'Unknown or inconsistent'
        END AS market,

        CASE
            WHEN COUNT(DISTINCT order_region) = 1
                AND COUNT(order_region) = COUNT(*)
            THEN MIN(order_region)
            ELSE 'Unknown or inconsistent'
        END AS order_region,

        CASE
            WHEN COUNT(DISTINCT customer_segment) = 1
                AND COUNT(customer_segment) = COUNT(*)
            THEN MIN(customer_segment)
            ELSE 'Unknown or inconsistent'
        END AS customer_segment,

        CASE
            WHEN COUNT(DISTINCT days_for_shipment_scheduled) = 1
                AND COUNT(days_for_shipment_scheduled) = COUNT(*)
            THEN MIN(days_for_shipment_scheduled)
        END AS scheduled_shipping_days,

        CASE
            WHEN COUNT(DISTINCT days_for_shipping_real) = 1
                AND COUNT(days_for_shipping_real) = COUNT(*)
            THEN MIN(days_for_shipping_real)
        END AS actual_shipping_days,

        CASE
            WHEN COUNT(DISTINCT shipping_delay_days) = 1
                AND COUNT(shipping_delay_days) = COUNT(*)
            THEN MIN(shipping_delay_days)
        END AS shipping_delay_days,

        COUNT(DISTINCT product_card_id)
            AS distinct_products,

        COUNT(DISTINCT category_id)
            AS distinct_categories,

        SUM(order_item_total)
            AS order_net_sales,

        SUM(order_profit_per_order)
            AS order_recorded_profit

    FROM order_items

    GROUP BY order_id
),

order_base AS (

    SELECT
        o.order_id,
        o.order_date,
        o.shipping_mode,
        o.is_late_delivery,
        o.is_on_time_or_early,
        o.total_order_items,
        o.total_units,

        a.market,
        a.order_region,
        a.customer_segment,
        a.scheduled_shipping_days,
        a.actual_shipping_days,
        a.shipping_delay_days,
        a.distinct_products,
        a.distinct_categories,
        a.order_net_sales,
        a.order_recorded_profit,

        DAYNAME(o.order_date)
            AS order_weekday,

        MONTHNAME(o.order_date)
            AS order_month_name,

        CASE
            WHEN DAYOFWEEK(o.order_date) IN (0, 6)
                THEN 'Weekend'
            ELSE 'Weekday'
        END AS weekday_type,

        CASE
            WHEN o.total_units = 1
                THEN '01. Single Unit'
            WHEN o.total_units <= 3
                THEN '02. 2-3 Units'
            WHEN o.total_units <= 5
                THEN '03. 4-5 Units'
            WHEN o.total_units <= 10
                THEN '04. 6-10 Units'
            ELSE '05. Above 10 Units'
        END AS order_size_band,

        CASE
            WHEN o.total_order_items = 1
                THEN '01. Single Item'
            WHEN o.total_order_items <= 3
                THEN '02. 2-3 Items'
            WHEN o.total_order_items <= 5
                THEN '03. 4-5 Items'
            ELSE '04. Above 5 Items'
        END AS order_complexity_band,

        CASE
            WHEN a.distinct_categories = 1
                THEN 'Single Category'
            WHEN a.distinct_categories > 1
                THEN 'Multiple Categories'
            ELSE 'Unknown'
        END AS category_complexity,

        CASE
            WHEN o.order_date < DATE '2017-10-01'
                THEN '01. Before October 2017'
            WHEN o.order_date < DATE '2017-11-01'
                THEN '02. October 2017 Transition'
            ELSE '03. November 2017 Onward'
        END AS structural_period

    FROM orders o

    LEFT JOIN order_attributes a
        ON o.order_id = a.order_id

    WHERE o.is_canceled = 0
),

baseline AS (

    SELECT
        COUNT(*) AS baseline_orders,

        SUM(is_late_delivery)
            AS baseline_late_orders,

        100.0 * SUM(is_late_delivery)
            / NULLIF(COUNT(*), 0)
            AS baseline_late_rate_pct

    FROM order_base
),

operational_segments AS (

    SELECT
        'Overall' AS analysis_dimension,
        'All Non-Canceled Orders' AS segment_name,
        *
    FROM order_base

    UNION ALL

    SELECT
        'Shipping Mode',
        shipping_mode,
        *
    FROM order_base

    UNION ALL

    SELECT
        'Scheduled Shipping Days',
        COALESCE(
            CAST(scheduled_shipping_days AS VARCHAR),
            'Unknown or inconsistent'
        ),
        *
    FROM order_base

    UNION ALL

    SELECT
        'Market',
        market,
        *
    FROM order_base

    UNION ALL

    SELECT
        'Region',
        CONCAT(market, ' | ', order_region),
        *
    FROM order_base

    UNION ALL

    SELECT
        'Customer Segment',
        customer_segment,
        *
    FROM order_base

    UNION ALL

    SELECT
        'Order Size',
        order_size_band,
        *
    FROM order_base

    UNION ALL

    SELECT
        'Order Complexity',
        order_complexity_band,
        *
    FROM order_base

    UNION ALL

    SELECT
        'Category Complexity',
        category_complexity,
        *
    FROM order_base

    UNION ALL

    SELECT
        'Order Weekday',
        order_weekday,
        *
    FROM order_base

    UNION ALL

    SELECT
        'Weekday vs Weekend',
        weekday_type,
        *
    FROM order_base

    UNION ALL

    SELECT
        'Order Month',
        order_month_name,
        *
    FROM order_base

    UNION ALL

    SELECT
        'Structural Period',
        structural_period,
        *
    FROM order_base

    UNION ALL

    SELECT
        'Shipping Mode x Region',
        CONCAT(
            shipping_mode,
            ' | ',
            market,
            ' | ',
            order_region
        ),
        *
    FROM order_base

    UNION ALL

    SELECT
        'Shipping Mode x Order Size',
        CONCAT(shipping_mode, ' | ', order_size_band),
        *
    FROM order_base

    UNION ALL

    SELECT
        'Shipping Mode x Structural Period',
        CONCAT(shipping_mode, ' | ', structural_period),
        *
    FROM order_base

    UNION ALL

    SELECT
        'Shipping Mode x Scheduled Days',
        CONCAT(
            shipping_mode,
            ' | ',
            COALESCE(
                CAST(scheduled_shipping_days AS VARCHAR),
                'Unknown'
            )
        ),
        *
    FROM order_base
),

segment_summary AS (

    SELECT
        analysis_dimension,
        segment_name,

        COUNT(*) AS total_orders,

        SUM(is_late_delivery)
            AS late_orders,

        SUM(is_on_time_or_early)
            AS on_time_or_early_orders,

        SUM(total_units)
            AS total_units,

        AVG(total_units)
            AS avg_units_per_order,

        AVG(total_order_items)
            AS avg_items_per_order,

        AVG(distinct_products)
            AS avg_distinct_products,

        AVG(scheduled_shipping_days)
            AS avg_scheduled_shipping_days,

        AVG(actual_shipping_days)
            AS avg_actual_shipping_days,

        AVG(shipping_delay_days)
            AS avg_shipping_delay_days,

        AVG(shipping_delay_days) FILTER (
            WHERE is_late_delivery = 1
        ) AS avg_late_order_delay_days,

        MAX(shipping_delay_days)
            AS max_shipping_delay_days,

        COUNT(shipping_delay_days)
            AS valid_delay_records,

        COUNT(*) FILTER (
            WHERE shipping_delay_days IS NULL
        ) AS missing_delay_records,

        SUM(order_net_sales)
            AS total_net_sales,

        SUM(order_recorded_profit)
            AS total_recorded_profit,

        SUM(
            CASE
                WHEN is_late_delivery = 1
                THEN order_net_sales
                ELSE 0
            END
        ) AS late_order_sales_exposure

    FROM operational_segments

    GROUP BY
        analysis_dimension,
        segment_name
),

risk_metrics AS (

    SELECT
        s.*,

        b.baseline_late_rate_pct,

        100.0 * late_orders
            / NULLIF(total_orders, 0)
            AS late_delivery_rate_pct,

        100.0 * on_time_or_early_orders
            / NULLIF(total_orders, 0)
            AS on_time_delivery_rate_pct,

        100.0 * total_orders
            / NULLIF(b.baseline_orders, 0)
            AS order_volume_share_pct,

        100.0 * late_orders
            / NULLIF(b.baseline_late_orders, 0)
            AS late_order_contribution_pct,

        100.0 * late_orders
            / NULLIF(total_orders, 0)
            - b.baseline_late_rate_pct
            AS late_rate_gap_pp,

        (
            100.0 * late_orders
            / NULLIF(total_orders, 0)
        ) / NULLIF(b.baseline_late_rate_pct, 0)
            AS relative_late_risk,

        total_orders
            * b.baseline_late_rate_pct / 100.0
            AS expected_late_orders_at_baseline,

        late_orders - (
            total_orders
            * b.baseline_late_rate_pct / 100.0
        ) AS excess_late_orders_vs_baseline,

        100.0 * late_order_sales_exposure
            / NULLIF(total_net_sales, 0)
            AS late_sales_exposure_pct,

        CASE
            WHEN total_orders < 100
                THEN 'Small Sample'
            WHEN total_orders < 500
                THEN 'Moderate Sample'
            ELSE 'Large Sample'
        END AS sample_size_flag

    FROM segment_summary s

    CROSS JOIN baseline b
),

ranked_segments AS (

    SELECT
        *,

        CASE
            WHEN total_orders >= 100
            THEN DENSE_RANK() OVER (
                PARTITION BY
                    analysis_dimension,
                    CASE
                        WHEN total_orders >= 100 THEN 1
                        ELSE 0
                    END
                ORDER BY late_delivery_rate_pct DESC
            )
        END AS delivery_risk_rank,

        DENSE_RANK() OVER (
            PARTITION BY analysis_dimension
            ORDER BY late_orders DESC
        ) AS operational_impact_rank,

        DENSE_RANK() OVER (
            PARTITION BY analysis_dimension
            ORDER BY late_order_sales_exposure DESC
        ) AS financial_exposure_rank,

        CASE
            WHEN analysis_dimension = 'Overall'
                THEN 'Overall Performance Baseline'

            WHEN total_orders < 100
                THEN 'Insufficient Sample - Monitor'

            WHEN late_delivery_rate_pct >= 80
                THEN 'Critical Delivery Risk'

            WHEN late_rate_gap_pp >= 10
                THEN 'High Relative Delivery Risk'

            WHEN late_order_contribution_pct >= 20
                THEN 'High Volume Impact'

            WHEN late_rate_gap_pp >= 5
                THEN 'Elevated Delivery Risk'

            WHEN late_rate_gap_pp <= -10
                THEN 'Below Baseline - Benchmark'

            ELSE 'Routine Monitoring'

        END AS investigation_priority

    FROM risk_metrics
)

SELECT
    analysis_dimension,
    segment_name,
    total_orders,
    late_orders,
    on_time_or_early_orders,
    total_units,

    ROUND(avg_units_per_order, 2)
        AS avg_units_per_order,

    ROUND(avg_items_per_order, 2)
        AS avg_items_per_order,

    ROUND(avg_distinct_products, 2)
        AS avg_distinct_products,

    ROUND(avg_scheduled_shipping_days, 2)
        AS avg_scheduled_shipping_days,

    ROUND(avg_actual_shipping_days, 2)
        AS avg_actual_shipping_days,

    ROUND(avg_shipping_delay_days, 2)
        AS avg_shipping_delay_days,

    ROUND(avg_late_order_delay_days, 2)
        AS avg_late_order_delay_days,

    max_shipping_delay_days,
    valid_delay_records,
    missing_delay_records,

    ROUND(baseline_late_rate_pct, 2)
        AS baseline_late_rate_pct,

    ROUND(late_delivery_rate_pct, 2)
        AS late_delivery_rate_pct,

    ROUND(on_time_delivery_rate_pct, 2)
        AS on_time_delivery_rate_pct,

    ROUND(order_volume_share_pct, 2)
        AS order_volume_share_pct,

    ROUND(late_order_contribution_pct, 2)
        AS late_order_contribution_pct,

    ROUND(late_rate_gap_pp, 2)
        AS late_rate_gap_pp,

    ROUND(relative_late_risk, 3)
        AS relative_late_risk,

    ROUND(expected_late_orders_at_baseline, 2)
        AS expected_late_orders_at_baseline,

    ROUND(excess_late_orders_vs_baseline, 2)
        AS excess_late_orders_vs_baseline,

    ROUND(total_net_sales, 2)
        AS total_net_sales,

    ROUND(total_recorded_profit, 2)
        AS total_recorded_profit,

    ROUND(late_order_sales_exposure, 2)
        AS late_order_sales_exposure,

    ROUND(late_sales_exposure_pct, 2)
        AS late_sales_exposure_pct,

    sample_size_flag,
    delivery_risk_rank,
    operational_impact_rank,
    financial_exposure_rank,
    investigation_priority

FROM ranked_segments

ORDER BY

    CASE analysis_dimension
        WHEN 'Overall' THEN 1
        WHEN 'Shipping Mode' THEN 2
        WHEN 'Scheduled Shipping Days' THEN 3
        WHEN 'Market' THEN 4
        WHEN 'Region' THEN 5
        WHEN 'Customer Segment' THEN 6
        WHEN 'Order Size' THEN 7
        WHEN 'Order Complexity' THEN 8
        WHEN 'Category Complexity' THEN 9
        WHEN 'Order Weekday' THEN 10
        WHEN 'Weekday vs Weekend' THEN 11
        WHEN 'Order Month' THEN 12
        WHEN 'Structural Period' THEN 13
        WHEN 'Shipping Mode x Region' THEN 14
        WHEN 'Shipping Mode x Order Size' THEN 15
        WHEN 'Shipping Mode x Structural Period' THEN 16
        WHEN 'Shipping Mode x Scheduled Days' THEN 17
        ELSE 18
    END,

    delivery_risk_rank ASC NULLS LAST,

    late_orders DESC;
