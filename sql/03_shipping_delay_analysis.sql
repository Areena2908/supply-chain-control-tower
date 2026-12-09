
-- Supply Chain Operations Control Tower
-- Shipping Delay Investigation
-- Granularity: Unique order level

WITH order_delays AS (
    SELECT
        order_id,
        MIN(shipping_delay_days) AS delay_days,
        COUNT(DISTINCT shipping_delay_days)
            AS distinct_delay_values,
        COUNT(shipping_delay_days)
            AS valid_delay_records,
        COUNT(*) AS item_records
    FROM order_items
    GROUP BY order_id
),

delay_analysis AS (
    SELECT
        o.order_id,
        o.shipping_mode,
        o.delivery_status,
        o.is_late_delivery,
        d.delay_days,

        CASE
            WHEN d.distinct_delay_values <> 1
                OR d.valid_delay_records <> d.item_records
                THEN 'Invalid or inconsistent'
            WHEN d.delay_days > 0 THEN 'Late'
            WHEN d.delay_days = 0 THEN 'On time'
            WHEN d.delay_days < 0 THEN 'Early'
        END AS calculated_status

    FROM orders o
    JOIN order_delays d
        ON o.order_id = d.order_id

    WHERE o.is_canceled = 0
)

SELECT
    shipping_mode,

    COUNT(*) AS total_orders,

    ROUND(
        AVG(delay_days) FILTER (
            WHERE calculated_status <> 'Invalid or inconsistent'
        ), 2
    ) AS avg_delay_days,

    ROUND(
        AVG(delay_days) FILTER (
            WHERE calculated_status = 'Late'
        ), 2
    ) AS avg_late_delay_days,

    MAX(delay_days) FILTER (
        WHERE calculated_status <> 'Invalid or inconsistent'
    ) AS max_delay_days,

    COUNT(*) FILTER (
        WHERE calculated_status = 'Late'
    ) AS calculated_late_orders,

    COUNT(*) FILTER (
        WHERE calculated_status = 'On time'
    ) AS calculated_on_time_orders,

    COUNT(*) FILTER (
        WHERE calculated_status = 'Early'
    ) AS calculated_early_orders,

    SUM(is_late_delivery) AS recorded_late_orders,

    COUNT(*) FILTER (
        WHERE
            (calculated_status = 'Late'
                AND delivery_status <> 'Late delivery')
            OR
            (calculated_status = 'On time'
                AND delivery_status <> 'Shipping on time')
            OR
            (calculated_status = 'Early'
                AND delivery_status <> 'Advance shipping')
    ) AS status_mismatches,

    COUNT(*) FILTER (
        WHERE calculated_status = 'Invalid or inconsistent'
    ) AS invalid_delay_orders

FROM delay_analysis

GROUP BY shipping_mode

ORDER BY avg_delay_days DESC;
