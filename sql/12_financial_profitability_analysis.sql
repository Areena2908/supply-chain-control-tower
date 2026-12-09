
-- ============================================================
-- SUPPLY CHAIN OPERATIONS CONTROL TOWER
-- Financial and Profitability Analysis
-- ============================================================

WITH financial_base AS (

    SELECT
        order_id,
        order_item_id,
        order_date,
        department_name,
        category_id,
        category_name,
        shipping_mode,
        delivery_status,
        is_canceled,
        is_late_delivery,
        order_item_quantity,

        sales AS gross_sales,
        order_item_total AS net_sales,
        order_item_discount AS discount_amount,
        order_profit_per_order AS recorded_profit,

        CASE
            WHEN order_item_discount / NULLIF(sales, 0) = 0
                THEN '01. No Discount'

            WHEN order_item_discount / NULLIF(sales, 0) <= 0.05
                THEN '02. Up to 5%'

            WHEN order_item_discount / NULLIF(sales, 0) <= 0.10
                THEN '03. Above 5% to 10%'

            WHEN order_item_discount / NULLIF(sales, 0) <= 0.15
                THEN '04. Above 10% to 15%'

            WHEN order_item_discount / NULLIF(sales, 0) <= 0.20
                THEN '05. Above 15% to 20%'

            ELSE '06. Above 20%'

        END AS discount_band

    FROM order_items
),

non_canceled_financials AS (

    SELECT *
    FROM financial_base
    WHERE is_canceled = 0
),

financial_segments AS (

    -- Overall financial performance

    SELECT
        'Executive' AS analysis_level,
        'Overall' AS segment_name,
        *
    FROM non_canceled_financials

    UNION ALL

    -- Department profitability

    SELECT
        'Department',
        department_name,
        *
    FROM non_canceled_financials

    UNION ALL

    -- Category profitability

    SELECT
        'Category',
        CONCAT(
            department_name,
            ' | ',
            category_name,
            ' (ID: ',
            category_id,
            ')'
        ),
        *
    FROM non_canceled_financials

    UNION ALL

    -- Shipping mode profitability

    SELECT
        'Shipping Mode',
        shipping_mode,
        *
    FROM non_canceled_financials

    UNION ALL

    -- Delivery status profitability

    SELECT
        'Delivery Status',
        delivery_status,
        *
    FROM non_canceled_financials

    UNION ALL

    -- Discount band profitability

    SELECT
        'Discount Band',
        discount_band,
        *
    FROM non_canceled_financials

    UNION ALL

    -- Monthly financial trends

    SELECT
        'Monthly',
        STRFTIME(order_date, '%Y-%m'),
        *
    FROM non_canceled_financials
),

financial_summary AS (

    SELECT
        analysis_level,
        segment_name,

        COUNT(DISTINCT order_id)
            AS total_orders,

        COUNT(*)
            AS total_order_items,

        SUM(order_item_quantity)
            AS total_units,

        SUM(gross_sales)
            AS total_gross_sales,

        SUM(discount_amount)
            AS total_discounts,

        SUM(net_sales)
            AS total_net_sales,

        SUM(recorded_profit)
            AS total_recorded_profit,

        COUNT(*) FILTER (
            WHERE recorded_profit < 0
        ) AS loss_making_items,

        COUNT(*) FILTER (
            WHERE recorded_profit = 0
        ) AS zero_profit_items,

        COUNT(*) FILTER (
            WHERE recorded_profit > 0
        ) AS profitable_items,

        SUM(
            CASE
                WHEN recorded_profit < 0
                THEN recorded_profit
                ELSE 0
            END
        ) AS total_negative_profit,

        SUM(
            CASE
                WHEN recorded_profit > 0
                THEN recorded_profit
                ELSE 0
            END
        ) AS total_positive_profit,

        COUNT(DISTINCT CASE
            WHEN is_late_delivery = 1
            THEN order_id
        END) AS late_orders,

        SUM(
            CASE
                WHEN is_late_delivery = 1
                THEN net_sales
                ELSE 0
            END
        ) AS late_order_net_sales,

        SUM(
            CASE
                WHEN is_late_delivery = 1
                THEN recorded_profit
                ELSE 0
            END
        ) AS late_order_recorded_profit

    FROM financial_segments

    GROUP BY
        analysis_level,
        segment_name
),

financial_metrics AS (

    SELECT
        *,

        100.0 * total_recorded_profit
            / NULLIF(total_net_sales, 0)
            AS profit_margin_pct,

        100.0 * total_discounts
            / NULLIF(total_gross_sales, 0)
            AS effective_discount_rate_pct,

        total_net_sales
            / NULLIF(total_orders, 0)
            AS avg_segment_sales_per_order,

        total_recorded_profit
            / NULLIF(total_orders, 0)
            AS avg_segment_profit_per_order,

        100.0 * loss_making_items
            / NULLIF(total_order_items, 0)
            AS loss_making_item_rate_pct,

        100.0 * profitable_items
            / NULLIF(total_order_items, 0)
            AS profitable_item_rate_pct,

        100.0 * late_orders
            / NULLIF(total_orders, 0)
            AS late_delivery_rate_pct,

        100.0 * late_order_net_sales
            / NULLIF(total_net_sales, 0)
            AS late_sales_exposure_pct,

        100.0 * total_net_sales
            / NULLIF(
                SUM(total_net_sales) OVER (
                    PARTITION BY analysis_level
                ), 0
            ) AS net_sales_share_pct,

        100.0 * total_recorded_profit
            / NULLIF(
                SUM(total_recorded_profit) OVER (
                    PARTITION BY analysis_level
                ), 0
            ) AS profit_contribution_pct

    FROM financial_summary
),

ranked_metrics AS (

    SELECT
        *,

        DENSE_RANK() OVER (
            PARTITION BY analysis_level
            ORDER BY total_net_sales DESC
        ) AS sales_rank,

        DENSE_RANK() OVER (
            PARTITION BY analysis_level
            ORDER BY total_recorded_profit DESC
        ) AS profit_rank,

        DENSE_RANK() OVER (
            PARTITION BY analysis_level
            ORDER BY profit_margin_pct DESC NULLS LAST
        ) AS margin_rank,

        DENSE_RANK() OVER (
            PARTITION BY analysis_level
            ORDER BY loss_making_item_rate_pct DESC NULLS LAST
        ) AS loss_risk_rank,

        DENSE_RANK() OVER (
            PARTITION BY analysis_level
            ORDER BY late_order_net_sales DESC
        ) AS late_sales_exposure_rank

    FROM financial_metrics
),

cancellation_summary AS (

    SELECT
        COUNT(DISTINCT order_id)
            AS canceled_orders,

        COUNT(*)
            AS canceled_order_items,

        SUM(order_item_quantity)
            AS canceled_units,

        SUM(gross_sales)
            AS canceled_gross_sales,

        SUM(discount_amount)
            AS canceled_discounts,

        SUM(net_sales)
            AS canceled_net_sales,

        SUM(recorded_profit)
            AS canceled_recorded_profit

    FROM financial_base

    WHERE is_canceled = 1
),

final_results AS (

    SELECT
        analysis_level,
        segment_name,
        total_orders,
        total_order_items,
        total_units,

        ROUND(total_gross_sales, 2)
            AS total_gross_sales,

        ROUND(total_discounts, 2)
            AS total_discounts,

        ROUND(total_net_sales, 2)
            AS total_net_sales,

        ROUND(total_recorded_profit, 2)
            AS total_recorded_profit,

        ROUND(profit_margin_pct, 2)
            AS profit_margin_pct,

        ROUND(effective_discount_rate_pct, 2)
            AS effective_discount_rate_pct,

        ROUND(avg_segment_sales_per_order, 2)
            AS avg_segment_sales_per_order,

        ROUND(avg_segment_profit_per_order, 2)
            AS avg_segment_profit_per_order,

        loss_making_items,
        zero_profit_items,
        profitable_items,

        ROUND(loss_making_item_rate_pct, 2)
            AS loss_making_item_rate_pct,

        ROUND(profitable_item_rate_pct, 2)
            AS profitable_item_rate_pct,

        ROUND(total_negative_profit, 2)
            AS total_negative_profit,

        ROUND(total_positive_profit, 2)
            AS total_positive_profit,

        late_orders,

        ROUND(late_delivery_rate_pct, 2)
            AS late_delivery_rate_pct,

        ROUND(late_order_net_sales, 2)
            AS late_order_net_sales,

        ROUND(late_order_recorded_profit, 2)
            AS late_order_recorded_profit,

        ROUND(late_sales_exposure_pct, 2)
            AS late_sales_exposure_pct,

        ROUND(net_sales_share_pct, 2)
            AS net_sales_share_pct,

        ROUND(profit_contribution_pct, 2)
            AS profit_contribution_pct,

        sales_rank,
        profit_rank,
        margin_rank,
        loss_risk_rank,
        late_sales_exposure_rank,

        CASE
            WHEN total_recorded_profit < 0
                THEN 'Negative recorded profit - investigate'

            WHEN loss_making_item_rate_pct >= 25
                THEN 'High loss-making item rate - review'

            WHEN profit_margin_pct < 10
                THEN 'Low profit margin - investigate'

            WHEN late_sales_exposure_pct >= 60
                THEN 'High late delivery sales exposure'

            ELSE 'Routine financial monitoring'

        END AS financial_recommendation

    FROM ranked_metrics

    UNION ALL

    -- Canceled transactions reported separately

    SELECT
        'Cancellation Exposure',
        'Canceled Transactions',
        canceled_orders,
        canceled_order_items,
        canceled_units,

        ROUND(canceled_gross_sales, 2),
        ROUND(canceled_discounts, 2),
        ROUND(canceled_net_sales, 2),
        ROUND(canceled_recorded_profit, 2),

        NULL, -- Profit margin
        NULL, -- Effective discount rate
        NULL, -- Average sales per order
        NULL, -- Average profit per order

        NULL, -- Loss-making items
        NULL, -- Zero-profit items
        NULL, -- Profitable items

        NULL, -- Loss-making item rate
        NULL, -- Profitable item rate
        NULL, -- Total negative profit
        NULL, -- Total positive profit

        NULL, -- Late orders
        NULL, -- Late delivery rate
        NULL, -- Late order net sales
        NULL, -- Late order recorded profit
        NULL, -- Late sales exposure
        NULL, -- Net sales share
        NULL, -- Profit contribution

        NULL, -- Sales rank
        NULL, -- Profit rank
        NULL, -- Margin rank
        NULL, -- Loss risk rank
        NULL, -- Late sales exposure rank

        'Recorded cancellation exposure - not confirmed revenue loss'

    FROM cancellation_summary
)

SELECT *
FROM final_results

ORDER BY
    CASE analysis_level
        WHEN 'Executive' THEN 1
        WHEN 'Cancellation Exposure' THEN 2
        WHEN 'Department' THEN 3
        WHEN 'Category' THEN 4
        WHEN 'Shipping Mode' THEN 5
        WHEN 'Delivery Status' THEN 6
        WHEN 'Discount Band' THEN 7
        WHEN 'Monthly' THEN 8
        ELSE 9
    END,

    CASE
        WHEN analysis_level IN ('Monthly', 'Discount Band')
        THEN segment_name
        ELSE NULL
    END,

    total_net_sales DESC;
