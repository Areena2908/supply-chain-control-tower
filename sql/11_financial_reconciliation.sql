
-- ============================================================
-- SUPPLY CHAIN OPERATIONS CONTROL TOWER
-- Financial Reconciliation Analysis
-- ============================================================

WITH financial_base AS (

    SELECT
        order_id,
        order_item_id,
        is_canceled,
        sales,
        order_item_total,
        order_item_discount,
        order_item_discount_rate,
        order_profit_per_order,
        order_item_profit_ratio,

        sales * order_item_discount_rate
            AS calculated_discount,

        order_item_total * order_item_profit_ratio
            AS profit_using_net_sales,

        sales * order_item_profit_ratio
            AS profit_using_gross_sales,

        order_item_discount / NULLIF(sales, 0)
            AS implied_discount_rate,

        order_profit_per_order
            / NULLIF(order_item_total, 0)
            AS implied_profit_ratio

    FROM order_items
),

reconciliation AS (

    SELECT
        *,

        order_item_discount - calculated_discount
            AS discount_difference,

        order_profit_per_order - profit_using_net_sales
            AS net_profit_difference,

        order_profit_per_order - profit_using_gross_sales
            AS gross_profit_difference,

        ABS(
            order_item_discount - calculated_discount
        ) AS abs_discount_difference,

        ABS(
            order_profit_per_order - profit_using_net_sales
        ) AS abs_net_profit_difference,

        ABS(
            order_profit_per_order - profit_using_gross_sales
        ) AS abs_gross_profit_difference,

        ABS(
            implied_discount_rate - order_item_discount_rate
        ) AS discount_rate_difference,

        ABS(
            implied_profit_ratio - order_item_profit_ratio
        ) AS profit_ratio_difference

    FROM financial_base
),

formula_comparison AS (

    SELECT
        'Discount: Gross Sales x Discount Rate'
            AS calculation_method,

        sales AS calculation_base,
        order_item_discount_rate AS stored_rate,
        implied_discount_rate AS implied_rate,
        discount_difference AS signed_difference,
        abs_discount_difference AS absolute_difference

    FROM reconciliation

    UNION ALL

    SELECT
        'Profit: Net Sales x Profit Ratio',

        order_item_total,
        order_item_profit_ratio,
        implied_profit_ratio,
        net_profit_difference,
        abs_net_profit_difference

    FROM reconciliation

    UNION ALL

    SELECT
        'Profit: Gross Sales x Profit Ratio',

        sales,
        order_item_profit_ratio,
        order_profit_per_order / NULLIF(sales, 0),
        gross_profit_difference,
        abs_gross_profit_difference

    FROM reconciliation
),

difference_summary AS (

    SELECT
        calculation_method,

        COUNT(*) AS total_records,

        COUNT(absolute_difference)
            AS comparable_records,

        COUNT(*) FILTER (
            WHERE absolute_difference <= 0.02
        ) AS records_within_tolerance,

        COUNT(*) FILTER (
            WHERE absolute_difference > 0.02
        ) AS mismatch_records,

        ROUND(
            100.0 * COUNT(*) FILTER (
                WHERE absolute_difference > 0.02
            ) / NULLIF(COUNT(absolute_difference), 0),
            2
        ) AS mismatch_rate_pct,

        ROUND(MIN(signed_difference), 6)
            AS min_signed_difference,

        ROUND(MAX(signed_difference), 6)
            AS max_signed_difference,

        ROUND(AVG(signed_difference), 6)
            AS avg_signed_difference,

        ROUND(AVG(absolute_difference), 6)
            AS mean_absolute_difference,

        ROUND(MEDIAN(absolute_difference), 6)
            AS median_absolute_difference,

        ROUND(
            QUANTILE_CONT(absolute_difference, 0.95),
            6
        ) AS p95_absolute_difference,

        ROUND(MAX(absolute_difference), 6)
            AS max_absolute_difference,

        ROUND(SUM(signed_difference), 2)
            AS total_signed_difference,

        ROUND(SUM(absolute_difference), 2)
            AS total_absolute_difference,

        COUNT(*) FILTER (
            WHERE absolute_difference > 0.02
              AND absolute_difference <= 0.10
        ) AS difference_002_to_010,

        COUNT(*) FILTER (
            WHERE absolute_difference > 0.10
              AND absolute_difference <= 0.50
        ) AS difference_010_to_050,

        COUNT(*) FILTER (
            WHERE absolute_difference > 0.50
              AND absolute_difference <= 1.00
        ) AS difference_050_to_100,

        COUNT(*) FILTER (
            WHERE absolute_difference > 1.00
        ) AS difference_above_100,

        -- Test whether stored rates have two-decimal precision

        COUNT(*) FILTER (
            WHERE ABS(
                stored_rate - ROUND(stored_rate, 2)
            ) <= 0.000001
        ) AS rates_consistent_with_2_decimals,

        COUNT(*) FILTER (
            WHERE ABS(
                stored_rate - ROUND(stored_rate, 3)
            ) <= 0.000001
        ) AS rates_consistent_with_3_decimals,

        COUNT(*) FILTER (
            WHERE ABS(
                stored_rate - ROUND(stored_rate, 4)
            ) <= 0.000001
        ) AS rates_consistent_with_4_decimals,

        -- Compare stored rates with implied rates

        ROUND(
            AVG(ABS(implied_rate - stored_rate)),
            8
        ) AS avg_rate_difference,

        ROUND(
            MAX(ABS(implied_rate - stored_rate)),
            8
        ) AS max_rate_difference,

        -- Test whether mismatches are compatible
        -- with rates rounded to two decimal places

        COUNT(*) FILTER (
            WHERE absolute_difference > 0.02
              AND ABS(
                  stored_rate - ROUND(stored_rate, 2)
              ) <= 0.000001
              AND absolute_difference <=
                  ABS(calculation_base) * 0.005 + 0.02
        ) AS mismatches_compatible_with_2dp_rounding,

        COUNT(*) FILTER (
            WHERE absolute_difference > 0.02
              AND NOT (
                  ABS(
                      stored_rate - ROUND(stored_rate, 2)
                  ) <= 0.000001
                  AND absolute_difference <=
                      ABS(calculation_base) * 0.005 + 0.02
              )
        ) AS mismatches_not_explained_by_2dp_rounding

    FROM formula_comparison

    GROUP BY calculation_method
)

SELECT *
FROM difference_summary

ORDER BY mean_absolute_difference;
