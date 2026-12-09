
-- ============================================================
-- SUPPLY CHAIN OPERATIONS CONTROL TOWER
-- Financial Data Validation
-- ============================================================

WITH financial_checks AS (

    SELECT
        order_id,
        order_item_id,
        is_canceled,

        sales,
        order_item_total,
        order_item_quantity,
        order_item_product_price,
        order_item_discount,
        order_item_discount_rate,
        order_profit_per_order,
        order_item_profit_ratio,
        benefit_per_order,
        sales_per_customer,
        product_price,

        -- Expected gross sales
        order_item_quantity * order_item_product_price
            AS calculated_gross_sales,

        -- Expected net sales
        sales - order_item_discount
            AS calculated_net_sales,

        -- Expected discount
        sales * order_item_discount_rate
            AS calculated_discount,

        -- Expected profit
        order_item_total * order_item_profit_ratio
            AS calculated_profit

    FROM order_items
),

validation_results AS (

    SELECT
        '01. Total order item records' AS validation_check,
        COUNT(*) AS records
    FROM financial_checks

    UNION ALL

    SELECT
        '02. Non-canceled order item records',
        COUNT(*)
    FROM financial_checks
    WHERE is_canceled = 0

    UNION ALL

    SELECT
        '03. Canceled order item records',
        COUNT(*)
    FROM financial_checks
    WHERE is_canceled = 1

    UNION ALL

    SELECT
        '04. Missing financial values',
        COUNT(*)
    FROM financial_checks
    WHERE sales IS NULL
       OR order_item_total IS NULL
       OR order_item_quantity IS NULL
       OR order_item_product_price IS NULL
       OR order_item_discount IS NULL
       OR order_item_discount_rate IS NULL
       OR order_profit_per_order IS NULL
       OR order_item_profit_ratio IS NULL
       OR benefit_per_order IS NULL
       OR sales_per_customer IS NULL
       OR product_price IS NULL

    UNION ALL

    SELECT
        '05. Negative gross sales',
        COUNT(*)
    FROM financial_checks
    WHERE sales < 0

    UNION ALL

    SELECT
        '06. Negative net sales',
        COUNT(*)
    FROM financial_checks
    WHERE order_item_total < 0

    UNION ALL

    SELECT
        '07. Negative discount amounts',
        COUNT(*)
    FROM financial_checks
    WHERE order_item_discount < 0

    UNION ALL

    SELECT
        '08. Invalid discount rates',
        COUNT(*)
    FROM financial_checks
    WHERE order_item_discount_rate < 0
       OR order_item_discount_rate > 1

    UNION ALL

    SELECT
        '09. Discount exceeds gross sales',
        COUNT(*)
    FROM financial_checks
    WHERE order_item_discount > sales

    UNION ALL

    SELECT
        '10. Gross sales calculation mismatch',
        COUNT(*)
    FROM financial_checks
    WHERE ABS(sales - calculated_gross_sales) > 0.02

    UNION ALL

    SELECT
        '11. Net sales calculation mismatch',
        COUNT(*)
    FROM financial_checks
    WHERE ABS(order_item_total - calculated_net_sales) > 0.02

    UNION ALL

    SELECT
        '12. Discount calculation mismatch',
        COUNT(*)
    FROM financial_checks
    WHERE ABS(order_item_discount - calculated_discount) > 0.02

    UNION ALL

    SELECT
        '13. Profit calculation mismatch',
        COUNT(*)
    FROM financial_checks
    WHERE ABS(order_profit_per_order - calculated_profit) > 0.02

    UNION ALL

    SELECT
        '14. Benefit and profit mismatch',
        COUNT(*)
    FROM financial_checks
    WHERE ABS(benefit_per_order - order_profit_per_order) > 0.02

    UNION ALL

    SELECT
        '15. Customer sales and net sales mismatch',
        COUNT(*)
    FROM financial_checks
    WHERE ABS(sales_per_customer - order_item_total) > 0.02

    UNION ALL

    SELECT
        '16. Product price and item price mismatch',
        COUNT(*)
    FROM financial_checks
    WHERE ABS(product_price - order_item_product_price) > 0.02

    UNION ALL

    SELECT
        '17. Loss-making non-canceled items',
        COUNT(*)
    FROM financial_checks
    WHERE order_profit_per_order < 0
      AND is_canceled = 0

    UNION ALL

    SELECT
        '18. Zero-profit non-canceled items',
        COUNT(*)
    FROM financial_checks
    WHERE order_profit_per_order = 0
      AND is_canceled = 0

    UNION ALL

    SELECT
        '19. Profitable non-canceled items',
        COUNT(*)
    FROM financial_checks
    WHERE order_profit_per_order > 0
      AND is_canceled = 0

    UNION ALL

    SELECT
        '20. Canceled items with positive net sales',
        COUNT(*)
    FROM financial_checks
    WHERE is_canceled = 1
      AND order_item_total > 0

    UNION ALL

    SELECT
        '21. Canceled items with nonzero profit',
        COUNT(*)
    FROM financial_checks
    WHERE is_canceled = 1
      AND order_profit_per_order <> 0

    UNION ALL

    SELECT
        '22. Nonpositive product unit prices',
        COUNT(*)
    FROM financial_checks
    WHERE order_item_product_price <= 0
       OR product_price <= 0
),

order_grain_checks AS (

    SELECT
        order_id,
        COUNT(*) AS item_count,
        COUNT(DISTINCT order_profit_per_order)
            AS distinct_profit_values,
        COUNT(DISTINCT benefit_per_order)
            AS distinct_benefit_values,
        COUNT(DISTINCT sales_per_customer)
            AS distinct_customer_sales_values

    FROM financial_checks

    GROUP BY order_id
),

grain_validation AS (

    SELECT
        '23. Orders containing multiple item records'
            AS validation_check,
        COUNT(*) AS records
    FROM order_grain_checks
    WHERE item_count > 1

    UNION ALL

    SELECT
        '24. Multi-item orders with varying profit values',
        COUNT(*)
    FROM order_grain_checks
    WHERE item_count > 1
      AND distinct_profit_values > 1

    UNION ALL

    SELECT
        '25. Multi-item orders with varying benefit values',
        COUNT(*)
    FROM order_grain_checks
    WHERE item_count > 1
      AND distinct_benefit_values > 1

    UNION ALL

    SELECT
        '26. Multi-item orders with varying customer sales',
        COUNT(*)
    FROM order_grain_checks
    WHERE item_count > 1
      AND distinct_customer_sales_values > 1
)

SELECT *
FROM validation_results

UNION ALL

SELECT *
FROM grain_validation

ORDER BY validation_check;
