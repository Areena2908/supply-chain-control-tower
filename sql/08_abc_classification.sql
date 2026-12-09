
-- ============================================================
-- SUPPLY CHAIN OPERATIONS CONTROL TOWER
-- ABC Demand Classification
-- ============================================================

WITH product_demand AS (

    SELECT
        product_card_id,
        product_name,
        category_name,
        department_name,

        SUM(order_item_quantity) AS historical_units,

        SUM(
            CASE
                WHEN order_date >= DATE '2017-10-01'
                THEN order_item_quantity
                ELSE 0
            END
        ) AS recent_units,

        MIN(order_date)::DATE AS first_order_date,

        MAX(order_date)::DATE AS last_order_date

    FROM order_items

    WHERE is_canceled = 0

    GROUP BY
        product_card_id,
        product_name,
        category_name,
        department_name
),

demand_distribution AS (

    SELECT
        *,

        SUM(historical_units) OVER ()
            AS total_historical_units,

        SUM(recent_units) OVER ()
            AS total_recent_units,

        SUM(historical_units) OVER (
            ORDER BY historical_units DESC, product_card_id
            ROWS BETWEEN UNBOUNDED PRECEDING
            AND CURRENT ROW
        ) AS cumulative_historical_units,

        SUM(recent_units) OVER (
            ORDER BY recent_units DESC, product_card_id
            ROWS BETWEEN UNBOUNDED PRECEDING
            AND CURRENT ROW
        ) AS cumulative_recent_units,

        ROW_NUMBER() OVER (
            ORDER BY historical_units DESC, product_card_id
        ) AS historical_demand_rank,

        CASE
            WHEN recent_units > 0 THEN
                RANK() OVER (
                    ORDER BY recent_units DESC
                )
            ELSE NULL
        END AS recent_demand_rank

    FROM product_demand
),

demand_percentages AS (

    SELECT
        *,

        100.0 * historical_units
            / NULLIF(total_historical_units, 0)
            AS historical_demand_share_pct,

        100.0 * recent_units
            / NULLIF(total_recent_units, 0)
            AS recent_demand_share_pct,

        100.0 * cumulative_historical_units
            / NULLIF(total_historical_units, 0)
            AS cumulative_historical_pct,

        100.0 * cumulative_recent_units
            / NULLIF(total_recent_units, 0)
            AS cumulative_recent_pct,

        100.0 * (
            cumulative_historical_units - historical_units
        ) / NULLIF(total_historical_units, 0)
            AS previous_historical_pct,

        100.0 * (
            cumulative_recent_units - recent_units
        ) / NULLIF(total_recent_units, 0)
            AS previous_recent_pct

    FROM demand_distribution
),

abc_classification AS (

    SELECT
        *,

        CASE
            WHEN previous_historical_pct < 80 THEN 'A'
            WHEN previous_historical_pct < 95 THEN 'B'
            ELSE 'C'
        END AS historical_abc_class,

        CASE
            WHEN recent_units = 0 THEN 'Inactive'
            WHEN previous_recent_pct < 80 THEN 'A'
            WHEN previous_recent_pct < 95 THEN 'B'
            ELSE 'C'
        END AS recent_abc_class

    FROM demand_percentages
)

SELECT
    product_card_id,
    product_name,
    category_name,
    department_name,

    historical_units,
    recent_units,

    ROUND(historical_demand_share_pct, 2)
        AS historical_demand_share_pct,

    ROUND(cumulative_historical_pct, 2)
        AS cumulative_historical_pct,

    ROUND(recent_demand_share_pct, 2)
        AS recent_demand_share_pct,

    ROUND(cumulative_recent_pct, 2)
        AS cumulative_recent_pct,

    historical_demand_rank,
    recent_demand_rank,

    historical_abc_class,
    recent_abc_class,

    first_order_date,
    last_order_date,

    CASE
        WHEN recent_abc_class = 'Inactive'
            THEN 'No recent recorded demand'

        WHEN historical_abc_class = recent_abc_class
            THEN 'Priority unchanged'

        WHEN recent_abc_class < historical_abc_class
            THEN 'Priority increased'

        ELSE 'Priority decreased'
    END AS priority_change,

    CASE
        WHEN recent_abc_class = 'Inactive'
            THEN 'Review product availability and lifecycle'

        WHEN recent_abc_class = 'A'
            THEN 'High priority - frequent demand review'

        WHEN recent_abc_class = 'B'
            THEN 'Medium priority - regular demand review'

        ELSE 'Low priority - periodic demand review'
    END AS planning_recommendation

FROM abc_classification

ORDER BY historical_demand_rank;
