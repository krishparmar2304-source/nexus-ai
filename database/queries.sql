-- Example business questions in SQL. They run on both SQLite and PostgreSQL.

-- 1. Revenue, units and gross profit by category
SELECT p.category,
       SUM(s.quantity_sold)                                  AS units,
       ROUND(CAST(SUM(s.revenue) AS NUMERIC), 2)             AS revenue,
       ROUND(CAST(SUM(s.revenue - s.quantity_sold * p.unit_cost) AS NUMERIC), 2) AS gross_profit
FROM sales s
JOIN products p ON p.product_id = s.product_id
GROUP BY p.category
ORDER BY revenue DESC;

-- 2. Top 10 products by revenue
SELECT p.product_name, SUM(s.quantity_sold) AS units, SUM(s.revenue) AS revenue
FROM sales s
JOIN products p ON p.product_id = s.product_id
GROUP BY p.product_id, p.product_name
ORDER BY revenue DESC
LIMIT 10;

-- 3. Stock compared with the next 30 days of forecast demand
WITH latest AS (SELECT MAX(run_id) AS run_id FROM model_runs),
ranked AS (
    SELECT f.product_id, f.predicted_demand,
           ROW_NUMBER() OVER (PARTITION BY f.product_id ORDER BY f.forecast_date) AS day_number
    FROM forecasts f
    JOIN latest l ON l.run_id = f.run_id
),
demand AS (
    SELECT product_id, SUM(predicted_demand) AS demand_30d
    FROM ranked WHERE day_number <= 30 GROUP BY product_id
),
stock AS (
    SELECT product_id, SUM(available_stock) AS available FROM inventory GROUP BY product_id
)
SELECT p.product_name, st.available, ROUND(CAST(d.demand_30d AS NUMERIC), 0) AS demand_30d,
       CASE WHEN st.available < d.demand_30d THEN 'Short' ELSE 'OK' END AS position
FROM products p
JOIN stock st ON st.product_id = p.product_id
JOIN demand d ON d.product_id = p.product_id
ORDER BY st.available / d.demand_30d;

-- 4. Test accuracy of each model in the latest training run
SELECT model_name, ROUND(CAST(wape AS NUMERIC), 1) AS wape, ROUND(CAST(mae AS NUMERIC), 2) AS mae
FROM model_metrics
WHERE run_id = (SELECT MAX(run_id) FROM model_runs)
  AND split = 'test' AND level = 'product' AND window_days = 1
ORDER BY wape;
