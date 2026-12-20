-- name: q1_net_revenue
SELECT round(sum(amount), 2) AS v FROM sales_lines WHERE NOT is_service;
-- name: q2_orders_2010
SELECT count(*) AS v FROM orders WHERE year(order_ts) = 2010;
-- name: q3_aov_2010
SELECT round(avg(amount), 2) AS v FROM orders WHERE year(order_ts) = 2010;
-- name: q4_repeat_share
SELECT round(100.0 * avg((n >= 2)::INT), 2) AS v
FROM (SELECT customer_id, count(*) AS n FROM orders WHERE customer_id IS NOT NULL GROUP BY 1);
-- name: q5_top_product_dec_2011
SELECT stock_code AS v FROM sales_lines WHERE NOT is_service AND invoice_date >= '2011-12-01' GROUP BY 1 ORDER BY sum(amount) DESC LIMIT 1;
-- name: q6_dec_vs_nov_2011
-- Данные кончаются 9 декабря 2011 года в 12:50, поэтому сравниваем первые 8 полных дней месяцев.
SELECT round(100.0 * (sum(amount) FILTER (invoice_date >= '2011-12-01' AND invoice_date < '2011-12-09')
                    / sum(amount) FILTER (invoice_date >= '2011-11-01' AND invoice_date < '2011-11-09') - 1), 1) AS v
FROM sales_lines WHERE NOT is_service;
-- name: q7_best_new_customers_month
-- Первый месяц выгрузки не считаем: все его покупатели «новые» только потому, что раньше данных нет.
SELECT strftime(m, '%Y-%m') AS v
FROM (SELECT customer_id, date_trunc('month', min(order_ts)) AS m FROM orders WHERE customer_id IS NOT NULL GROUP BY 1)
WHERE m > (SELECT date_trunc('month', min(invoice_date)) FROM sales_lines)
GROUP BY m ORDER BY count(*) DESC LIMIT 1;
