-- Автоматические проверки качества данных (DQ Assertions) на слоях raw / sales_lines / orders.
-- Каждая строка возвращает метрику проверки и ожидаемый порог.

-- name: dq_overlap_removed
-- Дубли перекрытия листов 1–9 декабря 2010 года (22 523 строки в raw) должны полностью отсутствовать в sales_lines.
SELECT count(*) AS v
FROM sales_lines
WHERE sheet = 2
  AND invoice_date >= TIMESTAMP '2010-12-01'
  AND invoice_date <  TIMESTAMP '2010-12-10';

-- name: dq_no_service_in_orders
-- В витрине orders не должно оставаться служебных позиций (POST, DOT, M, D, BANK CHARGES и т.д.).
SELECT count(*) AS v
FROM orders o
JOIN sales_lines s ON s.invoice = o.invoice
WHERE NOT EXISTS (
    SELECT 1 FROM sales_lines s2
    WHERE s2.invoice = o.invoice AND NOT s2.is_service AND NOT s2.is_cancel AND s2.quantity > 0 AND s2.price > 0
);

-- name: dq_positive_orders
-- Каждый заказ в витрине orders должен иметь положительную сумму и числовой номер накладной.
SELECT count(*) AS v
FROM orders
WHERE amount <= 0 OR amount IS NULL OR NOT regexp_matches(invoice, '^[0-9]+$');

-- name: dq_last_month_days
-- Число торговых дней в последнем месяце выгрузки (8 < 20 → сигнал неполного месяца; 3 дек 2011 был выходным).
SELECT count(DISTINCT cast(invoice_date AS DATE)) AS v
FROM sales_lines
WHERE date_trunc('month', invoice_date) = (SELECT date_trunc('month', max(invoice_date)) FROM sales_lines);

-- name: dq_top_cancel_outlier
-- Крупнейшая отмена одной позицией (абсолютная сумма, £) — ловит гигантское сторно на £168 469,60 (80 995 шт.).
SELECT round(max(abs(amount)), 2) AS v
FROM sales_lines
WHERE is_cancel AND NOT is_service;
