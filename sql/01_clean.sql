-- Чистый слой. Каждое правило отбора записано и имеет причину.
-- raw: все строки двух листов файла, sheet = 1 (2009–2010) или 2 (2010–2011).

-- Правило 1. Листы перекрываются: 1–9 декабря 2010 года записаны в обоих, строка в строку.
--            Берём эти дни только из первого листа.
CREATE OR REPLACE VIEW sales_lines AS
SELECT *,
       quantity * price AS amount,
       -- Правило 2. Служебные строки не товар: почта, комиссии, списание долга, ручные правки, скидки, образцы, тесты.
       upper(stock_code) IN ('POST','DOT','C2','C3','M','D','S','B','CRUK','AMAZONFEE','BANK CHARGES',
                             'ADJUST','ADJUST2','TEST001','TEST002','GIFT') AS is_service,
       -- Правило 3. Отмена: номер накладной начинается с C.
       invoice LIKE 'C%' AS is_cancel
FROM raw
WHERE sheet = 1 OR invoice_date >= TIMESTAMP '2010-12-10';

-- Правило 4. Заказ: обычная накладная (не отмена и не бухгалтерская правка A…), где есть хотя бы один товар
--            с положительными ценой и количеством. Накладные с нулевой ценой — это списания склада, а не продажи.
CREATE OR REPLACE VIEW orders AS
SELECT invoice,
       min(invoice_date) AS order_ts,
       max(customer_id)  AS customer_id,
       sum(amount)       AS amount
FROM sales_lines
WHERE NOT is_cancel AND NOT is_service AND regexp_matches(invoice, '^[0-9]+$') AND quantity > 0 AND price > 0
GROUP BY invoice;
