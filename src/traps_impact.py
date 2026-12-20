"""Считает точную финансовую и продуктовую цену каждой из 4 ловушек данных (наивный vs чистый расчёт).
Запуск: python src/traps_impact.py -> out/traps_impact.json"""
import json
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
con = duckdb.connect()
con.execute(f"CREATE VIEW raw AS SELECT * FROM read_parquet('{ROOT / 'data/retail.parquet'}')")
con.execute((ROOT / "sql/01_clean.sql").read_text(encoding="utf-8"))

# 1. Перекрытие листов 1–9 декабря 2010
overlap_rows = int(con.execute("""
    SELECT count(*) FROM raw
    WHERE sheet = 2 AND invoice_date >= TIMESTAMP '2010-12-01' AND invoice_date < TIMESTAMP '2010-12-10'
""").fetchone()[0])

service_sql = """upper(stock_code) IN ('POST','DOT','C2','C3','M','D','S','B','CRUK','AMAZONFEE','BANK CHARGES',
                 'ADJUST','ADJUST2','TEST001','TEST002','GIFT')"""
overlap_rev = float(con.execute(f"""
    SELECT round(sum(quantity * price), 2) FROM raw
    WHERE sheet = 2 AND invoice_date >= TIMESTAMP '2010-12-01' AND invoice_date < TIMESTAMP '2010-12-10'
      AND NOT ({service_sql})
""").fetchone()[0])

clean_rev = float(con.execute("SELECT round(sum(amount), 2) FROM sales_lines WHERE NOT is_service").fetchone()[0])
naive_rev_with_overlap = float(con.execute(f"SELECT round(sum(quantity * price), 2) FROM raw WHERE NOT ({service_sql})").fetchone()[0])

clean_aov_2010 = float(con.execute("SELECT round(avg(amount), 2) FROM orders WHERE year(order_ts) = 2010").fetchone()[0])
naive_aov_2010_overlap = float(con.execute(f"""
    SELECT round(avg(ord_sum), 2) FROM (
        SELECT invoice, sum(quantity * price) AS ord_sum
        FROM raw
        WHERE invoice NOT LIKE 'C%' AND NOT ({service_sql}) AND regexp_matches(invoice, '^[0-9]+$')
          AND quantity > 0 AND price > 0 AND year(invoice_date) = 2010
        GROUP BY invoice
    )
""").fetchone()[0])
clean_orders_2010 = int(con.execute("SELECT count(*) FROM orders WHERE year(order_ts) = 2010").fetchone()[0])
naive_orders_2010_all_inv = int(con.execute("SELECT count(DISTINCT invoice) FROM raw WHERE sheet = 1 AND year(invoice_date) = 2010").fetchone()[0])

# 2. Гигантская отмена (товар-лидер декабря 2011)
top_cancel_row = con.execute("""
    SELECT stock_code, description, invoice, quantity, round(price, 2), round(abs(amount), 2), invoice_date
    FROM sales_lines
    WHERE is_cancel AND NOT is_service
    ORDER BY abs(amount) DESC
    LIMIT 1
""").fetchone()
giant_sku, giant_desc, giant_inv, giant_qty, giant_price, giant_amt, giant_dt = top_cancel_row

clean_top_dec = con.execute("""
    SELECT stock_code, round(sum(amount), 2)
    FROM sales_lines
    WHERE NOT is_service AND invoice_date >= TIMESTAMP '2011-12-01'
    GROUP BY 1 ORDER BY 2 DESC LIMIT 1
""").fetchone()
naive_top_dec = con.execute("""
    SELECT stock_code, round(sum(amount), 2)
    FROM sales_lines
    WHERE NOT is_service AND NOT is_cancel AND quantity > 0 AND invoice_date >= TIMESTAMP '2011-12-01'
    GROUP BY 1 ORDER BY 2 DESC LIMIT 1
""").fetchone()

# 3. Обрезанный декабрь 2011
max_ts = str(con.execute("SELECT max(invoice_date) FROM sales_lines").fetchone()[0])
dec_days = int(con.execute("""
    SELECT count(DISTINCT cast(invoice_date AS DATE)) FROM sales_lines
    WHERE invoice_date >= TIMESTAMP '2011-12-01'
""").fetchone()[0])
dec_rev_all = float(con.execute("SELECT round(sum(amount), 2) FROM sales_lines WHERE NOT is_service AND invoice_date >= TIMESTAMP '2011-12-01'").fetchone()[0])
nov_rev_all = float(con.execute("SELECT round(sum(amount), 2) FROM sales_lines WHERE NOT is_service AND invoice_date >= TIMESTAMP '2011-11-01' AND invoice_date < TIMESTAMP '2011-12-01'").fetchone()[0])
dec_vs_nov_naive = round(100.0 * (dec_rev_all / nov_rev_all - 1), 1)
dec_vs_nov_8full = float(con.execute("""
    SELECT round(100.0 * (
        sum(amount) FILTER (invoice_date >= '2011-12-01' AND invoice_date < '2011-12-09')
        / sum(amount) FILTER (invoice_date >= '2011-11-01' AND invoice_date < '2011-11-09') - 1
    ), 1) FROM sales_lines WHERE NOT is_service
""").fetchone()[0])
dec_vs_nov_9days = float(con.execute("""
    SELECT round(100.0 * (
        sum(amount) FILTER (invoice_date >= '2011-12-01' AND invoice_date < '2011-12-10')
        / sum(amount) FILTER (invoice_date >= '2011-11-01' AND invoice_date < '2011-11-10') - 1
    ), 1) FROM sales_lines WHERE NOT is_service
""").fetchone()[0])
dec_vs_nov_same_ts = float(con.execute("""
    SELECT round(100.0 * (
        sum(amount) FILTER (invoice_date >= '2011-12-01' AND invoice_date <= '2011-12-09 12:50:00')
        / sum(amount) FILTER (invoice_date >= '2011-11-01' AND invoice_date <= '2011-11-09 12:50:00') - 1
    ), 1) FROM sales_lines WHERE NOT is_service
""").fetchone()[0])

# 4. Левая граница (новые клиенты)
cohort_top2 = con.execute("""
    SELECT strftime(m, '%Y-%m') AS ym, count(*) AS cnt
    FROM (SELECT customer_id, date_trunc('month', min(order_ts)) AS m FROM orders WHERE customer_id IS NOT NULL GROUP BY 1)
    GROUP BY 1 ORDER BY 2 DESC LIMIT 2
""").fetchall()
total_rows_raw = int(con.execute("SELECT count(*) FROM raw").fetchone()[0])
total_rows_clean = int(con.execute("SELECT count(*) FROM sales_lines").fetchone()[0])

out = {
    "dataset": {
        "name": "Online Retail II (UCI)",
        "rows_raw": total_rows_raw,
        "rows_after_dedup_overlap": total_rows_clean,
        "period_start": str(con.execute("SELECT min(invoice_date) FROM sales_lines").fetchone()[0]),
        "period_end": max_ts,
    },
    "trap_1_sheet_overlap": {
        "label": "Перекрытие листов 1–9 дек 2010",
        "overlap_rows": overlap_rows,
        "extra_revenue_gbp": round(overlap_rev, 2),
        "clean_revenue_gbp": clean_rev,
        "naive_revenue_gbp": naive_rev_with_overlap,
        "clean_aov_2010_gbp": clean_aov_2010,
        "naive_aov_2010_gbp": naive_aov_2010_overlap,
        "aov_distortion_pct": round(100.0 * (naive_aov_2010_overlap / clean_aov_2010 - 1), 1),
        "clean_orders_2010": clean_orders_2010,
        "naive_orders_2010_all_invoices": naive_orders_2010_all_inv,
    },
    "trap_2_giant_cancellation": {
        "label": "Отменённый заказ на 80 995 шт.",
        "stock_code": giant_sku,
        "description": giant_desc,
        "cancel_invoice": giant_inv,
        "qty": abs(int(giant_qty)),
        "unit_price_gbp": float(giant_price),
        "amount_gbp": float(giant_amt),
        "date": str(giant_dt),
        "clean_top_dec_2011": {"stock_code": clean_top_dec[0], "revenue_gbp": float(clean_top_dec[1])},
        "naive_top_dec_2011": {"stock_code": naive_top_dec[0], "revenue_gbp": float(naive_top_dec[1])},
    },
    "trap_3_truncated_month": {
        "label": "Обрезанный декабрь 2011",
        "max_timestamp": max_ts,
        "dec_days_covered": dec_days,
        "naive_dec_vs_nov_pct": dec_vs_nov_naive,
        "clean_8_full_days_pct": dec_vs_nov_8full,
        "same_ts_9days_1250_pct": dec_vs_nov_same_ts,
        "raw_9_days_pct": dec_vs_nov_9days,
        "swing_pp": round(dec_vs_nov_8full - dec_vs_nov_naive, 1),
    },
    "trap_4_left_censoring": {
        "label": "Левая граница выгрузки (декабрь 2009)",
        "naive_top_month": cohort_top2[0][0],
        "naive_top_customers": int(cohort_top2[0][1]),
        "clean_top_month": cohort_top2[1][0],
        "clean_top_customers": int(cohort_top2[1][1]),
    },
}

out_path = ROOT / "out/traps_impact.json"
out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
