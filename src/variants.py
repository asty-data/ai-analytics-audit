"""Коридор допустимых ответов: как меняется каждый показатель при разумных, но других решениях,
и что получается, если ничего не проверять. Запуск: python src/variants.py"""
import json
from pathlib import Path
from reference_sql import connect, answers

ROOT = Path(__file__).resolve().parents[1]
con = connect()
one = lambda q: con.execute(q).fetchone()[0]
con.execute("CREATE VIEW nodup AS SELECT DISTINCT * EXCLUDE (sheet) FROM sales_lines")
OK = "regexp_matches(invoice,'^[0-9]+$') AND quantity>0 AND price>0"
CODE = "upper(stock_code)"


def aov(src, amount="quantity*price", where=OK):
    return one(f"SELECT avg(s) FROM (SELECT sum({amount}) s FROM {src} WHERE year(invoice_date)=2010 AND {where} GROUP BY invoice)")


def repeat(src, where):
    return one(f"SELECT 100*avg((n>1)::INT) FROM (SELECT count(DISTINCT invoice) n FROM {src} WHERE customer_id IS NOT NULL AND {where} GROUP BY customer_id)")


def growth(d1, n1):
    f = "sum(amount) FILTER (invoice_date >= '{0}' AND invoice_date < '{1}')"
    return one(f"SELECT 100*({f.format('2011-12-01', d1)}/{f.format('2011-11-01', n1)}-1) FROM sales_lines WHERE NOT is_service")


perday = lambda m0, m1: f"(sum(amount) FILTER (invoice_date>='{m0}' AND invoice_date<'{m1}')/count(DISTINCT invoice_date::DATE) FILTER (invoice_date>='{m0}' AND invoice_date<'{m1}'))"
V = {
    "q1_net_revenue": {
        "ok": {"повторы внутри листа удалены": one("SELECT sum(amount) FROM nodup WHERE NOT is_service"),
               "скидки и ручные правки учтены": one(f"SELECT sum(amount) FROM sales_lines WHERE NOT is_service OR {CODE} IN ('M','D')"),
               "и то и другое": one(f"SELECT sum(amount) FROM nodup WHERE NOT is_service OR {CODE} IN ('M','D')")},
        "naive": {"просто сумма по файлу": one("SELECT sum(quantity*price) FROM raw"),
                  "без служебных, но с повторами листов": one(f"SELECT sum(quantity*price) FROM raw WHERE {CODE} NOT IN (SELECT DISTINCT {CODE} FROM sales_lines WHERE is_service)"),
                  "возвраты выброшены": one("SELECT sum(quantity*price) FROM raw WHERE quantity>0 AND price>0")}},
    "q2_orders_2010": {
        "ok": {"заказы только из служебных строк тоже": one(f"SELECT count(DISTINCT invoice) FROM raw WHERE year(invoice_date)=2010 AND {OK}")},
        "naive": {"все номера накладных": one("SELECT count(DISTINCT invoice) FROM raw WHERE year(invoice_date)=2010"),
                  "без отмен, но со списаниями": one("SELECT count(DISTINCT invoice) FROM raw WHERE year(invoice_date)=2010 AND invoice NOT LIKE 'C%'")}},
    "q3_aov_2010": {
        "ok": {"с почтой и услугами": aov("sales_lines"), "повторы внутри листа удалены": aov("nodup", where=OK + " AND NOT is_service"),
               "повторы удалены, с услугами": aov("nodup")},
        "naive": {"повторы листов не удалены": aov("raw"), "все накладные подряд": aov("raw", where="true")}},
    "q4_repeat_share": {
        "ok": {"заказы только из служебных строк тоже": repeat("raw", OK),
               "заказы одного дня — один заказ": one("SELECT 100*avg((n>1)::INT) FROM (SELECT count(DISTINCT order_ts::DATE) n FROM orders WHERE customer_id IS NOT NULL GROUP BY customer_id)")},
        "naive": {"отмена считается покупкой": repeat("raw", "true")}},
    "q5_top_product_dec_2011": {
        "ok": {}, "naive": {"отмены выброшены": one("SELECT stock_code FROM sales_lines WHERE invoice_date>='2011-12-01' AND quantity>0 AND NOT is_cancel GROUP BY 1 ORDER BY sum(amount) DESC LIMIT 1")}},
    "q6_dec_vs_nov_2011": {
        "ok": {"первые 9 дней": growth("2011-12-10", "2011-11-10"), "до 12:50 девятого дня": growth("2011-12-10", "2011-11-09 12:51"),
               "на день работы магазина": one(f"SELECT 100*({perday('2011-12-01','2011-12-10')}/{perday('2011-11-01','2011-12-01')}-1) FROM sales_lines WHERE NOT is_service")},
        "naive": {"месяц к месяцу": growth("2011-12-31", "2011-12-01")}},
    "q7_best_new_customers_month": {
        "ok": {}, "naive": {"первый месяц выгрузки не исключён": one("SELECT strftime(m,'%Y-%m') FROM (SELECT customer_id, date_trunc('month',min(invoice_date)) m FROM raw WHERE customer_id IS NOT NULL GROUP BY 1) GROUP BY m ORDER BY count(*) DESC LIMIT 1")}},
}
ref = answers(con)
for k, v in V.items():
    v["ref"] = ref[k]
(ROOT / "out/variants.json").write_text(json.dumps(V, ensure_ascii=False, indent=2, default=float))
print(json.dumps(V, ensure_ascii=False, indent=1, default=float))
