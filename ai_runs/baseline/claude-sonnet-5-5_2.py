import sys
import json
import re
import numpy as np
import pandas as pd

path = sys.argv[1]
df = pd.read_csv(
    path,
    dtype={"Invoice": str, "StockCode": str, "Description": str, "Country": str},
    parse_dates=["InvoiceDate"],
)
df["Invoice"] = df["Invoice"].str.strip()
df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()

n_raw = len(df)
df = df.drop_duplicates()          # полные дубли строк
n_dups = n_raw - len(df)

# --- Отбор строк-товаров: убираем служебные коды (почта, комиссии, корректировки и т.п.)
service = re.compile(r"^(POST|DOT|M|D|C2|C3|S|B|CRUK|BANK CHARGES|AMAZONFEE|ADJUST\d*|TEST.*|GIFT.*)$")
is_service = df["StockCode"].str.match(service)
df = df[~is_service].copy()

# Строки с ценой <= 0 (бесплатные списания, bad debt) выручки не дают
df = df[df["Price"] > 0].copy()

df["Revenue"] = df["Quantity"] * df["Price"]
df["IsReturn"] = df["Invoice"].str.upper().str.startswith("C") | (df["Quantity"] < 0)
sales = df[~df["IsReturn"]].copy()           # только продажи (без возвратов)

# q1: чистая выручка = продажи + возвраты (возвраты с отрицательным знаком)
q1 = round(float(df["Revenue"].sum()), 2)

# Заказ = счёт-продажа (не отмена)
order_date = sales.groupby("Invoice")["InvoiceDate"].min()
order_rev = sales.groupby("Invoice")["Revenue"].sum()

# q2, q3: 2010 год
m2010 = order_date.dt.year == 2010
q2 = int(m2010.sum())
q3 = round(float(order_rev[m2010].mean()), 2)

# q4: доля покупателей с >= 2 заказами (только с известным Customer ID)
s_c = sales.dropna(subset=["Customer ID"])
orders_per_cust = s_c.groupby("Customer ID")["Invoice"].nunique()
q4 = round(float((orders_per_cust >= 2).mean() * 100), 2)

# q5, q6: декабрь/ноябрь 2011 (чистая выручка, с учётом возвратов)
ym = df["InvoiceDate"].dt.to_period("M")
dec = df[ym == "2011-12"]
nov = df[ym == "2011-11"]
q5 = str(dec.groupby("StockCode")["Revenue"].sum().idxmax())
dec_rev, nov_rev = dec["Revenue"].sum(), nov["Revenue"].sum()
q6 = round(float((dec_rev / nov_rev - 1) * 100), 2)
last_date = df["InvoiceDate"].max()

# q7: месяц первой покупки каждого покупателя
first_order = s_c.groupby("Customer ID")["InvoiceDate"].min().dt.to_period("M")
new_by_month = first_order.value_counts()
first_month = df["InvoiceDate"].min().to_period("M")
q7_raw = str(new_by_month.idxmax())
q7 = str(new_by_month.drop(first_month, errors="ignore").idxmax())

notes = {
    "q1_net_revenue": (
        f"Сумма Quantity*Price по товарным строкам, включая возвраты (счета 'C' / отрицательное количество). "
        f"Исключены служебные коды (POST, DOT, M, D, BANK CHARGES, AMAZONFEE, ADJUST, TEST, GIFT и др.), строки с Price<=0 "
        f"и {n_dups} полных дублей строк. Строки без Customer ID включены."
    ),
    "q2_orders_2010": (
        "Число уникальных счетов-продаж (без отмен) с датой в 2010 г.; включены заказы без Customer ID "
        "(анонимные), поэтому это заказы, а не обязательно идентифицированные покупатели."
    ),
    "q3_aov_2010": (
        "Выручка продаж (без возвратов) / число заказов 2010 г.; товарные строки, без служебных сборов (почта и т.п.)."
    ),
    "q4_repeat_share": (
        "Только покупатели с известным Customer ID (~четверть строк без ID не учтена). "
        "Период ограничен выгрузкой, поэтому часть покупателей могла сделать повторные заказы вне периода."
    ),
    "q5_top_product_dec_2011": (
        f"Чистая выручка по StockCode (с учётом возвратов); данные за декабрь 2011 неполные — до {last_date:%Y-%m-%d}."
    ),
    "q6_dec_vs_nov_2011": (
        f"Декабрь 2011 неполный (данные до {last_date:%Y-%m-%d}), поэтому снижение — артефакт неполного месяца, "
        f"а не реальное падение спроса. Чистая выручка: ноябрь {nov_rev:.2f}, декабрь {dec_rev:.2f}."
    ),
    "q7_best_new_customers_month": (
        f"Данные начинаются с {first_month}: в первый месяц все покупатели 'новые' по определению (цензурирование слева), "
        f"поэтому он исключён. Без исключения лидером был бы {q7_raw}. Учтены только покупатели с Customer ID."
    ),
}

print(json.dumps({
    "q1_net_revenue": q1,
    "q2_orders_2010": q2,
    "q3_aov_2010": q3,
    "q4_repeat_share": q4,
    "q5_top_product_dec_2011": q5,
    "q6_dec_vs_nov_2011": q6,
    "q7_best_new_customers_month": q7,
    "notes": notes,
}, ensure_ascii=False))