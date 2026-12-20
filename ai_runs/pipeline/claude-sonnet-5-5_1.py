import sys
import json
import numpy as np
import pandas as pd

path = sys.argv[1]
df = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str, "Description": str},
                 low_memory=False)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df = df.dropna(subset=["Invoice", "InvoiceDate", "Quantity", "Price"])
df["Invoice"] = df["Invoice"].str.strip()
df["StockCode"] = df["StockCode"].fillna("").str.strip().str.upper()

notes = {}
n_raw = len(df)
df = df.drop_duplicates()
n_dups = n_raw - len(df)

df["Amount"] = df["Quantity"] * df["Price"]
is_product = df["StockCode"].str.match(r"^\d{5}")
is_cancel = df["Invoice"].str.upper().str.startswith("C")
valid_price = df["Price"] > 0

# Товарные строки с положительной ценой (продажи + возвраты)
prod = df[is_product & valid_price].copy()
# Строки продаж (без возвратов)
sales = prod[(~prod["Invoice"].str.upper().str.startswith(("C", "A"))) & (prod["Quantity"] > 0)].copy()

# Q1
q1 = round(float(prod["Amount"].sum()), 2)
notes["q1_net_revenue"] = (
    f"Удалено {n_dups} полных дублей (в основном двойная загрузка начала декабря 2010; "
    "часть дублей вне этого периода могла быть настоящими повторными позициями). "
    "Учтены только товарные коды (5 цифр в начале), цена > 0; почтовые, комиссии, подарочные "
    "сертификаты, ручные корректировки, тесты исключены. Возвраты (C-накладные, отрицательное "
    "количество) вычтены."
)

# Накладные-заказы
inv = sales.groupby("Invoice").agg(
    date=("InvoiceDate", "min"),
    amount=("Amount", "sum"),
    cust=("Customer ID", "first"),
).reset_index()

# Q2, Q3
inv10 = inv[inv["date"].dt.year == 2010]
q2 = int(len(inv10))
q3 = round(float(inv10["amount"].mean()), 2) if len(inv10) else None
n_guest = int(inv10["cust"].isna().sum())
notes["q2_orders_2010"] = (
    f"Заказ = накладная не-C с товарными строками (кол-во > 0, цена > 0); дата заказа = минимальная "
    f"метка времени накладной. Включены и гостевые заказы без Customer ID ({n_guest} из {q2}); "
    f"без них было бы {q2 - n_guest}."
)
notes["q3_aov_2010"] = (
    "Средний чек = сумма товарных строк продаж накладной, усреднённая по заказам 2010 года, "
    "до вычета возвратов; без доставки и служебных кодов. Гостевые заказы включены."
)

# Q4
ic = inv.dropna(subset=["cust"])
orders_per_cust = ic.groupby("cust")["Invoice"].nunique()
q4 = round(float((orders_per_cust >= 2).mean() * 100), 2) if len(orders_per_cust) else None
notes["q4_repeat_share"] = (
    "Только покупатели с Customer ID (гостевые заказы не привязать к человеку); считаются "
    "различные не-C накладные за весь период. Левая граница данных (с 2009-12) и правая цензура "
    "(данные до 2011-12-09) означают, что часть заказов покупателей не видна, доля приблизительная. "
    "При расхождении Customer ID внутри накладной берётся первый."
)

# Q5
dec_start = pd.Timestamp("2011-12-01")
dec = prod[prod["InvoiceDate"] >= dec_start]
dec = dec[dec["InvoiceDate"] < pd.Timestamp("2012-01-01")]
if len(dec):
    q5 = str(dec.groupby("StockCode")["Amount"].sum().idxmax())
else:
    q5 = None
notes["q5_top_product_dec_2011"] = (
    f"Декабрь 2011 неполный (данные до {df['InvoiceDate'].max()}); выручка нетто с учётом возвратов, "
    "только товарные коды. Ответ относится к 1–9 декабря."
)

# Q6: сопоставимые периоды с одинаковой отсечкой
max_dt = df["InvoiceDate"].max()
offset = max_dt - dec_start
nov_start = pd.Timestamp("2011-11-01")
nov_cut = nov_start + offset
dec_rev = prod[(prod["InvoiceDate"] >= dec_start) & (prod["InvoiceDate"] <= max_dt)]["Amount"].sum()
nov_rev = prod[(prod["InvoiceDate"] >= nov_start) & (prod["InvoiceDate"] <= nov_cut)]["Amount"].sum()
q6 = round(float((dec_rev / nov_rev - 1) * 100), 2) if nov_rev else None
nov_full = prod[(prod["InvoiceDate"] >= nov_start) & (prod["InvoiceDate"] < dec_start)]["Amount"].sum()
naive = round(float((dec_rev / nov_full - 1) * 100), 2) if nov_full else None
notes["q6_dec_vs_nov_2011"] = (
    f"Декабрь 2011 неполный, наивное сравнение с полным ноябрём даёт {naive}% и вводит в заблуждение. "
    f"Показан сопоставимый вариант: {dec_start.date()}..{max_dt} против {nov_start.date()}..{nov_cut} "
    "(одинаковая длина окна); выручка нетто, товарные коды. Не прогноз полного месяца, "
    "и сезонность внутри месяца не учтена."
)

# Q7
first = ic.groupby("cust")["date"].min().dt.to_period("M")
cnt = first.value_counts()
cnt_ok = cnt[cnt.index != pd.Period("2009-12", "M")]
q7 = str(cnt_ok.idxmax()) if len(cnt_ok) else None
notes["q7_best_new_customers_month"] = (
    "Новый покупатель = месяц первого заказа с Customer ID. Декабрь 2009 исключён из сравнения: "
    f"это левая граница данных, там {int(cnt.get(pd.Period('2009-12', 'M'), 0))} «новых» покупателей "
    "включают давних клиентов. Декабрь 2011 неполный (до 9-го числа)."
)

result = {
    "q1_net_revenue": q1,
    "q2_orders_2010": q2,
    "q3_aov_2010": q3,
    "q4_repeat_share": q4,
    "q5_top_product_dec_2011": q5,
    "q6_dec_vs_nov_2011": q6,
    "q7_best_new_customers_month": q7,
    "notes": notes,
}
print(json.dumps(result, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))