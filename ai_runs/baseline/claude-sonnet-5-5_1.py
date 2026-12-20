import sys
import json
import numpy as np
import pandas as pd

path = sys.argv[1]
df = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str}, low_memory=False)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["Invoice"] = df["Invoice"].astype(str).str.strip()
df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
df["Line"] = df["Quantity"] * df["Price"]
df["Month"] = df["InvoiceDate"].dt.to_period("M")

is_cancel = df["Invoice"].str.startswith("C")
is_adjust = df["Invoice"].str.startswith("A")          # корректировки безнадёжных долгов
is_product = df["StockCode"].str.match(r"^\d{5}")      # исключаем POST, DOT, M, D, BANK CHARGES, AMAZONFEE, ADJUST, TEST, gift_ и т.п.
valid_price = df["Price"] > 0

base = df[is_product & valid_price & ~is_adjust]
sales = base[(~base["Invoice"].str.startswith("C")) & (base["Quantity"] > 0)]
returns = base[base["Invoice"].str.startswith("C") & (base["Quantity"] < 0)]
net = pd.concat([sales, returns])   # возвраты имеют отрицательную Line

# q1
q1 = net["Line"].sum()

# заказы: счета без C/A, с хотя бы одной товарной строкой продажи
orders = sales.groupby("Invoice").agg(date=("InvoiceDate", "min"),
                                      revenue=("Line", "sum"),
                                      cust=("Customer ID", "first"))
# q2, q3
o2010 = orders[orders["date"].dt.year == 2010]
q2 = int(len(o2010))
q3 = float(o2010["revenue"].mean())

# q4
oc = orders.dropna(subset=["cust"])
cnt = oc.groupby("cust").size()
q4 = float((cnt >= 2).mean() * 100)

# q5, q6
nm = net.copy()
dec = nm[nm["Month"] == pd.Period("2011-12")]
nov = nm[nm["Month"] == pd.Period("2011-11")]
q5 = str(dec.groupby("StockCode")["Line"].sum().idxmax())
dec_rev, nov_rev = dec["Line"].sum(), nov["Line"].sum()
q6 = float((dec_rev / nov_rev - 1) * 100)

# q7
first = oc.groupby("cust")["date"].min().dt.to_period("M")
new_by_month = first.value_counts().sort_index()
first_month = df["Month"].min()
q7_raw = str(new_by_month.idxmax())
q7 = str(new_by_month.drop(first_month, errors="ignore").idxmax())

last_date = df["InvoiceDate"].max()
notes = {
    "q1_net_revenue": "Только товарные строки (StockCode начинается с 5 цифр; почтовые, комиссии, DOT, M, gift-ваучеры и т.п. исключены), цена>0, счета 'A' исключены; возвраты (счета 'C') вычтены; строки без Customer ID включены; дубликаты строк не удалялись.",
    "q2_orders_2010": "Число уникальных счетов без C/A с товарной продажей в 2010 г., включая счета без Customer ID (гости).",
    "q3_aov_2010": "Сумма товарных строк счёта (Quantity*Price, без вычета возвратов) в среднем по заказам 2010 г.; доставка и сборы не входят.",
    "q4_repeat_share": "Только покупатели с известным Customer ID; считаются уникальные заказы (без отмен); знаменатель — покупатели хотя бы с одним заказом.",
    "q5_top_product_dec_2011": f"Выручка нетто (с учётом возвратов); данные за декабрь 2011 неполные — до {last_date:%Y-%m-%d}.",
    "q6_dec_vs_nov_2011": f"Декабрь 2011 неполный (данные до {last_date:%Y-%m-%d}), поэтому снижение отражает короткий период, а не реальную динамику месяца целиком. Выручка нетто.",
    "q7_best_new_customers_month": f"Первый месяц данных ({first_month}) исключён: там все существующие клиенты выглядят «новыми» (без истории до начала выгрузки). Без исключения победил бы {q7_raw}. Учитываются только клиенты с Customer ID.",
}

res = {
    "q1_net_revenue": round(float(q1), 2),
    "q2_orders_2010": q2,
    "q3_aov_2010": round(q3, 2),
    "q4_repeat_share": round(q4, 2),
    "q5_top_product_dec_2011": q5,
    "q6_dec_vs_nov_2011": round(q6, 2),
    "q7_best_new_customers_month": q7,
    "notes": notes,
}
print(json.dumps(res, ensure_ascii=False))