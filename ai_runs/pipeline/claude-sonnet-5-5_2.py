import sys, json, re
import numpy as np
import pandas as pd

path = sys.argv[1]
df = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str, "Description": str,
                              "Customer ID": str, "Country": str}, low_memory=False)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df = df.dropna(subset=["InvoiceDate", "Quantity", "Price", "Invoice"]).copy()
df["Invoice"] = df["Invoice"].str.strip()
df["StockCode"] = df["StockCode"].fillna("").str.strip()
cid = pd.to_numeric(df["Customer ID"], errors="coerce")
df["Cust"] = cid.round().astype("Int64")

notes = {}
n_raw = len(df)

# --- 1. Дубли: удаляем только в аномальных днях (>20% дублей) ---
dup = df.duplicated(keep="first")
day = df["InvoiceDate"].dt.date
share = dup.groupby(day).mean()
bad_days = set(share[share > 0.20].index)
drop_mask = dup & day.isin(bad_days)
df = df[~drop_mask].copy()
n_dropped = int(drop_mask.sum())

# --- 2. Нормализация накладных ---
df["IsCancel"] = df["Invoice"].str.startswith("C")
df["IsAdj"] = df["Invoice"].str.startswith("A")
# дата накладной = минимум по накладной (несколько меток времени)
df["InvDate"] = df.groupby("Invoice")["InvoiceDate"].transform("min")
# покупатель накладной = первый непустой (расхождения Customer ID не валят скрипт)
inv_cust = df.dropna(subset=["Cust"]).groupby("Invoice")["Cust"].first()
df["InvCust"] = df["Invoice"].map(inv_cust)

is_product = df["StockCode"].str.match(r"^\d{5}[A-Za-z]*$")
valid = is_product & (df["Price"] > 0) & (~df["IsAdj"])
p = df[valid].copy()
p["Rev"] = p["Quantity"] * p["Price"]            # дробные пенсы не округляем построчно
sales = p[(~p["IsCancel"]) & (p["Quantity"] > 0)]  # строки продаж

res = {}

# q1
res["q1_net_revenue"] = round(float(p["Rev"].sum()), 2)
notes["q1_net_revenue"] = (
    f"Только товарные коды (5 цифр + буквы), цена>0, без накладных A; возвраты (C) вычтены. "
    f"Почтовые/служебные коды, Manual, Discount, комиссии исключены. Удалено {n_dropped} полных дублей "
    f"в днях с долей дублей >20% (наложение выгрузок в декабре 2010). Включены и строки без Customer ID.")

# q2
s2010 = sales[(sales["InvDate"].dt.year == 2010) & sales["InvCust"].notna()]
res["q2_orders_2010"] = int(s2010["Invoice"].nunique())
notes["q2_orders_2010"] = ("Заказ = уникальная накладная продажи (не C) с товарными строками, "
                           "дата накладной = минимальная метка времени; только покупатели с Customer ID. "
                           "Накладные гостей без ID не учтены.")

# q3
s3 = sales[sales["InvDate"].dt.year == 2010]
per_inv = s3.groupby("Invoice")["Rev"].sum()
res["q3_aov_2010"] = round(float(per_inv.mean()), 2) if len(per_inv) else None
notes["q3_aov_2010"] = ("Средняя товарная выручка на накладную продажи 2010 года до вычета возвратов; "
                        "включены накладные без Customer ID, поэтому число заказов больше, чем в q2.")

# q4
cs = sales.dropna(subset=["InvCust"])
cnt = cs.groupby("InvCust")["Invoice"].nunique()
res["q4_repeat_share"] = round(float((cnt >= 2).mean() * 100), 2) if len(cnt) else None
notes["q4_repeat_share"] = ("Доля покупателей с >=2 различными накладными продаж среди покупателей с хотя бы одним заказом. "
                            "Окно 2009-12…2011-12 конечно: ранние покупатели имеют больше времени на повтор, "
                            "поздние (2011) недонаблюдены, оценка смещена. Гости без ID исключены.")

# q5
dec = p[(p["InvDate"] >= "2011-12-01") & (p["InvDate"] < "2012-01-01")]
byprod = dec.groupby("StockCode")["Rev"].sum()
res["q5_top_product_dec_2011"] = str(byprod.idxmax()) if len(byprod) else None
notes["q5_top_product_dec_2011"] = ("Нетто-выручка (продажи минус возвраты) по StockCode за доступную часть декабря 2011 (до 9 числа). "
                                    "Нетто нужно, потому что партия 23843 на 80995 шт. продана и отменена в тот же день; "
                                    "по валовым продажам она дала бы ложного лидера.")

# q6
last = p["InvDate"].max() if len(p) else df["InvDate"].max()
cur_start = pd.Timestamp("2011-12-01")
prev_start = pd.Timestamp("2011-11-01")
span = last - cur_start
cur = p[(p["InvDate"] >= cur_start) & (p["InvDate"] <= last)]["Rev"].sum()
prev_same = p[(p["InvDate"] >= prev_start) & (p["InvDate"] <= prev_start + span)]["Rev"].sum()
prev_full = p[(p["InvDate"] >= prev_start) & (p["InvDate"] < cur_start)]["Rev"].sum()
res["q6_dec_vs_nov_2011"] = round(float((cur / prev_same - 1) * 100), 2) if prev_same else None
naive = round(float((cur / prev_full - 1) * 100), 2) if prev_full else None
notes["q6_dec_vs_nov_2011"] = (
    f"Декабрь 2011 неполный (данные до {last}). Сравнение честное: декабрь с 1-го до {last} против ноября за тот же "
    f"интервал (с 1-го до того же дня и времени). Наивное сравнение с полным ноябрём дало бы {naive}% и "
    f"было бы искажено неполным месяцем. Нетто-выручка по товарным кодам.")

# q7
first = cs.groupby("InvCust")["InvDate"].min()
fm = first.dt.to_period("M")
vc = fm.value_counts()
vc = vc[(vc.index > pd.Period("2009-12")) & (vc.index < pd.Period("2011-12"))]
res["q7_best_new_customers_month"] = str(vc.idxmax()) if len(vc) else None
notes["q7_best_new_customers_month"] = (
    "Новый покупатель = месяц первой накладной продажи с Customer ID. 2009-12 исключён: это левая граница, "
    "где все активные покупатели выглядят «новыми» (когорта не отличима от уже существующих). "
    "2011-12 исключён как неполный месяц. Диапазон сравнения 2010-01…2011-11.")

res["notes"] = notes
res["notes"]["_data_quality"] = (f"Строк после чтения: {n_raw}; удалено дублей в аномальных днях: {n_dropped}; "
                                 f"аномальных дней: {len(bad_days)}.")

def conv(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    return str(o)

print(json.dumps(res, ensure_ascii=False, default=conv))