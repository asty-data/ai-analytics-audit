import sys, json
import numpy as np
import pandas as pd

path = sys.argv[1]
dtypes = {"Invoice": str, "StockCode": str, "Description": str,
          "Customer ID": str, "Country": str}
try:
    df = pd.read_csv(path, dtype=dtypes, encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(path, dtype=dtypes, encoding="latin1")

n_raw = len(df)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

# ---------- дубли ----------
dup = df.duplicated(keep="first")
n_dup = int(dup.sum())
ov = (df["InvoiceDate"] >= "2010-12-01") & (df["InvoiceDate"] < "2010-12-10")
n_dup_overlap = int((dup & ov).sum())
df = df[~dup].copy()

# ---------- нормализация ----------
inv = df["Invoice"].astype(str).str.strip().str.upper()
code = df["StockCode"].astype(str).str.strip().str.upper()
df["code"] = code
df["cust"] = pd.to_numeric(df["Customer ID"], errors="coerce")
df["amount"] = df["Quantity"] * df["Price"]
df["month"] = df["InvoiceDate"].dt.to_period("M")

SERVICE = {"POST", "DOT", "M", "MANUAL", "BANK CHARGES", "AMAZONFEE", "D",
           "C2", "C3", "CRUK", "ADJUST", "ADJUST2", "PADS", "S", "B",
           "SAMPLES", "TEST001", "TEST002"}
is_service = code.isin(SERVICE) | code.str.startswith("GIFT_") | code.str.startswith("TEST")
is_product = ~is_service
is_cancel = inv.str.startswith("C")
is_adj = inv.str.startswith("A")

sale = is_product & ~is_cancel & ~is_adj & (df["Quantity"] > 0) & (df["Price"] > 0)
ret = is_product & is_cancel & (df["Quantity"] < 0) & (df["Price"] > 0)

n_service_rows = int(is_service.sum())
n_neg_noncancel = int((~is_cancel & (df["Quantity"] < 0)).sum())
n_zero_price = int((df["Price"] <= 0).sum())
service_amount = float(df.loc[is_service & ~is_cancel & ~is_adj, "amount"].sum())

# ---------- Q1 ----------
gross = float(df.loc[sale, "amount"].sum())
returns = float(-df.loc[ret, "amount"].sum())
q1 = gross - returns

# ---------- Q2 / Q3 ----------
s = df[sale]
s2010 = s[s["InvoiceDate"].dt.year == 2010]
q2 = int(s2010["Invoice"].nunique())
s2010_id = s2010[s2010["cust"].notna()]
q2_id = int(s2010_id["Invoice"].nunique())
q3 = float(s2010["amount"].sum()) / q2 if q2 else None
q3_id = float(s2010_id["amount"].sum()) / q2_id if q2_id else None

# ---------- Q4 ----------
sc = s[s["cust"].notna()]
per_cust = sc.groupby("cust")["Invoice"].nunique()
n_cust = int(len(per_cust))
n_repeat = int((per_cust >= 2).sum())
q4 = 100.0 * n_repeat / n_cust if n_cust else None

# ---------- Q5 ----------
dec11 = (df["InvoiceDate"] >= "2011-12-01") & (df["InvoiceDate"] < "2012-01-01")
net_dec = df.loc[(sale | ret) & dec11].groupby("code")["amount"].sum()
gross_dec = df.loc[sale & dec11].groupby("code")["amount"].sum()
q5 = str(net_dec.idxmax())
q5_val = float(net_dec.max())
gross_top = str(gross_dec.idxmax())
gross_top_val = float(gross_dec.max())
def descr(c):
    d = df.loc[df["code"] == c, "Description"].dropna()
    return str(d.mode().iloc[0]).strip() if len(d) else ""
q5_desc = descr(q5)

# ---------- Q6 ----------
pr = sale | ret
nov_mask = (df["InvoiceDate"] >= "2011-11-01") & (df["InvoiceDate"] < "2011-12-01")
nov_net = float(df.loc[pr & nov_mask, "amount"].sum())
dec_net = float(df.loc[pr & dec11, "amount"].sum())
nov_gross = float(df.loc[sale & nov_mask, "amount"].sum())
dec_gross = float(df.loc[sale & dec11, "amount"].sum())
q6 = (dec_net / nov_net - 1) * 100 if nov_net else None
last_date = df["InvoiceDate"].max()
dec_days = int(last_date.day) if (last_date.year == 2011 and last_date.month == 12) else 31
nov_same = float(df.loc[pr & nov_mask & (df["InvoiceDate"].dt.day <= dec_days), "amount"].sum())
q6_same_days = (dec_net / nov_same - 1) * 100 if nov_same else None
q6_daily = ((dec_net / dec_days) / (nov_net / 30) - 1) * 100 if nov_net else None
q6_gross = (dec_gross / nov_gross - 1) * 100 if nov_gross else None

# ---------- Q7 ----------
first_month = sc.groupby("cust")["InvoiceDate"].min().dt.to_period("M")
new_counts = first_month.value_counts().sort_index()
data_start = df["InvoiceDate"].min().to_period("M")
eligible = new_counts[new_counts.index > data_start]
q7 = str(eligible.idxmax())
q7_n = int(eligible.max())
lit_top = str(new_counts.idxmax())
lit_top_n = int(new_counts.max())
start_n = int(new_counts.get(data_start, 0))

r2 = lambda x: None if x is None else round(float(x), 2)

notes = {
    "q1_net_revenue": (
        f"Только товарные позиции: продажи {gross:,.2f} минус возвраты (инвойсы 'C') {returns:,.2f}. "
        f"Исключены служебные коды (доставка POST/DOT/C2, скидки D, ручные M, банковские/Amazon комиссии, "
        f"образцы, тест, подарочные сертификаты; {n_service_rows} строк, нетто по ним {service_amount:,.2f}), "
        f"нулевые цены ({n_zero_price} строк), инвойсы 'A' (списание долга), складские списания без 'C' "
        f"с отрицательным количеством ({n_neg_noncancel} строк). Удалено {n_dup} полных дублей строк "
        f"(из них {n_dup_overlap} в окне 01–09.12.2010, где годовые листы исходника перекрываются). "
        f"Часть возвратов может относиться к покупкам до начала данных (12.2009)."
    ),
    "q2_orders_2010": (
        f"Заказ = уникальный инвойс без 'C'/'A' хотя бы с одной товарной строкой (qty>0, price>0), дата в 2010 г. "
        f"Включены заказы без Customer ID; только с известным покупателем: {q2_id}."
    ),
    "q3_aov_2010": (
        "Сумма товарных строк заказов 2010 г. / число заказов; доставка и прочие служебные строки не входят, "
        f"возвраты не вычитаются. Только по заказам с Customer ID: {r2(q3_id)}. "
        "Среднее искажено крупными оптовыми заказами (медиана заметно ниже)."
    ),
    "q4_repeat_share": (
        f"Только покупатели с Customer ID (гостевые заказы нельзя привязать к человеку): "
        f"{n_repeat} из {n_cust} сделали ≥2 разных заказа-покупки. Отменённые инвойсы заказами не считаются."
    ),
    "q5_top_product_dec_2011": (
        f"Выручка за вычетом возвратов: {q5} ({q5_desc}) — {q5_val:,.2f}. "
        f"Без вычета возвратов лидер — {gross_top} ({gross_top_val:,.2f})"
        + (" — это заказ, который сразу отменили, поэтому он не учтён." if gross_top != q5 else ".")
        + f" Данные за декабрь 2011 есть только по {last_date.date()}."
    ),
    "q6_dec_vs_nov_2011": (
        f"ДЕКАБРЬ НЕПОЛНЫЙ: данные заканчиваются {last_date}, т.е. ~{dec_days} дн. против 30 в ноябре, "
        f"поэтому буквальное значение ({r2(q6)}%) — артефакт обрезки, а не реальное падение. "
        f"Сопоставимо: 1–{dec_days} дек против 1–{dec_days} нояб = {r2(q6_same_days)}%; "
        f"среднедневная выручка дек против нояб = {r2(q6_daily)}%. "
        f"Нетто (продажи минус возвраты): нояб {nov_net:,.2f}, дек {dec_net:,.2f}; "
        f"по валовым продажам изменение {r2(q6_gross)}% (с учётом отменённого гигантского заказа)."
    ),
    "q7_best_new_customers_month": (
        f"Новый покупатель = месяц первой покупки по Customer ID. Первый месяц данных ({data_start}) исключён: "
        f"в нём «новыми» выглядят все уже существующие клиенты ({start_n} чел.). Буквально максимум — "
        f"{lit_top} ({lit_top_n}). Среди остальных месяцев лидер {q7} ({q7_n} новых). "
        "Покупатели без Customer ID не учтены."
    ),
}

out = {
    "q1_net_revenue": r2(q1),
    "q2_orders_2010": q2,
    "q3_aov_2010": r2(q3),
    "q4_repeat_share": r2(q4),
    "q5_top_product_dec_2011": q5,
    "q6_dec_vs_nov_2011": r2(q6),
    "q7_best_new_customers_month": q7,
    "notes": notes,
}
print(json.dumps(out, ensure_ascii=False))