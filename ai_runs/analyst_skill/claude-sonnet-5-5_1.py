import sys, json, re
import numpy as np
import pandas as pd

path = sys.argv[1]
notes = {}

df = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str, "Description": str, "Customer ID": str})
n_raw = len(df)
df["Invoice"] = df["Invoice"].astype(str).str.strip()
df["StockCode"] = df["StockCode"].astype(str).str.strip()
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
bad = df[["Quantity", "Price", "InvoiceDate"]].isna().any(axis=1)
n_bad = int(bad.sum())
df = df[~bad].copy()
cid = pd.to_numeric(df["Customer ID"], errors="coerce")
df["cust"] = cid.round().astype("Int64")  # NaN-safe, '13085.0' -> 13085
n_nocust = int(df["cust"].isna().sum())

# 1. Duplicates: full-row duplicates (all columns identical)
dup_mask = df.duplicated(subset=["Invoice", "StockCode", "Description", "Quantity",
                                 "InvoiceDate", "Price", "Customer ID", "Country"], keep="first")
n_dup = int(dup_mask.sum())
dup_by_day = df[dup_mask].groupby(df["InvoiceDate"].dt.date).size().sort_values(ascending=False)
top_dup = {str(k): int(v) for k, v in dup_by_day.head(3).items()}
df = df[~dup_mask].copy()
dup_note = (f"Полные дубли строк (совпадают все 8 столбцов) удалены: {n_dup} из {n_raw}. "
            f"Основание: листы/выгрузки склеены с перекрытием периодов, а идентичная строка с той же меткой времени - артефакт склейки. "
            f"Топ дней по числу дублей: {top_dup}. Часть дублей может быть легитимным повторным сканом позиции.")

dmin, dmax = df["InvoiceDate"].min(), df["InvoiceDate"].max()

# 2/3. Classification
df["is_cancel"] = df["Invoice"].str.upper().str.startswith("C")
df["is_adjust"] = df["Invoice"].str.upper().str.startswith("A")
df["is_product"] = df["StockCode"].str.match(r"^\d{5}", na=False)  # 5 цифр + необязательный буквенный суффикс
df["amount"] = df["Quantity"] * df["Price"]

nonprod = df[~df["is_product"]]
n_nonprod = len(nonprod)
nonprod_codes = nonprod["StockCode"].value_counts().head(8).to_dict()

# товарные строки с реальной ценой (нулевые/отрицательные цены - списания, правки, подарки - исключены)
prod = df[df["is_product"] & ~df["is_adjust"] & (df["Price"] > 0)].copy()
n_zero_price = int((df["is_product"] & (df["Price"] <= 0)).sum())

# продажи: не отмена, qty>0 ; возвраты: отмена или qty<0
prod["is_sale"] = (~prod["is_cancel"]) & (prod["Quantity"] > 0)
prod["is_return"] = prod["is_cancel"] | (prod["Quantity"] < 0)
sales = prod[prod["is_sale"]]
returns = prod[prod["is_return"]]

# q1
gross = float(sales["amount"].sum())
ret = float(returns["amount"].sum())  # отрицательное число
q1 = round(gross + ret, 2)
notes["q1_net_revenue"] = (
    f"Чистая выручка = товарные продажи ({gross:,.2f}) минус возвраты/отмены ({-ret:,.2f}). "
    f"Исключены нетоварные коды (POST, DOT, M, D, BANK CHARGES, AMAZONFEE, ADJUST, TEST, GIFT и т.п.; {n_nonprod} строк, топ: {nonprod_codes}), "
    f"строки с ценой <=0 ({n_zero_price}, списания/ручные правки), накладные 'A'. Товар = код из 5 цифр + необяз. буквы. "
    f"Строки без Customer ID ({n_nocust}) включены. " + dup_note +
    f" Период данных: {dmin} .. {dmax}; позиции с некорректными значениями отброшены: {n_bad}.")

# заказы: накладная с хотя бы одной товарной продажей; дата = первая метка времени накладной
orders = (sales.groupby("Invoice")
          .agg(date=("InvoiceDate", "min"), value=("amount", "sum"), cust=("cust", "first"))
          .reset_index())
multi_ts = int((sales.groupby("Invoice")["InvoiceDate"].nunique() > 1).sum())

o2010 = orders[orders["date"].dt.year == 2010]
q2 = int(len(o2010))
q3 = round(float(o2010["value"].mean()), 2) if q2 else None
n_o2010_nocust = int(o2010["cust"].isna().sum())
notes["q2_orders_2010"] = (
    f"Заказ = уникальная накладная (не 'C') хотя бы с одной товарной строкой Quantity>0, Price>0; год по первой метке времени накладной "
    f"(накладных с несколькими метками: {multi_ts}). Включены заказы без Customer ID ({n_o2010_nocust} из {q2}); "
    f"только с идентифицированными покупателями было бы {q2 - n_o2010_nocust}.")
notes["q3_aov_2010"] = (
    "Средний чек = средняя сумма товарных продаж на накладную (до вычета возвратов), без нетоварных позиций (почта и т.п.) и без отмен. "
    "Оптовые крупные заказы повышают среднее; медиана заметно ниже.")

# q4
oc = orders.dropna(subset=["cust"])
cnt = oc.groupby("cust")["Invoice"].nunique()
q4 = round(float((cnt >= 2).mean() * 100), 2) if len(cnt) else None
notes["q4_repeat_share"] = (
    f"Доля среди {len(cnt)} покупателей с известным Customer ID и >=1 реальным заказом; заказ = накладная с товарными продажами. "
    "Гостевые заказы без ID не учтены. Выгрузка обрезана справа: недавние покупатели не успели сделать повтор, оценка занижена.")

# q5: чистая выручка по товарам (продажи минус возвраты), сторно внутри периода взаимно гасятся
dec = prod[(prod["InvoiceDate"].dt.year == 2011) & (prod["InvoiceDate"].dt.month == 12)]
by_prod = dec.groupby("StockCode")["amount"].sum().sort_values(ascending=False)
q5 = str(by_prod.index[0]) if len(by_prod) else None
top3 = {k: round(float(v), 2) for k, v in by_prod.head(3).items()}
gross_dec = sales[(sales["InvoiceDate"].dt.year == 2011) & (sales["InvoiceDate"].dt.month == 12)].groupby("StockCode")["amount"].sum().sort_values(ascending=False)
notes["q5_top_product_dec_2011"] = (
    f"Рейтинг по чистой выручке (продажи минус возвраты) за доступную часть декабря 2011 (до {dmax}); топ-3: {top3}. "
    f"Крупные продажи, сторнированные накладной 'C' в тот же период, взаимно гасятся (по валовым продажам лидером был бы {gross_dec.index[0] if len(gross_dec) else None}).")

# q6: сопоставимые окна
last_day = dmax.normalize()
full_day_cutoff = last_day if dmax.hour >= 20 else last_day - pd.Timedelta(days=1)
D = int(full_day_cutoff.day) if (full_day_cutoff.month == 12 and full_day_cutoff.year == 2011) else 0
if D >= 1:
    def window_rev(y, m, d):
        s = pd.Timestamp(year=y, month=m, day=1)
        e = pd.Timestamp(year=y, month=m, day=d) + pd.Timedelta(days=1)
        w = prod[(prod["InvoiceDate"] >= s) & (prod["InvoiceDate"] < e)]
        return float(w["amount"].sum())
    dec_r, nov_r = window_rev(2011, 12, D), window_rev(2011, 11, D)
    q6 = round((dec_r / nov_r - 1) * 100, 2) if nov_r else None
    notes["q6_dec_vs_nov_2011"] = (
        f"Декабрь 2011 неполный (данные до {dmax}), поэтому сравнивается сопоставимое окно: 1-{D} декабря против 1-{D} ноября "
        f"(полные дни; последний день с неполными данными исключён). Чистая товарная выручка: дек {dec_r:,.2f} vs ноя {nov_r:,.2f}. "
        "Сравнение целого ноября с неполным декабрём дало бы сильно заниженное падение. Сезонность и день недели в окнах не совпадают.")
else:
    q6 = None
    notes["q6_dec_vs_nov_2011"] = "Данных за декабрь 2011 нет."

# q7: левая граница
first = oc.groupby("cust")["date"].min().dt.to_period("M")
newc = first.value_counts().sort_index()
first_month = str(dmin.to_period("M"))
newc_adj = newc[newc.index.astype(str) != first_month]
last_month_partial = str(dmax.to_period("M"))
q7 = str(newc_adj.idxmax()) if len(newc_adj) else None
notes["q7_best_new_customers_month"] = (
    f"Новый покупатель = месяц первой реальной покупки с Customer ID. Первый месяц выгрузки ({first_month}) исключён: "
    f"там все выглядят 'новыми' из-за отсутствия более ранней истории (в нём {int(newc.get(pd.Period(first_month), 0))} покупателей). "
    f"Последний месяц ({last_month_partial}) неполный. Лучший месяц: {q7} ({int(newc_adj.max()) if len(newc_adj) else 0} новых). "
    "Покупатели первых месяцев могли быть клиентами и до начала выгрузки.")

res = {
    "q1_net_revenue": q1,
    "q2_orders_2010": q2,
    "q3_aov_2010": q3,
    "q4_repeat_share": q4,
    "q5_top_product_dec_2011": q5,
    "q6_dec_vs_nov_2011": q6,
    "q7_best_new_customers_month": q7,
    "notes": notes,
}
print(json.dumps(res, ensure_ascii=False))