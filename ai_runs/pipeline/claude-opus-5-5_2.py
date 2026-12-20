import sys, json
import numpy as np
import pandas as pd

Q = ["q1_net_revenue", "q2_orders_2010", "q3_aov_2010", "q4_repeat_share",
     "q5_top_product_dec_2011", "q6_dec_vs_nov_2011", "q7_best_new_customers_month"]
notes = {k: [] for k in Q}
general = []


def r2(x):
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return None
        return float(round(float(x), 2))
    except Exception:
        return None


path = sys.argv[1]
dtypes = {"Invoice": str, "StockCode": str, "Description": str, "Customer ID": str, "Country": str}
try:
    df = pd.read_csv(path, dtype=dtypes, encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(path, dtype=dtypes, encoding="latin-1")

# нормализация имён столбцов
ren = {}
for c in df.columns:
    k = c.strip().lower().replace("_", " ")
    if k == "customer id" or k == "customerid":
        ren[c] = "Customer ID"
    elif k == "invoiceno" or k == "invoice":
        ren[c] = "Invoice"
    elif k == "unitprice" or k == "price":
        ren[c] = "Price"
    else:
        ren[c] = c.strip()
df = df.rename(columns=ren)

n_raw = len(df)

# 1. Полные повторы строк (на исходных значениях)
dup_mask = df.duplicated(keep="first")
n_dup = int(dup_mask.sum())
df = df[~dup_mask].copy()
general.append(f"Удалено полных повторов строк: {n_dup} из {n_raw} (основная масса — 2010-12-01..09, "
               f"наложение двух годовых выгрузок; остальные ~1-2% трактованы как двойные пробития).")

# 2. Типы
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
bad = df["Quantity"].isna() | df["Price"].isna() | df["InvoiceDate"].isna() | df["Invoice"].isna()
if bad.any():
    general.append(f"Отброшено строк с нечитаемыми Quantity/Price/InvoiceDate/Invoice: {int(bad.sum())}.")
df = df[~bad].copy()

df["Invoice"] = df["Invoice"].astype(str).str.strip()
df["sc"] = df["StockCode"].fillna("").astype(str).str.strip().str.upper()
df["cust"] = pd.to_numeric(df["Customer ID"], errors="coerce")
df["amount"] = df["Quantity"] * df["Price"]  # дробные пенсы сохраняются, округление только в конце

first_ch = df["Invoice"].str[:1]
is_cancel = first_ch == "C"
is_adj = first_ch == "A"
is_regular = df["Invoice"].str.match(r"^\d")
n_other_prefix = int((~is_cancel & ~is_adj & ~is_regular).sum())
if n_other_prefix:
    general.append(f"Строк с прочими префиксами накладной (исключены): {n_other_prefix}.")

# 3. Служебные (нетоварные) коды
SERVICE = {"POST", "DOT", "M", "C2", "C3", "D", "S", "BANK CHARGES", "ADJUST", "ADJUST2",
           "AMAZONFEE", "CRUK", "B", "BANK CHARGE", ""}
is_service = (df["sc"].isin(SERVICE) | df["sc"].str.startswith("GIFT_") | df["sc"].str.startswith("TEST"))
is_product = ~is_service

# 4. Нормализация накладной: одна дата (минимальная) и один покупатель (первый непустой)
ts_per_inv = df.groupby("Invoice")["InvoiceDate"].nunique()
n_multi_ts = int((ts_per_inv > 1).sum())
df["inv_date"] = df.groupby("Invoice")["InvoiceDate"].transform("min")
cust_per_inv = df.groupby("Invoice")["cust"].nunique()
n_multi_cust = int((cust_per_inv > 1).sum())
df["inv_cust"] = df.groupby("Invoice")["cust"].transform("first")
if n_multi_ts:
    general.append(f"Накладных с несколькими временными метками: {n_multi_ts}; дата накладной = минимальная метка.")
if n_multi_cust:
    general.append(f"Накладных с разными Customer ID: {n_multi_cust}; взят первый непустой ID.")

n_frac = int(((df["Price"] * 100) % 1).abs().gt(1e-9).sum())
if n_frac:
    general.append(f"Строк с дробными пенсами в цене: {n_frac}; посчитаны как есть, округление только итогов.")
n_desc_na = int(df["Description"].isna().sum())
if n_desc_na:
    general.append(f"Пустых Description: {n_desc_na} (на расчёт не влияет).")

# 5. Продажи и возвраты товаров
sale = is_regular & (df["Quantity"] > 0) & (df["Price"] > 0) & is_product
ret = is_cancel & (df["Quantity"] < 0) & (df["Price"] > 0) & is_product
S = df[sale]
R = df[ret]
NET = df[sale | ret]

service_sales = float(df[is_regular & is_service & (df["Price"] > 0)]["amount"].sum())
adj_sum = float(df[is_adj]["amount"].sum())

# --- q1
gross = float(S["amount"].sum())
returns = float(R["amount"].sum())
q1 = gross + returns
notes["q1_net_revenue"] += [
    "Нетто = продажи товаров (обычные накладные, Quantity>0, Price>0, без служебных кодов) "
    "+ возвраты товаров по C-накладным (отрицательные суммы).",
    f"Валовые продажи товаров: {r2(gross)}, возвраты: {r2(returns)}.",
    f"Исключены: служебные коды (почтовые сборы, комиссии Amazon, Manual, скидки и т.п.; "
    f"сумма по обычным накладным {r2(service_sales)}), A-накладные списания долга ({r2(adj_sum)}), "
    "строки с нулевой ценой и складские корректировки.",
    "Часть возвратов относится к покупкам до 2009-12 (до начала данных), поэтому нетто слегка занижено.",
]

# --- таблица заказов
orders = S.groupby("Invoice").agg(date=("inv_date", "first"), cust=("inv_cust", "first"),
                                  rev=("amount", "sum"))
orders = orders[orders["rev"] > 0]
o2010 = orders[orders["date"].dt.year == 2010]

# --- q2
q2 = int(len(o2010))
q2_id = int(o2010["cust"].notna().sum())
notes["q2_orders_2010"] += [
    "Заказ = уникальная обычная (не C/A) накладная с хотя бы одной товарной строкой Quantity>0, Price>0; "
    "год по минимальной дате накладной; повторы строк удалены.",
    f"Включены заказы без Customer ID (гостевые); только с идентифицированным покупателем: {q2_id}.",
]

# --- q3
q3 = float(o2010["rev"].mean()) if len(o2010) else None
notes["q3_aov_2010"] += [
    "Средний чек = товарная выручка заказа до возвратов / число заказов 2010 г. (те же заказы, что в q2); "
    "почтовые и прочие служебные строки в чек не входят.",
    f"Только по заказам с Customer ID: {r2(o2010[o2010['cust'].notna()]['rev'].mean()) if q2_id else None}.",
]

# --- q4
oc = orders.dropna(subset=["cust"]).groupby("cust").size()
q4 = float((oc >= 2).mean() * 100) if len(oc) else None
notes["q4_repeat_share"] += [
    f"Доля покупателей с Customer ID и ≥2 различными заказами (обычные накладные с товаром) среди всех "
    f"покупателей с ≥1 заказом ({len(oc)}), %. Отменённые накладные заказами не считаются; гостевые заказы "
    "исключены, т.к. их нельзя привязать к покупателю."
]

# --- q5
dec11 = NET[(NET["inv_date"] >= "2011-12-01") & (NET["inv_date"] < "2012-01-01")]
q5 = None
if len(dec11):
    net_by = dec11.groupby("sc")["amount"].sum()
    q5 = str(net_by.idxmax())
    gross_by = dec11[dec11["Quantity"] > 0].groupby("sc")["amount"].sum()
    g_top = str(gross_by.idxmax()) if len(gross_by) else None
    notes["q5_top_product_dec_2011"].append(
        "Выручка по нетто (продажи минус возвраты в декабре 2011). Декабрь неполный — данные до 2011-12-09.")
    if g_top != q5:
        notes["q5_top_product_dec_2011"].append(
            f"Наивный валовой лидер — {g_top} ({r2(gross_by.max())}), но его крупная продажа отменена в тот же "
            f"день (C-накладная), поэтому он не учитывается; нетто-лидер {q5} ({r2(net_by.max())}).")

# --- q6
max_ts = df["InvoiceDate"].max()


def net_between(a, b):
    m = (NET["inv_date"] >= a) & (NET["inv_date"] <= b)
    return float(NET.loc[m, "amount"].sum())


dec_start, nov_start = pd.Timestamp("2011-12-01"), pd.Timestamp("2011-11-01")
dec_cmp = net_between(dec_start, max_ts)
nov_cut = max_ts - pd.DateOffset(months=1)
nov_cmp = net_between(nov_start, nov_cut)
nov_full = net_between(nov_start, pd.Timestamp("2011-11-30 23:59:59"))
q6 = (dec_cmp / nov_cmp - 1) * 100 if nov_cmp else None
naive = (dec_cmp / nov_full - 1) * 100 if nov_full else None
dec_days = (max_ts.normalize() - dec_start).days + 1
daily = ((dec_cmp / dec_days) / (nov_full / 30) - 1) * 100 if nov_full else None
notes["q6_dec_vs_nov_2011"] += [
    f"Декабрь 2011 в данных неполный (последняя запись {max_ts}). Основной ответ — честное сравнение "
    f"сопоставимых периодов: 1–{max_ts.day} декабря до {max_ts.time()} vs 1 ноября – {nov_cut} "
    f"(нетто-выручка товаров: {r2(dec_cmp)} vs {r2(nov_cmp)}).",
    f"Наивное сравнение неполного декабря с полным ноябрём ({r2(nov_full)}) дало бы {r2(naive)}% — "
    f"искажено границей данных. По среднедневной выручке: {r2(daily)}%.",
    "Отменённая в тот же день покупка 80995 шт. (581483 / C581484) взаимно погашена в нетто.",
]

# --- q7
first = orders.dropna(subset=["cust"]).groupby("cust")["date"].min()
fm = first.dt.to_period("M").value_counts().sort_index()
data_first_month = df["InvoiceDate"].min().to_period("M")
data_last_month = max_ts.to_period("M")
fm_fair = fm[fm.index != data_first_month]
q7 = str(fm_fair.idxmax()) if len(fm_fair) else (str(fm.idxmax()) if len(fm) else None)
notes["q7_best_new_customers_month"] += [
    "Новый покупатель = Customer ID в месяце его первого обычного заказа с товаром.",
    f"Первый месяц данных {data_first_month} исключён: история до него отсутствует, и все активные "
    f"покупатели выглядят новыми (левая граница когорт). Наивный ответ был бы "
    f"{str(fm.idxmax()) if len(fm) else None} ({int(fm.max()) if len(fm) else 0} чел.); "
    f"честный — {q7} ({int(fm_fair.max()) if len(fm_fair) else 0} чел.).",
    f"Ранние месяцы 2010 г. всё ещё частично завышены (нет истории до 2009-12); "
    f"{data_last_month} неполный.",
]

out = {
    "q1_net_revenue": r2(q1),
    "q2_orders_2010": q2,
    "q3_aov_2010": r2(q3),
    "q4_repeat_share": r2(q4),
    "q5_top_product_dec_2011": q5,
    "q6_dec_vs_nov_2011": r2(q6),
    "q7_best_new_customers_month": q7,
}
gen = " ".join(general)
out["notes"] = {k: (" ".join(v) + " | Общее: " + gen).strip() for k, v in notes.items()}
print(json.dumps(out, ensure_ascii=False))