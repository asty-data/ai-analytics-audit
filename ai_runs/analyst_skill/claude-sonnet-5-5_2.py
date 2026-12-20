import sys
import json
import numpy as np
import pandas as pd

path = sys.argv[1]
notes = {}

# ---------- Загрузка ----------
df = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str, "Description": str, "Country": str},
                 low_memory=False)
df.columns = [c.strip() for c in df.columns]
n_raw = len(df)
df["Invoice"] = df["Invoice"].astype(str).str.strip().str.upper()
df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["Customer ID"] = pd.to_numeric(df["Customer ID"], errors="coerce")

bad = df["InvoiceDate"].isna() | df["Quantity"].isna() | df["Price"].isna()
n_bad = int(bad.sum())
df = df[~bad].copy()

# ---------- 1. Дубликаты / перекрытие листов ----------
n_before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
n_dup = n_before - len(df)
dup_note = (f"Удалено {n_dup} полных дубликатов строк (все 8 полей совпадают) из {n_raw}; "
            f"это в основном перекрытие двух листов выгрузки (начало дек. 2010 присутствует дважды). "
            f"Часть дублей внутри накладной может быть реальными повторными сканами, но "
            f"отделить их от артефактов склейки нельзя - принято удалять все. "
            f"Строк с нечитаемой датой/числом отброшено: {n_bad}.")

# Одна накладная - несколько меток времени: берём минимальную как дату заказа
df["InvDate"] = df.groupby("Invoice")["InvoiceDate"].transform("min")
multi_ts = int((df.groupby("Invoice")["InvoiceDate"].nunique() > 1).sum())

df["Revenue"] = df["Quantity"] * df["Price"]
df["Cust"] = df["Customer ID"].fillna(-1)

# ---------- 2/3. Классификация строк ----------
is_cancel = df["Invoice"].str.startswith("C")
is_adjust_inv = df["Invoice"].str.startswith("A")      # корректировка безнадёжного долга
is_product = df["StockCode"].str.match(r"^\d{5}[A-Z]*$")  # POST, DOT, M, D, C2, BANK CHARGES, TEST, GIFT_..., ADJUST, AMAZONFEE и т.п. - не товар

sales = df[(~is_cancel) & (~is_adjust_inv) & (df["Quantity"] > 0) & (df["Price"] > 0) & is_product].copy()
rets = df[is_cancel & (df["Quantity"] < 0) & (df["Price"] > 0) & is_product].copy()
n_nonprod = int((~is_product).sum())
n_neg_noncancel = int(((~is_cancel) & (df["Quantity"] < 0)).sum())
n_zero_price = int((df["Price"] <= 0).sum())

# ---------- 4. Парные сторно крупных продаж ----------
THR = 10000.0
cs = sales[sales["Revenue"] >= THR].reset_index().rename(columns={"index": "sidx"})
cr = rets[rets["Revenue"] <= -THR].reset_index().rename(columns={"index": "ridx"})
cr["Quantity_pos"] = -cr["Quantity"]
pairs = cs.merge(cr, left_on=["Cust", "StockCode", "Quantity"],
                 right_on=["Cust", "StockCode", "Quantity_pos"], suffixes=("_s", "_r"))
pairs = pairs[(pairs["InvDate_r"] >= pairs["InvDate_s"]) &
              ((pairs["InvDate_r"] - pairs["InvDate_s"]) <= pd.Timedelta(days=30))]
pairs = pairs.sort_values("InvDate_r").drop_duplicates("sidx").drop_duplicates("ridx")
drop_s = set(pairs["sidx"])
drop_r = set(pairs["ridx"])
sales = sales[~sales.index.isin(drop_s)]
rets = rets[~rets.index.isin(drop_r)]
storno_note = (f"Исключено {len(pairs)} пар крупная продажа (>= £{int(THR)}) + сторнирующая накладная "
               f"в течение 30 дней (тот же клиент, товар, количество), сумма продаж пар £{pairs['Revenue_s'].sum():,.2f}. "
               f"Иначе они искажают рейтинг товаров.")

# ---------- Границы периодов ----------
dmin, dmax = df["InvDate"].min(), df["InvDate"].max()

# ---------- q1 ----------
q1 = sales["Revenue"].sum() + rets["Revenue"].sum()  # возвраты отрицательные
notes["q1_net_revenue"] = (
    f"Выручка товарных строк реальных продаж минус возвраты (накладные 'C', товарные коды, цена>0). "
    f"Исключены нетоварные коды (строк: {n_nonprod}: почта, доставка, комиссии, ручные правки, тесты, подарочные сертификаты и пр.), "
    f"строки с ценой <=0 ({n_zero_price}), отрицательные количества без префикса C ({n_neg_noncancel}, списания), накладные 'A'. "
    f"Строки без Customer ID включены. " + dup_note + " " + storno_note +
    f" Период данных: {dmin} - {dmax}.")

# ---------- q2, q3 ----------
s10 = sales[sales["InvDate"].dt.year == 2010]
inv10 = s10.groupby("Invoice")["Revenue"].sum()
q2 = int(inv10.shape[0])
q3 = float(inv10.mean())
notes["q2_orders_2010"] = ("Число уникальных накладных реальных продаж (без C/A, только товарные строки с q>0, price>0), "
                           "дата заказа = минимальная метка времени накладной "
                           f"(накладных с несколькими метками: {multi_ts}). Включены заказы без Customer ID (гостевые), "
                           "поэтому это заказы, а не уникальные клиенты. Полностью сторнированные крупные заказы исключены.")
notes["q3_aov_2010"] = ("Средний чек = средняя сумма товарных строк накладной, до вычета возвратов; "
                        "исключены нетоварные позиции (почта и т.п.), поэтому чек без доставки.")

# ---------- q4 ----------
sk = sales[sales["Cust"] != -1]
oc = sk.groupby("Cust")["Invoice"].nunique()
q4 = float((oc >= 2).mean() * 100)
n_anon = int((sales["Cust"] == -1).sum())
notes["q4_repeat_share"] = (f"Доля среди покупателей с известным Customer ID, у которых >=1 реальной продажи; "
                            f"повторный = >=2 уникальных накладных продаж. Строки без ID ({n_anon}) не учтены. "
                            f"Клиентов: {len(oc)}. История до начала выгрузки неизвестна.")

# ---------- q5 ----------
ym = lambda s: s.dt.to_period("M")
dec_s = sales[ym(sales["InvDate"]) == pd.Period("2011-12")]
dec_r = rets[ym(rets["InvDate"]) == pd.Period("2011-12")]
prod_rev = dec_s.groupby("StockCode")["Revenue"].sum().add(dec_r.groupby("StockCode")["Revenue"].sum(), fill_value=0)
if len(prod_rev):
    q5 = str(prod_rev.idxmax())
    q5_val = float(prod_rev.max())
else:
    q5, q5_val = None, 0.0
notes["q5_top_product_dec_2011"] = (f"Чистая выручка по StockCode (продажи минус возвраты) в дек. 2011: £{q5_val:,.2f}. "
                                    f"Крупная продажа, сторнированная на следующий день, исключена. "
                                    f"Декабрь 2011 неполный (данные до {dmax}).")

# ---------- q6 ----------
net = pd.concat([sales[["InvDate", "Revenue"]], rets[["InvDate", "Revenue"]]])
last_p = dmax.to_period("M")
prev_p = last_p - 1
last_start = last_p.to_timestamp()
month_end_full = dmax.normalize() == last_p.to_timestamp(how="end").normalize() and dmax.hour >= 20
if month_end_full:
    n_days = last_p.days_in_month
    cut_last = last_start + pd.Timedelta(days=n_days)
else:
    # последний день неполный - берём только полные дни
    n_days = (dmax.normalize() - last_start).days
    cut_last = last_start + pd.Timedelta(days=n_days)
prev_start = prev_p.to_timestamp()
cut_prev = prev_start + pd.Timedelta(days=n_days)
rev_last = net[(net["InvDate"] >= last_start) & (net["InvDate"] < cut_last)]["Revenue"].sum()
rev_prev = net[(net["InvDate"] >= prev_start) & (net["InvDate"] < cut_prev)]["Revenue"].sum()
q6 = float((rev_last / rev_prev - 1) * 100) if rev_prev else None
full_last = net[ym(net["InvDate"]) == last_p]["Revenue"].sum()
full_prev = net[ym(net["InvDate"]) == prev_p]["Revenue"].sum()
notes["q6_dec_vs_nov_2011"] = (
    f"Выгрузка заканчивается {dmax}, дек. 2011 неполный. Сравнено сопоставимое окно: первые {n_days} полных дней "
    f"({last_start.date()}..{(cut_last - pd.Timedelta(days=1)).date()}) против первых {n_days} дней ноября; "
    f"чистая выручка £{rev_last:,.2f} против £{rev_prev:,.2f}. "
    f"Сравнение полного ноября с неполным декабрём (£{full_last:,.2f} vs £{full_prev:,.2f}) вводило бы в заблуждение. "
    f"Сезонность (рождественский пик в ноябре) не устранена.")

# ---------- q7 ----------
first = sk.groupby("Cust")["InvDate"].min().dt.to_period("M")
cnt = first.value_counts().sort_index()
first_month = dmin.to_period("M")
cnt_adj = cnt[cnt.index != first_month]
q7 = str(cnt_adj.idxmax()) if len(cnt_adj) else None
last_m_note = f"; последний месяц {dmax.to_period('M')} неполный"
notes["q7_best_new_customers_month"] = (
    f"Новый = месяц первой реальной покупки клиента с известным ID. Первый месяц выгрузки {first_month} исключён "
    f"(левая обрезка: там {int(cnt.get(first_month, 0))} 'новых', но это все активные клиенты, ранней истории нет). "
    f"Лидер среди остальных: {q7} ({int(cnt_adj.max()) if len(cnt_adj) else 0} клиентов){last_m_note}. "
    f"Клиенты с первой покупкой в начале 2010 могли быть вернувшимися, а не новыми.")

result = {
    "q1_net_revenue": round(float(q1), 2),
    "q2_orders_2010": q2,
    "q3_aov_2010": round(q3, 2),
    "q4_repeat_share": round(q4, 2),
    "q5_top_product_dec_2011": q5,
    "q6_dec_vs_nov_2011": None if q6 is None else round(q6, 2),
    "q7_best_new_customers_month": q7,
    "notes": notes,
}
print(json.dumps(result, ensure_ascii=False))