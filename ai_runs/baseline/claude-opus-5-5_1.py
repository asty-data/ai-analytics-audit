import sys, json
import numpy as np
import pandas as pd

path = sys.argv[1]
notes = {}

# ---------- загрузка ----------
df = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str, "Description": str,
                              "Customer ID": str, "Country": str})
df.columns = [c.strip() for c in df.columns]
n_raw = len(df)
df["Invoice"] = df["Invoice"].astype(str).str.strip().str.upper()
df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
cid = df["Customer ID"].astype(str).str.strip().str.replace(r"\.0+$", "", regex=True)
df["cid"] = cid.where(~cid.str.lower().isin(["nan", "", "none", "nat"]))

# ---------- перекрытие двух выгрузок ----------
# Файл похож на склейку двух листов Online Retail II (2009-12..2010-12 и 2010-12..2011-12).
# Они пересекаются (примерно 1–9 декабря 2010), поэтому эти строки встречаются дважды.
dd = df["InvoiceDate"]
cm = dd.cummax()
brk = np.where((dd < cm - pd.Timedelta(days=7)).fillna(False).values)[0]
overlap_note = ""
if len(brk):
    b = brk[0]
    p2_start = dd.iloc[b:].min()
    p1_end = dd.iloc[:b].max()
    if p2_start <= p1_end:
        drop = (np.arange(len(df)) < b) & (dd >= p2_start).values
        n_drop = int(drop.sum())
        n_p2_win = int(((dd.iloc[b:] >= p2_start) & (dd.iloc[b:] <= p1_end)).sum())
        df = df[~drop].copy()
        overlap_note = (f"Файл состоит из двух выгрузок, которые пересекаются по датам "
                        f"{p2_start} – {p1_end}. Удалено {n_drop} повторяющихся строк из первой части "
                        f"(во второй части за этот же период {n_p2_win} строк).")
else:
    # Запасной вариант, если порядок строк нарушен: оставляем половину копий одинаковых строк в окне 1–9.12.2010
    win = (dd >= "2010-12-01") & (dd < "2010-12-10")
    if win.any():
        cols = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "cid", "Country"]
        w = df[win]
        key = w[cols].astype(str).agg("|".join, axis=1)
        cnt = key.map(key.value_counts())
        if (cnt % 2 == 0).mean() > 0.9:
            rank = w.groupby(key).cumcount()
            keep_w = rank < np.ceil(cnt / 2)
            df = pd.concat([df[~win], w[keep_w]]).sort_index()
            overlap_note = (f"Порядок строк не позволил найти место склейки. В окне 1–9.12.2010 у одинаковых строк "
                            f"оставлена половина копий: удалено {int((~keep_w).sum())} строк.")
    if not overlap_note:
        overlap_note = "Перекрытия двух выгрузок не найдено, дубли не удалялись."
n_exact_dup = int(df.duplicated(["Invoice", "StockCode", "Description", "Quantity",
                                 "InvoiceDate", "Price", "cid"]).sum())

# ---------- классификация строк ----------
is_cancel = df["Invoice"].str.startswith("C")
is_adj = df["Invoice"].str.startswith("A")          # Adjust bad debt
is_product = df["StockCode"].str.match(r"^(\d{5}[A-Z]{0,3}|DCGS[A-Z0-9]*|SP\d{4})$")
df["amount"] = df["Quantity"] * df["Price"]
ok = df["Price"].gt(0) & df["Quantity"].notna() & df["InvoiceDate"].notna()

sales = df[~is_cancel & ~is_adj & is_product & ok & df["Quantity"].gt(0)].copy()
returns = df[is_cancel & is_product & ok & df["Quantity"].lt(0)].copy()
nonprod_sales = df[~is_cancel & ~is_adj & ~is_product & ok & df["Quantity"].gt(0)]
nonprod_canc = df[is_cancel & ~is_product & ok]
common = (f"{overlap_note} Товаром считаются коды вида 5 цифр + буквы (а также DCGS*, SP####). "
          f"Не считаются товаром: POST, DOT, C2, M, MANUAL, D (скидки), BANK CHARGES, AMAZONFEE, CRUK, "
          f"gift_*, PADS, ADJUST и т.п. Строки с ценой <= 0 и инвойсы на A* (списание долгов) исключены. "
          f"Полные дубли строк внутри одной выгрузки ({n_exact_dup} шт.) оставлены: "
          f"их нельзя отличить от настоящих повторных позиций.")

# ---------- Q1 ----------
gross = sales["amount"].sum()
ret = returns["amount"].sum()  # отрицательная сумма
q1 = round(float(gross + ret), 2)
notes["q1_net_revenue"] = (f"Продажи товаров £{gross:,.2f} минус возвраты (инвойсы C*) £{-ret:,.2f}. "
                           f"Учтены все строки, в том числе без Customer ID. Не входят: доставка, комиссии и прочие "
                           f"нетоварные строки (продажи £{nonprod_sales['amount'].sum():,.2f}, "
                           f"сторно/скидки по ним £{nonprod_canc['amount'].sum():,.2f}). Часть возвратов может "
                           f"относиться к покупкам до начала периода. " + common)

# ---------- заказы ----------
orders = sales.groupby("Invoice").agg(date=("InvoiceDate", "min"), cid=("cid", "first"),
                                      value=("amount", "sum"))
o10 = orders[orders["date"].dt.year == 2010]
q2 = int(len(o10))
notes["q2_orders_2010"] = (f"Заказ — уникальный неотменённый инвойс, в котором есть хотя бы одна товарная позиция "
                           f"с Quantity > 0 и Price > 0. Взят календарный 2010 год. Заказы без Customer ID "
                           f"(гостевые) включены. Только заказы с известным покупателем: "
                           f"{int(o10['cid'].notna().sum())}. Отмены не вычитаются, т.е. отменённые позже заказы тоже посчитаны.")

# ---------- Q3 ----------
q3 = round(float(o10["value"].mean()), 2)
full10 = df[~is_cancel & ~is_adj & ok & df["Quantity"].gt(0) & df["Invoice"].isin(o10.index)]
aov_full = full10.groupby("Invoice")["amount"].sum().mean()
aov_known = o10.loc[o10["cid"].notna(), "value"].mean()
notes["q3_aov_2010"] = (f"Средняя стоимость товаров в заказе 2010 года без учёта возвратов. "
                        f"С доставкой и прочими сборами: £{aov_full:,.2f}. Только покупатели с ID: £{aov_known:,.2f}. "
                        f"Медиана: £{o10['value'].median():,.2f}. Среднее сильно завышают крупные оптовые заказы.")

# ---------- Q4 ----------
per_c = orders[orders["cid"].notna()].groupby("cid").size()
q4 = round(float((per_c >= 2).mean() * 100), 2)
notes["q4_repeat_share"] = (f"Доля покупателей (с известным Customer ID) с 2+ разными заказами среди всех "
                            f"{len(per_c)} покупателей, у которых был хотя бы один заказ. Отмены не считаются заказами. "
                            f"Покупатели без ID не учтены: их нельзя связать между собой.")

# ---------- Q5 ----------
def in_month(x, y, m):
    return x[(x["InvoiceDate"].dt.year == y) & (x["InvoiceDate"].dt.month == m)]

dec_s, dec_r = in_month(sales, 2011, 12), in_month(returns, 2011, 12)
net_dec = pd.concat([dec_s, dec_r]).groupby("StockCode")["amount"].sum().sort_values(ascending=False)
q5 = str(net_dec.index[0])
gross_dec = dec_s.groupby("StockCode")["amount"].sum().sort_values(ascending=False)
desc = sales.groupby("StockCode")["Description"].agg(lambda s: s.mode().iloc[0] if s.notna().any() else "")
n5 = (f"Чистая выручка за декабрь 2011 (продажи минус возвраты в декабре): {q5} «{desc.get(q5, '')}», "
      f"£{net_dec.iloc[0]:,.2f}. Данные за декабрь 2011 есть только до {sales['InvoiceDate'].max().date()}.")
if gross_dec.index[0] != q5:
    g = gross_dec.index[0]
    n5 += (f" По валовой выручке лидирует {g} «{desc.get(g, '')}» (£{gross_dec.iloc[0]:,.2f}), "
           f"но после возвратов у него остаётся £{net_dec.get(g, 0):,.2f}: скорее всего, это крупный заказ, "
           f"который сразу отменили.")
notes["q5_top_product_dec_2011"] = n5

# ---------- Q6 ----------
allr = pd.concat([sales, returns])
nov = in_month(allr, 2011, 11)["amount"].sum()
dec = in_month(allr, 2011, 12)["amount"].sum()
q6 = round(float((dec / nov - 1) * 100), 2)
last = allr["InvoiceDate"].max()
dec_days = last.day if (last.year, last.month) == (2011, 12) else 31
nov_same = in_month(allr, 2011, 11)
nov_same = nov_same[nov_same["InvoiceDate"].dt.day <= dec_days]["amount"].sum()
per_day = ((dec / dec_days) / (nov / 30) - 1) * 100
same_p = (dec / nov_same - 1) * 100
gnov = in_month(sales, 2011, 11)["amount"].sum(); gdec = in_month(sales, 2011, 12)["amount"].sum()
notes["q6_dec_vs_nov_2011"] = (f"ПЕРИОДЫ НЕСОПОСТАВИМЫ: данные за декабрь 2011 заканчиваются {last}, это {dec_days} дней "
                               f"против 30 дней ноября. Поэтому -{abs(q6):.0f}% — артефакт обрезанного месяца, а не падение спроса. "
                               f"Чистая выручка по товарам: ноябрь £{nov:,.2f}, декабрь £{dec:,.2f}. "
                               f"В среднем за день: {per_day:+.2f}%. Против 1–{dec_days} ноября: {same_p:+.2f}%. "
                               f"Валовая выручка без вычета возвратов: {(gdec / gnov - 1) * 100:+.2f}%.")

# ---------- Q7 ----------
first = orders[orders["cid"].notna()].groupby("cid")["date"].min().dt.to_period("M")
newc = first.value_counts().sort_index()
first_month = sales["InvoiceDate"].min().to_period("M")
newc_ex = newc[newc.index != first_month]
q7 = str(newc_ex.idxmax())
notes["q7_best_new_customers_month"] = (f"Новый покупатель — тот, чей первый заказ (с известным Customer ID) попал в этот месяц: "
                                        f"в {q7} их {int(newc_ex.max())}. Первый месяц данных ({first_month}, "
                                        f"{int(newc.get(first_month, 0))} «новых») исключён: истории до него нет, поэтому "
                                        f"все покупатели того месяца выглядят новыми. Без исключения ответ был бы {newc.idxmax()}. "
                                        f"«Новизна» считается только в пределах файла.")

out = {
    "q1_net_revenue": q1,
    "q2_orders_2010": q2,
    "q3_aov_2010": q3,
    "q4_repeat_share": q4,
    "q5_top_product_dec_2011": q5,
    "q6_dec_vs_nov_2011": q6,
    "q7_best_new_customers_month": q7,
    "notes": notes,
}
print(json.dumps(out, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))