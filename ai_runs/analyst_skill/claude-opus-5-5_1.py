import sys, json, re
import numpy as np
import pandas as pd

path = sys.argv[1]
notes = {}

def r2(x):
    try:
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)
    except Exception:
        return None

# ---------------- загрузка ----------------
read_kw = dict(dtype=str, keep_default_na=True)
try:
    df = pd.read_csv(path, encoding="utf-8", **read_kw)
except UnicodeDecodeError:
    df = pd.read_csv(path, encoding="latin-1", **read_kw)

df.columns = [c.strip() for c in df.columns]
colmap = {}
for c in df.columns:
    k = c.lower().replace(" ", "").replace("_", "")
    if k in ("invoice", "invoiceno"): colmap[c] = "Invoice"
    elif k == "stockcode": colmap[c] = "StockCode"
    elif k == "description": colmap[c] = "Description"
    elif k == "quantity": colmap[c] = "Quantity"
    elif k == "invoicedate": colmap[c] = "InvoiceDate"
    elif k in ("price", "unitprice"): colmap[c] = "Price"
    elif k in ("customerid", "customer"): colmap[c] = "CustomerID"
    elif k == "country": colmap[c] = "Country"
df = df.rename(columns=colmap)
n_raw = len(df)

df["Invoice"] = df["Invoice"].astype(str).str.strip()
df["StockCode"] = df["StockCode"].astype(str).str.strip()
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
cid = pd.to_numeric(df["CustomerID"], errors="coerce")
df["CustomerID"] = cid.round().astype("Int64").astype(str).where(cid.notna(), None)

bad = df["InvoiceDate"].isna() | df["Quantity"].isna() | df["Price"].isna()
n_bad = int(bad.sum())
df = df[~bad].copy()

dmin, dmax = df["InvoiceDate"].min(), df["InvoiceDate"].max()
data_notes = [f"Строк в файле: {n_raw}; с непарсящимися датой/кол-вом/ценой отброшено: {n_bad}.",
              f"Период выгрузки: {dmin} — {dmax}."]

# ---------------- 1. дубликаты / перекрытие листов ----------------
df = df.reset_index(drop=True)
runmax = df["InvoiceDate"].cummax()
jump = (runmax - df["InvoiceDate"]) > pd.Timedelta(days=30)
removed_overlap = 0
if jump.any():
    split = int(np.argmax(jump.values))
    A, B = df.iloc[:split], df.iloc[split:]
    a_max = A["InvoiceDate"].max()
    a_inv = set(A["Invoice"].unique())
    drop_mask = B["Invoice"].isin(a_inv) & (B["InvoiceDate"] <= a_max)
    removed_overlap = int(drop_mask.sum())
    ov = B.loc[drop_mask, "InvoiceDate"]
    if removed_overlap:
        data_notes.append(
            f"Файл — склейка минимум двух выгрузок (дата откатывается назад на строке {split}). "
            f"Перекрытие {ov.min().date()}…{ov.max().date()}: удалено {removed_overlap} строк накладных, "
            f"которые уже есть в первой части (дедупликация на уровне накладной).")
    df = pd.concat([A, B[~drop_mask]], ignore_index=True)

dup_mask = df.duplicated(keep="first")
n_dup = int(dup_mask.sum())
if n_dup:
    by_day = df.loc[dup_mask, "InvoiceDate"].dt.date.value_counts().head(3)
    data_notes.append(
        f"Удалено ещё {n_dup} полных дубликатов строк (идентичны по всем полям, включая время; "
        f"считаем повторной выгрузкой/повторным сканом). Дни с наибольшим числом дублей: "
        + ", ".join(f"{d}: {c}" for d, c in by_day.items()) + ".")
df = df[~dup_mask].reset_index(drop=True)

# ---------------- 2–3. классификация строк ----------------
inv_up = df["Invoice"].str.upper()
is_cancel = inv_up.str.startswith("C")
is_other_prefix = inv_up.str.match(r"^[A-BD-Z]") & ~is_cancel  # напр. 'A' = adjust bad debt
code_up = df["StockCode"].str.upper()
is_product = code_up.str.match(r"^\d{5}[A-Z]{0,4}$")
service_codes = code_up[~is_product].value_counts()

df["Rev"] = df["Quantity"] * df["Price"]  # дробные пенсы допускаются, округляем только итог

sale = (~is_cancel) & (~is_other_prefix) & is_product & (df["Quantity"] > 0) & (df["Price"] > 0)
ret = is_cancel & is_product & (df["Quantity"] < 0) & (df["Price"] > 0)
neg_noncancel = (~is_cancel) & (df["Quantity"] <= 0)
zero_price = (~is_cancel) & (df["Price"] <= 0)

data_notes.append(
    f"Возвраты = накладные с префиксом 'C' (товарных строк: {int(ret.sum())}). "
    f"Накладные с иными буквенными префиксами (корректировки долга и т.п.): {int(is_other_prefix.sum())} — исключены. "
    f"Строк не-'C' с кол-вом ≤0 (списания/порча/правки склада): {int(neg_noncancel.sum())}, "
    f"с ценой ≤0: {int(zero_price.sum())} — исключены.")
data_notes.append(
    "Товар = StockCode из 5 цифр (+ до 4 букв). Нетоварные коды исключены из товарной выручки; топ по числу строк: "
    + ", ".join(f"{k}: {v}" for k, v in service_codes.head(12).items()) + ".")
nonprod_rev = df.loc[(~is_cancel) & (~is_product) & (df["Quantity"] > 0) & (df["Price"] > 0), "Rev"].sum()
data_notes.append(f"Выручка нетоварных строк (почта, доставка, комиссии, ручные правки и т.п.), не вошедшая в расчёт: £{r2(nonprod_rev)}.")

n_noid = int(df.loc[sale, "CustomerID"].isna().sum())
data_notes.append(f"Товарных строк продаж без Customer ID: {n_noid} — учитываются в выручке и заказах, но не в метриках по клиентам.")

S = df[sale].copy()
R = df[ret].copy()
S["InvStart"] = S.groupby("Invoice")["InvoiceDate"].transform("min")
multi_ts = int((S.groupby("Invoice")["InvoiceDate"].nunique() > 1).sum())
if multi_ts:
    data_notes.append(f"{multi_ts} накладных содержат несколько временных меток; дата заказа = минимальная метка накладной.")

# ---------------- 4. выбросы и парные сторно ----------------
pairs = pd.DataFrame()
try:
    s_ = S[S["CustomerID"].notna()][["CustomerID", "StockCode", "Quantity", "InvoiceDate", "Rev"]].reset_index().rename(columns={"index": "s_idx"})
    r_ = R[R["CustomerID"].notna()][["CustomerID", "StockCode", "Quantity", "InvoiceDate"]].reset_index().rename(columns={"index": "r_idx"})
    r_["Quantity"] = -r_["Quantity"]
    m = s_.merge(r_, on=["CustomerID", "StockCode", "Quantity"], suffixes=("_s", "_r"))
    m["lag"] = m["InvoiceDate_r"] - m["InvoiceDate_s"]
    m = m[(m["lag"] >= pd.Timedelta(0)) & (m["lag"] <= pd.Timedelta(days=60))]
    m = m.sort_values(["lag"]).drop_duplicates("r_idx").drop_duplicates("s_idx")
    pairs = m
except Exception as e:
    data_notes.append(f"Поиск парных сторно не удался ({type(e).__name__}); рейтинги — по нетто-выручке.")
storno_sale_idx = set(pairs["s_idx"]) if len(pairs) else set()
S["Stornoed"] = S.index.isin(storno_sale_idx)

top_pos = S.nlargest(3, "Rev")
top_neg = R.nsmallest(3, "Rev")
data_notes.append(
    "Крупнейшие продажи: " + "; ".join(
        f"{r.Invoice} {r.StockCode} qty={int(r.Quantity)} £{r2(r.Rev)} {r.InvoiceDate.date()}"
        + (" [сторнирована]" if r.Index in storno_sale_idx else "")
        for r in top_pos.reset_index().rename(columns={"index": "Index"}).itertuples())
    + ". Крупнейшие возвраты: " + "; ".join(
        f"{r.Invoice} {r.StockCode} qty={int(r.Quantity)} £{r2(r.Rev)} {r.InvoiceDate.date()}" for r in top_neg.itertuples())
    + f". Найдено парных сторно (тот же клиент/товар/кол-во, отмена ≤60 дн.): {len(pairs)} на £{r2(pairs['Rev'].sum() if len(pairs) else 0)}.")

# ---------------- q1 ----------------
gross = S["Rev"].sum()
returns_amt = -R["Rev"].sum()
q1 = r2(gross - returns_amt)
early_ret = R[R["InvoiceDate"] < dmin + pd.Timedelta(days=30)]["Rev"].sum()
notes["q1_net_revenue"] = (
    f"Товарные продажи £{r2(gross)} минус товарные возвраты (накладные 'C') £{r2(returns_amt)}. "
    f"Без нетоварных строк (почта, доставка, комиссии, ручные правки, корректировки долга), дублей и строк с ценой ≤0. "
    f"Часть возвратов может относиться к покупкам до начала выгрузки (возвраты за первые 30 дней: £{r2(-early_ret)}). "
    f"Период — до {dmax.date()}, последний месяц неполный.")

# ---------------- q2, q3 ----------------
inv = S.groupby("Invoice").agg(start=("InvStart", "min"), rev=("Rev", "sum"),
                               cust=("CustomerID", "first"))
inv2010 = inv[inv["start"].dt.year == 2010]
q2 = int(len(inv2010))
q3 = r2(inv2010["rev"].mean()) if q2 else None
id2010 = inv2010[inv2010["cust"].notna()]
notes["q2_orders_2010"] = (
    f"Заказ = уникальная накладная без префикса 'C'/'A', где есть хотя бы одна товарная строка с кол-вом >0 и ценой >0; "
    f"год — по первой метке накладной. Учтены и анонимные покупки (без Customer ID); "
    f"если считать только по известным клиентам — {len(id2010)}. "
    f"Декабрь 2010 есть в обеих частях склейки — дубли удалены.")
notes["q3_aov_2010"] = (
    f"Средний чек = товарная выручка накладной до возвратов (без почты/доставки и прочих нетоварных строк), усреднено по {q2} заказам 2010 г. "
    f"Только по известным клиентам: £{r2(id2010['rev'].mean()) if len(id2010) else None}; медиана £{r2(inv2010['rev'].median()) if q2 else None}. "
    f"Средний чек сильно зависит от оптовых заказов.")

# ---------------- q4 ----------------
cust_orders = inv[inv["cust"].notna()].groupby("cust").size()
q4 = r2((cust_orders >= 2).mean() * 100) if len(cust_orders) else None
inv_ns = S[~S["Stornoed"]].groupby("Invoice").agg(cust=("CustomerID", "first"))
co_ns = inv_ns[inv_ns["cust"].notna()].groupby("cust").size()
notes["q4_repeat_share"] = (
    f"Доля в % от {len(cust_orders)} покупателей с Customer ID и хотя бы одним реальным заказом за весь период; "
    f"повторный покупатель = ≥2 разных накладных-продаж. Анонимные покупки исключены. "
    f"Если не учитывать полностью сторнированные строки: {r2((co_ns >= 2).mean() * 100) if len(co_ns) else None}%. "
    f"Выгрузка ограничена с обеих сторон, поэтому реальная доля повторных покупателей скорее занижена.")

# ---------------- последний день: полный или нет ----------------
day = S["InvoiceDate"].dt.normalize()
last_ts = S.groupby(day)["InvoiceDate"].max()
last_hour = last_ts.dt.hour + last_ts.dt.minute / 60
last_day = last_ts.index.max()
typical_close = float(last_hour.iloc[:-1].median()) if len(last_hour) > 1 else 24.0
last_day_partial = bool(last_hour.iloc[-1] < typical_close - 1.0)
last_full_day = last_day - pd.Timedelta(days=1) if last_day_partial else last_day

Rday = R["InvoiceDate"].dt.normalize()
def net_between(a, b):  # включительно по дням
    return S.loc[(day >= a) & (day <= b), "Rev"].sum() + R.loc[(Rday >= a) & (Rday <= b), "Rev"].sum()

# ---------------- q5 ----------------
dec_a, dec_b = pd.Timestamp("2011-12-01"), pd.Timestamp("2011-12-31")
Sd = S[(day >= dec_a) & (day <= dec_b)]
Rd = R[(Rday >= dec_a) & (Rday <= dec_b)]
net_dec = Sd.groupby("StockCode")["Rev"].sum().add(Rd.groupby("StockCode")["Rev"].sum(), fill_value=0)
q5 = str(net_dec.idxmax()) if len(net_dec) else None
gross_dec_naive = Sd.groupby("StockCode")["Rev"].sum()
gross_dec_clean = Sd[~Sd["Stornoed"]].groupby("StockCode")["Rev"].sum()
naive_top = str(gross_dec_naive.idxmax()) if len(gross_dec_naive) else None
clean_top = str(gross_dec_clean.idxmax()) if len(gross_dec_clean) else None
desc = S.groupby("StockCode")["Description"].agg(lambda x: x.dropna().mode().iat[0] if x.dropna().size else "")
notes["q5_top_product_dec_2011"] = (
    f"Декабрь 2011 в выгрузке только до {dmax.date()} (неполный месяц). Рейтинг по нетто-выручке товара "
    f"(продажи минус возвраты в декабре): {q5} «{desc.get(q5, '')}», £{r2(net_dec.max()) if len(net_dec) else None}. "
    f"Наивный топ по валовым продажам: {naive_top} — "
    + ("совпадает." if naive_top == q5 else "искажён крупной продажей, сторнированной отменой; исключён.")
    + f" Топ по валовым продажам без парных сторно: {clean_top}.")

# ---------------- q6 ----------------
q6 = None
if dmax >= pd.Timestamp("2011-12-01") and dmax < pd.Timestamp("2012-01-01") and last_full_day >= dec_a:
    N = int(last_full_day.day)
    dec_net = net_between(dec_a, pd.Timestamp(f"2011-12-{N:02d}"))
    nov_net = net_between(pd.Timestamp("2011-11-01"), pd.Timestamp(f"2011-11-{N:02d}"))
    q6 = r2((dec_net / nov_net - 1) * 100) if nov_net else None
    full_nov = net_between(pd.Timestamp("2011-11-01"), pd.Timestamp("2011-11-30"))
    full_dec = net_between(dec_a, dec_b)
    naive = r2((full_dec / full_nov - 1) * 100) if full_nov else None
    notes["q6_dec_vs_nov_2011"] = (
        f"Данные обрываются {dmax} (последний день {'неполный' if last_day_partial else 'полный'}: последняя транзакция "
        f"в {last_hour.iloc[-1]:.2f} ч при типичной {typical_close:.2f} ч). Сравнено сопоставимое окно: 1–{N} декабря "
        f"(£{r2(dec_net)}) против 1–{N} ноября (£{r2(nov_net)}), нетто товарная выручка (продажи минус возвраты). "
        f"Сравнивать полные месяцы некорректно: получилось бы {naive}%. "
        f"Ограничение: дни недели в окнах и предрождественская сезонность различаются.")
else:
    nov = net_between(pd.Timestamp("2011-11-01"), pd.Timestamp("2011-11-30"))
    dec = net_between(dec_a, dec_b)
    q6 = r2((dec / nov - 1) * 100) if nov else None
    notes["q6_dec_vs_nov_2011"] = "Декабрь 2011 полный (или отсутствует) — сравнены полные месяцы, нетто товарная выручка."

# ---------------- q7 ----------------
first = inv[inv["cust"].notna()].groupby("cust")["start"].min()
new_by_m = first.dt.to_period("M").value_counts().sort_index()
first_m = dmin.to_period("M")
cand = new_by_m[new_by_m.index != first_m]
q7 = str(cand.idxmax()) if len(cand) else None
top3 = cand.sort_values(ascending=False).head(3)
notes["q7_best_new_customers_month"] = (
    f"Новый покупатель = Customer ID, у которого в этом месяце первый реальный заказ в выгрузке. "
    f"Первый месяц {first_m} ({int(new_by_m.get(first_m, 0))} «новых») исключён: истории до начала выгрузки нет, поэтому все клиенты там выглядят новыми. "
    f"Ближайшие следующие месяцы тоже могут быть завышены за счёт вернувшихся старых клиентов. "
    f"Топ-3 без первого месяца: " + ", ".join(f"{k}: {v}" for k, v in top3.items())
    + f". Последний месяц {dmax.to_period('M')} неполный.")

notes["data_quality"] = " ".join(data_notes)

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