import sys, json, math
import numpy as np
import pandas as pd

PROD_RE = r'^(?:\d{5}[A-Z]{0,3}|DCGS[A-Z0-9]*|PADS)$'


def read_csv(path):
    for enc in ("utf-8", "latin1"):
        try:
            return pd.read_csv(path, dtype=str, encoding=enc), enc
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, dtype=str, encoding="latin1", encoding_errors="replace"), "latin1-replace"


def fnum(x, nd=2):
    try:
        x = float(x)
        return None if (math.isnan(x) or math.isinf(x)) else round(x, nd)
    except Exception:
        return None


def compute(d, data_start_month, last_ts):
    res, info = {}, {}
    inv = d["Invoice"].fillna("").str.strip().str.upper()
    sc = d["StockCode"].fillna("").str.strip().str.upper()
    first = inv.str[:1]
    q, p, ts = d["Quantity"], d["Price"], d["ts"]
    is_cancel = first.eq("C")
    is_adj = first.eq("A")
    is_sale_inv = inv.str.match(r"^\d+$")
    is_prod = sc.str.match(PROD_RE)
    val = q * p

    sale = is_sale_inv & is_prod & (q > 0) & (p > 0) & ts.notna()
    ret = is_cancel & is_prod & (p > 0) & q.notna() & ts.notna()

    info["adj_rows"] = int(is_adj.sum())
    info["other_prefix_rows"] = int((~is_sale_inv & ~is_cancel & ~is_adj).sum())
    info["neg_qty_noncancel"] = int((is_sale_inv & (q < 0)).sum())
    info["zero_price"] = int((p == 0).sum())
    svc = ~is_prod & (is_sale_inv | is_cancel)
    info["service_rows"] = int(svc.sum())
    info["service_sum"] = float(val[svc].sum())
    info["cancel_pos_qty"] = int((ret & (q > 0)).sum())
    info["frac_pence_rows"] = int(((p * 100 - (p * 100).round()).abs() > 1e-6).sum())

    # invoice-level time and customer
    g_ts = d.groupby(inv)["ts"]
    inv_ts = g_ts.transform("min")
    info["multi_ts_invoices"] = int((g_ts.nunique() > 1).sum())
    tmp = pd.DataFrame({"inv": inv, "cid": d["cid"]}).dropna(subset=["cid"])
    cnt = tmp.groupby(["inv", "cid"]).size().reset_index(name="n")
    info["multi_cid_invoices"] = int((cnt.groupby("inv").size() > 1).sum())
    best = (cnt.sort_values(["inv", "n", "cid"], ascending=[True, False, True])
               .drop_duplicates("inv").set_index("inv")["cid"])
    inv_cid = inv.map(best)

    L = pd.DataFrame({"inv": inv, "sc": sc, "val": val, "ts": inv_ts, "cid": inv_cid})
    S = L[sale]
    R = L[ret].copy()
    R["val"] = -R["val"].abs()

    # q1
    try:
        res["q1"] = S["val"].sum() + R["val"].sum()
        info["gross_sales"] = float(S["val"].sum())
        info["returns"] = float(R["val"].sum())
    except Exception as e:
        res["q1"] = None; info["q1_err"] = repr(e)

    orders = S.groupby("inv").agg(val=("val", "sum"), ts=("ts", "first"), cid=("cid", "first"))

    # q2, q3
    try:
        o10 = orders[orders["ts"].dt.year == 2010]
        res["q2"] = int(len(o10))
        res["q3"] = float(o10["val"].mean()) if len(o10) else None
        info["q2_with_id"] = int(o10["cid"].notna().sum())
        info["q3_with_id"] = float(o10.loc[o10["cid"].notna(), "val"].mean()) if info["q2_with_id"] else None
        info["q3_median"] = float(o10["val"].median()) if len(o10) else None
    except Exception as e:
        res["q2"] = res["q3"] = None; info["q23_err"] = repr(e)

    # q4
    try:
        oc = orders.dropna(subset=["cid"]).groupby("cid").size()
        res["q4"] = float((oc >= 2).mean() * 100) if len(oc) else None
        info["q4_customers"] = int(len(oc))
    except Exception as e:
        res["q4"] = None; info["q4_err"] = repr(e)

    def in_rng(df, a, b):
        return (df["ts"] >= a) & (df["ts"] < b)

    def net(a, b):
        return float(S.loc[in_rng(S, a, b), "val"].sum() + R.loc[in_rng(R, a, b), "val"].sum())

    nov0, dec0, jan0 = pd.Timestamp("2011-11-01"), pd.Timestamp("2011-12-01"), pd.Timestamp("2012-01-01")

    # q5
    try:
        gs = S.loc[in_rng(S, dec0, jan0)].groupby("sc")["val"].sum()
        gr = R.loc[in_rng(R, dec0, jan0)].groupby("sc")["val"].sum()
        nt = gs.add(gr, fill_value=0)
        res["q5"] = str(nt.idxmax()) if len(nt) else None
        info["q5_net_val"] = float(nt.max()) if len(nt) else None
        info["q5_gross_leader"] = str(gs.idxmax()) if len(gs) else None
        info["q5_gross_val"] = float(gs.max()) if len(gs) else None
    except Exception as e:
        res["q5"] = None; info["q5_err"] = repr(e)

    # q6
    try:
        dec_full, nov_full = net(dec0, jan0), net(nov0, dec0)
        info["q6_naive"] = (dec_full / nov_full - 1) * 100 if nov_full else None
        info["dec_full"], info["nov_full"] = dec_full, nov_full
        incomplete = last_ts < pd.Timestamp("2011-12-31 23:59:59")
        info["q6_incomplete"] = bool(incomplete)
        if incomplete and last_ts >= dec0:
            off = last_ts - dec0 + pd.Timedelta(seconds=1)
            dec_c, nov_c = net(dec0, dec0 + off), net(nov0, nov0 + off)
            info["dec_cmp"], info["nov_cmp"] = dec_c, nov_c
            res["q6"] = (dec_c / nov_c - 1) * 100 if nov_c else None
            dec_days = S.loc[in_rng(S, dec0, jan0), "ts"].dt.normalize().nunique()
            nov_days = S.loc[in_rng(S, nov0, dec0), "ts"].dt.normalize().nunique()
            info["dec_days"], info["nov_days"] = int(dec_days), int(nov_days)
            if dec_days and nov_days and nov_full:
                info["q6_daily"] = ((dec_full / dec_days) / (nov_full / nov_days) - 1) * 100
        else:
            res["q6"] = info["q6_naive"]
    except Exception as e:
        res["q6"] = None; info["q6_err"] = repr(e)

    # q7
    try:
        fo = orders.dropna(subset=["cid"]).groupby("cid")["ts"].min().dt.to_period("M")
        vc = fo.value_counts().sort_index()
        info["q7_naive"] = str(vc.idxmax()) if len(vc) else None
        info["q7_naive_n"] = int(vc.max()) if len(vc) else None
        vc2 = vc.drop(data_start_month, errors="ignore")
        res["q7"] = str(vc2.idxmax()) if len(vc2) else None
        info["q7_n"] = int(vc2.max()) if len(vc2) else None
    except Exception as e:
        res["q7"] = None; info["q7_err"] = repr(e)
    return res, info


def main():
    notes = {k: "" for k in ["q1_net_revenue", "q2_orders_2010", "q3_aov_2010", "q4_repeat_share",
                             "q5_top_product_dec_2011", "q6_dec_vs_nov_2011", "q7_best_new_customers_month"]}
    df, enc = read_csv(sys.argv[1])
    df.columns = [c.strip() for c in df.columns]
    norm = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}
    ren = {}
    for std in ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Country"]:
        k = std.lower()
        if k in norm:
            ren[norm[k]] = std
    for k in ("customerid", "customer"):
        if k in norm:
            ren[norm[k]] = "CustomerID"; break
    df = df.rename(columns=ren)
    if "Description" not in df.columns:
        df["Description"] = np.nan
    if "CustomerID" not in df.columns:
        df["CustomerID"] = np.nan
    raw_cols = [c for c in ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate",
                            "Price", "CustomerID", "Country"] if c in df.columns]
    n_raw = len(df)

    # parsing
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    ts = pd.to_datetime(df["InvoiceDate"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    if ts.isna().any():
        ts = ts.fillna(pd.to_datetime(df["InvoiceDate"].where(ts.isna()), errors="coerce"))
    df["ts"] = ts
    cid = df["CustomerID"].astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    df["cid"] = cid.where(cid.notna() & (cid != "") & (cid.str.lower() != "nan")).astype(object)
    df.loc[df["cid"].isna(), "cid"] = np.nan

    bad_parse = int((df["ts"].isna() | df["Quantity"].isna() | df["Price"].isna()).sum())
    empty_desc = int(df["Description"].isna().sum())
    no_cid = int(df["cid"].isna().sum())

    # duplicates: overlap of two exports
    h = pd.util.hash_pandas_object(df[raw_cols].astype(object), index=False)
    df["_h"] = h.values
    dup_first = df.duplicated("_h", keep="first")
    n_dup = int(dup_first.sum())
    day = df["ts"].dt.normalize()
    share = dup_first.groupby(day).mean()
    bad_days = share[share > 0.2].index
    in_bad = day.isin(bad_days)
    sub = df.loc[in_bad, "_h"]
    if len(sub):
        cc = sub.groupby(sub).cumcount().values
        sz = sub.groupby(sub).transform("size").values
        drop_idx = sub.index[cc >= np.ceil(sz / 2.0)]
    else:
        drop_idx = sub.index
    prim = df.drop(index=drop_idx)
    alt = df[~dup_first]
    removed_overlap = int(len(drop_idx))
    bad_days_s = ", ".join(str(pd.Timestamp(x).date()) for x in bad_days)

    data_start_month = df["ts"].min().to_period("M")
    last_ts = df["ts"].max()

    r, info = compute(prim, data_start_month, last_ts)
    try:
        ra, _ = compute(alt, data_start_month, last_ts)
    except Exception:
        ra = {}

    dq = (f"Строк {n_raw}, кодировка {enc}. Полных повторов {n_dup}; в днях-склейках ({bad_days_s}) "
          f"удалено {removed_overlap} строк (оставлено ceil(n/2) копий каждой строки), остальные повторы "
          f"считаются реальными строками. Нераспарсенных строк {bad_parse}, пустых Description {empty_desc}, "
          f"без Customer ID {no_cid}. Накладных с несколькими временными метками {info.get('multi_ts_invoices')} "
          f"(взято минимальное время), с разными Customer ID {info.get('multi_cid_invoices')} (взят самый частый ID).")

    def alt_s(k, nd=2):
        v = ra.get(k)
        return f" При полном drop_duplicates: {fnum(v, nd) if isinstance(v, (int, float, np.floating)) else v}."

    notes["q1_net_revenue"] = (
        f"Продажи товаров {fnum(info.get('gross_sales'))} минус возвраты (накладные C) {fnum(-info.get('returns', 0))}. "
        f"Исключены: накладные A ({info['adj_rows']} строк, списание долга), служебные коды (доставка, комиссии, "
        f"Manual, Discount, сертификаты, TEST, B и т.п.: {info['service_rows']} строк, {fnum(info['service_sum'])} £), "
        f"цена 0 ({info['zero_price']}), отрицательное количество вне возвратов ({info['neg_qty_noncancel']}). "
        f"Дробные пенсы ({info['frac_pence_rows']} строк) сохраняются, округляется только итог. "
        f"Возвраты товаров, купленных до начала данных, вычтены, хотя их продаж в данных нет. "
        f"Гигантские заказы, отменённые сразу (80995 и 74215 шт.), гасятся возвратами." + alt_s("q1") + " " + dq)
    notes["q2_orders_2010"] = (
        "Заказ = уникальная накладная без префикса и хотя бы с одной строкой продажи товара (кол-во>0, цена>0), "
        "год по самому раннему времени накладной. Накладные без Customer ID тоже учтены; "
        f"только с ID: {info.get('q2_with_id')}." + alt_s("q2", 0) + " В декабре 2010 устранена склейка выгрузок.")
    notes["q3_aov_2010"] = (
        "Средняя сумма товарных строк заказов 2010 года до вычета возвратов (без доставки и служебных строк). "
        f"Только заказы с ID: {fnum(info.get('q3_with_id'))}; медиана: {fnum(info.get('q3_median'))}. "
        "На среднее сильно влияют крупные оптовые заказы, включая позже отменённые." + alt_s("q3"))
    notes["q4_repeat_share"] = (
        f"Только покупатели с Customer ID ({info.get('q4_customers')}), у которых есть хотя бы один заказ-продажа. "
        "Повторный = два и более разных заказа; возвраты не считаются заказами. "
        "Правая граница данных занижает долю для покупателей, пришедших в конце периода." + alt_s("q4"))
    q5n = (f"Чистая выручка (продажи минус возвраты, декабрь 2011) лидера {fnum(info.get('q5_net_val'))} £. "
           f"Данные за декабрь только до {last_ts}, то есть месяц неполный.")
    if info.get("q5_gross_leader") and info.get("q5_gross_leader") != r.get("q5"):
        q5n += (f" Без учёта возвратов лидером был бы {info['q5_gross_leader']} ({fnum(info.get('q5_gross_val'))} £): "
                "это заказ 80995 шт., отменённый через 12 минут.")
    notes["q5_top_product_dec_2011"] = q5n + alt_s("q5")
    if info.get("q6_incomplete"):
        notes["q6_dec_vs_nov_2011"] = (
            f"Декабрь 2011 неполный (данные до {last_ts}). Ответ — честное сравнение чистой выручки "
            f"1 декабря–{last_ts} ({fnum(info.get('dec_cmp'))} £) с тем же отрезком ноября "
            f"({fnum(info.get('nov_cmp'))} £). Наивное сравнение полных месяцев "
            f"({fnum(info.get('dec_full'))} против {fnum(info.get('nov_full'))}) даёт {fnum(info.get('q6_naive'))}% — "
            f"это артефакт обрезки. По средней выручке за торговый день ({info.get('dec_days')} против "
            f"{info.get('nov_days')} дн.): {fnum(info.get('q6_daily'))}%. Ноябрь — сезонный пик, поэтому даже "
            "честное сравнение не равно прогнозу на весь декабрь." + alt_s("q6"))
    else:
        notes["q6_dec_vs_nov_2011"] = "Декабрь полный, сравнение полных месяцев по чистой выручке." + alt_s("q6")
    notes["q7_best_new_customers_month"] = (
        f"Новый покупатель = месяц первого заказа-продажи с Customer ID. Первый месяц данных ({data_start_month}) "
        f"исключён: из-за левой границы в нём «новыми» выглядят все действующие клиенты (наивный ответ "
        f"{info.get('q7_naive')}, {info.get('q7_naive_n')} чел.). Ответ {r.get('q7')} — {info.get('q7_n')} чел. "
        "В первые месяцы 2010 года часть «новых» всё ещё может быть старыми клиентами, "
        "не покупавшими в декабре 2009." + alt_s("q7"))

    for k in ("q1_err", "q23_err", "q4_err", "q5_err", "q6_err", "q7_err"):
        if k in info:
            notes["q1_net_revenue"] += f" Ошибка {k}: {info[k]}."

    out = {
        "q1_net_revenue": fnum(r.get("q1")),
        "q2_orders_2010": int(r["q2"]) if r.get("q2") is not None else None,
        "q3_aov_2010": fnum(r.get("q3")),
        "q4_repeat_share": fnum(r.get("q4")),
        "q5_top_product_dec_2011": r.get("q5"),
        "q6_dec_vs_nov_2011": fnum(r.get("q6")),
        "q7_best_new_customers_month": r.get("q7"),
        "notes": notes,
    }
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()