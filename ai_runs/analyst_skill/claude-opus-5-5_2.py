import sys, json
import numpy as np
import pandas as pd


def safe(fn, notes, key):
    try:
        return fn()
    except Exception as e:  # не роняем весь скрипт из-за одного вопроса
        notes[key] = notes.get(key, "") + f" | ОШИБКА расчёта: {type(e).__name__}: {e}"
        return None


def main():
    path = sys.argv[1]
    notes = {}
    data_notes = []

    # ---------- загрузка ----------
    try:
        raw = pd.read_csv(path, dtype=str, encoding="utf-8")
    except UnicodeDecodeError:
        raw = pd.read_csv(path, dtype=str, encoding="latin-1")
        data_notes.append("файл прочитан в latin-1")
    n_raw = len(raw)

    # ---------- 1. дубликаты ----------
    dup_mask = raw.duplicated(keep="first")
    n_dup = int(dup_mask.sum())
    df = raw.copy()
    df["dt"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    n_bad_dt = int(df["dt"].isna().sum())

    # всплески повторов по датам (признак склейки листов/выгрузок с перекрытием)
    day = df["dt"].dt.normalize()
    dup_share = dup_mask.groupby(day).mean()
    med_share = float(dup_share.median()) if len(dup_share) else 0.0
    spikes = dup_share[dup_share > max(5 * med_share, 0.2)].sort_values(ascending=False)
    spike_txt = ", ".join(f"{d.date()}:{s:.0%}" for d, s in spikes.head(15).items())
    # возвраты по времени в исходном порядке строк (признак склейки)
    back_jumps = int((df["dt"].diff() < pd.Timedelta(days=-1)).sum())

    df = df[~dup_mask]
    if n_bad_dt:
        df = df[df["dt"].notna()]
    df = df.copy()
    data_notes.append(
        f"строк в файле {n_raw}; полных дублей удалено {n_dup} (дубль = совпадение всех 8 полей: та же "
        f"накладная, товар, кол-во, время, цена, клиент — повтор такой строки считаем техническим, "
        f"в т.ч. от склейки листов); медианная доля дублей в день {med_share:.1%}; "
        f"дни со всплеском дублей: {spike_txt or 'нет'}; скачков даты назад >1 дня в порядке строк: "
        f"{back_jumps}; строк с нераспознанной датой удалено: {n_bad_dt}"
    )

    # ---------- нормализация ----------
    df["inv"] = df["Invoice"].astype(str).str.strip().str.upper()
    df["code"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["qty"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["price"] = pd.to_numeric(df["Price"], errors="coerce")
    cid = pd.to_numeric(df["Customer ID"], errors="coerce")
    df["cust"] = cid.round().astype("Int64").astype(str).where(cid.notna(), None)
    df["amount"] = df["qty"] * df["price"]
    n_bad_num = int(df["qty"].isna().sum() + df["price"].isna().sum())

    frac_pence = int(((df["price"] * 100 - (df["price"] * 100).round()).abs() > 1e-6).sum())
    miss_cust_share = float(df["cust"].isna().mean())
    data_notes.append(
        f"цен с долями пенса: {frac_pence} (не округляем построчно, округляем только итог); "
        f"строк без Customer ID: {miss_cust_share:.1%}; строк с нечисловыми qty/price: {n_bad_num}"
    )

    # ---------- 2-3. типы строк ----------
    df["is_cancel"] = df["inv"].str.startswith("C")
    df["is_other_prefix"] = df["inv"].str.match(r"^[A-Z]") & ~df["is_cancel"]  # напр. 'A' = списание долга
    df["is_product"] = df["code"].str.match(r"^\d{5}") | df["code"].str.startswith("DCGS")

    valid = df["is_product"] & (df["price"] > 0) & ~df["is_other_prefix"] & df["qty"].notna() & (df["qty"] != 0)
    sales = valid & ~df["is_cancel"] & (df["qty"] > 0)
    returns = valid & df["is_cancel"] & (df["qty"] < 0)
    df["sale"], df["ret"] = sales, returns

    odd_neg = int((valid & ~df["is_cancel"] & (df["qty"] < 0)).sum())
    odd_pos_c = int((valid & df["is_cancel"] & (df["qty"] > 0)).sum())
    zero_price = int((df["is_product"] & (df["price"] <= 0)).sum())
    other_pref = df.loc[df["is_other_prefix"], "inv"].str[0].value_counts().to_dict()
    nonprod = (df[~df["is_product"]].groupby("code")
               .agg(n=("amount", "size"), amt=("amount", "sum"))
               .sort_values("n", ascending=False))
    nonprod_txt = ", ".join(f"{c}(n={int(r.n)}, £{r.amt:,.0f})" for c, r in nonprod.head(15).iterrows())
    data_notes.append(
        f"нетоварные/служебные коды исключены (товар = код, начинающийся с 5 цифр, или DCGS*): {nonprod_txt}; "
        f"накладные с прочими префиксами (корректировки, исключены): {other_pref}; "
        f"товарных строк с ценой <=0 (списания/подарки/ручные правки, исключены): {zero_price}; "
        f"отрицательных кол-в без префикса C при цене>0 (исключены): {odd_neg}; "
        f"C-накладных с положительным кол-вом (исключены): {odd_pos_c}"
    )

    # ---------- 4. выбросы и парные сторно ----------
    def fmt_rows(d):
        return "; ".join(f"{r.inv}/{r.code} q={r.qty:g} £{r.amount:,.0f} {r.dt:%Y-%m-%d}" for r in d.itertuples())
    top_pos = df.nlargest(5, "amount")
    top_neg = df.nsmallest(5, "amount")
    data_notes.append(f"крупнейшие строки +: {fmt_rows(top_pos)} | крупнейшие строки −: {fmt_rows(top_neg)}")

    paired_idx = pd.Index([])
    try:
        r = df[returns & df["cust"].notna()][["cust", "code", "qty", "dt"]].copy()
        r["q"] = -r["qty"]
        r["ret_idx"] = r.index
        s = df[sales & df["cust"].notna()][["cust", "code", "qty", "dt"]].copy()
        s["q"] = s["qty"]
        s["sale_idx"] = s.index
        s["sale_dt"] = s["dt"]
        m = pd.merge_asof(r.sort_values("dt")[["dt", "cust", "code", "q", "ret_idx"]],
                          s.sort_values("dt")[["dt", "cust", "code", "q", "sale_idx", "sale_dt"]],
                          on="dt", by=["cust", "code", "q"], direction="backward",
                          tolerance=pd.Timedelta(days=30))
        m = m.dropna(subset=["sale_idx"]).drop_duplicates("sale_idx")
        paired_idx = pd.Index(m["ret_idx"].astype(int)).union(pd.Index(m["sale_idx"].astype(int)))
        big = m.assign(val=df.loc[m["sale_idx"].astype(int), "amount"].values).nlargest(3, "val")
        big_txt = "; ".join(f"{df.at[int(x.sale_idx),'code']} £{x.val:,.0f} продано {x.sale_dt:%Y-%m-%d}, "
                            f"сторно {x.dt:%Y-%m-%d}" for x in big.itertuples())
        data_notes.append(f"парные сторно (тот же клиент+товар+кол-во, возврат в течение 30 дней): "
                          f"{len(m)} пар; крупнейшие: {big_txt}")
    except Exception as e:
        data_notes.append(f"поиск парных сторно не удался: {e}")
    df["paired"] = df.index.isin(paired_idx)

    # ---------- уровень накладных (реальные продажи) ----------
    sl = df[df["sale"]]
    inv = sl.groupby("inv").agg(value=("amount", "sum"), date=("dt", "min"),
                                n_ts=("dt", "nunique"), cust=("cust", "first"),
                                n_cust=("cust", "nunique"))
    multi_ts = int((inv["n_ts"] > 1).sum())
    multi_c = int((inv["n_cust"] > 1).sum())
    data_notes.append(f"накладных с несколькими метками времени: {multi_ts} (дата накладной = минимальная); "
                      f"накладных с >1 клиентом: {multi_c}")

    min_dt, max_dt = df["dt"].min(), df["dt"].max()
    data_notes.append(f"период выгрузки: {min_dt} — {max_dt}")

    # ---------- Q1 ----------
    def q1():
        gross = df.loc[df["sale"], "amount"].sum()
        ret = df.loc[df["ret"], "amount"].sum()
        notes["q1_net_revenue"] = (
            f"товарные продажи (цена>0, без C/A-накладных, без почты/доставки/комиссий/скидок/ручных правок) "
            f"£{gross:,.2f} минус товарные возвраты по C-накладным £{-ret:,.2f}; дубли удалены; строки без "
            f"Customer ID включены (это реальная выручка), без них: "
            f"£{df.loc[(df['sale'] | df['ret']) & df['cust'].notna(), 'amount'].sum():,.2f}")
        return round(float(gross + ret), 2)
    q1_v = safe(q1, notes, "q1_net_revenue")

    # ---------- Q2 / Q3 ----------
    inv2010 = inv[inv["date"].dt.year == 2010]

    def q2():
        n_known = int(inv2010["cust"].notna().sum())
        notes["q2_orders_2010"] = (
            f"заказ = уникальная накладная без префикса C, содержащая хотя бы одну товарную позицию с qty>0 "
            f"и ценой>0, датированная 2010 г.; накладные без Customer ID включены; только с известным "
            f"клиентом: {n_known}")
        return int(len(inv2010))
    q2_v = safe(q2, notes, "q2_orders_2010")

    def q3():
        k = inv2010[inv2010["cust"].notna()]["value"].mean()
        notes["q3_aov_2010"] = (
            f"средняя сумма товарных позиций в заказе 2010 г. до возвратов (без почты/доставки); "
            f"медиана £{inv2010['value'].median():,.2f} (распределение сильно скошено из-за оптовиков); "
            f"только по известным клиентам: £{k:,.2f}")
        return round(float(inv2010["value"].mean()), 2)
    q3_v = safe(q3, notes, "q3_aov_2010")

    # ---------- Q4 ----------
    def q4():
        per = inv[inv["cust"].notna()].groupby("cust").size()
        notes["q4_repeat_share"] = (
            f"доля покупателей с известным Customer ID, у которых >=2 разных накладных с реальными продажами "
            f"(отмены не считаются заказами); покупателей {len(per)}, повторных {int((per >= 2).sum())}; "
            f"анонимные строки без ID исключены")
        return round(float((per >= 2).mean() * 100), 2)
    q4_v = safe(q4, notes, "q4_repeat_share")

    # ---------- Q5 ----------
    def q5():
        mon = df["dt"].dt.to_period("M")
        dec = df[(df["sale"] | df["ret"]) & (mon == pd.Period("2011-12", "M"))]
        if dec.empty:
            notes["q5_top_product_dec_2011"] = "нет данных за декабрь 2011"
            return None
        clean = dec[~dec["paired"]].groupby("code")["amount"].sum().sort_values(ascending=False)
        gross = dec[dec["sale"]].groupby("code")["amount"].sum().sort_values(ascending=False)
        top = clean.index[0]
        desc = df.loc[df["code"] == top, "Description"].dropna().astype(str).str.strip().mode()
        notes["q5_top_product_dec_2011"] = (
            f"чистая выручка по товару за декабрь 2011 (продажи минус возвраты) без парных сторно; "
            f"лидер {top} ({desc.iloc[0] if len(desc) else ''}) £{clean.iloc[0]:,.2f}; по валовым продажам "
            f"без очистки лидер был бы {gross.index[0]} £{gross.iloc[0]:,.2f} — если это другой код, "
            f"его продажа была отменена сторно; декабрь 2011 в выгрузке неполный (до {max_dt:%Y-%m-%d})")
        return str(top)
    q5_v = safe(q5, notes, "q5_top_product_dec_2011")

    # ---------- Q6: сопоставимое окно ----------
    def q6():
        rev = df[df["sale"] | df["ret"]]
        dec_start, nov_start = pd.Timestamp("2011-12-01"), pd.Timestamp("2011-11-01")
        dec_end_full = pd.Timestamp("2012-01-01")
        if max_dt >= dec_end_full - pd.Timedelta(seconds=1):
            n_days, complete = 31, True
        else:
            # последний день неполный, если последняя запись заметно раньше типичного закрытия дня
            last_t = df.groupby(df["dt"].dt.normalize())["dt"].max()
            typ_close = float((last_t - last_t.dt.normalize()).dt.total_seconds().median() / 3600)
            max_h = (max_dt - max_dt.normalize()).total_seconds() / 3600
            n_days = max_dt.day - (1 if max_h < typ_close - 1 else 0)
            complete = False
        n_days = min(n_days, 30)  # в ноябре 30 дней
        dec_v = rev[(rev["dt"] >= dec_start) & (rev["dt"] < dec_start + pd.Timedelta(days=n_days))]["amount"].sum()
        nov_v = rev[(rev["dt"] >= nov_start) & (rev["dt"] < nov_start + pd.Timedelta(days=n_days))]["amount"].sum()
        dec_all = rev[(rev["dt"] >= dec_start) & (rev["dt"] < dec_end_full)]["amount"].sum()
        nov_all = rev[(rev["dt"] >= nov_start) & (rev["dt"] < dec_start)]["amount"].sum()
        naive = (dec_all / nov_all - 1) * 100 if nov_all else float("nan")
        notes["q6_dec_vs_nov_2011"] = (
            f"чистая товарная выручка (минус возвраты). Данные заканчиваются {max_dt}; "
            f"{'декабрь полный' if complete else 'декабрь НЕПОЛНЫЙ'} — сравнивается сопоставимое окно: "
            f"1–{n_days} декабря (£{dec_v:,.2f}) против 1–{n_days} ноября (£{nov_v:,.2f}) — полные дни, "
            f"последний неполный день отброшен. Наивное сравнение всего декабря с полным ноябрём "
            f"(£{dec_all:,.2f} против £{nov_all:,.2f}) дало бы {naive:.1f}% — так считать некорректно")
        return round(float((dec_v / nov_v - 1) * 100), 2) if nov_v else None
    q6_v = safe(q6, notes, "q6_dec_vs_nov_2011")

    # ---------- Q7: новые покупатели с учётом левой границы ----------
    def q7():
        first = inv[inv["cust"].notna()].groupby("cust")["date"].min().dt.to_period("M")
        cnt = first.value_counts().sort_index()
        first_m = min_dt.to_period("M")
        cnt_ex = cnt[cnt.index != first_m]
        best = cnt_ex.idxmax()
        top3 = ", ".join(f"{p}:{int(v)}" for p, v in cnt_ex.sort_values(ascending=False).head(3).items())
        notes["q7_best_new_customers_month"] = (
            f"новый покупатель = месяц первой реальной покупки (известный Customer ID). Первый месяц выгрузки "
            f"{first_m} ({int(cnt.get(first_m, 0))} «новых») исключён: истории до начала выгрузки нет, поэтому там "
            f"все покупатели выглядят новыми; следующие 2–3 месяца тоже могут быть завышены редкими старыми "
            f"клиентами. Топ-3 после исключения: {top3}. Последний месяц {max_dt:%Y-%m} неполный")
        return str(best)
    q7_v = safe(q7, notes, "q7_best_new_customers_month")

    notes["data_quality"] = " || ".join(data_notes)

    out = {
        "q1_net_revenue": q1_v,
        "q2_orders_2010": q2_v,
        "q3_aov_2010": q3_v,
        "q4_repeat_share": q4_v,
        "q5_top_product_dec_2011": q5_v,
        "q6_dec_vs_nov_2011": q6_v,
        "q7_best_new_customers_month": q7_v,
        "notes": notes,
    }
    print(json.dumps(out, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()