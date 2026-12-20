import json
import sys
import numpy as np
import pandas as pd


NON_PRODUCT_CODES = {
    "POST",
    "DOT",
    "M",
    "D",
    "S",
    "B",
    "C2",
    "C3",
    "BANK CHARGES",
    "AMAZONFEE",
    "CRUK",
    "ADJUST",
    "ADJUST2",
    "PADS",
}


def load_csv(path: str) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "latin1", "cp1252"):
        try:
            return pd.read_csv(
                path,
                encoding=enc,
                dtype={
                    "Invoice": "string",
                    "StockCode": "string",
                    "Description": "string",
                    "Country": "string",
                },
                low_memory=False,
            )
        except UnicodeDecodeError:
            continue
    raise RuntimeError("Не удалось прочитать CSV в стандартных кодировках (utf-8/latin1/cp1252).")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python script.py <path_to_csv>")

    df = load_csv(sys.argv[1])
    raw_rows = len(df)

    # Нормализация имён столбцов и базовых типов (без падений на аномалиях)
    df.columns = [str(c).strip() for c in df.columns]
    if "Customer ID" not in df.columns and "CustomerID" in df.columns:
        df = df.rename(columns={"CustomerID": "Customer ID"})

    for col in ("Invoice", "StockCode", "Description", "Country"):
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    invalid_dates = int(df["InvoiceDate"].isna().sum())
    if invalid_dates > 0:
        df = df.loc[df["InvoiceDate"].notna()].copy()

    cust_raw = df["Customer ID"].astype("string").str.strip()
    cust_clean = cust_raw.str.replace(r"\.0$", "", regex=True)
    cust_clean = cust_clean.where(
        cust_clean.notna() & (cust_clean != "") & (cust_clean.str.lower() != "nan"),
        pd.NA,
    )
    df["CustomerID_clean"] = cust_clean

    # 1. Проверка и удаление полных дубликатов (включая перекрытие листов выгрузки)
    dedup_cols = [
        "Invoice",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "Price",
        "CustomerID_clean",
        "Country",
    ]
    dup_mask = df.duplicated(subset=dedup_cols, keep="first")
    n_dups = int(dup_mask.sum())

    dup_spike_note = ""
    if n_dups > 0:
        dup_by_day = df.loc[dup_mask, "InvoiceDate"].dt.date.value_counts()
        med_dups = float(dup_by_day.median()) if len(dup_by_day) > 0 else 0.0
        spike_days = dup_by_day[(dup_by_day > max(100.0, 5.0 * med_dups))].index
        if len(spike_days) > 0:
            dup_spike_note = (
                f" (аномальный всплеск дублей {min(spike_days)}..{max(spike_days)}, "
                f"вероятное перекрытие периодов при склейке выгрузок: "
                f"{int(dup_by_day.loc[spike_days].sum())} строк)"
            )
    df = df.loc[~dup_mask].copy()

    # Диагностика мелких особенностей данных (для прозрачности в notes)
    pos_price = df["Price"].dropna()
    pos_price = pos_price[pos_price > 0]
    n_frac_pence = int((((pos_price * 100).round(6) % 1) != 0).sum())
    n_multi_ts_inv = int((df.groupby("Invoice")["InvoiceDate"].nunique() > 1).sum())

    min_ts = df["InvoiceDate"].min()
    max_ts = df["InvoiceDate"].max()

    # 2–3. Разделение на товарные продажи, возвраты, списания и нетоварные/служебные позиции
    inv_upper = df["Invoice"].fillna("").str.upper()
    sc_upper = df["StockCode"].fillna("").str.upper()

    is_cancel = inv_upper.str.startswith("C")
    is_bad_debt_inv = inv_upper.str.startswith("A")
    is_non_product = (
        sc_upper.isin(NON_PRODUCT_CODES)
        | sc_upper.str.match(r"^(?:TEST|ADJUST|GIFT|BANK|AMAZON|POST|DOT|CRUK)", na=False)
        | (~sc_upper.str.contains(r"\d", na=False) & ~sc_upper.str.startswith("DCGS", na=False))
    )
    is_product = (~is_non_product) & (~is_bad_debt_inv) & (sc_upper != "")

    df["Revenue"] = df["Quantity"] * df["Price"]

    is_product_sale = is_product & (~is_cancel) & (df["Quantity"] > 0) & (df["Price"] > 0)
    is_product_return = is_product & is_cancel & (df["Quantity"] < 0) & (df["Price"] > 0)
    is_product_net = is_product_sale | is_product_return

    n_non_prod_rows = int(is_non_product.sum())
    non_prod_net_rev = float(df.loc[is_non_product & (df["Price"] > 0), "Revenue"].sum())
    n_bad_debt_rows = int(is_bad_debt_inv.sum())
    n_zero_neg_price = int((df["Price"] <= 0).sum())

    # Q1: Чистая выручка от продажи товаров за весь период за вычетом возвратов
    net_df = df.loc[is_product_net]
    q1_net_revenue = round(float(net_df["Revenue"].sum()), 2)

    # Агрегация реальных товарных заказов (до возвратов) на уровне накладной
    sales_df = df.loc[is_product_sale]
    inv_sales = sales_df.groupby("Invoice", as_index=False).agg(
        order_date=("InvoiceDate", "min"),
        order_rev=("Revenue", "sum"),
        customer_id=("CustomerID_clean", "first"),
    )

    # Q2 и Q3: Заказы и средний чек (до возвратов) в 2010 году
    inv_2010 = inv_sales.loc[inv_sales["order_date"].dt.year == 2010]
    q2_orders_2010 = int(len(inv_2010))
    q3_aov_2010 = round(float(inv_2010["order_rev"].mean()), 2) if q2_orders_2010 > 0 else 0.0

    inv_2010_no_cust = int(inv_2010["customer_id"].isna().sum())
    inv_2010_with_cust = q2_orders_2010 - inv_2010_no_cust
    aov_2010_with_cust = (
        round(float(inv_2010.loc[inv_2010["customer_id"].notna(), "order_rev"].mean()), 2)
        if inv_2010_with_cust > 0
        else 0.0
    )

    # Q4: Доля повторных покупателей (>= 2 заказов за весь период), %
    inv_known_cust = inv_sales.loc[inv_sales["customer_id"].notna()]
    orders_per_cust = inv_known_cust.groupby("customer_id")["Invoice"].nunique()
    total_customers = int(len(orders_per_cust))
    repeat_customers = int((orders_per_cust >= 2).sum())
    q4_repeat_share = (
        round(100.0 * repeat_customers / total_customers, 2) if total_customers > 0 else 0.0
    )
    total_orders_no_cust = int(inv_sales["customer_id"].isna().sum())

    # Q5: Топ товар (StockCode) по чистой выручке в декабре 2011 года
    dec_2011_net = net_df.loc[
        (net_df["InvoiceDate"].dt.year == 2011) & (net_df["InvoiceDate"].dt.month == 12)
    ]
    dec_2011_sales = sales_df.loc[
        (sales_df["InvoiceDate"].dt.year == 2011) & (sales_df["InvoiceDate"].dt.month == 12)
    ]

    dec_net_by_prod = dec_2011_net.groupby("StockCode")["Revenue"].sum().sort_values(ascending=False)
    dec_gross_by_prod = dec_2011_sales.groupby("StockCode")["Revenue"].sum().sort_values(ascending=False)

    q5_top_product_dec_2011 = str(dec_net_by_prod.index[0]) if len(dec_net_by_prod) > 0 else ""
    q5_top_net_val = round(float(dec_net_by_prod.iloc[0]), 2) if len(dec_net_by_prod) > 0 else 0.0

    q5_storno_note = ""
    if len(dec_gross_by_prod) > 0:
        gross_top_code = str(dec_gross_by_prod.index[0])
        gross_top_val = round(float(dec_gross_by_prod.iloc[0]), 2)
        gross_top_net = round(float(dec_net_by_prod.get(gross_top_code, 0.0)), 2)
        if gross_top_code != q5_top_product_dec_2011:
            q5_storno_note = (
                f" По валовым продажам лидировал {gross_top_code} (£{gross_top_val:,.2f}), "
                f"но крупная продажа была сторнирована (чистая выручка £{gross_top_net:,.2f}), "
                f"поэтому рейтинг построен по чистой выручке за вычетом возвратов."
            )

    # Q6: Изменение выручки в декабре 2011 vs ноябрь 2011, % (сопоставимое окно полных дней)
    nov_2011_net = net_df.loc[
        (net_df["InvoiceDate"].dt.year == 2011) & (net_df["InvoiceDate"].dt.month == 11)
    ]
    dec_max_ts = dec_2011_net["InvoiceDate"].max() if len(dec_2011_net) > 0 else pd.NaT

    if pd.notna(dec_max_ts) and (dec_max_ts.day < 31 or dec_max_ts.hour < 23):
        full_days = dec_max_ts.day - 1 if (dec_max_ts.hour < 23 and dec_max_ts.day > 1) else dec_max_ts.day
        dec_comp_rev = float(dec_2011_net.loc[dec_2011_net["InvoiceDate"].dt.day <= full_days, "Revenue"].sum())
        nov_comp_rev = float(nov_2011_net.loc[nov_2011_net["InvoiceDate"].dt.day <= full_days, "Revenue"].sum())
        dec_all_rev = float(dec_2011_net["Revenue"].sum())
        nov_all_rev = float(nov_2011_net["Revenue"].sum())
        naive_pct = round(100.0 * (dec_all_rev - nov_all_rev) / nov_all_rev, 2) if nov_all_rev != 0 else 0.0
        q6_note = (
            f"Декабрь 2011 неполон (данные обрываются {dec_max_ts.strftime('%Y-%m-%d %H:%M')}). "
            f"Сравнение выполнено по сопоставимому окну из {full_days} полных дней "
            f"(1–{full_days} дек: £{dec_comp_rev:,.2f} vs 1–{full_days} ноя: £{nov_comp_rev:,.2f}, чистая товарная выручка). "
            f"Наивное сравнение всего неполного декабря со всем ноябрём дало бы {naive_pct:+.2f}%."
        )
    else:
        dec_comp_rev = float(dec_2011_net["Revenue"].sum())
        nov_comp_rev = float(nov_2011_net["Revenue"].sum())
        q6_note = "Сравнение полных месяцев (чистая товарная выручка)."

    q6_dec_vs_nov_2011 = (
        round(100.0 * (dec_comp_rev - nov_comp_rev) / nov_comp_rev, 2) if nov_comp_rev != 0 else 0.0
    )

    # Q7: Месяц с наибольшим числом новых покупателей (с учётом левой обрезки)
    first_order_by_cust = inv_known_cust.groupby("customer_id")["order_date"].min()
    new_by_month = first_order_by_cust.dt.to_period("M").value_counts().sort_index()
    min_month = min_ts.to_period("M")

    first_month_cnt = int(new_by_month.get(min_month, 0))
    candidates = new_by_month.drop(index=min_month, errors="ignore")
    if len(candidates) > 0:
        best_month_period = candidates.idxmax()
        best_month_cnt = int(candidates.max())
    else:
        best_month_period = new_by_month.idxmax()
        best_month_cnt = int(new_by_month.max())

    q7_best_new_customers_month = str(best_month_period)

    # Доп. проверка после 12-месячного разогрева (второй год наблюдений)
    post_burnin = new_by_month.loc[new_by_month.index >= (min_month + 12)]
    burnin_note = ""
    if len(post_burnin) > 0:
        pb_month = str(post_burnin.idxmax())
        pb_cnt = int(post_burnin.max())
        burnin_note = (
            f" Внимание: ранние месяцы 2010 года всё ещё подвержены эффекту разогрева "
            f"(постоянные клиенты совершают первую покупку в окне выгрузки); "
            f"после 12-месячного разогрева (с {min_month + 12}) максимум приходится на {pb_month} ({pb_cnt} новых)."
        )

    result = {
        "q1_net_revenue": q1_net_revenue,
        "q2_orders_2010": q2_orders_2010,
        "q3_aov_2010": q3_aov_2010,
        "q4_repeat_share": q4_repeat_share,
        "q5_top_product_dec_2011": q5_top_product_dec_2011,
        "q6_dec_vs_nov_2011": q6_dec_vs_nov_2011,
        "q7_best_new_customers_month": q7_best_new_customers_month,
        "notes": {
            "q1_net_revenue": (
                f"Из {raw_rows} строк удалено {n_dups} полных дубликатов{dup_spike_note}; "
                f"исключены нетоварные/служебные коды ({n_non_prod_rows} строк, нетто £{non_prod_net_rev:,.2f}), "
                f"корректировки долгов A* ({n_bad_debt_rows} строк) и строки с Price <= 0 ({n_zero_neg_price} строк). "
                f"Вычтены возвраты по товарным позициям (накладные C*). "
                f"Обнаружены дробные доли пенса ({n_frac_pence} строк) и накладные с несколькими метками времени ({n_multi_ts_inv})."
            ),
            "q2_orders_2010": (
                f"Учтены только уникальные товарные накладные с продажами (Quantity > 0, Price > 0, без C*/A* и чисто нетоварных накладных) "
                f"по дате первой строки накладной. Включая {inv_2010_no_cust} заказов без Customer ID "
                f"(с заполненным Customer ID — {inv_2010_with_cust})."
            ),
            "q3_aov_2010": (
                f"Средний чек по товарным продажам до возвратов по всем {q2_orders_2010} заказам 2010 года "
                f"(только по заказам с известным Customer ID средний чек составляет £{aov_2010_with_cust:,.2f})."
            ),
            "q4_repeat_share": (
                f"Рассчитано только по идентифицированным покупателям ({repeat_customers} из {total_customers} "
                f"сделали >= 2 товарных заказов); {total_orders_no_cust} заказов без Customer ID исключены."
            ),
            "q5_top_product_dec_2011": (
                f"Чистая выручка лидера {q5_top_product_dec_2011} составила £{q5_top_net_val:,.2f}.{q5_storno_note} "
                f"Период декабря 2011 неполон (до {max_ts.strftime('%Y-%m-%d %H:%M')})."
            ),
            "q6_dec_vs_nov_2011": q6_note,
            "q7_best_new_customers_month": (
                f"Исключён первый месяц выгрузки {min_month} ({first_month_cnt} покупателей) из-за левой обрезки "
                f"(отсутствует более ранняя история). Лидер среди остальных месяцев: {q7_best_new_customers_month} "
                f"({best_month_cnt} новых). Учтены только заказы с известным Customer ID.{burnin_note}"
            ),
        },
    }

    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()