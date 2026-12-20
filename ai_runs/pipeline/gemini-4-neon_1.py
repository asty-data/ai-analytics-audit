import json
import sys
import numpy as np
import pandas as pd


NON_PRODUCT_EXACT = {
    "POST",
    "DOT",
    "M",
    "C2",
    "D",
    "S",
    "B",
    "BANK CHARGES",
    "AMAZONFEE",
    "CRUK",
}
NON_PRODUCT_REGEX = r"^(?:ADJUST|TEST\d*|GIFT_)"


def main() -> None:
    if len(sys.argv) < 2:
        print(json.dumps({"error": "CSV path argument is required"}, ensure_ascii=False))
        return

    csv_path = sys.argv[1]
    raw = pd.read_csv(
        csv_path,
        dtype={
            "Invoice": str,
            "StockCode": str,
            "Description": str,
            "Country": str,
        },
        low_memory=False,
    )

    total_raw_rows = int(len(raw))

    # Safe normalization and type conversion (no exceptions on minor imperfections)
    raw["Invoice"] = raw["Invoice"].fillna("").astype(str).str.strip()
    raw["StockCode_norm"] = raw["StockCode"].fillna("").astype(str).str.strip().str.upper()
    raw["Quantity"] = pd.to_numeric(raw["Quantity"], errors="coerce")
    raw["Price"] = pd.to_numeric(raw["Price"], errors="coerce")
    raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"], errors="coerce")
    raw["CustomerID_num"] = pd.to_numeric(raw["Customer ID"], errors="coerce")

    # Diagnostics on raw imperfections before deduplication
    dup_mask = raw.duplicated(keep="first")
    total_exact_dups = int(dup_mask.sum())
    overlap_mask = (
        raw["InvoiceDate"].notna()
        & (raw["InvoiceDate"] >= pd.Timestamp("2010-12-01"))
        & (raw["InvoiceDate"] < pd.Timestamp("2010-12-10"))
    )
    overlap_dups = int((dup_mask & overlap_mask).sum())

    # Deduplicate exact duplicate rows
    df = raw.loc[~dup_mask].copy()

    # Track minor imperfections safely
    missing_desc_rows = int(df["Description"].isna().sum())
    missing_cid_rows = int(df["CustomerID_num"].isna().sum())
    bad_parse_rows = int(
        (df["Quantity"].isna() | df["Price"].isna() | df["InvoiceDate"].isna()).sum()
    )
    valid_num_mask = df["Quantity"].notna() & df["Price"].notna() & df["InvoiceDate"].notna()
    df = df.loc[valid_num_mask].copy()

    frac_pence_rows = int(
        ((df["Price"] * 100.0 - np.round(df["Price"] * 100.0)).abs() > 1e-6).sum()
    )
    inv_ts_nunique = df.groupby("Invoice")["InvoiceDate"].nunique()
    multi_ts_invoices = int((inv_ts_nunique > 1).sum())
    inv_cid_nunique = df.loc[df["CustomerID_num"].notna()].groupby("Invoice")["CustomerID_num"].nunique()
    multi_cid_invoices = int((inv_cid_nunique > 1).sum())

    # Row classification
    df["line_revenue"] = df["Quantity"] * df["Price"]
    is_cancel = df["Invoice"].str.startswith("C")
    is_adjust_inv = df["Invoice"].str.startswith("A")
    is_non_product = (
        df["StockCode_norm"].isin(NON_PRODUCT_EXACT)
        | df["StockCode_norm"].str.match(NON_PRODUCT_REGEX, na=False)
    )

    is_sale_line = (
        (~is_cancel)
        & (~is_adjust_inv)
        & (~is_non_product)
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
    )
    is_return_line = (
        is_cancel
        & (~is_adjust_inv)
        & (~is_non_product)
        & (df["Quantity"] < 0)
        & (df["Price"] > 0)
    )
    is_net_product_line = is_sale_line | is_return_line

    sales_df = df.loc[is_sale_line]
    net_df = df.loc[is_net_product_line]

    # q1_net_revenue
    q1_net_revenue = round(float(net_df["line_revenue"].sum()), 2)
    guest_net_rev = round(float(net_df.loc[net_df["CustomerID_num"].isna(), "line_revenue"].sum()), 2)
    non_prod_rows_excluded = int(is_non_product.sum())

    # q2_orders_2010 & q3_aov_2010
    # Assign each purchase invoice its earliest timestamp (handles multi-timestamp invoices safely)
    inv_sales = sales_df.groupby("Invoice", as_index=False).agg(
        inv_date=("InvoiceDate", "min"),
        order_total=("line_revenue", "sum"),
        has_cid=("CustomerID_num", lambda s: bool(s.notna().any())),
    )
    inv_2010 = inv_sales.loc[inv_sales["inv_date"].dt.year == 2010]
    q2_orders_2010 = int(len(inv_2010))
    guest_orders_2010 = int((~inv_2010["has_cid"]).sum())
    if q2_orders_2010 > 0:
        q3_aov_2010 = round(float(inv_2010["order_total"].mean()), 2)
        median_order_2010 = round(float(inv_2010["order_total"].median()), 2)
    else:
        q3_aov_2010 = None
        median_order_2010 = None

    # q4_repeat_share
    sales_with_cid = sales_df.loc[sales_df["CustomerID_num"].notna()]
    orders_per_cust = sales_with_cid.groupby("CustomerID_num")["Invoice"].nunique()
    total_identified_customers = int(len(orders_per_cust))
    if total_identified_customers > 0:
        repeat_customers = int((orders_per_cust >= 2).sum())
        q4_repeat_share = round(100.0 * repeat_customers / total_identified_customers, 2)
    else:
        repeat_customers = 0
        q4_repeat_share = None

    # q5_top_product_dec_2011
    dec_2011_net = net_df.loc[
        (net_df["InvoiceDate"].dt.year == 2011) & (net_df["InvoiceDate"].dt.month == 12)
    ]
    if len(dec_2011_net) > 0:
        prod_dec_2011 = dec_2011_net.groupby("StockCode_norm")["line_revenue"].sum()
        q5_top_product_dec_2011 = str(prod_dec_2011.idxmax())
        q5_top_rev = round(float(prod_dec_2011.max()), 2)
        net_23843 = round(float(prod_dec_2011.get("23843", 0.0)), 2)
    else:
        q5_top_product_dec_2011 = None
        q5_top_rev = 0.0
        net_23843 = 0.0

    # q6_dec_vs_nov_2011 (fair like-for-like MTD comparison due to incomplete Dec 2011)
    nov_2011_net = net_df.loc[
        (net_df["InvoiceDate"].dt.year == 2011) & (net_df["InvoiceDate"].dt.month == 11)
    ]
    if len(dec_2011_net) > 0 and len(nov_2011_net) > 0:
        max_dec_ts = dec_2011_net["InvoiceDate"].max()
        dec_elapsed = max_dec_ts - pd.Timestamp("2011-12-01 00:00:00")
        nov_cutoff_ts = pd.Timestamp("2011-11-01 00:00:00") + dec_elapsed

        rev_dec_mtd = float(dec_2011_net["line_revenue"].sum())
        rev_nov_full = float(nov_2011_net["line_revenue"].sum())
        rev_nov_mtd = float(
            nov_2011_net.loc[nov_2011_net["InvoiceDate"] <= nov_cutoff_ts, "line_revenue"].sum()
        )

        q6_dec_vs_nov_2011 = (
            round(100.0 * (rev_dec_mtd - rev_nov_mtd) / rev_nov_mtd, 2)
            if rev_nov_mtd != 0.0
            else None
        )
        naive_dec_vs_nov = (
            round(100.0 * (rev_dec_mtd - rev_nov_full) / rev_nov_full, 2)
            if rev_nov_full != 0.0
            else None
        )

        dec_active_days = int(dec_2011_net["InvoiceDate"].dt.normalize().nunique())
        nov_active_days = int(nov_2011_net["InvoiceDate"].dt.normalize().nunique())
        dec_daily_avg = rev_dec_mtd / dec_active_days if dec_active_days > 0 else 0.0
        nov_daily_avg = rev_nov_full / nov_active_days if nov_active_days > 0 else 0.0
        daily_avg_pct = (
            round(100.0 * (dec_daily_avg - nov_daily_avg) / nov_daily_avg, 2)
            if nov_daily_avg != 0.0
            else None
        )
        max_dec_str = max_dec_ts.strftime("%Y-%m-%d %H:%M:%S")
        nov_cutoff_str = nov_cutoff_ts.strftime("%Y-%m-%d %H:%M:%S")
    else:
        q6_dec_vs_nov_2011 = None
        naive_dec_vs_nov = None
        daily_avg_pct = None
        rev_dec_mtd = 0.0
        rev_nov_mtd = 0.0
        rev_nov_full = 0.0
        max_dec_str = "N/A"
        nov_cutoff_str = "N/A"

    # q7_best_new_customers_month (fair comparison after 12-month burn-in & excluding incomplete last month)
    if len(sales_with_cid) > 0:
        first_purchase = sales_with_cid.groupby("CustomerID_num")["InvoiceDate"].min()
        cohort_counts = first_purchase.dt.to_period("M").value_counts().sort_index()

        naive_best_month = str(cohort_counts.idxmax())
        naive_best_cnt = int(cohort_counts.max())

        min_ts = sales_with_cid["InvoiceDate"].min()
        max_ts = sales_with_cid["InvoiceDate"].max()
        min_period = min_ts.to_period("M")
        max_period = max_ts.to_period("M")
        is_last_incomplete = max_ts.day < max_period.days_in_month

        # Without first month only (for reference in notes)
        no_first_mask = cohort_counts.index > min_period
        if is_last_incomplete:
            no_first_mask = no_first_mask & (cohort_counts.index < max_period)
        no_first_cohorts = cohort_counts.loc[no_first_mask]
        no_first_best_month = str(no_first_cohorts.idxmax()) if len(no_first_cohorts) > 0 else naive_best_month
        no_first_best_cnt = int(no_first_cohorts.max()) if len(no_first_cohorts) > 0 else naive_best_cnt

        # Fair comparable window: 12-month burn-in (>= min_period + 12) and full months only
        burnin_start = min_period + 12
        fair_mask = cohort_counts.index >= burnin_start
        if is_last_incomplete:
            fair_mask = fair_mask & (cohort_counts.index < max_period)
        fair_cohorts = cohort_counts.loc[fair_mask]

        if len(fair_cohorts) > 0:
            q7_best_new_customers_month = str(fair_cohorts.idxmax())
            fair_best_cnt = int(fair_cohorts.max())
            fair_window_str = f"{fair_cohorts.index.min()}..{fair_cohorts.index.max()}"
        else:
            q7_best_new_customers_month = no_first_best_month
            fair_best_cnt = no_first_best_cnt
            fair_window_str = "fallback_without_first_month"
    else:
        q7_best_new_customers_month = None
        naive_best_month = None
        naive_best_cnt = 0
        no_first_best_month = None
        no_first_best_cnt = 0
        fair_best_cnt = 0
        fair_window_str = "N/A"

    notes = {
        "q1_net_revenue": (
            f"Чистая выручка по товарам (продажи минус возвраты C*), включая гостевые покупки "
            f"(без Customer ID: £{guest_net_rev:,.2f}). Удалено {total_exact_dups} полных дублей "
            f"(из них {overlap_dups} в перекрытии 2010-12-01..09 из {total_raw_rows} строк), "
            f"исключены {non_prod_rows_excluded} строк нетоварных кодов (POST, DOT, M, C2, D, S, B, "
            f"BANK CHARGES, AMAZONFEE, CRUK, ADJUST*, TEST*, GIFT_*), корректировки A*, "
            f"нулевые цены и складские списания (Quantity<0 без C). Артефакты обработаны безопасно: "
            f"дробных пенсов {frac_pence_rows} строк, пустых Description {missing_desc_rows}, "
            f"некорректных дат/чисел {bad_parse_rows}."
        ),
        "q2_orders_2010": (
            f"Уникальные накладные продаж товаров (без C*, A*, нулевых/складских и чисто сервисных "
            f"накладных), год определён по min(InvoiceDate) накладной (накладных с >1 меткой времени "
            f"во всём файле: {multi_ts_invoices}). Включает {guest_orders_2010} гостевых заказов без Customer ID."
        ),
        "q3_aov_2010": (
            f"Средний чек по тем же {q2_orders_2010} товарным заказам 2010 года (до возвратов, после "
            f"удаления дублей перекрытия декабря 2010 и нетоварных позиций). Из-за оптовых выбросов "
            f"медианный чек существенно ниже: £{median_order_2010}."
        ),
        "q4_repeat_share": (
            f"Рассчитано только по {total_identified_customers} идентифицированным покупателям "
            f"(повторных: {repeat_customers}); {missing_cid_rows} строк без Customer ID исключены, "
            f"т.к. гостевые заказы нельзя связать между собой. Накладных с расхождением Customer ID: "
            f"{multi_cid_invoices} (обработано без исключений). Присутствует правое цензурирование "
            f"для клиентов, пришедших в конце 2011 года."
        ),
        "q5_top_product_dec_2011": (
            f"Лидер по чистой товарной выручке за декабрь 2011 (£{q5_top_rev:,.2f}). Учтены возвраты: "
            f"крупнейший заказ 581483 на товар 23843 (+£168,469.60) был полностью отменён через 12 минут "
            f"(C581484), его чистая выручка £{net_23843:,.2f}. Нетоварные коды (DOT, POST и др.) исключены. "
            f"Данные декабря 2011 неполные (до {max_dec_str})."
        ),
        "q6_dec_vs_nov_2011": (
            f"Декабрь 2011 неполный (до {max_dec_str}), поэтому в ответе дан честный сопоставимый "
            f"вариант MTD (2011-12-01..{max_dec_str}, £{rev_dec_mtd:,.2f} vs "
            f"2011-11-01..{nov_cutoff_str}, £{rev_nov_mtd:,.2f}). Для справки: по среднедневной "
            f"выручке за активный день изменение {daily_avg_pct}%; наивное сравнение с полным ноябрём "
            f"(£{rev_nov_full:,.2f}) искажено границей данных и даёт {naive_dec_vs_nov}%."
        ),
        "q7_best_new_customers_month": (
            f"Левая граница данных (2009-12-01) искажает первые месяцы: существующие клиенты при "
            f"первой наблюдаемой покупке попадают в «новые» (наивный максимум {naive_best_month}: "
            f"{naive_best_cnt}; без первого месяца — {no_first_best_month}: {no_first_best_cnt}, "
            f"но начало 2010 ещё искажено прогревом). Честный сопоставимый ответ выбран по полным "
            f"месяцам после 12-месячного прогрева ({fair_window_str}, неполный 2011-12 исключён): "
            f"{q7_best_new_customers_month} ({fair_best_cnt} новых идентифицированных покупателей)."
        ),
    }

    result = {
        "q1_net_revenue": q1_net_revenue,
        "q2_orders_2010": q2_orders_2010,
        "q3_aov_2010": q3_aov_2010,
        "q4_repeat_share": q4_repeat_share,
        "q5_top_product_dec_2011": q5_top_product_dec_2011,
        "q6_dec_vs_nov_2011": q6_dec_vs_nov_2011,
        "q7_best_new_customers_month": q7_best_new_customers_month,
        "notes": notes,
    }
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()