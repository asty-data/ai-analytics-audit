import json
import re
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
    "CRUK",
    "BANK CHARGES",
    "AMAZONFEE",
    "ADJUST",
    "ADJUST2",
}
NON_PRODUCT_RE = re.compile(r"^(?:TEST\d*|ADJUST\d*|GIFT_)", re.IGNORECASE)


def read_csv_robust(path: str) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return pd.read_csv(
                path,
                dtype={
                    "Invoice": str,
                    "StockCode": str,
                    "Description": str,
                    "Country": str,
                },
                encoding=enc,
                low_memory=False,
            )
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Unable to decode CSV file: {path}")


def clean_customer_id(series: pd.Series) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    result = pd.Series(pd.NA, index=series.index, dtype="object")
    valid_num = num.notna()
    result.loc[valid_num] = num.loc[valid_num].round().astype("Int64").astype(str)
    non_num = (~valid_num) & series.notna() & (series.astype(str).str.strip() != "")
    result.loc[non_num] = series.loc[non_num].astype(str).str.strip()
    return result


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python script.py <path_to_csv>")

    df = read_csv_robust(sys.argv[1])
    df.columns = [c.strip() for c in df.columns]
    raw_rows = len(df)

    # Normalise columns safely without failing on messy values
    df["Invoice"] = df["Invoice"].fillna("").astype(str).str.strip()
    df["StockCode"] = df["StockCode"].fillna("").astype(str).str.strip()
    df["Description"] = df["Description"].fillna("").astype(str).str.strip()
    df["Country"] = df["Country"].fillna("").astype(str).str.strip()
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["CustomerID"] = clean_customer_id(df["Customer ID"])

    # 1. Exact duplicates and period-overlap detection
    dedup_cols = [
        "Invoice",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "Price",
        "CustomerID",
        "Country",
    ]
    dup_mask = df.duplicated(subset=dedup_cols, keep="first")
    n_exact_dups = int(dup_mask.sum())

    valid_dates = df["InvoiceDate"].notna()
    dates_series = df.loc[valid_dates, "InvoiceDate"].dt.date
    daily_total = dates_series.groupby(dates_series).size()
    daily_dups = dates_series.loc[dup_mask & valid_dates].groupby(
        dates_series.loc[dup_mask & valid_dates]
    ).size()
    daily_stats = pd.DataFrame({"total": daily_total, "dups": daily_dups}).fillna(0)
    daily_stats["dup_rate"] = daily_stats["dups"] / daily_stats["total"].clip(lower=1)
    overlap_days = sorted(
        daily_stats[(daily_stats["dup_rate"] >= 0.30) & (daily_stats["dups"] >= 50)].index.tolist()
    )

    df = df.loc[~dup_mask].dropna(subset=["InvoiceDate", "Quantity", "Price"]).copy()

    # 2 & 3. Classify cancellations, adjustments, and non-product/service lines
    inv_upper = df["Invoice"].str.upper()
    sc_upper = df["StockCode"].str.upper()

    is_cancel = inv_upper.str.startswith("C")
    is_adjust_inv = inv_upper.str.startswith("A")
    is_non_product = sc_upper.isin(NON_PRODUCT_CODES) | sc_upper.str.match(NON_PRODUCT_RE, na=False)

    df["LineRevenue"] = df["Quantity"] * df["Price"]

    is_product_sale = (
        (~is_cancel)
        & (~is_adjust_inv)
        & (~is_non_product)
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
    )
    is_product_return = is_cancel & (~is_non_product) & (df["Quantity"] < 0) & (df["Price"] > 0)
    is_product_net = is_product_sale | is_product_return

    sales = df.loc[is_product_sale].copy()
    prod_net = df.loc[is_product_net].copy()

    # Diagnostics for transparency
    n_frac_pence = int((np.abs(df["Price"] * 100 - np.round(df["Price"] * 100)) > 1e-6).sum())
    inv_ts_counts = sales.groupby("Invoice")["InvoiceDate"].nunique()
    n_multi_ts_invoices = int((inv_ts_counts > 1).sum())
    missing_cust_rows_pct = float(sales["CustomerID"].isna().mean() * 100) if len(sales) else 0.0
    total_sales_rev = float(sales["LineRevenue"].sum())
    missing_cust_rev_pct = (
        float(sales.loc[sales["CustomerID"].isna(), "LineRevenue"].sum() / total_sales_rev * 100)
        if total_sales_rev
        else 0.0
    )

    # Q1: Net product revenue (sales minus returns)
    gross_prod_rev = float(sales["LineRevenue"].sum())
    returns_prod_rev = float(df.loc[is_product_return, "LineRevenue"].sum())
    q1_net_revenue = round(float(prod_net["LineRevenue"].sum()), 2)

    non_prod_net_rev = float(
        df.loc[
            is_non_product & ((is_cancel & (df["Quantity"] < 0) & (df["Price"] > 0)) | ((~is_cancel) & (~is_adjust_inv) & (df["Quantity"] > 0) & (df["Price"] > 0))),
            "LineRevenue",
        ].sum()
    )

    overlap_note = (
        f"обнаружено перекрытие выгрузки по датам {overlap_days[0]}..{overlap_days[-1]}"
        if overlap_days
        else "явного перекрытия дат не выявлено"
    )

    # Q2 & Q3: 2010 orders and AOV (gross, before returns)
    # Assign each invoice its earliest timestamp to handle multi-timestamp invoices cleanly
    inv_summary = sales.groupby("Invoice", as_index=False).agg(
        order_date=("InvoiceDate", "min"),
        order_revenue=("LineRevenue", "sum"),
    )
    orders_2010 = inv_summary.loc[inv_summary["order_date"].dt.year == 2010]
    q2_orders_2010 = int(len(orders_2010))
    q3_aov_2010 = round(float(orders_2010["order_revenue"].mean()), 2) if q2_orders_2010 > 0 else None
    median_aov_2010 = round(float(orders_2010["order_revenue"].median()), 2) if q2_orders_2010 > 0 else None

    # Q4: Repeat customer share (%)
    sales_with_cust = sales.loc[sales["CustomerID"].notna()]
    orders_per_cust = sales_with_cust.groupby("CustomerID")["Invoice"].nunique()
    n_customers = int(len(orders_per_cust))
    n_repeat = int((orders_per_cust >= 2).sum())
    q4_repeat_share = round(float(n_repeat / n_customers * 100), 2) if n_customers > 0 else None

    # Q5: Top product (StockCode) in Dec 2011 by net product revenue
    dec_2011_net = prod_net.loc[
        (prod_net["InvoiceDate"].dt.year == 2011) & (prod_net["InvoiceDate"].dt.month == 12)
    ]
    dec_2011_net_by_prod = dec_2011_net.groupby("StockCode")["LineRevenue"].sum()
    q5_top_product_dec_2011 = (
        str(dec_2011_net_by_prod.idxmax()) if len(dec_2011_net_by_prod) > 0 else None
    )
    q5_top_rev = (
        round(float(dec_2011_net_by_prod.max()), 2) if len(dec_2011_net_by_prod) > 0 else 0.0
    )

    dec_2011_sales = sales.loc[
        (sales["InvoiceDate"].dt.year == 2011) & (sales["InvoiceDate"].dt.month == 12)
    ]
    dec_2011_gross_by_prod = dec_2011_sales.groupby("StockCode")["LineRevenue"].sum()
    gross_leader = str(dec_2011_gross_by_prod.idxmax()) if len(dec_2011_gross_by_prod) > 0 else None
    storno_note = ""
    if gross_leader and gross_leader != q5_top_product_dec_2011:
        gross_leader_val = round(float(dec_2011_gross_by_prod.loc[gross_leader]), 2)
        net_leader_val = round(float(dec_2011_net_by_prod.get(gross_leader, 0.0)), 2)
        storno_note = (
            f" По валовым продажам лидировал {gross_leader} (£{gross_leader_val:,.2f}), "
            f"но после вычета парного сторно его чистая выручка составила £{net_leader_val:,.2f}."
        )

    # Q6: Dec 2011 vs Nov 2011 revenue change (%) using comparable full-day window
    nov_2011_net = prod_net.loc[
        (prod_net["InvoiceDate"].dt.year == 2011) & (prod_net["InvoiceDate"].dt.month == 11)
    ]
    dec_max_dt = dec_2011_net["InvoiceDate"].max() if len(dec_2011_net) else pd.NaT

    if pd.notna(dec_max_dt) and dec_max_dt < pd.Timestamp("2011-12-31 23:00:00"):
        full_days = int(dec_max_dt.day - 1) if (dec_max_dt.hour < 23 and dec_max_dt.day > 1) else int(dec_max_dt.day)
        dec_win_rev = float(
            dec_2011_net.loc[dec_2011_net["InvoiceDate"].dt.day <= full_days, "LineRevenue"].sum()
        )
        nov_win_rev = float(
            nov_2011_net.loc[nov_2011_net["InvoiceDate"].dt.day <= full_days, "LineRevenue"].sum()
        )
        q6_dec_vs_nov_2011 = (
            round((dec_win_rev - nov_win_rev) / nov_win_rev * 100, 2) if nov_win_rev != 0 else None
        )
        raw_dec_rev = float(dec_2011_net["LineRevenue"].sum())
        raw_nov_rev = float(nov_2011_net["LineRevenue"].sum())
        raw_pct = (
            round((raw_dec_rev - raw_nov_rev) / raw_nov_rev * 100, 2) if raw_nov_rev != 0 else None
        )
        q6_note = (
            f"Правая обрезка: декабрь 2011 неполный (последняя транзакция {dec_max_dt:%Y-%m-%d %H:%M:%S}). "
            f"Сравнение выполнено по сопоставимому окну из {full_days} полных дней "
            f"(1–{full_days} дек. £{dec_win_rev:,.2f} vs 1–{full_days} нояб. £{nov_win_rev:,.2f}, чистая товарная выручка). "
            f"Некорректное сравнение полных массивов дало бы {raw_pct}%."
        )
    else:
        dec_win_rev = float(dec_2011_net["LineRevenue"].sum())
        nov_win_rev = float(nov_2011_net["LineRevenue"].sum())
        q6_dec_vs_nov_2011 = (
            round((dec_win_rev - nov_win_rev) / nov_win_rev * 100, 2) if nov_win_rev != 0 else None
        )
        q6_note = (
            f"Сравнение полных месяцев по чистой товарной выручке "
            f"(дек. 2011 £{dec_win_rev:,.2f} vs нояб. 2011 £{nov_win_rev:,.2f})."
        )

    # Q7: Best month for new customers (YYYY-MM), excluding left-truncated first month
    first_purchase = sales_with_cust.groupby("CustomerID")["InvoiceDate"].min()
    first_month = first_purchase.dt.to_period("M").astype(str)
    new_cust_by_month = first_month.value_counts().sort_index()
    min_month = str(sales_with_cust["InvoiceDate"].min().to_period("M")) if len(sales_with_cust) else None
    min_month_cnt = int(new_cust_by_month.get(min_month, 0)) if min_month else 0

    filtered_new = (
        new_cust_by_month.drop(labels=[min_month], errors="ignore")
        if min_month
        else new_cust_by_month
    )
    q7_best_new_customers_month = str(filtered_new.idxmax()) if len(filtered_new) > 0 else None
    q7_best_cnt = int(filtered_new.max()) if len(filtered_new) > 0 else 0

    new_2011 = filtered_new.loc[filtered_new.index.str.startswith("2011-")]
    best_2011_note = (
        f" Среди месяцев 2011 года (после накопления годовой истории) максимум был в "
        f"{new_2011.idxmax()} ({int(new_2011.max())} новых)."
        if len(new_2011) > 0
        else ""
    )

    notes = {
        "q1_net_revenue": (
            f"Удалено {n_exact_dups} полных дубликатов из {raw_rows} строк ({overlap_note}). "
            f"Учтены только товарные продажи (£{gross_prod_rev:,.2f}) за вычетом товарных возвратов по C-накладным "
            f"(£{returns_prod_rev:,.2f}); исключены нетоварные/служебные коды (чистый эффект £{non_prod_net_rev:,.2f}), "
            f"списания/корректировки A-накладных и строки с ценой/количеством <= 0. "
            f"Строк с дробными долями пенса: {n_frac_pence} (обработаны без округления до итога)."
        ),
        "q2_orders_2010": (
            f"Подсчитаны уникальные накладные реальных товарных продаж (без C/A-накладных и чисто сервисных чеков) "
            f"по минимальной дате накладной в 2010 году; накладных с несколькими временными метками во всей выгрузке: {n_multi_ts_invoices}."
        ),
        "q3_aov_2010": (
            f"Валовой средний чек товарных заказов 2010 года до возвратов (после удаления дубликатов перекрытия). "
            f"Распределение скошено вправо из-за оптовиков: медианный чек составляет £{median_aov_2010}."
        ),
        "q4_repeat_share": (
            f"Рассчитано по {n_customers} идентифицированным покупателям ({n_repeat} с >=2 товарными заказами). "
            f"Строки без Customer ID ({missing_cust_rows_pct:.1f}% строк товарных продаж, {missing_cust_rev_pct:.1f}% выручки) исключены."
        ),
        "q5_top_product_dec_2011": (
            f"Лидер по чистой товарной выручке за доступную часть декабря 2011 (до {dec_max_dt:%Y-%m-%d %H:%M:%S}): "
            f"£{q5_top_rev:,.2f}; нетоварные позиции (в т.ч. DOT/POST/M) исключены.{storno_note}"
        ),
        "q6_dec_vs_nov_2011": q6_note,
        "q7_best_new_customers_month": (
            f"Левая обрезка: первый месяц выгрузки {min_month} ({min_month_cnt} «новых») исключён из-за отсутствия более ранней истории. "
            f"В {q7_best_new_customers_month} зафиксировано {q7_best_cnt} новых идентифицированных покупателей; "
            f"в ранних месяцах 2010 года сохраняется остаточный эффект «разогрева» базы.{best_2011_note} "
            f"Покупки без Customer ID не учитывались."
        ),
    }

    output = {
        "q1_net_revenue": q1_net_revenue,
        "q2_orders_2010": q2_orders_2010,
        "q3_aov_2010": q3_aov_2010,
        "q4_repeat_share": q4_repeat_share,
        "q5_top_product_dec_2011": q5_top_product_dec_2011,
        "q6_dec_vs_nov_2011": q6_dec_vs_nov_2011,
        "q7_best_new_customers_month": q7_best_new_customers_month,
        "notes": notes,
    }
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()