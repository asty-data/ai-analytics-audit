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
    "POSTAGE",
    "DISCOUNT",
    "CARRIAGE",
    "MANUAL",
}
NON_PRODUCT_PREFIXES = ("ADJUST", "TEST", "GIFT_")


def load_csv(path: str) -> pd.DataFrame:
    dtype_map = {
        "Invoice": "string",
        "StockCode": "string",
        "Description": "string",
        "Country": "string",
    }
    try:
        return pd.read_csv(path, dtype=dtype_map, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, dtype=dtype_map, encoding="latin1", low_memory=False)


def main() -> None:
    if len(sys.argv) < 2:
        print(json.dumps({"error": "CSV path argument is required"}, ensure_ascii=False))
        return

    df = load_csv(sys.argv[1])
    raw_rows = len(df)

    # Безопасное приведение типов без исключений
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["Customer ID"] = pd.to_numeric(df["Customer ID"], errors="coerce")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    # Удаление полных дубликатов (включая склейку 1–9 декабря 2010 г.)
    df = df.drop_duplicates().copy()
    dup_removed = raw_rows - len(df)

    inv = df["Invoice"].fillna("").str.strip()
    code = df["StockCode"].fillna("").str.strip().str.upper()

    df["_inv"] = inv
    df["_code"] = code
    df["_is_cancel"] = inv.str.startswith("C")
    df["_is_adjust"] = inv.str.startswith("A")
    df["_is_sale_inv"] = (~df["_is_cancel"]) & (~df["_is_adjust"]) & (inv != "")
    df["_is_product"] = ~(
        code.isin(NON_PRODUCT_EXACT)
        | code.str.startswith(NON_PRODUCT_PREFIXES)
        | (code == "")
    )
    df["_rev"] = df["Quantity"] * df["Price"]

    # Диагностика второстепенных аномалий (без остановки скрипта)
    price_valid = df["Price"].dropna()
    frac_pence_rows = int(
        (np.abs(price_valid * 100 - np.round(price_valid * 100)) > 1e-6).sum()
    )
    missing_desc_rows = int(df["Description"].isna().sum())
    missing_cust_rows = int(df["Customer ID"].isna().sum())
    missing_cust_pct = round(missing_cust_rows / len(df) * 100, 1) if len(df) > 0 else 0.0
    multi_ts_invoices = int((df.groupby("_inv")["InvoiceDate"].nunique() > 1).sum())
    multi_cust_invoices = int(
        (df.groupby("_inv")["Customer ID"].nunique(dropna=True) > 1).sum()
    )

    # Базовые рабочие срезы
    valid_net_mask = (
        df["_is_product"]
        & (df["Price"] > 0)
        & df["InvoiceDate"].notna()
        & (
            (df["_is_sale_inv"] & (df["Quantity"] > 0))
            | (df["_is_cancel"] & (df["Quantity"] < 0))
        )
    )
    valid_sales_mask = (
        df["_is_product"]
        & df["_is_sale_inv"]
        & (df["Price"] > 0)
        & (df["Quantity"] > 0)
        & df["InvoiceDate"].notna()
    )

    net_df = df.loc[valid_net_mask]
    sales_df = df.loc[valid_sales_mask]

    # Q1: чистая товарная выручка за весь период
    q1_net_revenue = round(float(net_df["_rev"].sum()), 2)

    # Q2 и Q3: заказы и средний чек в 2010 году (до возвратов)
    orders_agg = sales_df.groupby("_inv", as_index=False).agg(
        order_date=("InvoiceDate", "min"),
        order_rev=("_rev", "sum"),
    )
    orders_2010 = orders_agg.loc[orders_agg["order_date"].dt.year == 2010]
    q2_orders_2010 = int(len(orders_2010))
    q3_aov_2010 = (
        round(float(orders_2010["order_rev"].mean()), 2) if q2_orders_2010 > 0 else 0.0
    )
    median_aov_2010 = (
        round(float(orders_2010["order_rev"].median()), 2) if q2_orders_2010 > 0 else 0.0
    )

    # Q4: доля повторных покупателей (>= 2 валидных товарных заказов)
    sales_cust = sales_df.loc[sales_df["Customer ID"].notna()]
    orders_per_cust = sales_cust.groupby("Customer ID")["_inv"].nunique()
    total_cust = int(len(orders_per_cust))
    repeat_cust = int((orders_per_cust >= 2).sum())
    q4_repeat_share = (
        round(repeat_cust / total_cust * 100, 2) if total_cust > 0 else 0.0
    )

    # Q5: топ-товар декабря 2011 года по чистой выручке
    dec_2011_net = net_df.loc[
        (net_df["InvoiceDate"].dt.year == 2011) & (net_df["InvoiceDate"].dt.month == 12)
    ]
    prod_dec_2011 = dec_2011_net.groupby("_code")["_rev"].sum()
    if not prod_dec_2011.empty:
        q5_top_product_dec_2011 = str(prod_dec_2011.idxmax())
        q5_top_rev = round(float(prod_dec_2011.max()), 2)
    else:
        q5_top_product_dec_2011 = ""
        q5_top_rev = 0.0

    # Q6: динамика декабря 2011 vs ноября 2011 (сопоставимый MTD-период)
    nov_2011_net = net_df.loc[
        (net_df["InvoiceDate"].dt.year == 2011) & (net_df["InvoiceDate"].dt.month == 11)
    ]
    max_dec_ts = dec_2011_net["InvoiceDate"].max()
    if pd.notna(max_dec_ts) and not nov_2011_net.empty:
        nov_cutoff = max_dec_ts - pd.DateOffset(months=1)
        dec_mtd_rev = float(dec_2011_net["_rev"].sum())
        nov_mtd_rev = float(
            nov_2011_net.loc[nov_2011_net["InvoiceDate"] <= nov_cutoff, "_rev"].sum()
        )
        q6_dec_vs_nov_2011 = (
            round((dec_mtd_rev - nov_mtd_rev) / nov_mtd_rev * 100, 2)
            if nov_mtd_rev != 0
            else 0.0
        )

        nov_full_rev = float(nov_2011_net["_rev"].sum())
        naive_dec_vs_nov = (
            round((dec_mtd_rev - nov_full_rev) / nov_full_rev * 100, 2)
            if nov_full_rev != 0
            else 0.0
        )

        full_day_limit = max_dec_ts.day - 1
        dec_full_days = float(
            dec_2011_net.loc[dec_2011_net["InvoiceDate"].dt.day <= full_day_limit, "_rev"].sum()
        )
        nov_full_days = float(
            nov_2011_net.loc[nov_2011_net["InvoiceDate"].dt.day <= full_day_limit, "_rev"].sum()
        )
        full_days_pct = (
            round((dec_full_days - nov_full_days) / nov_full_days * 100, 2)
            if nov_full_days != 0
            else 0.0
        )
        max_dec_str = max_dec_ts.strftime("%Y-%m-%d %H:%M:%S")
        nov_cutoff_str = nov_cutoff.strftime("%Y-%m-%d %H:%M:%S")
    else:
        q6_dec_vs_nov_2011 = 0.0
        naive_dec_vs_nov = 0.0
        full_days_pct = 0.0
        full_day_limit = 0
        max_dec_str = "N/A"
        nov_cutoff_str = "N/A"

    # Q7: лучший месяц по притоку новых покупателей (с учётом левой и правой границ)
    if not sales_cust.empty:
        first_purchase = sales_cust.groupby("Customer ID")["InvoiceDate"].min()
        first_months = first_purchase.dt.to_period("M").astype(str)
        new_by_month = first_months.value_counts().sort_index()

        naive_best_month = str(new_by_month.idxmax())
        naive_best_cnt = int(new_by_month.max())

        min_period = sales_cust["InvoiceDate"].min().to_period("M")
        max_period = sales_cust["InvoiceDate"].max().to_period("M")
        min_month = str(min_period)
        max_month = str(max_period)

        no_first = new_by_month.loc[
            (new_by_month.index > min_month) & (new_by_month.index < max_month)
        ]
        no_first_month = str(no_first.idxmax()) if not no_first.empty else naive_best_month
        no_first_cnt = int(no_first.max()) if not no_first.empty else naive_best_cnt

        burnin_start = str(min_period + 12)
        comparable_months = new_by_month.loc[
            (new_by_month.index >= burnin_start) & (new_by_month.index < max_month)
        ]
        if not comparable_months.empty:
            q7_best_new_customers_month = str(comparable_months.idxmax())
            q7_best_cnt = int(comparable_months.max())
        else:
            q7_best_new_customers_month = no_first_month
            q7_best_cnt = no_first_cnt
    else:
        q7_best_new_customers_month = ""
        q7_best_cnt = 0
        naive_best_month = ""
        naive_best_cnt = 0
        no_first_month = ""
        no_first_cnt = 0
        burnin_start = ""
        max_month = ""

    notes = {
        "q1_net_revenue": (
            f"Удалено {dup_removed} полных дубликатов (включая перекрытие 1–9 дек. 2010). "
            f"Исключены A-накладные, Price<=0, списания (Quantity<0 вне C) и нетоварные коды "
            f"(POST, DOT, M, AMAZONFEE, BANK CHARGES, ADJUST*, TEST*, GIFT_* и др.). "
            f"Крупные отменённые заказы 581483/C581484 и 541431/C541433 обнуляются в чистой выручке. "
            f"Обнаружено строк с дробными пенсами: {frac_pence_rows}, с пустым Description: {missing_desc_rows} (обработаны безопасно)."
        ),
        "q2_orders_2010": (
            f"Уникальные обычные товарные накладные (~C, ~A, Quantity>0, Price>0) с датой заказа min(InvoiceDate) в 2010 г., "
            f"включая гостевые заказы без Customer ID. Накладных с несколькими временными метками во всём файле: {multi_ts_invoices} "
            f"(дата заказа определена по min(InvoiceDate))."
        ),
        "q3_aov_2010": (
            f"Средний чек до возвратов по валидным товарным заказам 2010 г. после дедупликации "
            f"(без дедупликации перекрытия 1–9 дек. 2010 чек был бы завышен). "
            f"Из-за оптовых заказов распределение скошено: медианный чек 2010 г. = £{median_aov_2010}."
        ),
        "q4_repeat_share": (
            f"Рассчитано по {total_cust} идентифицированным покупателям с >=1 валидным товарным заказом "
            f"({repeat_cust} с >=2 заказами). Исключены строки без Customer ID ({missing_cust_rows} строк, {missing_cust_pct}% после дедупликации). "
            f"Накладных с расхождением Customer ID: {multi_cust_invoices}."
        ),
        "q5_top_product_dec_2011": (
            f"Декабрь 2011 неполный (данные до {max_dec_str}). Использована чистая выручка (продажи минус возвраты, "
            f"£{q5_top_rev} у лидера {q5_top_product_dec_2011}), поэтому мгновенно отменённый заказ 581483/C581484 "
            f"по коду 23843 обнулён, а нетоварные коды (включая DOT) исключены."
        ),
        "q6_dec_vs_nov_2011": (
            f"Декабрь 2011 обрывается на {max_dec_str}, поэтому посчитано сопоставимое MTD-сравнение чистой товарной выручки: "
            f"2011-12-01..{max_dec_str} vs 2011-11-01..{nov_cutoff_str} ({q6_dec_vs_nov_2011}%). "
            f"Для справки: сравнение полных дней 1–{full_day_limit} числа даёт {full_days_pct}%, "
            f"а наивное сравнение неполного декабря с полным ноябрём искажено ({naive_dec_vs_nov}%)."
        ),
        "q7_best_new_customers_month": (
            f"Из-за левой границы данных наивный лидер {naive_best_month} ({naive_best_cnt} покупателей) "
            f"содержит всю существующую базу, а начало 2010 г. также завышено (без 1-го месяца лидер: {no_first_month}, {no_first_cnt}). "
            f"Для честного сравнения взяты полные месяцы после 12-месячного окна прогрева ({burnin_start}..до {max_month}): "
            f"лидер {q7_best_new_customers_month} ({q7_best_cnt} новых идентифицированных покупателей; ~{missing_cust_pct}% строк без Customer ID исключены)."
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