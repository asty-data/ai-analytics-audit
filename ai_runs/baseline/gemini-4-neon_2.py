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
    "BANK CHARGES",
    "CRUK",
    "AMAZONFEE",
    "ADJUST",
    "ADJUST2",
    "C2",
    "C3",
    "TEST001",
    "TEST002",
}


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python script.py <path_to_csv>")

    csv_path = sys.argv[1]
    df = pd.read_csv(
        csv_path,
        dtype={
            "Invoice": str,
            "StockCode": str,
            "Description": str,
            "Country": str,
        },
        parse_dates=["InvoiceDate"],
    )

    n_raw = len(df)
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["Customer ID"] = pd.to_numeric(df["Customer ID"], errors="coerce").astype("Int64")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    # Удаляем полные дубликаты строк (в т.ч. пересечение листов 1–9 декабря 2010 г.)
    df = df.drop_duplicates().copy()
    n_dups = n_raw - len(df)

    df = df.dropna(subset=["Invoice", "StockCode", "Quantity", "Price", "InvoiceDate"]).copy()

    inv_upper = df["Invoice"].str.upper()
    code_upper = df["StockCode"].str.upper()

    is_cancel = inv_upper.str.startswith("C")
    is_bad_debt = inv_upper.str.startswith("A")
    is_product = ~code_upper.isin(NON_PRODUCT_CODES)
    valid_price = df["Price"] > 0

    df["Revenue"] = df["Quantity"] * df["Price"]

    # Продажи товаров (без отмен, списаний/корректировок, служебных кодов и нулевых/отрицательных цен)
    valid_sale = (~is_cancel) & (~is_bad_debt) & is_product & (df["Quantity"] > 0) & valid_price
    # Возвраты/отмены товаров
    valid_return = is_cancel & is_product & (df["Quantity"] < 0) & valid_price

    sales_df = df[valid_sale].copy()
    product_net_df = df[valid_sale | valid_return].copy()

    # Доля строк без Customer ID среди товарных продаж
    missing_cust_sales_share = float(sales_df["Customer ID"].isna().mean() * 100.0) if len(sales_df) else 0.0
    missing_cust_orders_2010 = 0

    # q1: чистая выручка от продажи товаров за весь период (за вычетом возвратов)
    q1_net_revenue = round(float(product_net_df["Revenue"].sum()), 2)
    non_prod_net_rev = float(
        df[(~is_product) & (~is_bad_debt) & valid_price & ((~is_cancel & (df["Quantity"] > 0)) | (is_cancel & (df["Quantity"] < 0)))]["Revenue"].sum()
    )

    # q2 и q3: заказы и средний чек в 2010 году (до возвратов)
    sales_2010 = sales_df[sales_df["InvoiceDate"].dt.year == 2010]
    order_totals_2010 = sales_2010.groupby("Invoice")["Revenue"].sum()
    q2_orders_2010 = int(len(order_totals_2010))
    q3_aov_2010 = round(float(order_totals_2010.mean()), 2) if q2_orders_2010 > 0 else 0.0
    median_order_2010 = round(float(order_totals_2010.median()), 2) if q2_orders_2010 > 0 else 0.0
    p99_order_2010 = round(float(np.percentile(order_totals_2010, 99)), 2) if q2_orders_2010 > 0 else 0.0
    missing_cust_orders_2010 = int(sales_2010[sales_2010["Customer ID"].isna()]["Invoice"].nunique())

    # q4: доля покупателей с 2+ заказами за весь период (среди идентифицированных)
    cust_sales = sales_df.dropna(subset=["Customer ID"])
    orders_per_cust = cust_sales.groupby("Customer ID")["Invoice"].nunique()
    q4_repeat_share = round(float((orders_per_cust >= 2).mean() * 100.0), 2) if len(orders_per_cust) else 0.0

    # q5: топ-товар по чистой выручке в декабре 2011 года
    dec_2011_net = product_net_df[
        (product_net_df["InvoiceDate"].dt.year == 2011) & (product_net_df["InvoiceDate"].dt.month == 12)
    ]
    dec_2011_sales = sales_df[
        (sales_df["InvoiceDate"].dt.year == 2011) & (sales_df["InvoiceDate"].dt.month == 12)
    ]
    rev_by_sku_dec_net = dec_2011_net.groupby("StockCode")["Revenue"].sum()
    rev_by_sku_dec_gross = dec_2011_sales.groupby("StockCode")["Revenue"].sum()

    q5_top_product_dec_2011 = str(rev_by_sku_dec_net.idxmax()) if len(rev_by_sku_dec_net) else None
    top_gross_dec = str(rev_by_sku_dec_gross.idxmax()) if len(rev_by_sku_dec_gross) else None
    top_gross_dec_val = float(rev_by_sku_dec_gross.max()) if len(rev_by_sku_dec_gross) else 0.0
    top_gross_dec_net_val = float(rev_by_sku_dec_net.get(top_gross_dec, 0.0)) if top_gross_dec else 0.0

    dec_max_date = dec_2011_net["InvoiceDate"].max()
    dec_max_day = int(dec_max_date.day) if pd.notna(dec_max_date) else 0

    # q6: изменение чистой выручки в декабре 2011 к ноябрю 2011, %
    nov_2011_net = product_net_df[
        (product_net_df["InvoiceDate"].dt.year == 2011) & (product_net_df["InvoiceDate"].dt.month == 11)
    ]
    rev_nov_2011 = float(nov_2011_net["Revenue"].sum())
    rev_dec_2011 = float(dec_2011_net["Revenue"].sum())
    q6_dec_vs_nov_2011 = (
        round(float((rev_dec_2011 - rev_nov_2011) / rev_nov_2011 * 100.0), 2)
        if rev_nov_2011 != 0
        else None
    )

    # Сопоставимое сравнение за первые dec_max_day дней ноября vs декабря 2011
    nov_same_days_rev = float(
        nov_2011_net[nov_2011_net["InvoiceDate"].dt.day <= dec_max_day]["Revenue"].sum()
    ) if dec_max_day > 0 else 0.0
    lfl_pct = (
        round(float((rev_dec_2011 - nov_same_days_rev) / nov_same_days_rev * 100.0), 2)
        if nov_same_days_rev != 0
        else None
    )

    # q7: месяц с наибольшим числом новых покупателей (YYYY-MM)
    first_purchase_date = cust_sales.groupby("Customer ID")["InvoiceDate"].min()
    first_month = first_purchase_date.dt.to_period("M").astype(str)
    new_cust_by_month = first_month.value_counts().sort_index()

    q7_best_new_customers_month = str(new_cust_by_month.idxmax()) if len(new_cust_by_month) else None
    min_date = df["InvoiceDate"].min()
    first_data_month = str(min_date.to_period("M")) if pd.notna(min_date) else ""

    if len(new_cust_by_month) > 1:
        after_first = new_cust_by_month[new_cust_by_month.index != first_data_month]
        best_after_first = str(after_first.idxmax())
        best_after_first_cnt = int(after_first.max())
    else:
        best_after_first = None
        best_after_first_cnt = 0

    q5_note_parts = [
        f"Декабрь 2011 неполный: данные обрываются {dec_max_date.strftime('%Y-%m-%d') if pd.notna(dec_max_date) else 'в начале месяца'} ({dec_max_day} дн.).",
        "Расчёт выполнен по чистой выручке от товаров (за вычетом возвратов и служебных кодов вроде DOT/POST/M).",
    ]
    if top_gross_dec and top_gross_dec != q5_top_product_dec_2011:
        q5_note_parts.append(
            f"Без учёта возвратов лидером был бы {top_gross_dec} (валовая £{top_gross_dec_val:,.2f}, но чистая £{top_gross_dec_net_val:,.2f} из-за отмены крупного заказа)."
        )

    notes = {
        "q1_net_revenue": (
            f"Удалено {n_dups} полных дубликатов строк (в т.ч. перекрытие 1–9 декабря 2010), "
            f"исключены корректировки долга (Invoice 'A*'), нулевые/отрицательные цены и нетоварные коды "
            f"(POST, DOT, M, D, S, B, AMAZONFEE, BANK CHARGES, CRUK, ADJUST и др.; их нетто-сумма £{non_prod_net_rev:,.2f}). "
            f"Заказы без Customer ID включены ({missing_cust_sales_share:.1f}% строк продаж)."
        ),
        "q2_orders_2010": (
            f"Учтены только уникальные товарные заказы (без отмен 'C*', списаний с Quantity<=0/Price<=0 и чисто служебных счетов). "
            f"Включает {missing_cust_orders_2010} гостевых заказов без Customer ID."
        ),
        "q3_aov_2010": (
            f"Средний чек сильно смещён вверх оптовыми заказами: медианный чек в 2010 г. — £{median_order_2010:,.2f}, "
            f"99-й перцентиль — £{p99_order_2010:,.2f}. Рассчитано после удаления дубликатов и служебных кодов, без вычета возвратов."
        ),
        "q4_repeat_share": (
            f"Рассчитано только по идентифицированным покупателям (исключено {missing_cust_sales_share:.1f}% строк продаж без Customer ID); "
            f"отмены ('C*') не считались заказами. Покупатели конца периода ограничены по времени для повторной покупки (right-censoring)."
        ),
        "q5_top_product_dec_2011": " ".join(q5_note_parts),
        "q6_dec_vs_nov_2011": (
            f"Нельзя понимать буквально: декабрь 2011 содержит только {dec_max_day} дн. (по {dec_max_date.strftime('%Y-%m-%d') if pd.notna(dec_max_date) else 'N/A'}) "
            f"против 30 дн. ноября. При сопоставимом сравнении 1–{dec_max_day} декабря к 1–{dec_max_day} ноября изменение составляет "
            f"{f'{lfl_pct:+.2f}%' if lfl_pct is not None else 'N/A'}."
        ),
        "q7_best_new_customers_month": (
            f"Нельзя понимать буквально из-за левого цензурирования: история начинается с {min_date.strftime('%Y-%m-%d') if pd.notna(min_date) else 'N/A'}, "
            f"поэтому в {first_data_month} все активные существующие клиенты попали в «новые» ({int(new_cust_by_month.get(first_data_month, 0))} чел.). "
            f"Без учёта стартового месяца максимум — {best_after_first} ({best_after_first_cnt} чел.), но первые месяцы 2010 также завышены. "
            f"Покупки без Customer ID исключены."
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