import json
import sys
import numpy as np
import pandas as pd


NON_PRODUCT_CODES = {
    "POST",
    "DOT",
    "M",
    "D",
    "B",
    "S",
    "C2",
    "BANK CHARGES",
    "AMAZONFEE",
    "CRUK",
    "ADJUST",
    "ADJUST2",
    "TEST001",
    "TEST002",
    "PADS",
}


def load_csv(path: str) -> pd.DataFrame:
    read_kwargs = {
        "dtype": {
            "Invoice": "string",
            "StockCode": "string",
            "Description": "string",
            "Customer ID": "string",
            "Country": "string",
        }
    }
    try:
        return pd.read_csv(path, encoding="utf-8", **read_kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1", **read_kwargs)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python script.py <path_to_csv>")

    df = load_csv(sys.argv[1])

    # Normalize key columns
    df["Invoice"] = df["Invoice"].str.strip()
    df["StockCode"] = df["StockCode"].str.strip()
    df["Customer ID"] = (
        df["Customer ID"]
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA})
    )
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

    # Drop exact duplicate rows (e.g. overlapping Dec 1-9, 2010 rows across source sheets)
    raw_rows = len(df)
    df = df.drop_duplicates().copy()
    dup_rows = raw_rows - len(df)

    df["Revenue"] = df["Quantity"] * df["Price"]

    inv_upper = df["Invoice"].str.upper()
    sc_upper = df["StockCode"].str.upper()

    is_cancel = inv_upper.str.startswith("C", na=False)
    is_bad_debt = inv_upper.str.startswith("A", na=False)
    is_non_product = (
        sc_upper.isin(NON_PRODUCT_CODES)
        | sc_upper.str.startswith("ADJUST", na=False)
        | sc_upper.str.startswith("TEST", na=False)
        | sc_upper.str.startswith("GIFT_", na=False)
        | df["StockCode"].isna()
        | (sc_upper == "")
    )
    valid_date = df["InvoiceDate"].notna()

    # Valid product sales (gross) and returns (credit notes with 'C' prefix)
    is_sale = (
        (~is_cancel)
        & (~is_bad_debt)
        & (~is_non_product)
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
        & valid_date
    )
    is_return = (
        is_cancel
        & (~is_non_product)
        & (df["Quantity"] < 0)
        & (df["Price"] > 0)
        & valid_date
    )
    is_net_product = is_sale | is_return

    sales_df = df.loc[is_sale]
    net_df = df.loc[is_net_product]

    # q1_net_revenue
    q1_net_revenue = round(float(net_df["Revenue"].sum()), 2)
    missing_cid_rev_share = (
        float(net_df.loc[net_df["Customer ID"].isna(), "Revenue"].sum())
        / q1_net_revenue
        * 100
        if q1_net_revenue
        else 0.0
    )

    # q2_orders_2010 & q3_aov_2010
    sales_2010 = sales_df.loc[sales_df["InvoiceDate"].dt.year == 2010]
    order_rev_2010 = sales_2010.groupby("Invoice")["Revenue"].sum()
    q2_orders_2010 = int(order_rev_2010.shape[0])
    q3_aov_2010 = round(float(order_rev_2010.mean()), 2) if q2_orders_2010 else 0.0
    median_aov_2010 = round(float(order_rev_2010.median()), 2) if q2_orders_2010 else 0.0
    orders_2010_no_cid = int(
        sales_2010.loc[sales_2010["Customer ID"].isna(), "Invoice"].nunique()
    )
    orders_2010_no_cid_pct = (
        orders_2010_no_cid / q2_orders_2010 * 100 if q2_orders_2010 else 0.0
    )

    # q4_repeat_share
    sales_with_cid = sales_df.loc[sales_df["Customer ID"].notna()]
    orders_per_cust = sales_with_cid.groupby("Customer ID")["Invoice"].nunique()
    q4_repeat_share = (
        round(float((orders_per_cust >= 2).mean() * 100), 2)
        if len(orders_per_cust)
        else 0.0
    )
    total_sales_orders = int(sales_df["Invoice"].nunique())
    missing_cid_orders_pct = (
        (1.0 - sales_with_cid["Invoice"].nunique() / total_sales_orders) * 100
        if total_sales_orders
        else 0.0
    )

    # q5_top_product_dec_2011
    dec_2011_net = net_df.loc[
        (net_df["InvoiceDate"].dt.year == 2011)
        & (net_df["InvoiceDate"].dt.month == 12)
    ]
    dec_2011_sales = sales_df.loc[
        (sales_df["InvoiceDate"].dt.year == 2011)
        & (sales_df["InvoiceDate"].dt.month == 12)
    ]
    dec_net_by_prod = (
        dec_2011_net.groupby("StockCode")["Revenue"].sum().sort_values(ascending=False)
    )
    dec_gross_by_prod = (
        dec_2011_sales.groupby("StockCode")["Revenue"]
        .sum()
        .sort_values(ascending=False)
    )
    q5_top_product_dec_2011 = (
        str(dec_net_by_prod.index[0]) if len(dec_net_by_prod) else ""
    )
    dec_max_date = dec_2011_net["InvoiceDate"].max()
    dec_days = int(dec_max_date.day) if pd.notna(dec_max_date) else 0

    top_gross_code = (
        str(dec_gross_by_prod.index[0]) if len(dec_gross_by_prod) else ""
    )
    top_gross_net_rev = (
        float(dec_net_by_prod.get(top_gross_code, 0.0)) if top_gross_code else 0.0
    )

    # q6_dec_vs_nov_2011
    nov_2011_net = net_df.loc[
        (net_df["InvoiceDate"].dt.year == 2011)
        & (net_df["InvoiceDate"].dt.month == 11)
    ]
    rev_nov = float(nov_2011_net["Revenue"].sum())
    rev_dec = float(dec_2011_net["Revenue"].sum())
    q6_dec_vs_nov_2011 = (
        round((rev_dec - rev_nov) / rev_nov * 100, 2) if rev_nov else 0.0
    )

    nov_days = 30
    daily_avg_pct = (
        round(((rev_dec / dec_days) / (rev_nov / nov_days) - 1.0) * 100, 2)
        if dec_days > 0 and rev_nov > 0
        else np.nan
    )
    rev_nov_same = float(
        nov_2011_net.loc[
            nov_2011_net["InvoiceDate"].dt.day <= dec_days, "Revenue"
        ].sum()
    )
    same_days_pct = (
        round((rev_dec - rev_nov_same) / rev_nov_same * 100, 2)
        if rev_nov_same > 0
        else np.nan
    )

    # q7_best_new_customers_month
    first_purchase = sales_with_cid.groupby("Customer ID")["InvoiceDate"].min()
    new_per_month = first_purchase.dt.to_period("M").astype(str).value_counts().sort_index()
    q7_best_new_customers_month = (
        str(new_per_month.idxmax()) if len(new_per_month) else ""
    )
    first_obs_month = str(new_per_month.index[0]) if len(new_per_month) else ""
    best_after_first = (
        str(new_per_month.iloc[1:].idxmax()) if len(new_per_month) > 1 else ""
    )
    best_after_first_cnt = (
        int(new_per_month.iloc[1:].max()) if len(new_per_month) > 1 else 0
    )
    new_2011 = new_per_month.loc[new_per_month.index >= "2011-01"]
    best_2011 = str(new_2011.idxmax()) if len(new_2011) else ""
    best_2011_cnt = int(new_2011.max()) if len(new_2011) else 0

    q5_note_parts = [
        f"Декабрь 2011 неполный: данные обрываются {dec_max_date.strftime('%Y-%m-%d') if pd.notna(dec_max_date) else 'N/A'} (только {dec_days} дн.).",
        "Расчёт по чистой выручке (за вычетом возвратов) без служебных кодов (DOT, POST, M и др.).",
    ]
    if top_gross_code and top_gross_code != q5_top_product_dec_2011:
        q5_note_parts.append(
            f"По валовой выручке (до возвратов) лидировал бы {top_gross_code}, но его чистая выручка составила £{top_gross_net_rev:,.2f} из-за отмены крупного заказа."
        )

    notes = {
        "q1_net_revenue": (
            f"Удалены {dup_rows} полных дубликатов строк; исключены нетоварные позиции (доставка, комиссии, скидки, ручные/долговые корректировки) "
            f"и списания с Price<=0. Заказы без Customer ID включены ({missing_cid_rev_share:.1f}% чистой выручки)."
        ),
        "q2_orders_2010": (
            f"Учтены уникальные товарные инвойсы с Quantity>0 и Price>0 (без возвратов 'C' и служебных корректировок), "
            f"включая заказы без Customer ID ({orders_2010_no_cid_pct:.1f}% заказов 2010 года); часть заказов могла быть позже отменена."
        ),
        "q3_aov_2010": (
            f"Распределение чеков сильно скошено вправо из-за оптовиков: средний чек £{q3_aov_2010:,.2f} существенно выше медианы (£{median_aov_2010:,.2f}). "
            "Нетоварные начисления (например, доставка) и возвраты не включены."
        ),
        "q4_repeat_share": (
            f"Рассчитано только по покупателям с заполненным Customer ID; {missing_cid_orders_pct:.1f}% товарных заказов не имеют Customer ID и исключены "
            "(среди неидентифицированных покупателей доля разовых, вероятно, выше, поэтому оценка смещена вверх). Также присутствует правое цензурирование для новых клиентов конца 2011 года."
        ),
        "q5_top_product_dec_2011": " ".join(q5_note_parts),
        "q6_dec_vs_nov_2011": (
            f"Прямое сравнение некорректно: декабрь 2011 неполный (данные только за {dec_days} дн. до "
            f"{dec_max_date.strftime('%Y-%m-%d') if pd.notna(dec_max_date) else 'N/A'} против {nov_days} дн. в ноябре). "
            f"По среднедневной выручке изменение составляет {daily_avg_pct:+.2f}%, а при сравнении первых {dec_days} дней декабря и ноября — {same_days_pct:+.2f}%."
        ),
        "q7_best_new_customers_month": (
            f"Сильное левое цензурирование: в первом месяце наблюдений ({first_obs_month}) и начале 2010 года к «новым» попадают существующие клиенты, "
            f"чьих прошлых покупок нет в файле. Без первого месяца максимум — {best_after_first} ({best_after_first_cnt} клиентов), "
            f"в 2011 году — {best_2011} ({best_2011_cnt} клиентов). Заказы без Customer ID исключены."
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