import sys
import json
import re
from decimal import Decimal, ROUND_HALF_UP
from collections import defaultdict, deque

import numpy as np
import pandas as pd


def money(value):
    """Округляем только итоговую денежную сумму, сохраняя доли пенса."""
    if value is None or pd.isna(value):
        return None
    return float(
        Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    )


def percent(numerator, denominator):
    if denominator is None or denominator == 0:
        return None
    return money(100.0 * numerator / denominator)


def summarize_codes(series, limit=20):
    counts = series.value_counts().head(limit)
    return ", ".join(f"{code}: {int(n)}" for code, n in counts.items()) or "нет"


def main(path):
    notes = {}

    columns = [
        "Invoice", "StockCode", "Description", "Quantity",
        "InvoiceDate", "Price", "Customer ID", "Country",
    ]

    read_options = {
        "usecols": columns,
        "dtype": {col: "string" for col in columns},
        "low_memory": False,
    }

    try:
        df = pd.read_csv(path, encoding="utf-8-sig", **read_options)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="cp1252", **read_options)

    original_rows = len(df)

    # ---------------------------------------------------------------
    # 1. Нормализация и проверка качества исходных данных.
    # ---------------------------------------------------------------

    for col in ["Invoice", "StockCode", "Customer ID", "Country"]:
        df[col] = df[col].str.strip().replace("", pd.NA)

    df["Invoice"] = (
        df["Invoice"].str.upper().str.replace(r"\.0+$", "", regex=True)
    )
    df["StockCode"] = (
        df["StockCode"].str.upper().str.replace(r"\.0+$", "", regex=True)
    )
    df["Customer ID"] = (
        df["Customer ID"].str.replace(r"\.0+$", "", regex=True)
    )

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    for col in ["Quantity", "Price"]:
        df[col] = (
            pd.to_numeric(df[col], errors="coerce")
            .astype("float64")
            .replace([np.inf, -np.inf], np.nan)
        )

    invalid_dates = int(df["InvoiceDate"].isna().sum())
    invalid_quantity = int(df["Quantity"].isna().sum())
    invalid_price = int(df["Price"].isna().sum())
    missing_invoice = int(df["Invoice"].isna().sum())
    missing_stock = int(df["StockCode"].isna().sum())
    missing_customer_raw = int(df["Customer ID"].isna().sum())

    fractional_pence = (
        df["Price"].notna()
        & ((df["Price"] * 100 - (df["Price"] * 100).round()).abs() > 1e-7)
    )

    min_date = df["InvoiceDate"].min()
    max_date = df["InvoiceDate"].max()

    notes["data_quality"] = (
        f"Исходных строк: {original_rows}. "
        f"Диапазон дат: {min_date} — {max_date}. "
        f"Некорректных или отсутствующих дат: {invalid_dates}, "
        f"количеств: {invalid_quantity}, цен: {invalid_price}, "
        f"номеров накладных: {missing_invoice}, "
        f"кодов товаров: {missing_stock}, "
        f"отсутствующих Customer ID: {missing_customer_raw}. "
        f"Строк с дробными долями пенса: {int(fractional_pence.sum())}. "
        "Цены до расчётов не округляются."
    )

    # ---------------------------------------------------------------
    # 2. Полные дубликаты и перекрытия календарных периодов.
    #
    # Одинаковый Invoice + StockCode сам по себе не означает дубль:
    # товар может встречаться в заказе несколько раз с разными
    # количествами, ценами или другими атрибутами.
    # ---------------------------------------------------------------

    duplicate = df.duplicated(subset=columns, keep="first")
    duplicate_count = int(duplicate.sum())

    daily = (
        pd.DataFrame({
            "date": df["InvoiceDate"].dt.normalize(),
            "duplicate": duplicate,
        })
        .groupby("date")
        .agg(rows=("duplicate", "size"), duplicates=("duplicate", "sum"))
    )

    daily["duplicate_rate"] = daily["duplicates"] / daily["rows"]

    # Высокая доля повторов с достаточным числом наблюдений.
    # Порог учитывает фоновую частоту повторов в самой выгрузке.
    typical_days = daily.loc[daily["rows"] >= 20, "duplicate_rate"]

    if len(typical_days):
        q25, q75 = typical_days.quantile([0.25, 0.75])
        spike_threshold = max(0.20, float(q75 + 3 * (q75 - q25)))
        spike_threshold = min(spike_threshold, 0.45)
    else:
        spike_threshold = 0.20

    spikes = daily.loc[
        (daily["rows"] >= 20)
        & (daily["duplicates"] >= 10)
        & (daily["duplicate_rate"] >= spike_threshold)
    ].sort_index()

    spike_details = ", ".join(
        f"{date:%Y-%m-%d} ({int(row.duplicates)}/{int(row.rows)}, "
        f"{row.duplicate_rate:.1%})"
        for date, row in spikes.head(20).iterrows()
    ) or "нет"

    # Дополнительный признак склейки выгрузок — возврат по времени
    # более чем на сутки в исходном порядке строк.
    time_rewinds = int(
        (df["InvoiceDate"].diff() < -pd.Timedelta(days=1)).sum()
    )

    df = df.loc[~duplicate].copy()
    df.reset_index(drop=True, inplace=True)

    notes["duplicates"] = (
        f"Удалено {duplicate_count} повторов с совпадением всех восьми "
        "исходных полей после нормализации идентификаторов, дат и чисел. "
        f"Осталось {len(df)} строк. "
        f"Дней с аномальной долей повторов: {len(spikes)}. "
        f"Порог: {spike_threshold:.1%}. Первые 20 таких дней: "
        f"{spike_details}. Возвратов по времени более чем на сутки "
        f"в исходном порядке: {time_rewinds}. "
        "Всплески могут указывать на перекрытие выгрузок. "
        "Целые даты не удалялись. Повторные позиции с различающимися "
        "атрибутами сохранены. Без идентификатора строки невозможно "
        "гарантированно отличить все реальные одинаковые позиции от "
        "технических дублей, поэтому возможна небольшая недооценка."
    )

    # ---------------------------------------------------------------
    # 3. Проверка накладных, возвратов и корректировок.
    # ---------------------------------------------------------------

    invoice = df["Invoice"].fillna("")
    stock = df["StockCode"].fillna("")
    description = df["Description"].fillna("").str.strip().str.upper()
    quantity = df["Quantity"]
    price = df["Price"]

    prefix = invoice.str.extract(r"^([^0-9]+)", expand=False)
    prefix = prefix.fillna("без префикса")
    prefix = prefix.mask(invoice.eq(""), "нет номера")

    is_regular_invoice = invoice.str.fullmatch(r"\d+", na=False)
    is_credit_invoice = invoice.str.fullmatch(r"C\d+", na=False)
    is_other_invoice = ~(is_regular_invoice | is_credit_invoice)

    notes["invoices"] = (
        f"Префиксы накладных после дедупликации: "
        f"{summarize_codes(prefix)}. "
        f"Строк с отрицательным количеством: {int((quantity < 0).sum())}, "
        f"с нулевым количеством: {int((quantity == 0).sum())}, "
        f"с нулевой ценой: {int((price == 0).sum())}, "
        f"с отрицательной ценой: {int((price < 0).sum())}. "
        f"Строк C с положительным количеством: "
        f"{int((is_credit_invoice & (quantity > 0)).sum())}. "
        f"Строк обычных накладных с отрицательным количеством: "
        f"{int((is_regular_invoice & (quantity < 0)).sum())}. "
        f"Строк с другими или отсутствующими номерами накладных: "
        f"{int(is_other_invoice.sum())}. "
        "Накладные C считаются возвратами независимо от знака количества. "
        "Отрицательные количества в обычных накладных с положительной "
        "ценой также считаются возвратами. Прочие префиксы, включая "
        "бухгалтерские корректировки A, исключены."
    )

    # ---------------------------------------------------------------
    # 4. Отделение товарных строк от услуг и служебных записей.
    # ---------------------------------------------------------------

    service_codes = {
        "POST", "DOT", "D", "M", "C2", "BANK CHARGES",
        "BANKCHARGES", "AMAZONFEE", "CRUK", "B", "S",
        "ADJUST", "ADJUST2", "PADS", "TEST001", "TEST002",
        "TEST", "CARRIAGE", "SHIPPING", "DELIVERY",
        "DISCOUNT", "MANUAL", "FEE", "FEES", "POSTAGE",
        "BAD DEBT", "WRITE OFF", "WRITEOFF",
    }

    service_code = (
        stock.isin(service_codes)
        | stock.str.match(
            r"^(?:GIFT[_\s-]?\d+|TEST\d*|ADJUST\d*|"
            r"AMAZONFEE\d*|BANK\s*CHARGES?)$",
            na=False,
        )
    )

    # Проверяем описание отдельно, поскольку часть служебных записей
    # может быть проведена под формально обычным товарным кодом.
    # Слово GIFT само по себе не исключаем: магазин продаёт подарки.
    service_description_pattern = re.compile(
        r"^(?:"
        r"POSTAGE(?:\s+AND\s+PACKING)?|"
        r"DOTCOM POSTAGE|"
        r"POSTAGE CHARGE|"
        r"CARRIAGE|"
        r"DELIVERY CHARGE|"
        r"SHIPPING(?: CHARGE)?|"
        r"BANK CHARGES?|"
        r"AMAZON FEES?|"
        r"DISCOUNT|"
        r"MANUAL(?: ADJUSTMENT)?|"
        r"ADJUSTMENT(?: TO .*)?|"
        r"ADJUST BAD DEBT|"
        r"BAD DEBT|"
        r"CRUK COMMISSION|"
        r"COMMISSION|"
        r"TEST(?: PRODUCT| ITEM)?|"
        r"FREE GIFT|"
        r"GIFT VOUCHER.*|"
        r"DOTCOMGIFTSHOP GIFT VOUCHER.*|"
        r"WRITE[ -]?OFF|"
        r"DAMAGED|"
        r"DAMAGES|"
        r"LOST|"
        r"FOUND|"
        r"CHECK|"
        r"SAMPLES?"
        r")$"
    )

    service_description = description.str.match(
        service_description_pattern, na=False
    )

    # В этой выгрузке обычные SKU преимущественно представляют собой
    # пятизначное число с возможным буквенным суффиксом.
    # Необычные цифровые SKU сохраняем, если нет признаков услуги.
    unusual_code = ~stock.str.fullmatch(r"\d{5}[A-Z]*", na=False)
    has_digit = stock.str.contains(r"\d", na=False)

    service = service_code | service_description | ~has_digit

    notes["non_merchandise"] = (
        f"Строк с нетипичным форматом SKU: {int(unusual_code.sum())}. "
        f"Частые нетипичные коды: "
        f"{summarize_codes(stock[unusual_code])}. "
        f"Исключено служебных и нетоварных строк: {int(service.sum())}. "
        f"Частые исключённые коды: {summarize_codes(stock[service])}. "
        "Исключены доставка, почта, комиссии, скидки отдельными строками, "
        "ручные и бухгалтерские корректировки, тестовые позиции, "
        "подарочные сертификаты, списания, бесплатные подарки и коды "
        "без цифр. Обычные товары со словом GIFT сохранены. "
        "Положительные цены товарных строк используются как фактические "
        "цены продажи. Отдельные скидки не распределяются по товарам. "
        "Классификация эвристическая, поскольку справочник SKU отсутствует."
    )

    valid = (
        df["InvoiceDate"].notna()
        & df["Invoice"].notna()
        & df["StockCode"].notna()
        & quantity.notna()
        & price.notna()
        & (quantity != 0)
        & (price > 0)
        & ~service
        & (is_regular_invoice | is_credit_invoice)
    )

    sale_mask = valid & is_regular_invoice & (quantity > 0)
    return_mask = valid & (is_credit_invoice | (quantity < 0))

    transactions = df.loc[
        sale_mask | return_mask,
        [
            "Invoice", "StockCode", "Quantity", "InvoiceDate",
            "Price", "Customer ID", "Country",
        ],
    ].copy()

    transactions["IsReturn"] = return_mask.loc[transactions.index].astype(bool)
    transactions["AbsQuantity"] = transactions["Quantity"].abs()
    transactions["Amount"] = (
        transactions["AbsQuantity"] * transactions["Price"]
    )

    transactions["NetAmount"] = np.where(
        transactions["IsReturn"],
        -transactions["Amount"],
        transactions["Amount"],
    )

    transactions["Day"] = transactions["InvoiceDate"].dt.normalize()
    transactions["Month"] = transactions["InvoiceDate"].dt.to_period("M")

    # ---------------------------------------------------------------
    # 5. Выбросы и быстрые парные сторно.
    #
    # Сопоставляем позиции по покупателю, товару, количеству и цене.
    # Каждая продажа может быть использована только один раз.
    # Для анонимных покупателей совпадение недостаточно надёжно.
    # ---------------------------------------------------------------

    pair_window = pd.Timedelta(hours=48)

    match_keys = ["Customer ID", "StockCode", "AbsQuantity", "Price"]

    known_transactions = transactions.loc[
        transactions["Customer ID"].notna()
    ]

    # Для экономии памяти ищем только ключи, встречающиеся в возвратах.
    return_keys = (
        known_transactions.loc[known_transactions["IsReturn"], match_keys]
        .drop_duplicates()
    )

    candidates = (
        known_transactions[
            match_keys + ["InvoiceDate", "Invoice", "IsReturn"]
        ]
        .rename_axis("RowID")
        .reset_index()
        .merge(return_keys, on=match_keys, how="inner", sort=False)
        .sort_values(
            ["InvoiceDate", "IsReturn", "RowID"],
            kind="stable",
        )
    )

    pending = defaultdict(deque)
    paired_sales = set()
    paired_returns = set()
    pairs = []

    for row in candidates[
        [
            "RowID", "Customer ID", "StockCode", "AbsQuantity",
            "Price", "InvoiceDate", "Invoice", "IsReturn",
        ]
    ].itertuples(index=False, name=None):
        row_id, customer, sku, qty, unit_price, timestamp, inv, is_return = row
        key = (customer, sku, qty, unit_price)
        queue = pending[key]

        while queue and timestamp - queue[0][0] > pair_window:
            queue.popleft()

        if not is_return:
            queue.append((timestamp, row_id, inv))
        elif queue:
            # Ближайшая предшествующая подходящая продажа.
            sale_time, sale_id, sale_inv = queue.pop()
            paired_sales.add(sale_id)
            paired_returns.add(row_id)
            pairs.append(
                (sale_id, row_id, sale_inv, inv, sale_time, timestamp)
            )

    transactions["PairedSale"] = transactions.index.isin(paired_sales)
    transactions["PairedReturn"] = transactions.index.isin(paired_returns)

    sales = transactions.loc[~transactions["IsReturn"]].copy()
    returns = transactions.loc[transactions["IsReturn"]].copy()

    def extreme_rows(frame, count=3):
        result = []
        for inv, sku, date, qty, amount, paired_sale, paired_return in (
            frame.nlargest(count, "Amount")[
                [
                    "Invoice", "StockCode", "InvoiceDate", "Quantity",
                    "NetAmount", "PairedSale", "PairedReturn",
                ]
            ].itertuples(index=False, name=None)
        ):
            result.append(
                f"{inv}/{sku}, {date:%Y-%m-%d %H:%M}, "
                f"кол-во {qty:g}, £{amount:.2f}, "
                f"парное сторно: {'да' if paired_sale or paired_return else 'нет'}"
            )
        return " | ".join(result) or "нет"

    invoice_totals = transactions.groupby("Invoice")["NetAmount"].sum()

    largest_positive = invoice_totals[invoice_totals > 0].nlargest(3)
    largest_negative = invoice_totals[invoice_totals < 0].nsmallest(3)

    def format_invoices(series):
        return ", ".join(
            f"{inv} (£{value:.2f})" for inv, value in series.items()
        ) or "нет"

    paired_amount = float(sales.loc[sales["PairedSale"], "Amount"].sum())

    cross_month_pairs = sum(
        sale_time.to_period("M") != return_time.to_period("M")
        for _, _, _, _, sale_time, return_time in pairs
    )

    notes["outliers"] = (
        f"Крупнейшие положительные позиции: {extreme_rows(sales)}. "
        f"Крупнейшие отрицательные позиции: {extreme_rows(returns)}. "
        f"Крупнейшие положительные накладные: "
        f"{format_invoices(largest_positive)}. "
        f"Крупнейшие отрицательные накладные: "
        f"{format_invoices(largest_negative)}. "
        f"Обнаружено {len(pairs)} пар позиций на £{paired_amount:.2f} "
        "с одинаковыми Customer ID, StockCode, абсолютным количеством "
        "и ценой, возвращённых в течение 48 часов. "
        f"Из них пересекают границу месяца: {cross_month_pairs}. "
        "Сопоставление эвристическое. Анонимные и частичные возвраты "
        "не сопоставляются автоматически, но учитываются в чистой выручке. "
        "Крупные оптовые продажи без признаков сторно не отсекаются."
    )

    # ---------------------------------------------------------------
    # 6. Формирование заказов.
    #
    # Заказ — уникальная обычная накладная с хотя бы одной платной
    # товарной позицией. Для валовых метрик берём продажи до возвратов.
    # ---------------------------------------------------------------

    orders = (
        sales.groupby("Invoice", sort=False)
        .agg(
            OrderDate=("InvoiceDate", "min"),
            LastDate=("InvoiceDate", "max"),
            GrossAmount=("Amount", "sum"),
            CustomerID=("Customer ID", "first"),
            CustomerCount=("Customer ID", "nunique"),
            TimestampCount=("InvoiceDate", "nunique"),
            AllPaired=("PairedSale", "all"),
        )
        .reset_index()
    )

    multi_timestamp = int((orders["TimestampCount"] > 1).sum())
    conflicting_customers = int((orders["CustomerCount"] > 1).sum())
    anonymous_orders = int((orders["CustomerCount"] == 0).sum())
    fully_paired_orders = int(orders["AllPaired"].sum())

    # Не приписываем спорную накладную произвольному покупателю.
    orders.loc[orders["CustomerCount"] != 1, "CustomerID"] = pd.NA

    notes["orders_definition"] = (
        "Заказ — уникальный номер обычной накладной с положительной "
        "платной товарной продажей. Накладные возвратов заказами "
        "не считаются. Дата заказа — минимальная временная метка "
        "его товарных продаж. "
        f"Накладных с несколькими временными метками: {multi_timestamp}, "
        f"без Customer ID: {anonymous_orders}, "
        f"с конфликтующими Customer ID: {conflicting_customers}. "
        "Если известен ровно один ID, он относится ко всей накладной. "
        "Анонимные и конфликтующие заказы входят в денежные показатели "
        "и число заказов, но исключаются из клиентских метрик. "
        f"Накладных, все позиции которых имеют быстрое парное сторно: "
        f"{fully_paired_orders}. Они сохранены в валовых показателях "
        "заказов до возвратов."
    )

    # ---------------------------------------------------------------
    # Q1. Чистая товарная выручка за весь наблюдаемый период.
    # ---------------------------------------------------------------

    gross_revenue = float(sales["Amount"].sum())
    return_revenue = float(returns["Amount"].sum())
    net_revenue = float(transactions["NetAmount"].sum())

    q1 = money(net_revenue)

    notes["q1_net_revenue"] = (
        f"Валовые товарные продажи £{gross_revenue:.2f} минус "
        f"товарные возвраты £{return_revenue:.2f}. "
        f"Учтено {len(sales)} строк продаж и {len(returns)} строк возвратов. "
        "Продажи и возвраты учитываются по датам соответствующих "
        "накладных, включая операции без Customer ID. "
        "Парные сторно взаимно компенсируются. "
        "Возвраты могут относиться к продажам до начала выгрузки, "
        "а часть возвратов последних продаж может находиться за её "
        "правой границей. Нетоварные платежи исключены. "
        "Налоговая составляющая отдельно не корректируется."
    )

    # ---------------------------------------------------------------
    # Q2–Q3. Число заказов и валовой средний чек в 2010 году.
    # ---------------------------------------------------------------

    orders_2010 = orders.loc[
        (orders["OrderDate"] >= pd.Timestamp("2010-01-01"))
        & (orders["OrderDate"] < pd.Timestamp("2011-01-01"))
    ]

    q2 = int(len(orders_2010))
    gross_2010 = float(orders_2010["GrossAmount"].sum())
    q3 = money(gross_2010 / q2) if q2 else None

    coverage_2010 = (
        pd.notna(min_date)
        and pd.notna(max_date)
        and min_date.normalize() <= pd.Timestamp("2010-01-01")
        and max_date.normalize() >= pd.Timestamp("2010-12-31")
    )

    coverage_warning = (
        "Границы выгрузки охватывают 2010 год."
        if coverage_2010
        else "Внимание: границы выгрузки не охватывают весь 2010 год."
    )

    notes["q2_orders_2010"] = (
        "Число уникальных накладных товарных продаж с датой заказа "
        "в 2010 году, включая заказы без Customer ID. "
        "Возвраты не создают дополнительных заказов. "
        f"{coverage_warning}"
    )

    notes["q3_aov_2010"] = (
        f"Валовая стоимость товарных заказов 2010 года "
        f"£{gross_2010:.2f}, делённая на {q2} заказов. "
        "Возвраты не вычитаются. Служебные позиции и доставка исключены. "
        f"{coverage_warning}"
    )

    # ---------------------------------------------------------------
    # Q4. Повторные покупки за весь период.
    # ---------------------------------------------------------------

    known_orders = orders.loc[orders["CustomerID"].notna()].copy()

    customer_orders = known_orders.groupby("CustomerID")["Invoice"].nunique()
    total_customers = int(len(customer_orders))
    repeat_customers = int((customer_orders >= 2).sum())

    q4 = percent(repeat_customers, total_customers)

    notes["q4_repeat_share"] = (
        f"{repeat_customers} из {total_customers} идентифицированных "
        "покупателей сделали минимум два разных заказа за наблюдаемый "
        "период. Заказы в один день также считаются разными при разных "
        "номерах накладных. Покупатели только с возвратами, анонимные "
        "и неоднозначно идентифицированные заказы исключены. "
        "История за пределами выгрузки неизвестна, поэтому показатель "
        "не является долей повторных покупок за весь срок жизни клиента."
    )

    # ---------------------------------------------------------------
    # Q5. Лидер по чистой товарной выручке в декабре 2011 года.
    # ---------------------------------------------------------------

    december_start = pd.Timestamp("2011-12-01")
    december_end = pd.Timestamp("2012-01-01")
    november_start = pd.Timestamp("2011-11-01")

    dec = transactions.loc[
        (transactions["InvoiceDate"] >= december_start)
        & (transactions["InvoiceDate"] < december_end)
    ]

    # Парные сторно внутри месяца дают ноль при суммировании.
    # Удаляем обе стороны таких пар из рейтинга явно, чтобы исключить
    # влияние крупных компенсирующих операций и ошибок float.
    same_december_pair_ids = set()

    for sale_id, return_id, _, _, sale_time, return_time in pairs:
        if (
            december_start <= sale_time < december_end
            and december_start <= return_time < december_end
        ):
            same_december_pair_ids.update([sale_id, return_id])

    dec_rank = dec.loc[~dec.index.isin(same_december_pair_ids)]

    product_revenue = (
        dec_rank.groupby("StockCode", as_index=False)["NetAmount"]
        .sum()
        .sort_values(
            ["NetAmount", "StockCode"],
            ascending=[False, True],
            kind="stable",
        )
    )

    product_revenue = product_revenue.loc[product_revenue["NetAmount"] > 0]

    if len(product_revenue):
        q5 = str(product_revenue.iloc[0]["StockCode"])
        top_amount = float(product_revenue.iloc[0]["NetAmount"])
        top_note = f"Чистая выручка лидера: £{top_amount:.2f}."
    else:
        q5 = None
        top_note = "Нет товаров с положительной чистой выручкой."

    if pd.notna(max_date) and december_start <= max_date < december_end:
        december_coverage = (
            f"Декабрь неполный, данные доступны только по {max_date} "
            "включительно. В рейтинге использована вся доступная "
            "часть декабря, включая последний неполный день."
        )
    elif pd.isna(max_date) or max_date < december_start:
        december_coverage = "Данные за декабрь 2011 года отсутствуют."
    else:
        december_coverage = "Правая граница выгрузки охватывает декабрь."

    notes["q5_top_product_dec_2011"] = (
        "StockCode с максимальной суммой товарных продаж за вычетом "
        "возвратов по датам операций в декабре 2011 года. "
        f"Взаимно исключено {len(same_december_pair_ids) // 2} "
        "пар быстрых сторно внутри декабря. Возвраты продаж других "
        "месяцев уменьшают декабрьскую выручку. "
        "При равенстве выручки выбран первый StockCode по алфавиту. "
        f"{top_note} {december_coverage}"
    )

    # ---------------------------------------------------------------
    # Q6. Сравнение сопоставимого количества полных календарных дней.
    #
    # Последний наблюдаемый день консервативно считаем неполным,
    # если нет наблюдений за следующим календарным днём.
    # ---------------------------------------------------------------

    q6 = None

    if pd.isna(min_date) or pd.isna(max_date):
        notes["q6_dec_vs_nov_2011"] = (
            "Невозможно определить границы доступных данных."
        )
    elif min_date > november_start or max_date < december_start:
        notes["q6_dec_vs_nov_2011"] = (
            "Недостаточно данных для сопоставления начала ноября "
            "и декабря 2011 года."
        )
    else:
        december_complete = max_date >= december_end

        if december_complete:
            dec_stop = december_end
            nov_stop = december_start
            comparison_note = (
                "Оба месяца охвачены выгрузкой, сравниваются полные "
                "календарные месяцы."
            )
        else:
            complete_days = max(
                0, int((max_date.normalize() - december_start).days)
            )
            complete_days = min(complete_days, 30)

            dec_stop = december_start + pd.Timedelta(days=complete_days)
            nov_stop = november_start + pd.Timedelta(days=complete_days)

            comparison_note = (
                f"Декабрь обрезан справа на {max_date}. "
                f"Последний наблюдаемый день {max_date:%Y-%m-%d} "
                "исключён как потенциально неполный. "
                f"Сравниваются первые {complete_days} полных календарных "
                "дней каждого месяца. Дни без операций учитываются "
                "в длительности окна. Различия в составе дней недели "
                "не корректируются."
            )

        if dec_stop <= december_start:
            notes["q6_dec_vs_nov_2011"] = (
                f"{comparison_note} Нет полного дня декабря для сравнения."
            )
        else:
            dec_window = transactions.loc[
                (transactions["InvoiceDate"] >= december_start)
                & (transactions["InvoiceDate"] < dec_stop)
            ]

            nov_window = transactions.loc[
                (transactions["InvoiceDate"] >= november_start)
                & (transactions["InvoiceDate"] < nov_stop)
            ]

            dec_net = float(dec_window["NetAmount"].sum())
            nov_net = float(nov_window["NetAmount"].sum())

            q6 = percent(dec_net - nov_net, nov_net)

            nov_last = nov_stop - pd.Timedelta(days=1)
            dec_last = dec_stop - pd.Timedelta(days=1)

            denominator_warning = ""
            if nov_net == 0:
                denominator_warning = (
                    " Ноябрьская выручка равна нулю, процент не определён."
                )
            elif nov_net < 0:
                denominator_warning = (
                    " Ноябрьская база отрицательна, интерпретация "
                    "процентного изменения ограничена."
                )

            notes["q6_dec_vs_nov_2011"] = (
                f"{comparison_note} "
                f"01.11.2011–{nov_last:%d.%m.%Y}: £{nov_net:.2f}. "
                f"01.12.2011–{dec_last:%d.%m.%Y}: £{dec_net:.2f}. "
                "Изменение = (чистая выручка декабря − чистая выручка "
                "ноября) / чистая выручка ноября × 100%. "
                "Возвраты учитываются по датам их оформления."
                f"{denominator_warning}"
            )

    # ---------------------------------------------------------------
    # Q7. Месяц с максимальным числом впервые наблюдаемых покупателей.
    # ---------------------------------------------------------------

    first_purchase = known_orders.groupby("CustomerID")["OrderDate"].min()
    first_month = first_purchase.dt.to_period("M")

    new_by_month = first_month.value_counts().sort_index()

    q7 = None

    if pd.notna(min_date) and pd.notna(max_date):
        left_month = min_date.to_period("M")
        right_month = max_date.to_period("M")

        # Первый месяц содержит накопленную клиентскую базу.
        # Последний наблюдаемый месяц консервативно исключаем,
        # если его полное покрытие не подтверждено.
        last_month_complete = (
            max_date.normalize() == right_month.end_time.normalize()
            and max_date.hour == 23
            and max_date.minute == 59
        )

        eligible_months = new_by_month.loc[new_by_month.index > left_month]

        if not last_month_complete:
            eligible_months = eligible_months.loc[
                eligible_months.index < right_month
            ]

        left_count = int(new_by_month.get(left_month, 0))
        right_count = int(new_by_month.get(right_month, 0))

        if len(eligible_months):
            best_month = eligible_months.idxmax()
            q7 = str(best_month)
            best_count = int(eligible_months.loc[best_month])
            result_note = (
                f"В месяце-лидере {best_month} впервые наблюдалось "
                f"{best_count} покупателей."
            )
        else:
            result_note = (
                "После исключения граничных месяцев недостаточно данных."
            )

        if len(new_by_month):
            raw_best = new_by_month.idxmax()
            raw_count = int(new_by_month.loc[raw_best])
            raw_note = (
                f"Без поправки на границы максимум был бы в "
                f"{raw_best} ({raw_count} покупателей)."
            )
        else:
            raw_note = "Нет идентифицированных покупателей."

        right_note = (
            f"Последний неполный месяц {right_month} "
            f"({right_count} покупателей) исключён из сравнения."
            if not last_month_complete
            else f"Последний месяц {right_month} включён в сравнение."
        )

        notes["q7_best_new_customers_month"] = (
            "Новый покупатель определяется по первой наблюдаемой "
            "товарной покупке известного Customer ID за всю выгрузку. "
            f"Первый месяц {left_month} ({left_count} покупателей) "
            "исключён из рейтинга из-за левой обрезки истории, "
            "но его покупки учитываются при определении первой покупки. "
            f"{right_note} {result_note} {raw_note} "
            "Истинную дату привлечения клиента без более ранней "
            "истории установить нельзя. При равенстве выбран "
            "более ранний месяц."
        )
    else:
        notes["q7_best_new_customers_month"] = (
            "Нет корректных дат для определения первой покупки."
        )

    result = {
        "q1_net_revenue": q1,
        "q2_orders_2010": q2,
        "q3_aov_2010": q3,
        "q4_repeat_share": q4,
        "q5_top_product_dec_2011": q5,
        "q6_dec_vs_nov_2011": q6,
        "q7_best_new_customers_month": q7,
        "notes": notes,
    }

    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1])