import sys
import json
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from functools import lru_cache

import numpy as np
import pandas as pd


COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]

ZERO = Decimal("0")
CENT = Decimal("0.01")
HUNDRED = Decimal("100")


def read_csv(path):
    for encoding in ("utf-8-sig", "cp1252", "latin1"):
        try:
            return pd.read_csv(
                path,
                dtype=str,
                encoding=encoding,
                keep_default_na=False,
                low_memory=False,
            )
        except UnicodeDecodeError:
            continue


@lru_cache(maxsize=100000)
def parse_decimal(value):
    try:
        number = Decimal(str(value).strip())
        return number if number.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def rounded(value):
    if value is None:
        return None
    if not isinstance(value, Decimal):
        value = Decimal(str(value))
    if not value.is_finite():
        return None
    return float(value.quantize(CENT, rounding=ROUND_HALF_UP))


def decimal_sum(series):
    return sum(series, ZERO)


def percentage_change(current, previous):
    if previous == ZERO:
        return None
    return rounded((current - previous) * HUNDRED / previous)


def display_number(value):
    return "не определено" if value is None else f"{value:.2f}"


def best_month(counts):
    if counts.empty:
        return None, 0, []
    counts = counts.sort_index()
    maximum = int(counts.max())
    winners = sorted(counts[counts == maximum].index.astype(str).tolist())
    return winners[0], maximum, winners


def month_summary(month, count, ties):
    if month is None:
        return "недостаточно данных"
    result = f"{month} ({count} покупателей)"
    if len(ties) > 1:
        result += ", равенство максимумов: " + ", ".join(ties)
    return result


def main():
    df = read_csv(sys.argv[1])
    df.columns = df.columns.str.strip()
    df = df[COLUMNS].copy()

    raw_rows = len(df)

    # Полные дубликаты удаляются до нормализации полей.
    duplicate_mask = df.duplicated(subset=COLUMNS, keep="first")
    duplicate_count = int(duplicate_mask.sum())

    duplicate_dec_2010 = int(
        df.loc[duplicate_mask, "InvoiceDate"]
        .str.strip()
        .str.startswith("2010-12")
        .sum()
    )

    df = df.loc[~duplicate_mask].copy()
    df.reset_index(drop=True, inplace=True)

    for column in ["Invoice", "StockCode", "Customer ID"]:
        df[column] = df[column].str.strip()

    df["Invoice"] = df["Invoice"].str.upper()
    df["StockCode"] = df["StockCode"].str.upper()

    # Идентификаторы вида 13085.0 и 13085 считаются одинаковыми.
    df["Customer ID"] = df["Customer ID"].str.replace(
        r"^(\d+)\.0+$", r"\1", regex=True
    )

    missing_customer = df["Customer ID"].str.upper().isin(
        ["", "NAN", "NONE", "NULL", "NA", "<NA>"]
    )
    df.loc[missing_customer, "Customer ID"] = pd.NA

    empty_description = (
        df["Description"].fillna("").str.strip().eq("")
    )

    original_dates = df["InvoiceDate"].str.strip()
    df["InvoiceDate"] = pd.to_datetime(
        original_dates,
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce",
    )

    # Допускаются и другие корректно распознаваемые представления даты.
    bad_date = df["InvoiceDate"].isna()
    if bad_date.any():
        df.loc[bad_date, "InvoiceDate"] = pd.to_datetime(
            original_dates.loc[bad_date],
            errors="coerce",
        )

    data_start = df["InvoiceDate"].min()
    data_end = df["InvoiceDate"].max()

    # Decimal сохраняет исходную точность, включая дробные пенсы.
    df["Price"] = df["Price"].map(parse_decimal)
    df["Quantity"] = df["Quantity"].map(parse_decimal)

    valid_price = df["Price"].map(
        lambda x: x is not None and x > ZERO
    )
    positive_quantity = df["Quantity"].map(
        lambda x: x is not None and x > ZERO
    )
    negative_quantity = df["Quantity"].map(
        lambda x: x is not None and x < ZERO
    )

    fractional_pence = df["Price"].map(
        lambda x: (
            x is not None
            and x * HUNDRED != (x * HUNDRED).to_integral_value()
        )
    )

    # Обычные накладные и кредитовые накладные.
    sales_invoice = df["Invoice"].str.fullmatch(r"\d+", na=False)
    credit_invoice = df["Invoice"].str.fullmatch(r"C\d+", na=False)
    adjustment_invoice = df["Invoice"].str.startswith("A", na=False)

    # Явная классификация товарных позиций.
    # Сохраняются артикулы с буквенными суффиксами, например 79323P,
    # а также известные товарные семейства DCGS с цифровым номером.
    non_product_codes = {
        "POST",
        "DOT",
        "M",
        "C2",
        "D",
        "S",
        "BANK CHARGES",
        "ADJUST",
        "ADJUST2",
        "AMAZONFEE",
        "CRUK",
        "B",
        "TEST001",
        "TEST002",
        "DCGSSGIRL",
        "DCGSSBOY",
    }

    stock = df["StockCode"]

    product_code = (
        stock.str.fullmatch(r"\d{5}[A-Z]*", na=False)
        | stock.str.fullmatch(r"DCGS\d+", na=False)
        | stock.isin({"PADS"})
    )

    product_code &= ~stock.isin(non_product_codes)
    product_code &= ~stock.str.startswith(
        ("GIFT_", "TEST", "ADJUST"), na=False
    )

    sale_mask = (
        sales_invoice
        & product_code
        & valid_price
        & positive_quantity
    )

    return_mask = (
        credit_invoice
        & product_code
        & valid_price
        & negative_quantity
    )

    transaction_mask = sale_mask | return_mask

    # Диагностика качества после удаления полных дубликатов.
    n_missing_customer = int(df["Customer ID"].isna().sum())
    n_empty_description = int(empty_description.sum())
    n_empty_description_used = int(
        (empty_description & transaction_mask).sum()
    )
    n_fractional_price = int(fractional_pence.sum())
    n_fractional_used = int(
        (fractional_pence & transaction_mask).sum()
    )
    n_invalid_dates = int(df["InvoiceDate"].isna().sum())
    n_invalid_price = int((~valid_price).sum())
    n_adjustments = int(adjustment_invoice.sum())
    n_non_product = int((~product_code).sum())

    n_negative_regular = int(
        (sales_invoice & negative_quantity).sum()
    )
    n_nonnegative_credit = int(
        (credit_invoice & ~negative_quantity).sum()
    )

    n_sales_lines = int(sale_mask.sum())
    n_return_lines = int(return_mask.sum())

    # Транзакции сохраняются независимо от наличия Customer ID.
    tx = df.loc[
        transaction_mask,
        [
            "Invoice",
            "StockCode",
            "Quantity",
            "Price",
            "InvoiceDate",
            "Customer ID",
        ],
    ].copy()

    tx["is_sale"] = sale_mask.loc[tx.index].to_numpy()

    tx["amount"] = [
        quantity * price
        for quantity, price in zip(tx["Quantity"], tx["Price"])
    ]

    sales = tx.loc[tx["is_sale"]].copy()

    # Уровень заказа: один Invoice соответствует одному заказу.
    # Датой заказа служит первая валидная дата товарной продажи.
    order_groups = sales.groupby("Invoice", sort=False)

    orders = order_groups.agg(
        order_date=("InvoiceDate", "min"),
        date_count=("InvoiceDate", "nunique"),
        gross_amount=("amount", "sum"),
    )

    # Используем все строки обычной накладной для восстановления ID.
    # Это позволяет восстановить ID по другой строке той же накладной.
    invoice_identity = (
        df.loc[
            sales_invoice & df["Invoice"].isin(orders.index),
            ["Invoice", "Customer ID"],
        ]
        .groupby("Invoice", sort=False)
        .agg(
            customer_id=("Customer ID", "first"),
            customer_count=("Customer ID", "nunique"),
        )
    )

    orders = orders.join(invoice_identity, how="left")
    orders["customer_count"] = (
        orders["customer_count"].fillna(0).astype(int)
    )

    # Конфликтующие ID нельзя разрешать произвольным выбором.
    orders.loc[
        orders["customer_count"] != 1, "customer_id"
    ] = pd.NA

    n_multiple_dates = int((orders["date_count"] > 1).sum())
    n_conflicting_ids = int((orders["customer_count"] > 1).sum())
    n_anonymous_orders = int((orders["customer_count"] == 0).sum())
    n_undated_orders = int(orders["order_date"].isna().sum())

    recovered_mask = (
        sales["Customer ID"].isna()
        & sales["Invoice"].map(orders["customer_count"]).eq(1)
    )
    n_recovered_lines = int(recovered_mask.sum())

    # q1. Чистая товарная выручка за весь наблюдаемый период.
    # Для этого показателя дата и Customer ID не обязательны.
    gross_revenue = decimal_sum(sales["amount"])
    signed_returns = decimal_sum(
        tx.loc[~tx["is_sale"], "amount"]
    )
    net_revenue = gross_revenue + signed_returns

    q1 = rounded(net_revenue)

    # q2. Уникальные заказы 2010 года.
    orders_2010 = orders.loc[
        (orders["order_date"] >= pd.Timestamp("2010-01-01"))
        & (orders["order_date"] < pd.Timestamp("2011-01-01"))
    ]

    q2 = int(len(orders_2010))
    n_anonymous_2010 = int(
        orders_2010["customer_id"].isna().sum()
    )

    # q3. Средний чек по тому же множеству заказов, до возвратов.
    gross_2010 = decimal_sum(orders_2010["gross_amount"])

    q3 = (
        rounded(gross_2010 / Decimal(q2))
        if q2 > 0
        else None
    )

    # q4. Повторные покупатели за весь период.
    identified_orders = orders.loc[
        orders["customer_id"].notna()
    ].copy()

    orders_per_customer = (
        identified_orders.groupby("customer_id", sort=False).size()
    )

    n_customers = int(len(orders_per_customer))
    n_repeat = int((orders_per_customer >= 2).sum())

    q4 = (
        rounded(Decimal(n_repeat) * HUNDRED / Decimal(n_customers))
        if n_customers > 0
        else None
    )

    # Для периодической выручки используется дата каждой операции.
    # Возврат относится к периоду его фактической регистрации.
    dated_tx = tx.loc[tx["InvoiceDate"].notna()].copy()
    n_undated_transactions = int(tx["InvoiceDate"].isna().sum())

    def period_transactions(start, end):
        start = pd.Timestamp(start)
        end = pd.Timestamp(end)
        return dated_tx.loc[
            (dated_tx["InvoiceDate"] >= start)
            & (dated_tx["InvoiceDate"] < end)
        ]

    def period_revenue(start, end):
        part = period_transactions(start, end)
        return decimal_sum(part["amount"])

    # q5. Лидер по чистой выручке доступной части декабря.
    december = period_transactions("2011-12-01", "2012-01-01")

    product_revenue = (
        december.groupby("StockCode", sort=True)["amount"].sum()
    )

    if product_revenue.empty:
        q5 = None
        top_revenue = None
        top_codes = []
    else:
        maximum_revenue = product_revenue.max()
        top_codes = sorted(
            product_revenue.index[
                product_revenue == maximum_revenue
            ].astype(str).tolist()
        )
        q5 = top_codes[0]
        top_revenue = rounded(maximum_revenue)

    # q6. Сопоставимые календарные окна.
    # 9 декабря неполное, поэтому основной вариант включает 1–8 числа.
    nov_start = pd.Timestamp("2011-11-01")
    dec_start = pd.Timestamp("2011-12-01")
    jan_start = pd.Timestamp("2012-01-01")

    nov_full = period_revenue(nov_start, dec_start)
    dec_available = period_revenue(dec_start, jan_start)

    naive_change = percentage_change(dec_available, nov_full)

    # Автоматически определяем число полностью прошедших дней декабря.
    if pd.isna(data_end) or data_end < dec_start:
        complete_days = 0
    else:
        complete_days = min(
            30,
            max(0, int((data_end.normalize() - dec_start).days)),
        )

    if complete_days > 0:
        nov_end_matched = nov_start + pd.Timedelta(days=complete_days)
        dec_end_matched = dec_start + pd.Timedelta(days=complete_days)

        nov_matched = period_revenue(nov_start, nov_end_matched)
        dec_matched = period_revenue(dec_start, dec_end_matched)

        q6 = percentage_change(dec_matched, nov_matched)
    else:
        nov_matched = ZERO
        dec_matched = ZERO
        q6 = None

    # Дополнительное сравнение до одинакового времени 9-го числа.
    partial_change = None
    partial_label = "недостаточно данных"

    if (
        pd.notna(data_end)
        and dec_start <= data_end < jan_start
    ):
        elapsed = data_end - dec_start
        nov_cutoff = nov_start + elapsed

        # Включаем последнюю наблюдаемую временную метку.
        epsilon = pd.Timedelta(nanoseconds=1)

        nov_same_time = period_revenue(
            nov_start, nov_cutoff + epsilon
        )
        dec_same_time = period_revenue(
            dec_start, data_end + epsilon
        )

        partial_change = percentage_change(
            dec_same_time, nov_same_time
        )
        partial_label = (
            f"по {data_end.day}-е число включительно "
            f"до {data_end.strftime('%H:%M:%S')}: "
            f"{display_number(partial_change)}%"
        )

    # q7. Когорты впервые наблюдаемых покупателей.
    # Используются только датированные идентифицированные заказы.
    cohort_orders = identified_orders.loc[
        identified_orders["order_date"].notna(),
        ["customer_id", "order_date"],
    ].copy()

    cohort_orders["month"] = (
        cohort_orders["order_date"].dt.to_period("M")
    )

    first_months = (
        cohort_orders.groupby("customer_id", sort=False)["month"].min()
    )

    naive_counts = first_months.value_counts().sort_index()
    naive_month, naive_count, naive_ties = best_month(naive_counts)

    q7 = None
    best_count = 0
    best_ties = []
    rolling_month = None
    rolling_count = 0
    rolling_ties = []
    eligible_label = "недостаточно полных месяцев"
    warmup_label = "не определён"

    if pd.notna(data_start) and pd.notna(data_end):
        first_observed_month = data_start.to_period("M")

        # Если выгрузка началась не первого числа, начальный месяц
        # не используется как полный месяц предыстории.
        first_history_month = (
            first_observed_month
            if data_start.day == 1
            else first_observed_month + 1
        )

        history_months = 12
        first_eligible_month = first_history_month + history_months

        # Консервативно исключаем терминальный месяц выгрузки.
        # В данном файле это незавершённый декабрь 2011 года.
        last_complete_month = data_end.to_period("M") - 1

        warmup_label = (
            f"{first_history_month}–{first_eligible_month - 1}"
        )

        if first_eligible_month <= last_complete_month:
            eligible_months = pd.period_range(
                first_eligible_month,
                last_complete_month,
                freq="M",
            )

            eligible_label = (
                f"{first_eligible_month}–{last_complete_month}"
            )

            # Основной вариант: первая покупка во всей доступной
            # истории после периода накопления наблюдений.
            eligible_first = first_months.loc[
                (first_months >= first_eligible_month)
                & (first_months <= last_complete_month)
            ]

            first_counts = (
                eligible_first.value_counts()
                .reindex(eligible_months, fill_value=0)
                .sort_index()
            )

            if int(first_counts.sum()) > 0:
                q7, best_count, best_ties = best_month(first_counts)

            # Проверка чувствительности: одинаковые 12 календарных
            # месяцев без покупок перед каждым исследуемым месяцем.
            # Эта метрика включает также реактивированных покупателей.
            monthly_customers = (
                cohort_orders[["customer_id", "month"]]
                .drop_duplicates()
                .sort_values(["customer_id", "month"])
                .copy()
            )

            monthly_customers["month_number"] = (
                monthly_customers["month"].astype("int64")
            )

            previous_month = (
                monthly_customers.groupby(
                    "customer_id", sort=False
                )["month_number"].shift(1)
            )

            no_purchase_in_lookback = (
                previous_month.isna()
                | (
                    monthly_customers["month_number"]
                    - previous_month
                    > history_months
                )
            )

            eligible_rolling = monthly_customers.loc[
                no_purchase_in_lookback
                & (
                    monthly_customers["month"]
                    >= first_eligible_month
                )
                & (
                    monthly_customers["month"]
                    <= last_complete_month
                )
            ]

            rolling_counts = (
                eligible_rolling.groupby("month").size()
                .reindex(eligible_months, fill_value=0)
                .sort_index()
            )

            if int(rolling_counts.sum()) > 0:
                (
                    rolling_month,
                    rolling_count,
                    rolling_ties,
                ) = best_month(rolling_counts)

    # DQ-Gate: отклонения отражаются в notes без аварийного
    # завершения из-за второстепенных особенностей выгрузки.
    date_start_text = (
        str(data_start) if pd.notna(data_start) else "не определено"
    )
    date_end_text = (
        str(data_end) if pd.notna(data_end) else "не определено"
    )

    dedup_note = (
        f"Из {raw_rows} строк удалено {duplicate_count} полных "
        f"дубликатов по восьми исходным полям, включая "
        f"{duplicate_dec_2010} в декабре 2010 года. "
        "Без идентификатора строки невозможно отличить все "
        "технические повторы от одинаковых реальных позиций."
    )

    product_note = (
        "Товарные коды: пять цифр с необязательным буквенным "
        "суффиксом, DCGS с цифровым номером и PADS. "
        "Служебные операции, доставка, комиссии, скидки, "
        "сертификаты и тестовые позиции исключены. "
        "Классификация эвристическая, возможны пропуски "
        "нестандартных товарных артикулов."
    )

    order_note = (
        "Заказ — уникальная цифровая накладная с товарной "
        "позицией положительной цены и количества. "
        f"У {n_multiple_dates} заказов несколько временных меток, "
        "использована минимальная дата товарной продажи. "
        f"Заказов без валидной даты: {n_undated_orders}."
    )

    customer_note = (
        f"После дедупликации строк без Customer ID: "
        f"{n_missing_customer}. "
        f"Для {n_recovered_lines} товарных строк ID восстановлен "
        "по единственному известному ID накладной. "
        f"Заказов без ID: {n_anonymous_orders}, "
        f"с конфликтующими ID: {n_conflicting_ids}. "
        "Обе категории исключены из клиентских метрик."
    )

    q5_tie_note = (
        "При равенстве выручки выбран лексикографически "
        "минимальный StockCode. Совпадающие лидеры: "
        + ", ".join(top_codes)
        + "."
        if len(top_codes) > 1
        else ""
    )

    q6_window_note = (
        f"Сравниваются 1–{complete_days} ноября и декабря 2011 "
        "года, только полностью прошедшие календарные дни. "
        f"Ноябрь: £{display_number(rounded(nov_matched))}, "
        f"декабрь: £{display_number(rounded(dec_matched))}."
        if complete_days > 0
        else "Недостаточно полностью наблюдаемых дней декабря."
    )

    notes = {
        "q1_net_revenue": (
            f"Период: {date_start_text} — {date_end_text}. "
            f"{dedup_note} {product_note} "
            f"Продажи: £{display_number(rounded(gross_revenue))}, "
            f"возвраты со знаком: "
            f"£{display_number(rounded(signed_returns))}. "
            f"Учтено строк продаж: {n_sales_lines}, "
            f"возвратов C с отрицательным количеством: "
            f"{n_return_lines}. "
            "Экстремальные операции сохранены, компенсирующие "
            "возвраты учитываются со знаком. "
            f"Строк с дробными пенсами: {n_fractional_price}, "
            f"из них учтено: {n_fractional_used}. "
            "Расчёты выполнены в Decimal без построчного округления. "
            f"Пустых описаний: {n_empty_description}, "
            f"из них учтено: {n_empty_description_used}. "
            f"Строк с неположительной или некорректной ценой: "
            f"{n_invalid_price}, корректировок A: {n_adjustments}, "
            f"нетоварных или нераспознанных кодов: {n_non_product}, "
            f"отрицательных количеств в обычных накладных: "
            f"{n_negative_regular}, некорректных количеств в C: "
            f"{n_nonnegative_credit}. "
            "Диагностические категории могут пересекаться. "
            "Возвраты учитываются даже при отсутствии исходной "
            "продажи в пределах выгрузки."
        ),
        "q2_orders_2010": (
            f"{order_note} {dedup_note} "
            "Период с 2010-01-01 включительно до 2011-01-01 "
            "исключительно. Возвраты и корректировки не являются "
            "заказами. Последующая отмена не исключает факт "
            "оформления заказа. "
            f"Включено заказов без однозначного Customer ID: "
            f"{n_anonymous_2010}."
        ),
        "q3_aov_2010": (
            f"{order_note} "
            f"Товарные продажи 2010 года до возвратов: "
            f"£{display_number(rounded(gross_2010))}. "
            f"Знаменатель: {q2} заказов. "
            "Доставка и прочие нетоварные позиции исключены. "
            "Анонимные заказы включены. Оптовые заказы сохранены. "
            "Возвраты не уменьшают средний чек. "
            "Округление выполнено после деления."
        ),
        "q4_repeat_share": (
            f"{customer_note} "
            f"Числитель: {n_repeat} покупателей с двумя или более "
            f"уникальными заказами. Знаменатель: {n_customers} "
            "идентифицированных покупателей с продажами. "
            "Результат выражен в процентах. "
            "Возвраты не являются повторными заказами. "
            "Покупатели имеют разную длительность наблюдения."
        ),
        "q5_top_product_dec_2011": (
            f"Доступная часть декабря 2011 года до {date_end_text}. "
            f"Чистая товарная выручка лидера: "
            f"£{display_number(top_revenue)}. "
            "Возвраты вычитаются по StockCode и дате регистрации. "
            "Крупная покупка и её компенсирующая отмена "
            "учитываются вместе. Лидер полного месяца неизвестен. "
            f"{product_note} {q5_tie_note}"
        ).strip(),
        "q6_dec_vs_nov_2011": (
            f"{q6_window_note} "
            "Изменение рассчитано как "
            "(декабрь / ноябрь − 1) × 100%. "
            f"Выгрузка заканчивается {date_end_text}. "
            f"Наивное сравнение доступного декабря "
            f"(£{display_number(rounded(dec_available))}) "
            f"с полным ноябрём "
            f"(£{display_number(rounded(nov_full))}): "
            f"{display_number(naive_change)}%. "
            f"Дополнительное сравнение {partial_label}. "
            "Основной результат характеризует начало месяца. "
            "Изменение за полный декабрь определить невозможно. "
            "Различия состава дней недели и сезонности сохраняются. "
            f"Некорректных дат во всей выгрузке: {n_invalid_dates}, "
            f"из них товарных операций без даты: "
            f"{n_undated_transactions}."
        ),
        "q7_best_new_customers_month": (
            f"{customer_note} "
            "Новый покупатель определяется по первой наблюдаемой "
            "товарной покупке во всей доступной истории. "
            f"Наивный максимум: "
            f"{month_summary(naive_month, naive_count, naive_ties)}. "
            "Начало выгрузки создаёт левое цензурирование: "
            "давние клиенты могут выглядеть новыми. "
            f"Первые 12 месяцев ({warmup_label}) используются "
            "как предыстория. Незавершённый последний месяц исключён. "
            f"Сопоставляемые месяцы: {eligible_label}. "
            f"Основной максимум: "
            f"{month_summary(q7, best_count, best_ties)}. "
            "Проверка с одинаковым окном отсутствия покупок "
            "за предыдущие 12 календарных месяцев: "
            f"{month_summary(rolling_month, rolling_count, rolling_ties)}. "
            "Последний вариант включает реактивированных клиентов. "
            "Истинную дату привлечения до начала выгрузки установить "
            "невозможно. При равенстве максимумов выбран ранний месяц."
        ),
    }

    # Недостаточность данных отражается JSON null.
    if q3 is None:
        notes["q3_aov_2010"] += " Нет заказов для расчёта."
    if q4 is None:
        notes["q4_repeat_share"] += (
            " Нет идентифицированных покупателей для расчёта."
        )
    if q5 is None:
        notes["q5_top_product_dec_2011"] += (
            " Нет подходящих товарных операций."
        )
    if q6 is None:
        notes["q6_dec_vs_nov_2011"] += (
            " Недостаточно данных или нулевая база сравнения."
        )
    if q7 is None:
        notes["q7_best_new_customers_month"] += (
            " Нет подходящих когорт для расчёта."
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

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()