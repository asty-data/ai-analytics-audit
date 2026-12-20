import sys
import json
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

import numpy as np
import pandas as pd


QUESTIONS = [
    "q1_net_revenue",
    "q2_orders_2010",
    "q3_aov_2010",
    "q4_repeat_share",
    "q5_top_product_dec_2011",
    "q6_dec_vs_nov_2011",
    "q7_best_new_customers_month",
]

Q1, Q2, Q3, Q4, Q5, Q6, Q7 = QUESTIONS

result = {key: None for key in QUESTIONS}
notes = {key: [] for key in QUESTIONS}


def add_note(keys, message):
    for key in keys:
        notes[key].append(message)


def rounded(value):
    if value is None:
        return None
    value = Decimal(value)
    if not value.is_finite():
        return None
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def parse_decimal(value):
    try:
        number = Decimal(str(value).strip())
        return number if number.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def percentage_change(current, previous):
    if previous <= 0:
        return None
    return rounded(
        Decimal(100) * Decimal(int(current) - int(previous))
        / Decimal(int(previous))
    )


def best_month(counts):
    if counts.empty:
        return None, 0
    maximum = int(counts.max())
    winners = counts[counts == maximum].sort_index()
    return str(winners.index[0]), maximum


def main(path):
    # Читаем текстовые поля без автоматического преобразования
    # идентификаторов и денежных значений в float.
    columns = [
        "Invoice",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "Price",
        "Customer ID",
        "Country",
    ]

    try:
        df = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
            low_memory=False,
        )
    except UnicodeDecodeError:
        df = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
            encoding="cp1252",
            low_memory=False,
        )

    df.columns = df.columns.str.strip()
    missing_columns = [c for c in columns if c not in df.columns]

    if missing_columns:
        add_note(
            QUESTIONS,
            "Отсутствуют обязательные столбцы: "
            + ", ".join(missing_columns),
        )
        return

    df = df[columns]
    raw_count = len(df)

    # Удаляем только полные совпадения всех исходных полей.
    # Не объединяем строки по Invoice + StockCode.
    duplicate_mask = df.duplicated(keep="first")
    duplicate_count = int(duplicate_mask.sum())

    december_duplicates = int(
        (
            duplicate_mask
            & df["InvoiceDate"].str.startswith("2010-12")
        ).sum()
    )

    df = df.loc[~duplicate_mask].copy()
    del duplicate_mask

    add_note(
        QUESTIONS,
        f"Из {raw_count} исходных строк удалено "
        f"{duplicate_count} точных повторов, из них "
        f"{december_duplicates} в декабре 2010 года. "
        "Возможна потеря законных идентичных позиций, поскольку "
        "идентификатор строки накладной отсутствует.",
    )

    if df.empty:
        add_note(QUESTIONS, "После удаления повторов данные отсутствуют.")
        return

    # Нормализация идентификаторов.
    df["invoice"] = df["Invoice"].str.strip().str.upper()
    df["sku"] = df["StockCode"].str.strip().str.upper()

    customer = (
        df["Customer ID"]
        .str.strip()
        .str.replace(r"\.0+$", "", regex=True)
    )

    missing_customer = customer.str.lower().isin(
        ["", "nan", "none", "null", "na", "<na>"]
    )
    df["customer"] = customer.mask(missing_customer)

    df["date"] = pd.to_datetime(
        df["InvoiceDate"],
        errors="coerce",
        yearfirst=True,
    )

    quantity = pd.to_numeric(df["Quantity"], errors="coerce")
    valid_quantity = (
        quantity.notna()
        & np.isfinite(quantity)
        & quantity.mod(1).eq(0)
    )

    df["qty"] = quantity.where(valid_quantity, 0).astype("int64")

    missing_description_count = int(
        df["Description"].str.strip().eq("").sum()
    )
    anonymous_count = int(df["customer"].isna().sum())
    invalid_date_count = int(df["date"].isna().sum())
    invalid_quantity_count = int((~valid_quantity).sum())

    add_note(
        QUESTIONS,
        f"После дедупликации пустых описаний: "
        f"{missing_description_count}. "
        "Описание не используется как обязательный признак товара. "
        f"Некорректных дат: {invalid_date_count}, "
        f"некорректных или дробных количеств: {invalid_quantity_count}. "
        "Строки с некорректной датой или количеством исключены.",
    )

    add_note(
        [Q1, Q2, Q3, Q5, Q6],
        f"Строк без Customer ID после дедупликации: {anonymous_count}. "
        "Анонимные продажи и возвраты учитываются.",
    )

    add_note(
        [Q4, Q7],
        f"Строк без Customer ID после дедупликации: {anonymous_count}. "
        "Для клиентских метрик необходим однозначный владелец заказа.",
    )

    # Точное преобразование цен в целочисленные денежные единицы.
    # Decimal применяется только к уникальным значениям цены.
    price_strings = df["Price"].str.strip()
    price_lookup = {
        value: parse_decimal(value)
        for value in price_strings.unique()
    }

    valid_prices = [
        price for price in price_lookup.values()
        if price is not None
    ]

    if not valid_prices:
        add_note(QUESTIONS, "Нет корректных значений цены.")
        return

    precision = max(
        2,
        max(
            max(0, -price.normalize().as_tuple().exponent)
            for price in valid_prices
        ),
    )
    scale = 10 ** precision

    price_units_lookup = {
        key: int(value * scale) if value is not None else 0
        for key, value in price_lookup.items()
    }

    invalid_price_keys = {
        key for key, value in price_lookup.items()
        if value is None
    }

    fractional_penny_keys = {
        key for key, value in price_lookup.items()
        if value is not None
        and value * 100 != (value * 100).to_integral_value()
    }

    fractional_penny_count = int(
        price_strings.isin(fractional_penny_keys).sum()
    )
    invalid_price_count = int(
        price_strings.isin(invalid_price_keys).sum()
    )

    # Для обычного диапазона цен используется int64.
    # При потенциальном переполнении переходим на Python int.
    max_price_units = max(
        abs(value) for value in price_units_lookup.values()
    )
    max_quantity = int(df["qty"].abs().max())

    use_python_int = (
        max_price_units * max(1, max_quantity) * max(1, len(df))
        > np.iinfo(np.int64).max
    )

    if use_python_int:
        df["price_units"] = pd.Series(
            [price_units_lookup[v] for v in price_strings],
            index=df.index,
            dtype=object,
        )
    else:
        df["price_units"] = (
            price_strings.map(price_units_lookup).astype("int64")
        )

    def money(units):
        return rounded(Decimal(int(units)) / Decimal(scale))

    nonpositive_price_count = int(
        (df["price_units"] <= 0).sum()
    ) - invalid_price_count

    add_note(
        QUESTIONS,
        f"Исключены строки с неположительной ценой "
        f"({nonpositive_price_count}) или некорректной ценой "
        f"({invalid_price_count}).",
    )

    add_note(
        [Q1, Q3, Q5, Q6],
        f"Обнаружено строк с дробными пенсами: "
        f"{fractional_penny_count}. "
        f"Расчёт выполнен с точностью 1/{scale} фунта, "
        "без промежуточного округления строк.",
    )

    # Список известных нетоварных кодов.
    # Реальные буквенно-цифровые SKU сохраняются.
    excluded_codes = {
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
        "BAD_DEBT",
        "PADS",
        "DCGSSGIRL",
        "DCGSSBOY",
        "CARRIAGE",
        "POSTAGE",
        "MANUAL",
        "DISCOUNT",
        "SAMPLES",
        "BANK CHARGE",
        "AMAZON FEE",
        "BACS",
        "FEE",
        "FEES",
    }

    excluded_pattern = (
        r"^(?:GIFT_|TEST|ADJUST|BANK CHARGES|"
        r"AMAZONFEE|BAD_DEBT)"
    )

    excluded_sku = (
        df["sku"].eq("")
        | df["sku"].isin(excluded_codes)
        | df["sku"].str.contains(
            excluded_pattern, regex=True, na=False
        )
    )

    excluded_sku_count = int(excluded_sku.sum())

    add_note(
        QUESTIONS,
        f"Исключено {excluded_sku_count} строк с пустыми, "
        "служебными, тестовыми кодами и сертификатами. "
        "Классификация основана на списке исключений StockCode. "
        "Буквенные суффиксы и прочие товарные коды сохранены. "
        "Без справочника товаров классификация остаётся оценочной.",
    )

    # Проверка границ наблюдения по исходным корректным датам.
    first_date = df["date"].min()
    last_date = df["date"].max()

    if pd.isna(first_date) or pd.isna(last_date):
        add_note(QUESTIONS, "Нет корректных дат наблюдения.")
        return

    # Продажа — цифровой Invoice, положительное количество.
    # Возврат — отрицательное количество в цифровой или C-накладной.
    # Положительные строки C и корректировки A исключаются.
    numeric_invoice = df["invoice"].str.fullmatch(
        r"\d+", na=False
    )
    credit_invoice = df["invoice"].str.fullmatch(
        r"C\d+", na=False
    )

    eligible = (
        ~excluded_sku
        & df["date"].notna()
        & valid_quantity
        & df["price_units"].gt(0)
    )

    sale_mask = eligible & numeric_invoice & df["qty"].gt(0)

    return_mask = (
        eligible
        & (numeric_invoice | credit_invoice)
        & df["qty"].lt(0)
    )

    unexpected_negative_count = int(
        (return_mask & numeric_invoice).sum()
    )
    positive_credit_count = int(
        (eligible & credit_invoice & df["qty"].gt(0)).sum()
    )
    adjustment_count = int(
        df["invoice"].str.startswith("A").sum()
    )

    add_note(
        QUESTIONS,
        f"Строк корректировок A: {adjustment_count}. "
        f"Положительных товарных строк C исключено: "
        f"{positive_credit_count}. "
        f"Отрицательных товарных строк в цифровых накладных: "
        f"{unexpected_negative_count}.",
    )

    add_note(
        [Q1, Q5, Q6],
        "Чистая выручка учитывает отрицательные количества "
        "в цифровых и C-накладных по дате возврата. "
        "Экстремальные операции сохранены. "
        "Возвраты могут относиться к продажам другого периода.",
    )

    if not (sale_mask | return_mask).any():
        add_note(QUESTIONS, "Нет подходящих товарных операций.")
        return

    transactions = df.loc[
        sale_mask | return_mask,
        ["invoice", "sku", "date", "qty", "price_units", "customer"],
    ].copy()

    if use_python_int:
        transactions["amount"] = (
            transactions["qty"].astype(object)
            * transactions["price_units"].astype(object)
        )
    else:
        transactions["amount"] = (
            transactions["qty"] * transactions["price_units"]
        )

    transactions["is_sale"] = transactions["qty"].gt(0)

    sales = transactions.loc[transactions["is_sale"]].copy()

    # q1. Чистая товарная выручка за весь наблюдаемый период.
    gross_units = int(sales["amount"].sum())
    return_units = int(
        transactions.loc[
            ~transactions["is_sale"], "amount"
        ].sum()
    )
    net_units = gross_units + return_units

    result[Q1] = money(net_units)

    add_note(
        [Q1],
        f"Период с {first_date} по {last_date}. "
        f"Валовые товарные продажи: £{money(gross_units):.2f}, "
        f"возвраты: £{money(return_units):.2f}. "
        "Доставка, комиссии и прочие нетоварные операции исключены.",
    )

    # Формируем один заказ на Invoice.
    # Для идентификации владельца проверяем все строки исходной
    # накладной, включая служебные позиции.
    if not sales.empty:
        orders = sales.groupby("invoice", sort=False).agg(
            order_date=("date", "min"),
            last_order_date=("date", "max"),
            gross=("amount", "sum"),
        )

        invoice_rows = df.loc[
            df["invoice"].isin(orders.index),
            ["invoice", "customer", "date"],
        ]

        identity = invoice_rows.groupby(
            "invoice", sort=False
        ).agg(
            customer=("customer", "first"),
            customer_count=("customer", "nunique"),
            timestamp_count=("date", "nunique"),
        )

        orders = orders.join(identity)

        conflicting_customers = int(
            orders["customer_count"].gt(1).sum()
        )
        multiple_timestamps = int(
            orders["timestamp_count"].gt(1).sum()
        )
        anonymous_orders = int(
            orders["customer_count"].eq(0).sum()
        )

        cross_year_orders = int(
            (
                orders["order_date"].dt.year
                != orders["last_order_date"].dt.year
            ).sum()
        )

        orders.loc[
            orders["customer_count"].ne(1), "customer"
        ] = pd.NA

        add_note(
            [Q2, Q3, Q4, Q7],
            f"Накладных с несколькими временными метками: "
            f"{multiple_timestamps}, с продажами в разных годах: "
            f"{cross_year_orders}. "
            "Дата заказа определяется по первой товарной продаже. "
            f"Накладных с несколькими Customer ID: "
            f"{conflicting_customers}, без Customer ID: "
            f"{anonymous_orders}.",
        )

        # q2 и q3. Заказы и средний чек до возвратов.
        orders_2010 = orders.loc[
            orders["order_date"].ge(pd.Timestamp("2010-01-01"))
            & orders["order_date"].lt(pd.Timestamp("2011-01-01"))
        ]

        count_2010 = len(orders_2010)

        if (
            first_date < pd.Timestamp("2011-01-01")
            and last_date >= pd.Timestamp("2010-01-01")
        ):
            result[Q2] = int(count_2010)

            if count_2010 > 0:
                gross_2010 = int(orders_2010["gross"].sum())
                result[Q3] = rounded(
                    Decimal(gross_2010)
                    / Decimal(scale)
                    / Decimal(count_2010)
                )

                add_note(
                    [Q3],
                    f"Валовая сумма заказов 2010 года: "
                    f"£{money(gross_2010):.2f}. "
                    f"Знаменатель: {count_2010} заказов. "
                    "Возвраты и последующие отмены не вычитаются.",
                )
            else:
                add_note([Q3], "Нет заказов для расчёта среднего чека.")
        else:
            add_note([Q2, Q3], "2010 год отсутствует в наблюдениях.")

        add_note(
            [Q2, Q3],
            "Один заказ соответствует одной цифровой накладной "
            "с минимум одной положительной товарной продажей. "
            "Заказы с неизвестным или неоднозначным владельцем "
            "также учитываются.",
        )

        # q4. Повторные покупатели.
        known_orders = orders.loc[
            orders["customer"].notna()
        ].copy()

        customer_orders = known_orders.groupby(
            "customer", sort=False
        ).size()

        customer_total = len(customer_orders)
        repeat_total = int(customer_orders.ge(2).sum())

        if customer_total > 0:
            result[Q4] = rounded(
                Decimal(repeat_total)
                * Decimal(100)
                / Decimal(customer_total)
            )
        else:
            add_note([Q4], "Нет идентифицированных покупателей.")

        add_note(
            [Q4],
            f"Покупателей с двумя и более заказами: {repeat_total}. "
            f"Всего идентифицированных покупателей с заказами: "
            f"{customer_total}. "
            "Возвраты не считаются отдельными заказами. "
            "Доля характеризует только наблюдаемый период.",
        )

        # q7. Первое появление покупателя в истории продаж.
        if not known_orders.empty:
            first_purchase = known_orders.groupby(
                "customer", sort=False
            )["order_date"].min()

            first_month = first_purchase.dt.to_period("M")
            cohort_counts = first_month.value_counts().sort_index()

            observation_start = first_date.to_period("M")
            observation_end = last_date.to_period("M")

            # Первый месяц включается в историю, если наблюдение
            # начинается с первого календарного дня.
            first_full_month = observation_start
            if first_date.day != 1:
                first_full_month += 1

            # Последний месяц консервативно исключаем при отсутствии
            # подтверждения наблюдения до конца последнего дня.
            last_full_month = observation_end - 1
            if last_date >= observation_end.end_time.floor("s"):
                last_full_month = observation_end

            # 12 месяцев предварительной истории.
            eligible_start = first_full_month + 12

            eligible_cohorts = cohort_counts.loc[
                (cohort_counts.index >= eligible_start)
                & (cohort_counts.index <= last_full_month)
            ]

            naive_winner, naive_count = best_month(cohort_counts)

            without_first_month = cohort_counts.loc[
                (cohort_counts.index > observation_start)
                & (cohort_counts.index <= last_full_month)
            ]

            short_winner, short_count = best_month(
                without_first_month
            )

            winner, winner_count = best_month(eligible_cohorts)
            result[Q7] = winner

            add_note(
                [Q7],
                "Новый покупатель определяется по первой наблюдаемой "
                "положительной товарной покупке за всю выгрузку. "
                "История до начала файла неизвестна. "
                "Использованы 12 месяцев предварительного наблюдения "
                "для снижения смещения левой границы. "
                f"Сравниваемые месяцы: {eligible_start} — "
                f"{last_full_month}. "
                f"Победитель: {winner}, покупателей: {winner_count}. "
                f"Наивный максимум: {naive_winner} "
                f"({naive_count}). "
                f"После исключения только первого и неполного "
                f"последнего месяцев: {short_winner} "
                f"({short_count}). "
                "Истинную дату привлечения покупателя установить "
                "невозможно. При равенстве выбран ранний месяц.",
            )

            if winner is None:
                add_note(
                    [Q7],
                    "Недостаточно полных месяцев после периода "
                    "предварительного наблюдения.",
                )
            else:
                tied_months = eligible_cohorts.loc[
                    eligible_cohorts.eq(winner_count)
                ]
                if len(tied_months) > 1:
                    add_note(
                        [Q7],
                        "Месяцы с одинаковым максимумом: "
                        + ", ".join(map(str, tied_months.index)),
                    )
        else:
            add_note([Q7], "Нет заказов с однозначным Customer ID.")
    else:
        add_note(
            [Q2, Q3, Q4, Q7],
            "Положительные товарные продажи отсутствуют.",
        )

    # q5. Лидер по чистой выручке за доступную часть декабря.
    dec_start = pd.Timestamp("2011-12-01")
    jan_start = pd.Timestamp("2012-01-01")
    nov_start = pd.Timestamp("2011-11-01")

    december = transactions.loc[
        transactions["date"].ge(dec_start)
        & transactions["date"].lt(jan_start)
    ]

    if not december.empty:
        product_revenue = december.groupby(
            "sku", sort=True
        )["amount"].sum()

        maximum = int(product_revenue.max())

        leaders = sorted(
            product_revenue.index[
                product_revenue.eq(maximum)
            ].tolist()
        )

        result[Q5] = str(leaders[0])

        add_note(
            [Q5],
            f"Доступные данные декабря заканчиваются "
            f"{min(last_date, jan_start - pd.Timedelta(seconds=1))}. "
            f"Чистая выручка лидера: £{money(maximum):.2f}. "
            "Продажи и возвраты агрегируются по StockCode. "
            "Результат не характеризует полный декабрь. "
            "При равенстве выбран лексикографически первый код.",
        )

        if len(leaders) > 1:
            add_note(
                [Q5],
                "Одинаковая максимальная выручка у кодов: "
                + ", ".join(leaders),
            )
    else:
        add_note([Q5], "Нет товарных операций за декабрь 2011 года.")

    # q6. Сравнение одинакового количества полных календарных дней.
    # Для предоставленного паспорта это 1–8 декабря и 1–8 ноября.
    def net_between(start, end):
        mask = (
            transactions["date"].ge(start)
            & transactions["date"].lt(end)
        )
        return int(transactions.loc[mask, "amount"].sum())

    if first_date <= nov_start + pd.Timedelta(days=1) and last_date >= dec_start:
        december_end = min(last_date.normalize(), jan_start)
        full_days = min(
            30,
            max(0, int((december_end - dec_start).days)),
        )

        if full_days > 0:
            delta = pd.Timedelta(days=full_days)

            nov_comparable = net_between(
                nov_start, nov_start + delta
            )
            dec_comparable = net_between(
                dec_start, dec_start + delta
            )

            result[Q6] = percentage_change(
                dec_comparable, nov_comparable
            )

            add_note(
                [Q6],
                f"Сравниваются дни 1–{full_days} обоих месяцев. "
                f"Ноябрь: £{money(nov_comparable):.2f}, "
                f"декабрь: £{money(dec_comparable):.2f}. "
                f"Последняя отметка выгрузки: {last_date}. "
                "Незавершённый последний день исключён. "
                "Изменение рассчитано как "
                "(декабрь / ноябрь − 1) × 100%. "
                "Экстраполяция на полный месяц не выполняется. "
                "Состав дней недели может различаться.",
            )

            if nov_comparable <= 0:
                add_note(
                    [Q6],
                    "База сравнения неположительна. "
                    "Процентное изменение не определено.",
                )

            # Наивный результат показываем только как диагностику.
            nov_full = net_between(nov_start, dec_start)
            dec_available = net_between(dec_start, jan_start)
            naive_change = percentage_change(
                dec_available, nov_full
            )

            if naive_change is not None:
                add_note(
                    [Q6],
                    f"Наивное сравнение доступного декабря "
                    f"(£{money(dec_available):.2f}) с полным ноябрём "
                    f"(£{money(nov_full):.2f}) дало бы "
                    f"{naive_change:.2f}%. "
                    "Оно искажено разной продолжительностью периодов.",
                )

            # Дополнительная проверка отсутствующих календарных дней.
            # Отсутствие операций может быть связано с выходными.
            for month_name, start in [
                ("ноябре", nov_start),
                ("декабре", dec_start),
            ]:
                observed_days = df.loc[
                    df["date"].ge(start)
                    & df["date"].lt(start + delta),
                    "date",
                ].dt.normalize().nunique()

                missing_days = full_days - int(observed_days)

                if missing_days > 0:
                    add_note(
                        [Q6],
                        f"В {month_name} в сравниваемом интервале "
                        f"дней без исходных записей: {missing_days}. "
                        "Они учитываются как дни с нулевой выручкой. "
                        "Отличить выходной от пропуска выгрузки "
                        "по этому файлу невозможно.",
                    )
        else:
            add_note(
                [Q6],
                "Нет полностью наблюдаемых дней декабря "
                "для сопоставимого расчёта.",
            )
    else:
        add_note(
            [Q6],
            "Недостаточно данных для сравнения ноября "
            "и декабря 2011 года.",
        )


if __name__ == "__main__":
    main(sys.argv[1])

    result["notes"] = {
        key: " ".join(notes[key])
        for key in QUESTIONS
    }

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
    )