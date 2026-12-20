import sys
import json
import re
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd


def rounded(value, digits=2):
    if value is None or pd.isna(value) or not np.isfinite(value):
        return None
    return float(
        Decimal(str(value)).quantize(
            Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP
        )
    )


def percentage(numerator, denominator):
    return rounded(100 * numerator / denominator) if denominator else None


def main(path):
    columns = [
        "Invoice", "StockCode", "Description", "Quantity",
        "InvoiceDate", "Price", "Customer ID", "Country"
    ]

    read_options = {
        "usecols": columns,
        "dtype": {
            "Invoice": "string",
            "StockCode": "string",
            "Description": "string",
            "Customer ID": "string",
            "Country": "string",
        },
        "low_memory": False,
    }

    try:
        df = pd.read_csv(path, encoding="utf-8-sig", **read_options)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="cp1252", **read_options)

    df = df[columns].copy()
    raw_count = len(df)
    notes = {}

    # ---------------------------------------------------------------
    # 1. Типы данных, границы периода и качество исходных полей.
    # ---------------------------------------------------------------

    for col in ["Invoice", "StockCode", "Customer ID", "Country"]:
        df[col] = df[col].str.strip().replace("", pd.NA)

    df["Invoice"] = df["Invoice"].str.replace(
        r"^(\d+)\.0+$", r"\1", regex=True
    )
    df["Customer ID"] = df["Customer ID"].str.replace(
        r"^(\d+)\.0+$", r"\1", regex=True
    )
    df["Customer ID"] = df["Customer ID"].mask(
        df["Customer ID"].str.upper().isin(
            ["NAN", "NONE", "NULL", "UNKNOWN", "0", "-1"]
        )
    )

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"], errors="coerce"
    )

    for col in ["Quantity", "Price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)

    date_min = df["InvoiceDate"].min()
    date_max = df["InvoiceDate"].max()

    bad_dates = int(df["InvoiceDate"].isna().sum())
    bad_numbers = int(df[["Quantity", "Price"]].isna().any(axis=1).sum())
    missing_invoice = int(df["Invoice"].isna().sum())
    missing_customer_raw = int(df["Customer ID"].isna().sum())

    fractional_pence = (
        (df["Price"] * 100 - (df["Price"] * 100).round()).abs() > 1e-7
    )
    fractional_count = int(fractional_pence.sum())

    notes["data_quality"] = (
        f"Исходных строк: {raw_count}. "
        f"Границы выгрузки: {date_min} — {date_max}. "
        f"Некорректных дат: {bad_dates}, "
        f"строк с некорректным количеством или ценой: {bad_numbers}, "
        f"без номера накладной: {missing_invoice}, "
        f"без Customer ID: {missing_customer_raw}. "
        f"Цен с дробными долями пенса: {fractional_count}. "
        "Промежуточные суммы не округляются до пенсов. "
        "Денежные результаты округлены до двух знаков после запятой."
    )

    # ---------------------------------------------------------------
    # 2. Полные дубликаты и перекрытия склеенных выгрузок.
    # ---------------------------------------------------------------

    # Повтор одного StockCode в накладной сам по себе не является
    # достаточным основанием для удаления строки.
    exact_duplicate = df.duplicated(subset=columns, keep="first")
    exact_count = int(exact_duplicate.sum())

    day = df["InvoiceDate"].dt.normalize()
    daily = pd.DataFrame({
        "day": day,
        "duplicate": exact_duplicate.astype("int64"),
    }).groupby("day").agg(
        rows=("duplicate", "size"),
        duplicates=("duplicate", "sum"),
    )

    daily["share"] = daily["duplicates"] / daily["rows"]

    # Робастная диагностика всплесков повторов по календарным дням.
    baseline = daily.loc[daily["rows"] >= 30, "share"]
    median_share = baseline.median() if len(baseline) else 0.0
    mad = (
        (baseline - median_share).abs().median()
        if len(baseline) else 0.0
    )
    threshold = max(0.10, median_share + 6 * 1.4826 * mad)

    spikes = daily[
        (daily["rows"] >= 30)
        & (daily["share"] > threshold)
        & (daily["duplicates"] >= 10)
    ].sort_index()

    spike_summary = ", ".join(
        f"{d:%Y-%m-%d} ({row['share']:.1%})"
        for d, row in spikes.head(20).iterrows()
    ) or "не обнаружены"

    # Ищем возврат календарной даты назад на несколько дней.
    # Такой переход может означать начало следующего листа.
    # Подтверждаем перекрытие большим числом совпадающих накладных
    # и товарных строк. Простая несортированность не удаляет данные.
    backwards = np.flatnonzero(
        day.diff().lt(pd.Timedelta(days=-2)).to_numpy()
    )

    overlap_drop = pd.Series(False, index=df.index)
    overlap_info = []

    # Ограничиваем поиск крупными переходами, чтобы обработка
    # несортированного файла не стала квадратичной по времени.
    if 0 < len(backwards) <= 30:
        for pos in backwards:
            start = day.iloc[pos]
            end = day.iloc[pos - 1]

            if pd.isna(start) or pd.isna(end):
                continue

            if (end - start).days > 90:
                continue

            in_window = day.between(start, end)
            left = df.loc[
                in_window & (df.index < pos) & ~overlap_drop
            ]
            right = df.loc[
                in_window & (df.index >= pos) & ~overlap_drop
            ]

            if min(len(left), len(right)) < 100:
                continue

            left_ids = pd.Index(left["Invoice"].dropna().unique())
            right_ids = pd.Index(right["Invoice"].dropna().unique())
            common_ids = left_ids.intersection(right_ids)

            if len(common_ids) < 20:
                continue

            invoice_coverage = len(common_ids) / max(
                1, min(len(left_ids), len(right_ids))
            )

            if invoice_coverage < 0.70:
                continue

            # Сверяем строки без Description, поскольку текстовые
            # описания одного товара могут исправляться между листами.
            business_key = [
                "Invoice", "StockCode", "Quantity", "InvoiceDate",
                "Price", "Customer ID", "Country"
            ]

            a = left.loc[left["Invoice"].isin(common_ids), business_key]
            b = right.loc[right["Invoice"].isin(common_ids), business_key]

            # Порядковый номер сохраняет кратность одинаковых строк
            # при сопоставлении двух выгрузок.
            a = a.copy()
            b = b.copy()
            a["_occ"] = a.groupby(
                business_key, dropna=False, sort=False
            ).cumcount()
            b["_occ"] = b.groupby(
                business_key, dropna=False, sort=False
            ).cumcount()

            key = business_key + ["_occ"]
            a_index = pd.MultiIndex.from_frame(a[key])
            b_index = pd.MultiIndex.from_frame(b[key])
            matched = b_index.isin(a_index)

            match_count = int(matched.sum())
            coverage = match_count / max(1, min(len(a), len(b)))

            if coverage >= 0.80 and match_count >= 100:
                overlap_drop.loc[b.index[matched]] = True
                overlap_info.append(
                    f"{start:%Y-%m-%d} — {end:%Y-%m-%d}: "
                    f"{match_count} совпавших строк, "
                    f"{len(common_ids)} общих накладных, "
                    f"покрытие строк {coverage:.1%}"
                )

    overlap_count = int(overlap_drop.sum())
    df = df.loc[~overlap_drop].copy()

    # После устранения перекрытия удаляем оставшиеся полные повторы.
    residual_duplicates = df.duplicated(subset=columns, keep="first")
    residual_count = int(residual_duplicates.sum())
    df = df.loc[~residual_duplicates].copy()

    overlap_summary = "; ".join(overlap_info) or (
        "подтверждённых перекрытий по переходам дат не найдено"
    )

    notes["duplicates"] = (
        f"Полных повторов сверх первого в исходных данных: {exact_count}. "
        f"Дни с аномальной долей повторов: {len(spikes)}. "
        f"Первые 20: {spike_summary}. "
        f"Переходов даты назад более чем на два дня: {len(backwards)}. "
        f"Перекрытия: {overlap_summary}. "
        f"Удалено при сопоставлении выгрузок: {overlap_count}, "
        f"затем полных повторов: {residual_count}. "
        f"Осталось строк: {len(df)}. "
        "Полным дублем считаю совпадение всех восьми полей после "
        "приведения типов. При подтверждённом перекрытии учитываю "
        "кратность строк и допускаю изменение Description. "
        "Без идентификатора строки накладной невозможно безошибочно "
        "отличить повторную запись от двух одинаковых реальных позиций. "
        "Удаление полных повторов может немного занизить выручку."
    )

    if len(backwards) > 30:
        notes["duplicates"] += (
            " Файл существенно несортирован. Сопоставление блоков по "
            "переходам дат пропущено, полные дубликаты удалены."
        )

    # ---------------------------------------------------------------
    # 3. Накладные, возвраты, цены и нетоварные позиции.
    # ---------------------------------------------------------------

    invoice = df["Invoice"].fillna("").str.upper()
    code = df["StockCode"].fillna("").str.upper()
    desc = (
        df["Description"].fillna("").str.upper()
        .str.replace(r"\s+", " ", regex=True).str.strip()
    )

    df["_code"] = code

    prefix = invoice.str.extract(r"^([A-Z]+)", expand=False)
    prefix = prefix.fillna("NUMERIC_OR_OTHER")
    prefix_counts = prefix.value_counts().to_dict()
    prefix_summary = ", ".join(
        f"{k}={int(v)}" for k, v in prefix_counts.items()
    )

    ordinary_invoice = invoice.str.fullmatch(r"\d+", na=False)
    credit_invoice = invoice.str.fullmatch(r"C\d+", na=False)

    qty = df["Quantity"]
    price = df["Price"]

    # Основной формат товарных артикулов в этой выгрузке —
    # пять цифр с возможным буквенным суффиксом.
    # Сохраняем, например, 79323P, 85099B и 15056BL.
    merchandise_format = code.str.fullmatch(
        r"\d{5}[A-Z]*", na=False
    )

    service_codes = {
        "POST", "DOT", "D", "M", "C2", "BANK CHARGES",
        "AMAZONFEE", "CRUK", "B", "S", "PADS",
        "TEST001", "TEST002", "ADJUST", "ADJUST2",
        "SP1002", "SP1003", "DCGS0003", "DCGS0004",
    }

    service_code = (
        code.isin(service_codes)
        | code.str.match(
            r"^(?:GIFT_?\d+|TEST\d*|ADJUST\d*|"
            r"BANK\s*CHARGES?|AMAZONFEE|DISCOUNT|"
            r"POSTAGE|CARRIAGE|SHIPPING|MANUAL)$",
            na=False,
        )
    )

    # Описания проверяются точечно. Слова GIFT и POST сами по себе
    # могут встречаться в обычных товарных наименованиях.
    service_description = desc.str.match(
        r"^(?:"
        r"POSTAGE(?: AND PACKING)?|DOTCOM POSTAGE|"
        r"CARRIAGE|SHIPPING(?: CHARGE)?|DELIVERY CHARGE|"
        r"DISCOUNT|MANUAL|MANUAL ADJUSTMENT|"
        r"BANK CHARGES?|AMAZON FEE|"
        r"COMMISSION|CRUK COMMISSION|"
        r"BAD DEBT|ADJUST(?:MENT)?|"
        r"TEST(?: PRODUCT)?|SAMPLES?|"
        r"GIFT VOUCHER(?: .*)?|"
        r"FREE GIFT|DAMAGED|DAMAGES|"
        r"WRITTEN OFF|WRITE OFF|STOCK ADJUSTMENT|"
        r"CHECK|CHECKED|LOST|FOUND|MISSING|"
        r"THROWN AWAY|DESTROYED|UNSALEABLE"
        r")$",
        na=False,
    )

    merchandise = (
        merchandise_format & ~service_code & ~service_description
    )

    unusual_codes = (
        code.loc[~merchandise_format & code.ne("")]
        .value_counts().head(25)
    )
    unusual_summary = ", ".join(
        f"{k}={int(v)}" for k, v in unusual_codes.items()
    ) or "нет"

    # Для денежных и временных метрик используем валидные строки.
    valid = (
        df["InvoiceDate"].notna()
        & qty.notna()
        & price.notna()
        & price.gt(0)
        & qty.ne(0)
        & merchandise
    )

    sale_mask = valid & ordinary_invoice & qty.gt(0)

    # Отрицательное количество на обычной накладной также
    # трактуем как возврат или уменьшение товарной выручки.
    negative_adjustment = valid & ordinary_invoice & qty.lt(0)
    return_mask = valid & (
        credit_invoice | negative_adjustment
    )

    positive_credit = int((valid & credit_invoice & qty.gt(0)).sum())

    notes["transactions"] = (
        f"Префиксы накладных по строкам: {prefix_summary}. "
        f"Отрицательных количеств: {int(qty.lt(0).sum())}, "
        f"нулевых количеств: {int(qty.eq(0).sum())}, "
        f"нулевых цен: {int(price.eq(0).sum())}, "
        f"отрицательных цен: {int(price.lt(0).sum())}. "
        f"Товарных строк продаж: {int(sale_mask.sum())}, "
        f"возвратов и уменьшений: {int(return_mask.sum())}. "
        f"Отрицательных товарных строк обычных накладных: "
        f"{int(negative_adjustment.sum())}. "
        f"Кредитных строк с положительным количеством: {positive_credit}. "
        "Продажа — цифровой Invoice, положительные Quantity и Price. "
        "Накладные C с ненулевым количеством учитываются как возвраты "
        "по абсолютной величине. Прочие префиксы, включая бухгалтерские "
        "корректировки A, исключены. Нулевые и отрицательные цены "
        "исключены из товарных продаж и возвратов."
    )

    notes["product_filter"] = (
        f"Строк вне товарного фильтра: {int((~merchandise).sum())}. "
        f"Наиболее частые нестандартные коды: {unusual_summary}. "
        "Товарный StockCode — пять цифр с необязательным буквенным "
        "суффиксом. Регистр нормализован. Исключены служебные коды "
        "и явно служебные описания, включая доставку, комиссии, "
        "скидки, ручные операции, списания и подарочные сертификаты. "
        "Обычные товары со словом GIFT сохранены. Фильтр формата "
        "может исключить отдельные реальные нестандартные артикулы."
    )

    work = df.loc[
        sale_mask | return_mask,
        [
            "Invoice", "_code", "Quantity", "InvoiceDate",
            "Price", "Customer ID", "Country"
        ],
    ].copy()

    work["_sale"] = sale_mask.loc[work.index].to_numpy()
    work["_abs_qty"] = work["Quantity"].abs()
    work["_amount"] = work["_abs_qty"] * work["Price"]
    work["_net"] = np.where(
        work["_sale"], work["_amount"], -work["_amount"]
    )

    work = work.loc[np.isfinite(work["_net"])].copy()

    # ---------------------------------------------------------------
    # 4. Проверка выбросов и быстрых парных сторно.
    # ---------------------------------------------------------------

    def describe_extreme(frame, largest=True):
        if frame.empty:
            return "нет"

        extreme = (
            frame.nlargest(3, "_net")
            if largest else frame.nsmallest(3, "_net")
        )
        return "; ".join(
            f"{row['Invoice']} / {row['_code']} / "
            f"{row['InvoiceDate']} / "
            f"{row['Quantity']:g} шт. / £{row['_net']:,.2f}"
            for _, row in extreme.iterrows()
        )

    largest_sales = describe_extreme(work[work["_sale"]])
    largest_returns = describe_extreme(work[~work["_sale"]], False)

    # Ищем однозначные быстрые полные отмены однотоварных заказов.
    # Требуем совпадения покупателя, страны, артикула, количества
    # и цены. Каждая продажа может быть погашена только один раз.
    # Обычные возвраты остаются в чистой выручке по дате возврата.
    invoice_sizes = work.groupby("Invoice", sort=False).size()

    candidates = work.loc[
        work["Customer ID"].notna()
        & work["Invoice"].map(invoice_sizes).eq(1)
        & (
            work["_sale"]
            | work["Invoice"].str.upper().str.fullmatch(
                r"C\d+", na=False
            )
        )
    ].copy()

    candidates["_country"] = (
        candidates["Country"].fillna("").str.upper()
    )

    match_fields = [
        "Customer ID", "_country", "_code", "_abs_qty", "Price"
    ]

    candidates = candidates.sort_values(
        "InvoiceDate", kind="stable"
    )

    cancelled_sales = set()
    cancelling_returns = set()
    pair_examples = []

    # Ограничиваем окно 24 часами. Не удаляем крупную транзакцию
    # только на основании её размера, поскольку есть оптовики.
    for _, group in candidates.groupby(
        match_fields, sort=False, dropna=False
    ):
        if len(group) < 2 or group["_sale"].nunique() < 2:
            continue

        pending = []
        for idx, is_sale, timestamp in zip(
            group.index,
            group["_sale"],
            group["InvoiceDate"],
        ):
            if is_sale:
                pending.append((idx, timestamp))
                continue

            if not pending:
                continue

            sale_idx, sale_time = pending[-1]
            elapsed = timestamp - sale_time

            if pd.Timedelta(0) <= elapsed <= pd.Timedelta(hours=24):
                pending.pop()
                cancelled_sales.add(sale_idx)
                cancelling_returns.add(idx)

                pair_examples.append((
                    float(work.at[sale_idx, "_amount"]),
                    str(work.at[sale_idx, "Invoice"]),
                    str(work.at[idx, "Invoice"]),
                    str(work.at[sale_idx, "_code"]),
                ))

    paired_indices = cancelled_sales | cancelling_returns
    work["_paired"] = work.index.isin(paired_indices)

    pair_examples.sort(reverse=True)
    pair_summary = "; ".join(
        f"{sale}/{credit}, {stock}, £{amount:,.2f}"
        for amount, sale, credit, stock in pair_examples[:5]
    ) or "нет"

    notes["outliers"] = (
        f"Крупнейшие положительные строки: {largest_sales}. "
        f"Крупнейшие отрицательные строки: {largest_returns}. "
        f"Быстрых парных сторно: {len(cancelled_sales)}. "
        f"Крупнейшие пары: {pair_summary}. "
        "Полной отменой считаю парные однотоварные накладные одного "
        "известного покупателя с совпадающими страной, артикулом, "
        "ценой и абсолютным количеством, если кредитная накладная "
        "следует за продажей в течение 24 часов. Обе стороны такой "
        "пары исключены из метрик. Остальные выбросы сохранены, "
        "так как крупные оптовые продажи могут быть реальными. "
        "Для остальных сторно влияние на товарный рейтинг снижается "
        "за счёт расчёта чистой выручки по артикулу."
    )

    clean = work.loc[~work["_paired"]].copy()
    sales = clean.loc[clean["_sale"]].copy()

    # ---------------------------------------------------------------
    # 5. Формирование заказов.
    # ---------------------------------------------------------------

    orders = (
        sales.groupby("Invoice", sort=False)
        .agg(
            order_date=("InvoiceDate", "min"),
            gross=(" _amount".strip(), "sum"),
            customer=("Customer ID", "first"),
            customer_count=("Customer ID", "nunique"),
            timestamp_count=("InvoiceDate", "nunique"),
        )
        .reset_index()
    )

    multiple_timestamps = int(orders["timestamp_count"].gt(1).sum())
    conflicting_customers = int(orders["customer_count"].gt(1).sum())

    # Не присваиваем неоднозначную накладную случайному покупателю.
    orders.loc[orders["customer_count"].gt(1), "customer"] = pd.NA

    anonymous_orders = int(orders["customer"].isna().sum())

    notes["orders"] = (
        "Заказ — уникальный Invoice хотя бы с одной реальной "
        "товарной продажей после исключения быстрых полных отмен. "
        "Дата заказа — минимальная временная метка его товарных строк. "
        f"Заказов с несколькими временными метками: {multiple_timestamps}. "
        f"Заказов с несколькими Customer ID: {conflicting_customers}. "
        f"Заказов без однозначного Customer ID: {anonymous_orders}. "
        "Анонимные заказы участвуют в выручке, числе заказов и среднем "
        "чеке, но исключаются из покупательских метрик."
    )

    # ---------------------------------------------------------------
    # Q1. Чистая товарная выручка за весь наблюдаемый период.
    # ---------------------------------------------------------------

    gross_total = float(sales["_amount"].sum())
    returns_total = float(
        clean.loc[~clean["_sale"], "_amount"].sum()
    )
    q1 = rounded(clean["_net"].sum())

    notes["q1_net_revenue"] = (
        f"Товарные продажи до обычных возвратов: £{gross_total:,.2f}. "
        f"Возвраты и уменьшения: £{returns_total:,.2f}. "
        "Чистая выручка рассчитана по всем странам и включает "
        "анонимные покупки. Возвраты учитываются по дате регистрации, "
        "даже если исходная продажа находится за границами выгрузки. "
        "Доставка, комиссии и прочие служебные операции исключены. "
        "Это товарная выручка по имеющимся операциям, "
        "а не бухгалтерская прибыль."
    )

    # ---------------------------------------------------------------
    # Q2–Q3. Заказы и средний чек за 2010 год.
    # ---------------------------------------------------------------

    orders_2010 = orders.loc[
        orders["order_date"].ge(pd.Timestamp("2010-01-01"))
        & orders["order_date"].lt(pd.Timestamp("2011-01-01"))
    ]

    q2 = int(len(orders_2010))
    gross_2010 = float(orders_2010["gross"].sum())
    q3 = rounded(gross_2010 / q2) if q2 else None

    coverage_2010 = (
        pd.notna(date_min)
        and pd.notna(date_max)
        and date_min.normalize() <= pd.Timestamp("2010-01-01")
        and date_max.normalize() >= pd.Timestamp("2010-12-31")
    )

    notes["q2_orders_2010"] = (
        "Число уникальных товарных заказов с датой начала в 2010 году. "
        "Возвраты, служебные накладные и выявленные быстрые полные "
        "отмены не считаются заказами. Customer ID не обязателен. "
        + (
            "Границы выгрузки охватывают 2010 год."
            if coverage_2010 else
            "Внимание: границы выгрузки не охватывают весь 2010 год."
        )
    )

    notes["q3_aov_2010"] = (
        f"Сумма товарных продаж по заказам 2010 года: "
        f"£{gross_2010:,.2f}. Делитель: {q2} заказов. "
        "Средний чек рассчитан до обычных возвратов, без доставки "
        "и служебных строк. Выявленные быстрые полные отмены "
        "исключены из числителя и знаменателя."
    )

    # ---------------------------------------------------------------
    # Q4. Доля покупателей с двумя и более заказами.
    # ---------------------------------------------------------------

    identified = orders.dropna(subset=["customer"]).copy()

    customer_orders = identified.groupby(
        "customer", sort=False
    )["Invoice"].nunique()

    buyer_count = int(len(customer_orders))
    repeat_count = int(customer_orders.ge(2).sum())
    q4 = percentage(repeat_count, buyer_count)

    notes["q4_repeat_share"] = (
        f"Покупателей с двумя и более заказами: {repeat_count} "
        f"из {buyer_count} идентифицированных покупателей. "
        "Единица покупателя — уникальный Customer ID. "
        "Результат выражен в процентах. Анонимные покупки исключены. "
        "Измеряется повторность внутри выгрузки. У покупателей, "
        "пришедших ближе к её концу, меньше времени на повторный заказ."
    )

    # ---------------------------------------------------------------
    # Q5. Товар с максимальной чистой выручкой в декабре 2011 года.
    # ---------------------------------------------------------------

    dec_start = pd.Timestamp("2011-12-01")
    dec_end = pd.Timestamp("2012-01-01")
    nov_start = pd.Timestamp("2011-11-01")

    december = clean.loc[
        clean["InvoiceDate"].ge(dec_start)
        & clean["InvoiceDate"].lt(dec_end)
    ]

    product_revenue = (
        december.groupby("_code", sort=True)["_net"]
        .sum()
        .sort_values(ascending=False, kind="stable")
    )

    if not product_revenue.empty:
        q5 = str(product_revenue.index[0])
        top_revenue = float(product_revenue.iloc[0])
        tied = product_revenue[
            np.isclose(
                product_revenue.to_numpy(),
                top_revenue,
                rtol=0,
                atol=1e-7,
            )
        ]
        q5 = str(sorted(tied.index)[0])

        top_info = (
            f"Чистая выручка лидера: £{top_revenue:,.2f}. "
            f"Артикулов с такой же максимальной выручкой: {len(tied)}."
        )
    else:
        q5 = None
        top_info = "Товарных операций за декабрь 2011 года нет."

    december_complete = (
        pd.notna(date_max)
        and date_max >= dec_end
    )

    if pd.isna(date_max) or date_max < dec_start:
        december_coverage = "Декабрь 2011 года отсутствует в выгрузке."
    elif december_complete:
        december_coverage = "Использован полный декабрь 2011 года."
    else:
        december_coverage = (
            f"Декабрь обрезан справа на {date_max}. "
            "В рейтинг включены все доступные декабрьские операции, "
            "включая последний неполный день. "
            "Лидер полного месяца может отличаться."
        )

    notes["q5_top_product_dec_2011"] = (
        f"{december_coverage} {top_info} "
        "Рейтинг построен по сумме чистой товарной выручки "
        "Quantity × Price с вычетом возвратов по StockCode. "
        "Быстрые парные сторно исключены. При равенстве выбирается "
        "лексикографически первый нормализованный StockCode."
    )

    # ---------------------------------------------------------------
    # Q6. Сопоставимые окна ноября и декабря 2011 года.
    # ---------------------------------------------------------------

    q6 = None

    if (
        pd.isna(date_min)
        or pd.isna(date_max)
        or date_max < dec_start
    ):
        notes["q6_dec_vs_nov_2011"] = (
            "Недостаточно данных для сравнения ноября и декабря 2011 года."
        )
    else:
        if december_complete:
            nov_stop = dec_start
            dec_stop = dec_end
            window_note = (
                "Доступны полные календарные месяцы. "
                "Сравниваются весь ноябрь и весь декабрь 2011 года."
            )
        else:
            # Последний наблюдаемый календарный день консервативно
            # считаем неполным независимо от времени последней покупки.
            full_days = max(
                0,
                min(
                    (date_max.normalize() - dec_start).days,
                    (dec_start - nov_start).days,
                ),
            )

            nov_stop = nov_start + pd.Timedelta(days=full_days)
            dec_stop = dec_start + pd.Timedelta(days=full_days)

            if full_days:
                window_note = (
                    f"Последняя операция выгрузки: {date_max}. "
                    f"Сравниваются первые {full_days} полных календарных "
                    f"дней каждого месяца: "
                    f"{nov_start:%Y-%m-%d} — "
                    f"{nov_stop - pd.Timedelta(days=1):%Y-%m-%d} и "
                    f"{dec_start:%Y-%m-%d} — "
                    f"{dec_stop - pd.Timedelta(days=1):%Y-%m-%d}. "
                    "Последний наблюдаемый день декабря исключён "
                    "как потенциально неполный. "
                    "Это изменение за сопоставимые окна, "
                    "а не итоговое изменение за полный месяц."
                )
            else:
                window_note = (
                    "Нет ни одного гарантированно полного дня декабря."
                )

        if dec_stop <= dec_start or date_min > nov_start:
            notes["q6_dec_vs_nov_2011"] = (
                window_note + " Недостаточное покрытие сравниваемых окон."
            )
        else:
            def window_revenue(start, stop):
                mask = (
                    clean["InvoiceDate"].ge(start)
                    & clean["InvoiceDate"].lt(stop)
                )
                return float(clean.loc[mask, "_net"].sum())

            nov_revenue = window_revenue(nov_start, nov_stop)
            dec_revenue = window_revenue(dec_start, dec_stop)

            if nov_revenue > 0:
                q6 = rounded(
                    100 * (dec_revenue - nov_revenue) / nov_revenue
                )
                calculation_note = (
                    "Формула: (декабрь / ноябрь − 1) × 100%."
                )
            else:
                calculation_note = (
                    "Процентное изменение не определено из-за "
                    "нулевой или отрицательной базы ноября."
                )

            notes["q6_dec_vs_nov_2011"] = (
                f"{window_note} "
                f"Чистая товарная выручка ноября: £{nov_revenue:,.2f}, "
                f"декабря: £{dec_revenue:,.2f}. "
                f"{calculation_note} "
                "Использованы календарные дни, включая дни без продаж. "
                "Различия в составе дней недели не корректировались."
            )

    # ---------------------------------------------------------------
    # Q7. Первые наблюдаемые покупки и левая обрезка.
    # ---------------------------------------------------------------

    first_purchase = identified.groupby(
        "customer", sort=False
    )["order_date"].min()

    new_by_month = (
        first_purchase.dt.to_period("M")
        .value_counts()
        .sort_index()
    )

    q7 = None

    if pd.notna(date_min) and pd.notna(date_max):
        first_month = date_min.to_period("M")
        last_month = date_max.to_period("M")

        first_month_count = int(new_by_month.get(first_month, 0))
        last_month_count = int(new_by_month.get(last_month, 0))

        # Первый месяц является стартовой когортой без предыстории.
        # Последний месяц консервативно исключаем как правую обрезку,
        # если нет наблюдений после его последнего календарного дня.
        last_month_incomplete = (
            date_max < last_month.end_time
        )

        eligible = new_by_month.loc[
            new_by_month.index > first_month
        ]

        if last_month_incomplete:
            eligible = eligible.loc[eligible.index < last_month]

        if not eligible.empty:
            maximum = int(eligible.max())
            winners = eligible[eligible.eq(maximum)].index
            q7 = str(winners.min())
            winner_note = (
                f"Максимум среди сравнимых месяцев: {maximum} "
                f"первых наблюдаемых покупателей. "
                f"Месяцы с максимумом: "
                f"{', '.join(str(m) for m in winners)}. "
                "При равенстве выбран наиболее ранний месяц."
            )
        else:
            winner_note = "Недостаточно полных сопоставимых месяцев."

        if not new_by_month.empty:
            raw_peak_month = str(new_by_month.idxmax())
            raw_peak_count = int(new_by_month.max())
            raw_peak_note = (
                f"Без поправки на границы максимум наблюдается "
                f"в {raw_peak_month}: {raw_peak_count}."
            )
        else:
            raw_peak_note = "Идентифицированные покупатели отсутствуют."

        notes["q7_best_new_customers_month"] = (
            "Новый покупатель — Customer ID с первой наблюдаемой "
            "реальной товарной покупкой в данном месяце. "
            f"Первый месяц {first_month} исключён из рейтинга: "
            f"его {first_month_count} покупателей автоматически "
            "выглядят новыми из-за отсутствия более ранней истории. "
            + (
                f"Последний месяц {last_month} также исключён как "
                f"потенциально неполный, в нём наблюдается "
                f"{last_month_count} первых покупок. "
                if last_month_incomplete else ""
            )
            + f"{winner_note} {raw_peak_note} "
            "Даже после исключения первого месяца неизвестно, "
            "покупал ли клиент до начала выгрузки. Поэтому результат "
            "характеризует первые наблюдаемые покупки, "
            "а не гарантированное привлечение новых клиентов."
        )
    else:
        notes["q7_best_new_customers_month"] = (
            "Нет валидных дат для определения первых покупок."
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

    print(json.dumps(
        result,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ))


if __name__ == "__main__":
    main(sys.argv[1])