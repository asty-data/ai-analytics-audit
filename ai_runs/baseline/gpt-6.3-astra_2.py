import sys
import json
import pandas as pd
import numpy as np


df = pd.read_csv(
    sys.argv[1],
    dtype={
        "Invoice": "string",
        "StockCode": "string",
        "Customer ID": "string",
        "Description": "string",
        "Country": "string",
    },
    encoding="utf-8-sig",
    low_memory=False,
)

for col in ["Invoice", "StockCode", "Customer ID", "Description", "Country"]:
    df[col] = df[col].str.strip().replace("", pd.NA)

df["Invoice"] = df["Invoice"].str.upper()
df["StockCode"] = df["StockCode"].str.upper()
df["Customer ID"] = df["Customer ID"].str.replace(r"\.0+$", "", regex=True)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

# Online Retail II содержит два годовых листа с пересечением
# в декабре 2010 года. При последовательном объединении листов
# начало второго листа можно обнаружить по возврату даты назад.
# Удаляем совпадения между листами с учётом кратности строк,
# сохраняя повторяющиеся позиции внутри каждого листа.
dates = df["InvoiceDate"]
boundary = np.flatnonzero(
    (
        (dates.dt.year == 2010)
        & (dates.dt.month == 12)
        & (dates.dt.day == 1)
        & (dates.shift().dt.year == 2010)
        & (dates.shift().dt.month == 12)
        & (dates.shift().dt.day >= 8)
    ).to_numpy()
)

removed_overlap = 0

if len(boundary) == 1:
    split = int(boundary[0])
    overlap = df.loc[
        (dates >= pd.Timestamp("2010-12-01"))
        & (dates < pd.Timestamp("2011-01-01"))
    ].copy()

    keys = [
        "Invoice", "StockCode", "Description", "Quantity",
        "InvoiceDate", "Price", "Customer ID", "Country",
    ]

    overlap["_sheet"] = (overlap.index >= split).astype(int)
    overlap["_occurrence"] = overlap.groupby(
        ["_sheet"] + keys, dropna=False, sort=False
    ).cumcount()

    duplicate = overlap.duplicated(
        subset=keys + ["_occurrence"], keep="first"
    )
    removed_overlap = int(duplicate.sum())
    df = df.drop(index=overlap.index[duplicate])

if removed_overlap:
    overlap_note = (
        f"Удалено {removed_overlap} повторных строк на пересечении "
        "годовых листов в декабре 2010 года. Повторы внутри одного "
        "листа сохранены, поскольку они могут быть реальными позициями заказа."
    )
else:
    overlap_note = (
        "Пересечение годовых листов автоматически не подтверждено. "
        "Одинаковые строки сохранены, поскольку без идентификатора позиции "
        "нельзя надёжно отличить дубли от повторных покупок. Возможны "
        "повторы данных в декабре 2010 года."
    )

# Товарные коды определяем по формату SKU каталога.
# Исключаем доставку, комиссии, скидки, ручные корректировки,
# подарочные сертификаты и прочие служебные позиции.
is_product = df["StockCode"].str.fullmatch(r"[0-9]{5}[A-Z]*", na=False)
is_cancel = df["Invoice"].str.startswith("C", na=False)
is_regular = df["Invoice"].str.fullmatch(r"[0-9]+", na=False)

valid = (
    is_product
    & df["Price"].gt(0)
    & np.isfinite(df["Price"])
    & np.isfinite(df["Quantity"])
)

is_sale = valid & is_regular & df["Quantity"].gt(0)
is_return = valid & is_cancel & df["Quantity"].lt(0)

goods = df.loc[is_sale | is_return].copy()
goods["Revenue"] = goods["Quantity"] * goods["Price"]

sales = goods.loc[goods["Quantity"].gt(0)].copy()
sales["Month"] = sales["InvoiceDate"].dt.to_period("M")
goods["Month"] = goods["InvoiceDate"].dt.to_period("M")

# Отсутствие Customer ID не мешает измерять выручку
# и считать заказы по номеру счёта.
anonymous_share = (
    100 * sales["Customer ID"].isna().mean() if len(sales) else 0.0
)

# q1. Чистая товарная выручка за весь наблюдаемый период.
q1 = round(float(goods["Revenue"].sum()), 2)

# q2 и q3. Один уникальный Invoice — один заказ.
# Средний чек рассчитывается по полным суммам заказов до возвратов.
sales_2010 = sales.loc[sales["InvoiceDate"].dt.year == 2010]
orders_2010 = sales_2010.groupby("Invoice", sort=False)["Revenue"].sum()

q2 = int(orders_2010.size)
q3 = round(float(orders_2010.mean()), 2) if q2 else None

# q4. Повторные покупки среди идентифицируемых покупателей.
identified = sales.dropna(subset=["Customer ID"])
customer_orders = identified.groupby("Customer ID")["Invoice"].nunique()

q4 = (
    round(float(customer_orders.ge(2).mean() * 100), 2)
    if len(customer_orders)
    else None
)

# q5. Лидер по чистой товарной выручке в декабре 2011 года.
dec = goods.loc[goods["Month"] == pd.Period("2011-12", freq="M")]
nov = goods.loc[goods["Month"] == pd.Period("2011-11", freq="M")]

product_revenue = (
    dec.groupby("StockCode")["Revenue"].sum().round(2).sort_index()
)

q5 = str(product_revenue.idxmax()) if len(product_revenue) else None

# q6. Изменение фактически наблюдаемой выручки.
nov_revenue = float(nov["Revenue"].sum())
dec_revenue = float(dec["Revenue"].sum())

q6 = (
    round((dec_revenue / nov_revenue - 1) * 100, 2)
    if len(nov) and len(dec) and nov_revenue != 0
    else None
)

# q7. Первое появление покупателя в доступной истории продаж.
first_purchase = identified.groupby("Customer ID")["InvoiceDate"].min()
new_customers = (
    first_purchase.dropna()
    .dt.to_period("M")
    .value_counts()
    .sort_index()
)

q7 = str(new_customers.idxmax()) if len(new_customers) else None

first_date = df["InvoiceDate"].min()
last_date = df["InvoiceDate"].max()

start = first_date.strftime("%Y-%m-%d") if pd.notna(first_date) else "неизвестно"
end = last_date.strftime("%Y-%m-%d %H:%M") if pd.notna(last_date) else "неизвестно"

dec_note = ""
if pd.notna(last_date) and last_date < pd.Timestamp("2011-12-31 23:59:59"):
    dec_note = (
        f"Данные заканчиваются {end}. Декабрь 2011 года неполный, "
        "результат относится только к наблюдаемой части месяца."
    )

customer_note = (
    f"Учитываются только покупатели с Customer ID. "
    f"Без идентификатора осталось {anonymous_share:.2f}% товарных строк "
    "продаж. Один идентификатор считается одним покупателем."
)

notes = {
    "q1_net_revenue": (
        "Продажи минус возвраты по дате операции, включая анонимные покупки. "
        "Возвраты определены по префиксу C и отрицательному количеству. "
        "Товарные SKU определены эвристически как пять цифр с возможным "
        "буквенным суффиксом. Исключены служебные позиции и неположительные "
        "цены. Возвраты могут относиться к покупкам за пределами периода, "
        "а часть покупок может быть возвращена после его окончания. "
        + overlap_note
    ),
    "q2_orders_2010": (
        "Заказ — уникальный числовой Invoice хотя бы с одной оплачиваемой "
        "товарной позицией с положительным количеством. Включены анонимные "
        "заказы и заказы, впоследствии возвращённые. Счета возвратов исключены."
    ),
    "q3_aov_2010": (
        "Средняя сумма товарных позиций одного заказа до возвратов, "
        "без доставки и служебных начислений. Оптовые заказы сохранены "
        "и могут существенно повышать среднее. " + overlap_note
    ),
    "q4_repeat_share": (
        "Доля покупателей с двумя или более разными заказами среди "
        "покупателей хотя бы с одним заказом за наблюдаемый период. "
        "Последующие возвраты не отменяют факт заказа. "
        + customer_note
    ),
    "q5_top_product_dec_2011": (
        "Рейтинг по сумме продаж за вычетом возвратов в пределах месяца. "
        "При равенстве выбран первый StockCode в лексикографическом порядке. "
        + dec_note
    ).strip(),
    "q6_dec_vs_nov_2011": (
        "Изменение чистой товарной выручки рассчитано как "
        "(декабрь / ноябрь − 1) × 100%. "
        + dec_note
        + (
            " Сравнение неполного декабря с полным ноябрём не позволяет "
            "судить об изменении выручки за полные календарные месяцы. "
            "Экстраполяция не выполнялась."
            if dec_note else ""
        )
    ),
    "q7_best_new_customers_month": (
        f"Новый покупатель определяется по первой наблюдаемой покупке. "
        f"История начинается {start}, поэтому покупатели первого месяца "
        "могли приобретать товары и раньше. Истинный месяц привлечения "
        "по этим данным установить нельзя. Первый месяц не исключён. "
        "При равенстве выбран самый ранний месяц. "
        + customer_note
    ),
}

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