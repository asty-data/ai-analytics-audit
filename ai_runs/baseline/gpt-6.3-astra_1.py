import sys
import json

import numpy as np
import pandas as pd


df = pd.read_csv(
    sys.argv[1],
    dtype={
        "Invoice": "string",
        "StockCode": "string",
        "Description": "string",
        "Customer ID": "string",
        "Country": "string",
    },
    low_memory=False,
    encoding="utf-8-sig",
)

df["Invoice"] = df["Invoice"].str.strip().str.upper()
df["StockCode"] = df["StockCode"].str.strip().str.upper()
df["Customer ID"] = (
    df["Customer ID"]
    .str.strip()
    .str.replace(r"\.0+$", "", regex=True)
    .replace("", pd.NA)
)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

# Полностью совпадающие строки считаем техническими дубликатами.
duplicates = int(df.duplicated().sum())
df = df.drop_duplicates().copy()

# Исключаем служебные операции, доставку, комиссии, скидки,
# подарочные сертификаты и бухгалтерские корректировки.
service_codes = {
    "POST", "DOT", "D", "M", "C2", "BANK CHARGES",
    "AMAZONFEE", "CRUK", "B", "S", "ADJUST", "ADJUST2",
    "PADS", "TEST001", "TEST002",
}

is_service = (
    df["StockCode"].isin(service_codes)
    | df["StockCode"].str.startswith("GIFT_", na=False)
)

is_cancellation = df["Invoice"].str.startswith("C", na=False)

valid = (
    df["Invoice"].notna()
    & df["Invoice"].ne("")
    & df["StockCode"].notna()
    & df["StockCode"].ne("")
    & ~is_service
    & np.isfinite(df["Price"])
    & np.isfinite(df["Quantity"])
    & df["Price"].gt(0)
)

# Продажа — положительное количество в обычном счёте.
# Возврат — отрицательное количество в кредитном счёте C.
# Отрицательные складские корректировки без C исключаем.
is_sale = valid & ~is_cancellation & df["Quantity"].gt(0)
is_return = valid & is_cancellation & df["Quantity"].lt(0)

goods = df.loc[is_sale | is_return].copy()
goods["Revenue"] = goods["Quantity"] * goods["Price"]
goods["Month"] = goods["InvoiceDate"].dt.to_period("M")

sales = goods.loc[goods["Quantity"].gt(0)].copy()
known_sales = sales.dropna(subset=["Customer ID"])

notes = {}

# q1. Чистая товарная выручка за весь наблюдаемый период.
q1 = round(float(goods["Revenue"].sum()), 2)

notes["q1_net_revenue"] = (
    "Сумма Quantity × Price по товарным продажам и возвратам, "
    "включая операции без Customer ID. Возвратом считается отрицательное "
    "количество в счёте с префиксом C. Служебные коды, доставка, комиссии, "
    "отдельные скидки, сертификаты и неположительные цены исключены. "
    f"Удалено полностью совпадающих строк: {duplicates}. "
    "Без идентификатора позиции нельзя гарантировать, что все такие "
    "совпадения являются техническими дубликатами. "
    "Возвраты учитываются по дате оформления, без сопоставления "
    "с исходной продажей."
)

# q2–q3. Один уникальный счёт продажи — один заказ.
sales_2010 = sales.loc[
    sales["InvoiceDate"].ge(pd.Timestamp("2010-01-01"))
    & sales["InvoiceDate"].lt(pd.Timestamp("2011-01-01"))
]

orders_2010 = sales_2010.groupby("Invoice", sort=False)["Revenue"].sum()

q2 = int(orders_2010.size)
q3 = round(float(orders_2010.mean()), 2) if q2 else None

notes["q2_orders_2010"] = (
    "Заказом считается уникальный Invoice хотя бы с одной товарной "
    "продажей. Включены заказы без Customer ID. Счета возвратов "
    "не считаются заказами. Впоследствии возвращённые покупки учитываются."
)

notes["q3_aov_2010"] = (
    "Среднее арифметическое товарных сумм заказов до возвратов. "
    "Включены анонимные и оптовые заказы. Крупные оптовые покупки "
    "могут существенно повышать средний чек."
)

# q4. Повторные покупки среди идентифицируемых покупателей.
customer_orders = known_sales.groupby("Customer ID")["Invoice"].nunique()

q4 = (
    round(float(customer_orders.ge(2).mean() * 100), 2)
    if not customer_orders.empty
    else None
)

anonymous_share = (
    float(sales["Customer ID"].isna().mean() * 100)
    if not sales.empty
    else 0.0
)

notes["q4_repeat_share"] = (
    "Доля среди покупателей с известным Customer ID, совершивших "
    "хотя бы один заказ. Повторная покупка означает минимум два "
    "разных Invoice за наблюдаемый период. "
    f"Без Customer ID осталось {anonymous_share:.2f}% строк продаж. "
    "Для анонимных покупателей повторные покупки определить невозможно."
)

# q5. Лидер по чистой товарной выручке в декабре 2011 года.
dec = goods.loc[goods["Month"].eq(pd.Period("2011-12", freq="M"))]
nov = goods.loc[goods["Month"].eq(pd.Period("2011-11", freq="M"))]

product_revenue = dec.groupby("StockCode")["Revenue"].sum().round(2)

if product_revenue.empty:
    q5 = None
    top_codes = []
else:
    top_codes = sorted(
        product_revenue.index[
            product_revenue.eq(product_revenue.max())
        ].tolist()
    )
    q5 = str(top_codes[0])

# Проверяем полноту декабря по последней дате исходного файла.
last_date = df["InvoiceDate"].max()
first_date = df["InvoiceDate"].min()

if pd.isna(last_date):
    december_note = "Не удалось определить границы наблюдаемого периода."
elif last_date.normalize() < pd.Timestamp("2011-12-01"):
    december_note = "В файле отсутствуют наблюдения за декабрь 2011 года."
elif last_date.normalize() < pd.Timestamp("2011-12-31"):
    december_note = (
        f"Данные заканчиваются {last_date:%Y-%m-%d}. "
        "Декабрь 2011 года представлен не полностью."
    )
else:
    december_note = (
        "Расчёт выполнен по имеющимся наблюдениям за декабрь 2011 года."
    )

notes["q5_top_product_dec_2011"] = (
    "Лидер по сумме Quantity × Price с учётом возвратов, "
    "сгруппированной по StockCode. " + december_note
)

if len(top_codes) > 1:
    notes["q5_top_product_dec_2011"] += (
        " При равенстве выручки выбран первый код в лексикографическом "
        f"порядке. Все лидеры: {', '.join(top_codes)}."
    )

# q6. Изменение чистой выручки по фактически доступным данным.
nov_revenue = float(nov["Revenue"].sum())
dec_revenue = float(dec["Revenue"].sum())

q6 = (
    round((dec_revenue / nov_revenue - 1) * 100, 2)
    if not nov.empty and not dec.empty and nov_revenue != 0
    else None
)

notes["q6_dec_vs_nov_2011"] = (
    "Изменение чистой товарной выручки рассчитано по формуле "
    "(выручка декабря / выручка ноября − 1) × 100%. "
    + december_note
)

if pd.notna(last_date) and last_date.normalize() < pd.Timestamp("2011-12-31"):
    notes["q6_dec_vs_nov_2011"] += (
        " Сравнение неполного декабря с полным ноябрём не позволяет "
        "судить об изменении выручки за полные календарные месяцы. "
        "Экстраполяция не выполнялась."
    )

if q6 is None:
    notes["q6_dec_vs_nov_2011"] += (
        " Процент не определён из-за отсутствия данных за один "
        "из месяцев или нулевой выручки ноября."
    )

# q7. Месяц первой наблюдаемой покупки каждого покупателя.
first_purchase = (
    known_sales.dropna(subset=["InvoiceDate"])
    .groupby("Customer ID")["InvoiceDate"]
    .min()
)

new_customers = (
    first_purchase.dt.to_period("M")
    .value_counts()
    .sort_index()
)

q7 = str(new_customers.idxmax()) if not new_customers.empty else None

notes["q7_best_new_customers_month"] = (
    "Новым считается покупатель с известным Customer ID в месяце "
    "его первой наблюдаемой покупки. История до начала файла неизвестна, "
    "поэтому ранее существовавшие покупатели могут считаться новыми. "
    "Первый месяц наблюдений особенно подвержен этому смещению. "
    "При равенстве выбран наиболее ранний месяц."
)

if pd.notna(first_date):
    notes["q7_best_new_customers_month"] += (
        f" Начало наблюдений: {first_date:%Y-%m-%d}."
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