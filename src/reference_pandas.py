"""Эталон, способ 2: pandas, независимо от SQL. Работает с тем же CSV, что получает ИИ (номера листа в нём нет).
Повторы листов ищет иначе: в 1–9 декабря 2010 года каждая строка встречается чётное число раз, берём половину.
Запуск: python src/reference_pandas.py"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "data/online_retail_ii.csv", dtype={"Invoice": str, "StockCode": str}, parse_dates=["InvoiceDate"])
cols = list(d.columns)
window = d.InvoiceDate.between("2010-12-01", "2010-12-10", inclusive="left")
w = d[window].copy()
w["k"] = w.groupby(cols, dropna=False).cumcount()
size = w.groupby(cols, dropna=False)["k"].transform("size")
assert (size % 2 == 0).all(), "повтор листов должен быть строка в строку"
d = pd.concat([d[~window], w[w.k < size / 2].drop(columns="k")])

service = {"POST", "DOT", "C2", "C3", "M", "D", "S", "B", "CRUK", "AMAZONFEE", "BANK CHARGES", "ADJUST", "ADJUST2", "TEST001", "TEST002", "GIFT"}
d["amount"] = d.Quantity * d.Price
goods = d[~d.StockCode.str.upper().isin(service)]
sold = goods[goods.Invoice.str.isdigit() & goods.Quantity.gt(0) & goods.Price.gt(0)]
orders = sold.groupby("Invoice").agg(ts=("InvoiceDate", "min"), customer=("Customer ID", "max"), amount=("amount", "sum"))
y10 = orders[orders.ts.dt.year == 2010]
by_customer = orders.dropna(subset="customer").groupby("customer")
first = by_customer.ts.min().dt.to_period("M")
total = lambda a, b: goods.loc[goods.InvoiceDate.between(a, b, inclusive="left"), "amount"].sum()
ans = {
    "q1_net_revenue": round(goods.amount.sum(), 2),
    "q2_orders_2010": len(y10),
    "q3_aov_2010": round(y10.amount.mean(), 2),
    "q4_repeat_share": round(by_customer.size().ge(2).mean() * 100, 2),
    "q5_top_product_dec_2011": goods[goods.InvoiceDate >= "2011-12-01"].groupby("StockCode").amount.sum().idxmax(),
    "q6_dec_vs_nov_2011": round((total("2011-12-01", "2011-12-09") / total("2011-11-01", "2011-11-09") - 1) * 100, 1),
    "q7_best_new_customers_month": str(first[first > first.min()].value_counts().idxmax()),
}
(ROOT / "out/reference_pandas.json").write_text(json.dumps(ans, ensure_ascii=False, indent=2))
sql = json.loads((ROOT / "out/reference_sql.json").read_text())
for k in sql:
    same = sql[k] == ans[k] or (isinstance(ans[k], float) and abs(sql[k] - ans[k]) < 0.011)
    print(("сошлось " if same else "РАЗНИЦА ") + k, sql[k], ans[k])
    assert same
