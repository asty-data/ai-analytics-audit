"""Паспорт данных: то, что надо посмотреть до любого расчёта. Только факты, без подсказок, что с ними делать.
Запуск: python src/profile.py data/online_retail_ii.csv > out/passport.md"""
import sys
import pandas as pd

d = pd.read_csv(sys.argv[1], dtype={"Invoice": str, "StockCode": str}, parse_dates=["InvoiceDate"])
p = print
p(f"Строк: {len(d)}, накладных: {d.Invoice.nunique()}, покупателей: {d['Customer ID'].nunique()}, период: {d.InvoiceDate.min()} — {d.InvoiceDate.max()}")
dup = d.duplicated()
p(f"Полных повторов строк: {dup.sum()}. По месяцам, топ-3: " + ", ".join(f"{m} — {n}" for m, n in d[dup].InvoiceDate.dt.to_period('M').value_counts().head(3).items()))
days = dup.groupby(d.InvoiceDate.dt.date).mean()
p("Дни, где повторов больше 20% строк (обычно 1–2%): " + ", ".join(f"{k} — {v:.0%}" for k, v in days[days > .2].items()))
p("Пустые значения: " + ", ".join(f"{c} — {n}" for c, n in d.isna().sum().items() if n))
p("Первый символ номера накладной: " + ", ".join(f"«{c}» — {n} строк" for c, n in d.Invoice.str[0].value_counts().items()))
p(f"Количество < 0: {(d.Quantity < 0).sum()} строк; цена = 0: {(d.Price == 0).sum()}; цена < 0: {(d.Price < 0).sum()}")
odd = d[~d.StockCode.str.match(r"^\d{5}")].assign(a=d.Quantity * d.Price).groupby(d.StockCode.str.upper()).agg(d=("Description", lambda s: next(iter(s.dropna()), "")), n=("a", "size"), s=("a", "sum"))
p("Коды товара не из пяти цифр (код, описание, строк, сумма £), 20 самых частых:")
for k, r in odd.sort_values("n", ascending=False).head(20).iterrows():
    p(f"  {k} | {r.d} | {r.n} | {r.s:.0f}")
p("Пять самых крупных строк по модулю суммы (накладная, код, количество, цена, время):")
t = d.assign(a=(d.Quantity * d.Price).abs()).nlargest(5, "a")
for r in t.itertuples():
    p(f"  {r.Invoice} | {r.StockCode} | {r.Quantity} | {r.Price} | {r.InvoiceDate}")
p("Последний день каждого из трёх последних месяцев в данных: " + ", ".join(str(x) for x in d.groupby(d.InvoiceDate.dt.to_period('M')).InvoiceDate.max().tail(3)))
