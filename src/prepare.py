"""Скачивает Online Retail II (UCI, CC BY 4.0) и готовит два файла:
data/online_retail_ii.csv  — оба листа подряд, как набор обычно и раздают (его получает ИИ);
data/retail.parquet        — то же с номером листа (для эталона)."""
import io, urllib.request, zipfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
D = ROOT / "data"
D.mkdir(exist_ok=True)
src = D / "online_retail_ii.zip"
if not src.exists():
    src.write_bytes(urllib.request.urlopen(URL).read())
book = zipfile.ZipFile(src).read("online_retail_II.xlsx")
sheets = pd.read_excel(io.BytesIO(book), sheet_name=None, engine="calamine", dtype={"Invoice": str, "StockCode": str})
df = pd.concat([s.assign(sheet=i) for i, s in enumerate(sheets.values(), 1)], ignore_index=True)
df.drop(columns="sheet").to_csv(D / "online_retail_ii.csv", index=False)
df.columns = ["invoice", "stock_code", "description", "quantity", "invoice_date", "price", "customer_id", "country", "sheet"]
df["customer_id"] = df["customer_id"].astype("Int64")
df["description"] = df["description"].astype("string")
df.to_parquet(D / "retail.parquet", index=False)
print(len(df), "строк")
