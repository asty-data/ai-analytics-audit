"""Эталон, способ 1: SQL (DuckDB). Запуск: python src/reference_sql.py"""
import json, re
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]


def connect():
    con = duckdb.connect()
    con.execute(f"CREATE VIEW raw AS SELECT * FROM read_parquet('{ROOT}/data/retail.parquet')")
    con.execute((ROOT / "sql/01_clean.sql").read_text())
    return con


def answers(con):
    parts = re.split(r"-- name: (\w+)\n", (ROOT / "sql/02_answers.sql").read_text())[1:]
    return {n: con.execute(q).fetchone()[0] for n, q in zip(parts[::2], parts[1::2])}


if __name__ == "__main__":
    a = answers(connect())
    (ROOT / "out/reference_sql.json").write_text(json.dumps(a, ensure_ascii=False, indent=2))
    print(json.dumps(a, ensure_ascii=False, indent=2))
