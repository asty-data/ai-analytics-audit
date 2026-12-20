"""Автотесты качества данных (Pandera + DuckDB SQL Assertions + сверка SQL↔pandas).
Запуск: pytest -v"""
import json
import re
from pathlib import Path
import duckdb
import pandas as pd
import pandera.pandas as pa
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_sql_blocks(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    blocks = {}
    parts = re.split(r"^--\s*name:\s*(\S+)\s*$", text, flags=re.M)
    for i in range(1, len(parts), 2):
        blocks[parts[i]] = parts[i + 1].strip()
    return blocks


@pytest.fixture(scope="module")
def con():
    c = duckdb.connect()
    c.execute(f"CREATE VIEW raw AS SELECT * FROM read_parquet('{ROOT / 'data/retail.parquet'}')")
    c.execute((ROOT / "sql/01_clean.sql").read_text(encoding="utf-8"))
    return c


def test_sql_dq_assertions(con):
    checks = _load_sql_blocks(ROOT / "sql/03_dq_assertions.sql")
    assert checks["dq_overlap_removed"]
    assert con.execute(checks["dq_overlap_removed"]).fetchone()[0] == 0
    assert con.execute(checks["dq_no_service_in_orders"]).fetchone()[0] == 0
    assert con.execute(checks["dq_positive_orders"]).fetchone()[0] == 0
    # Ловушки в сырых данных должны детектироваться автоматически
    last_days = con.execute(checks["dq_last_month_days"]).fetchone()[0]
    assert last_days == 8, f"Ожидали сигнал неполного месяца (8 торговых дней), получили {last_days}"
    top_cancel = con.execute(checks["dq_top_cancel_outlier"]).fetchone()[0]
    assert top_cancel > 100_000, f"Ожидали крупную отмену > £100k, получили {top_cancel}"


def test_orders_schema_pandera(con):
    df = con.execute("SELECT invoice, order_ts, customer_id, amount FROM orders").df()
    schema = pa.DataFrameSchema(
        {
            "invoice": pa.Column(str, pa.Check.str_matches(r"^[0-9]+$"), unique=True, nullable=False),
            "order_ts": pa.Column("datetime64[us]", nullable=False),
            "customer_id": pa.Column("Int64", nullable=True),
            "amount": pa.Column(float, pa.Check.gt(0), nullable=False),
        }
    )
    validated = schema.validate(df)
    assert len(validated) > 30_000


def test_sql_equals_pandas_reconciliation():
    ref_sql = json.loads((ROOT / "out/reference_sql.json").read_text(encoding="utf-8"))
    ref_pd = json.loads((ROOT / "out/reference_pandas.json").read_text(encoding="utf-8"))
    assert set(ref_sql) == set(ref_pd)
    for k in ref_sql:
        if isinstance(ref_sql[k], (int, float)):
            assert abs(float(ref_sql[k]) - float(ref_pd[k])) <= 0.01, f"{k}: SQL={ref_sql[k]} vs pandas={ref_pd[k]}"
        else:
            assert ref_sql[k] == ref_pd[k], f"{k}: SQL={ref_sql[k]} vs pandas={ref_pd[k]}"


def test_traps_impact_reconciles():
    p = ROOT / "out/traps_impact.json"
    assert p.exists(), "Сначала запустите python src/traps_impact.py"
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["trap_1_sheet_overlap"]["overlap_rows"] == 22523
    assert data["trap_2_giant_cancellation"]["qty"] == 80995
    assert data["trap_3_truncated_month"]["dec_days_covered"] == 8
    assert data["trap_3_truncated_month"]["naive_dec_vs_nov_pct"] < -60
    assert data["trap_3_truncated_month"]["clean_8_full_days_pct"] > 5
    assert data["trap_4_left_censoring"]["naive_top_month"] == "2009-12"
    assert data["trap_4_left_censoring"]["clean_top_month"] == "2010-03"


def test_saved_runs():
    checks = json.loads((ROOT / "out/reference_sql.json").read_text())
    for mode, expected in zip(("baseline","analyst_skill","pipeline"),(28,29,27)):
        records = [json.loads(p.read_text()) for p in (ROOT/"ai_runs"/mode).glob("*.json")]
        assert len(records) == len({(r["model"],r["run"]) for r in records}) == 8
        assert all(r["attempts"] == 1 for r in records)
        assert sum(r["answers"][k] == v for r in records for k,v in checks.items()) == expected
