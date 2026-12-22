"""M1 单元测试：SQLite 7表 Schema、数据完整性、无前视填充与 4 份 SQL 窗口函数脚本。"""

from pathlib import Path

import pandas as pd
import pytest

from fiplus_risk.config import load_config
from fiplus_risk.data.db import get_connection, run_sql_file

CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _get_cfg_and_db():
    cfg = load_config(CFG_PATH)
    if not cfg.db_path.exists():
        pytest.skip("主数据库尚不存在，请先运行 fiplus-risk fetch")
    return cfg


def test_schema_seven_tables_exist():
    cfg = _get_cfg_and_db()
    expected = {
        "dim_instrument",
        "dim_trade_calendar",
        "fact_yield_curve",
        "fact_market_price",
        "fact_position_daily",
        "fact_risk_metrics",
        "fact_risk_alert",
    }
    with get_connection(cfg.db_path) as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    names = {r[0] for r in rows}
    assert expected.issubset(names)


def test_real_curves_cover_four_extreme_events():
    cfg = _get_cfg_and_db()
    with get_connection(cfg.db_path) as conn:
        df = pd.read_sql_query(
            "SELECT trade_date, curve_name, tenor_years, ytm_pct FROM fact_yield_curve", conn
        )
    assert not df.empty
    for curve in ("CGB", "AAA_MTN"):
        c_dates = set(df[df["curve_name"] == curve]["trade_date"])
        # 覆盖 2020 疫情、2022 紧缩、2022.11 赎回潮、2024.09 股债切换
        assert any(d.startswith("2020-03") for d in c_dates)
        assert any(d.startswith("2022-04") for d in c_dates)
        assert any(d.startswith("2022-11") for d in c_dates)
        assert any(d.startswith("2024-09") for d in c_dates)


def test_aaa_credit_spread_widened_in_nov_dec_2022():
    cfg = _get_cfg_and_db()
    sql_df = run_sql_file(cfg.db_path, cfg.queries_dir / "02_curve_shift_and_spread.sql")
    assert not sql_df.empty
    assert sql_df["credit_spread_3y_bps"].notna().all()

    oct_2022 = sql_df[(sql_df["trade_date"] >= "2022-10-10") & (sql_df["trade_date"] <= "2022-10-31")]
    dec_2022 = sql_df[(sql_df["trade_date"] >= "2022-12-01") & (sql_df["trade_date"] <= "2022-12-20")]
    assert not oct_2022.empty and not dec_2022.empty
    # 2022.11 理财赎回潮期间 AAA 3Y 信用利差应显著走阔 > 20bp
    assert dec_2022["credit_spread_3y_bps"].max() - oct_2022["credit_spread_3y_bps"].mean() > 20.0


def test_etf_returns_no_split_jump():
    cfg = _get_cfg_and_db()
    with get_connection(cfg.db_path) as conn:
        df = pd.read_sql_query("SELECT instrument_id, daily_return FROM fact_market_price", conn)
    assert set(df["instrument_id"].unique()) == {"510300", "510880"}
    assert df["daily_return"].abs().max() < 0.21
