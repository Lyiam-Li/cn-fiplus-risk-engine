"""从 SQLite 风控数据库加载曲线、ETF 行情、持仓估值与风险结果。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fiplus_risk.data.db import get_connection


def load_yield_curves(db_path: Path) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT trade_date, curve_name, tenor_years, ytm_pct, source
            FROM fact_yield_curve
            ORDER BY trade_date, curve_name, tenor_years
            """,
            conn,
        )


def load_market_prices(db_path: Path) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT trade_date, instrument_id, close, adj_close, unit_nav, acc_nav, daily_return, volume, amount
            FROM fact_market_price
            ORDER BY trade_date, instrument_id
            """,
            conn,
        )


def load_trade_calendar(db_path: Path) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM dim_trade_calendar ORDER BY trade_date",
            conn,
        )


def load_positions(db_path: Path, portfolio_id: str) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT p.*, i.name AS instrument_name, i.asset_class, i.valuation_type, i.tenor_years
            FROM fact_position_daily p
            JOIN dim_instrument i ON p.instrument_id = i.instrument_id
            WHERE p.portfolio_id = ?
            ORDER BY p.trade_date, p.instrument_id
            """,
            conn,
            params=(portfolio_id,),
        )


def load_portfolio_pnl_matrix(db_path: Path, portfolio_id: str) -> pd.DataFrame:
    """返回 index=trade_date, columns=instrument_id 的每日 Clean P&L (元) 宽表。"""
    pos = load_positions(db_path, portfolio_id)
    if pos.empty:
        return pd.DataFrame()
    piv = pos.pivot(index="trade_date", columns="instrument_id", values="daily_pnl").sort_index()
    return piv.fillna(0.0)


def load_risk_metrics(db_path: Path, portfolio_id: str) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT * FROM fact_risk_metrics
            WHERE portfolio_id = ?
            ORDER BY trade_date, model_name, confidence_level
            """,
            conn,
            params=(portfolio_id,),
        )


def load_risk_alerts(db_path: Path, portfolio_id: str) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT * FROM fact_risk_alert
            WHERE portfolio_id = ?
            ORDER BY trade_date, severity, rule_code
            """,
            conn,
            params=(portfolio_id,),
        )
