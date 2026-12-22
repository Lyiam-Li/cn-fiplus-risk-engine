"""M4 事后检验、巴塞尔预警回填与 CCP 动态保证金执行封装。"""

from __future__ import annotations

import pandas as pd

from fiplus_risk.backtest.basel_tests import run_all_backtests
from fiplus_risk.backtest.ccp_margin import run_ccp_margin_analysis
from fiplus_risk.config import ProjectConfig
from fiplus_risk.data.db import get_connection, run_sql_file
from fiplus_risk.data.loader import load_portfolio_pnl_matrix, load_risk_metrics


def populate_risk_alerts_from_sql(cfg: ProjectConfig) -> pd.DataFrame:
    """运行 04_limit_breach_alerts.sql 并将标准预警写入 fact_risk_alert 表。"""
    sql_path = cfg.queries_dir / "04_limit_breach_alerts.sql"
    alerts_df = run_sql_file(cfg.db_path, sql_path)
    with get_connection(cfg.db_path) as conn:
        conn.execute("DELETE FROM fact_risk_alert WHERE portfolio_id = ?", (cfg.portfolio_id,))
        if not alerts_df.empty:
            recs = [
                (
                    str(r.trade_date),
                    str(r.portfolio_id),
                    str(r.rule_code),
                    str(r.severity),
                    None if pd.isna(r.metric_value) else float(r.metric_value),
                    None if pd.isna(r.threshold_value) else float(r.threshold_value),
                    str(r.message),
                )
                for r in alerts_df.itertuples(index=False)
            ]
            conn.executemany(
                """
                INSERT INTO fact_risk_alert
                    (trade_date, portfolio_id, rule_code, severity, metric_value, threshold_value, message)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                recs,
            )
    return alerts_df


def run_m4_backtest_and_ccp(cfg: ProjectConfig, save_outputs: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    risk_df = load_risk_metrics(cfg.db_path, cfg.portfolio_id)
    if risk_df.empty:
        raise RuntimeError("fact_risk_metrics 为空，请先运行 M3 VaR/ES 计量引擎 (fiplus-risk var)")

    bt_df, es_df, tl_df = run_all_backtests(risk_df)

    pnl_mat = load_portfolio_pnl_matrix(cfg.db_path, cfg.portfolio_id)
    port_pnl = pnl_mat.sum(axis=1)
    c_cfg = cfg.ccp_margin
    ccp_ts_df, ccp_sum_df = run_ccp_margin_analysis(
        port_pnl=port_pnl,
        initial_notional=cfg.initial_notional,
        primary_mpor=int(c_cfg.get("mpor_days", 2)),
        mpor_grid=[int(x) for x in c_cfg.get("mpor_sensitivity_days", [1, 2, 3, 5])],
        window_days=int(c_cfg.get("window_days", 250)),
        im_confidence=float(c_cfg.get("im_confidence", 0.99)),
        apc_stress_weight=float(c_cfg.get("apc_stress_weight", 0.25)),
    )

    alerts_df = populate_risk_alerts_from_sql(cfg)

    if save_outputs:
        out_dir = cfg.output_dir / "m4_backtest"
        out_dir.mkdir(parents=True, exist_ok=True)
        bt_df.to_csv(out_dir / "basel_var99_backtest.csv", index=False, encoding="utf-8-sig")
        es_df.to_csv(out_dir / "acerbi_szekely_es975_test.csv", index=False, encoding="utf-8-sig")
        tl_df.to_csv(out_dir / "rolling_250_traffic_light.csv", index=False, encoding="utf-8-sig")
        ccp_ts_df.to_csv(out_dir / "ccp_margin_timeseries.csv", index=False, encoding="utf-8-sig")
        ccp_sum_df.to_csv(out_dir / "ccp_margin_mpor_summary.csv", index=False, encoding="utf-8-sig")
        alerts_df.to_csv(out_dir / "risk_alerts.csv", index=False, encoding="utf-8-sig")

    return bt_df, es_df, tl_df, ccp_ts_df, ccp_sum_df, alerts_df
