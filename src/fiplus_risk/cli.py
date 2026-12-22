"""统一 CLI 入口：fetch / check-sql / price / var / backtest / stress / report / demo。"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sqlite3
from pathlib import Path

import pandas as pd

from fiplus_risk.backtest.runner import run_m4_backtest_and_ccp
from fiplus_risk.config import ProjectConfig, load_config
from fiplus_risk.data.db import run_sql_file
from fiplus_risk.data.fetcher import fetch_and_load_all
from fiplus_risk.data.loader import load_risk_alerts, load_risk_metrics
from fiplus_risk.models.runner import run_m3_var_es
from fiplus_risk.pricing.valuation import run_daily_valuation
from fiplus_risk.reporting.html_dashboard import build_offline_html_dashboard
from fiplus_risk.reporting.plots import (
    plot_01_curve_and_spread,
    plot_02_krd_and_reval_error,
    plot_03_var_es_backtest_breaches,
    plot_04_risk_decomposition_euler,
    plot_05_ccp_margin_and_procyclicality,
    plot_06_stress_and_reverse,
)
from fiplus_risk.reporting.report_builder import build_markdown_report
from fiplus_risk.stress.runner import run_m5_stress_tests

logger = logging.getLogger(__name__)


def _cmd_fetch(cfg: ProjectConfig, use_cache: bool) -> None:
    counts = fetch_and_load_all(cfg, use_cache=use_cache)
    print(f"[M1] 数据落库完成: {cfg.db_path}")
    for k, v in counts.items():
        print(f"  - {k}: {v:,} 行")


def _cmd_check_sql(cfg: ProjectConfig) -> None:
    out_dir = cfg.output_dir / "m1_sql_checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in [
        "01_daily_portfolio_pnl.sql",
        "02_curve_shift_and_spread.sql",
        "03_rolling_var_traffic_light.sql",
        "04_limit_breach_alerts.sql",
    ]:
        sql_path = cfg.queries_dir / name
        df = run_sql_file(cfg.db_path, sql_path)
        df.to_csv(out_dir / f"{sql_path.stem}.csv", index=False, encoding="utf-8-sig")
        print(f"[SQL] {name}: 返回 {len(df):,} 行")


def _cmd_report(cfg: ProjectConfig, meta: dict | None = None, copy_docs_assets: bool = False) -> None:
    rep_dir = cfg.output_dir / "m6_report"
    charts_dir = rep_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    curve_sql_df = run_sql_file(cfg.db_path, cfg.queries_dir / "02_curve_shift_and_spread.sql")
    risk_df = load_risk_metrics(cfg.db_path, cfg.portfolio_id)
    alerts_df = load_risk_alerts(cfg.db_path, cfg.portfolio_id)

    pricing_df = pd.read_csv(cfg.output_dir / "m2_pricing" / "bond_pricing_crosscheck.csv")
    krd_df = pd.read_csv(cfg.output_dir / "m2_pricing" / "krd_profile.csv")
    reval_df = pd.read_csv(cfg.output_dir / "m2_pricing" / "reval_error_comparison.csv")

    var_sum_df = pd.read_csv(cfg.output_dir / "m3_var_es" / "var_es_model_summary.csv")
    decomp_norm = pd.read_csv(cfg.output_dir / "m3_var_es" / "decomp_param_normal_99.csv")
    decomp_es = pd.read_csv(cfg.output_dir / "m3_var_es" / "decomp_es_975.csv")

    bt_df = pd.read_csv(cfg.output_dir / "m4_backtest" / "basel_var99_backtest.csv")
    es_df = pd.read_csv(cfg.output_dir / "m4_backtest" / "acerbi_szekely_es975_test.csv")
    ccp_ts = pd.read_csv(cfg.output_dir / "m4_backtest" / "ccp_margin_timeseries.csv")
    ccp_sum = pd.read_csv(cfg.output_dir / "m4_backtest" / "ccp_margin_mpor_summary.csv")

    hist_df = pd.read_csv(cfg.output_dir / "m5_stress" / "historical_scenarios.csv")
    hypo_df = pd.read_csv(cfg.output_dir / "m5_stress" / "hypothetical_scenarios.csv")
    rev_df = pd.read_csv(cfg.output_dir / "m5_stress" / "reverse_stress_tests.csv")

    weights_map = {x.instrument_id: x.weight for x in cfg.portfolio}
    chart_paths = {
        "01_curve": plot_01_curve_and_spread(curve_sql_df, charts_dir / "01_curve_and_credit_spread.png"),
        "02_krd": plot_02_krd_and_reval_error(krd_df, reval_df, charts_dir / "02_krd_and_reval_error.png"),
        "03_var": plot_03_var_es_backtest_breaches(risk_df, charts_dir / "03_var_es_backtest_breaches.png"),
        "04_euler": plot_04_risk_decomposition_euler(decomp_norm, decomp_es, weights_map, charts_dir / "04_risk_decomposition_euler.png"),
        "05_ccp": plot_05_ccp_margin_and_procyclicality(ccp_ts, ccp_sum, charts_dir / "05_ccp_margin_and_procyclicality.png"),
        "06_stress": plot_06_stress_and_reverse(hist_df, hypo_df, rev_df, charts_dir / "06_stress_and_reverse_stress.png"),
    }

    if copy_docs_assets:
        assets_dir = cfg.root_dir / "docs" / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        for p in chart_paths.values():
            shutil.copy2(p, assets_dir / p.name)

    if meta is None:
        meta_path = cfg.output_dir / "m3_var_es" / "m3_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            r_dates = sorted(risk_df["trade_date"].unique().tolist())
            meta = {
                "oos_start": r_dates[0] if r_dates else "",
                "oos_end": r_dates[-1] if r_dates else "",
                "oos_days": len(r_dates),
                "median_copula_df": 0.0,
                "tail_dep_rates_credit_emp_5pct": 0.0,
                "tail_dep_rates_equity_emp_5pct": 0.0,
            }

    md_path = build_markdown_report(
        out_path=rep_dir / "risk_report.md",
        portfolio_name=cfg.portfolio_name,
        meta=meta,
        pricing_df=pricing_df,
        krd_df=krd_df,
        reval_df=reval_df,
        var_summary_df=var_sum_df,
        bt_df=bt_df,
        es_df=es_df,
        ccp_sum_df=ccp_sum,
        hist_df=hist_df,
        hypo_df=hypo_df,
        rev_df=rev_df,
        alerts_df=alerts_df,
    )

    port_krd = float(krd_df[krd_df["instrument_id"] == "PORTFOLIO_TOTAL"]["eff_duration"].iloc[0])
    tot_dv01 = float(pricing_df["dv01_rmb"].sum())
    garch_bt = bt_df[bt_df["model_name"] == "GARCH_EVT"].iloc[0]
    wmp_row = hist_df[hist_df["scenario_name"] == "2022_11_WMP_Redemption"]
    wmp_loss = f"{float(wmp_row['total_pnl_rmb'].iloc[0])/1e4:+.1f} 万" if not wmp_row.empty else "N/A"
    ccp2 = ccp_sum[ccp_sum["mpor_days"] == 2].iloc[0] if (ccp_sum["mpor_days"] == 2).any() else ccp_sum.iloc[0]

    kpis = [
        ("组合有效久期 / DV01", f"{port_krd:.2f} 年", f"DV01 {tot_dv01:,.0f} 元/bp（1亿元净值）"),
        ("GARCH-EVT 99% 穿透", f"{int(garch_bt['breaches'])} 次 ({garch_bt['obs_rate']*100:.2f}%)", f"最新250日：{garch_bt['latest_zone']} ({int(garch_bt['latest_250_breaches'])}次)"),
        ("CCP 2日保证金覆盖率", f"{ccp2['apc_coverage_rate']*100:.2f}%", f"APC峰谷比 {ccp2['apc_peak_to_trough']:.2f}x vs HS {ccp2['hs_peak_to_trough']:.2f}x"),
        ("2022.11 理财赎回潮", wmp_loss, "全重定价（含AAA信用利差走阔）"),
        ("样本外风控交易日", f"{meta.get('oos_days', 0):,} 天", f"{meta.get('oos_start','')} → {meta.get('oos_end','')}"),
    ]

    alerts_sum = (
        alerts_df.groupby(["rule_code", "severity"], as_index=False).size().rename(columns={"size": "alert_days"})
        if not alerts_df.empty
        else pd.DataFrame()
    )
    html_path = build_offline_html_dashboard(
        out_path=rep_dir / "dashboard.html",
        title="cn-fiplus-risk-engine｜固收+ 组合市场风险计量与压力测试看板",
        subtitle=f"{cfg.portfolio_name} | 样本外区间：{meta.get('oos_start','')} 至 {meta.get('oos_end','')}",
        kpis=kpis,
        chart_paths=chart_paths,
        tables={
            "var_summary": var_sum_df,
            "alerts_summary": alerts_sum,
            "pricing": pricing_df,
            "krd": krd_df,
            "reval": reval_df,
            "basel_bt": bt_df,
            "es_test": es_df,
            "ccp_summary": ccp_sum,
            "hist_stress": hist_df,
            "hypo_stress": hypo_df,
            "reverse_stress": rev_df,
        },
    )
    print(f"[M6] 报告与离线看板已生成:\n  - {md_path}\n  - {html_path}")


def _cmd_build_sample_db(cfg: ProjectConfig) -> None:
    """将真实市场底座数据压缩导出至 data/sample/risk_sample.db 供零联网离线复现。

    删除可重新计算的衍生事实表，仅保留基础维度与真实市场曲线/行情表以大幅压缩仓库体积。
    """
    sample_path = cfg.root_dir / "data" / "sample" / "risk_sample.db"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    if sample_path.exists():
        sample_path.unlink()
    shutil.copy2(cfg.db_path, sample_path)
    conn = sqlite3.connect(str(sample_path))
    for tbl in ("fact_risk_alert", "fact_risk_metrics", "fact_position_daily"):
        conn.execute(f"DELETE FROM {tbl};")
    conn.commit()
    conn.execute("VACUUM;")
    conn.close()
    print(f"[M6] 离线样本库构建完成: {sample_path} ({sample_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="固收+ 组合市场风险计量与极端情景压力测试引擎")
    parser.add_argument(
        "command",
        choices=["fetch", "check-sql", "price", "var", "backtest", "stress", "report", "demo", "build-sample"],
        help="执行阶段",
    )
    parser.add_argument("--config", required=True, help="YAML 配置文件路径")
    parser.add_argument("--use-cache", action="store_true", help="优先复用本地 CSV 缓存")
    parser.add_argument("--copy-assets", action="store_true", help="同步 6 张图表到 docs/assets/")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.command == "fetch":
        _cmd_fetch(cfg, use_cache=args.use_cache)
    elif args.command == "check-sql":
        _cmd_check_sql(cfg)
    elif args.command == "price":
        pos_df, pricing_df, krd_df, _ = run_daily_valuation(cfg, save_outputs=True)
        print(f"[M2] 日度估值完成: fact_position_daily {len(pos_df):,} 行, 债券校验 {len(pricing_df)} 只, KRD 行 {len(krd_df)}")
    elif args.command == "var":
        risk_df, var_sum, meta = run_m3_var_es(cfg, save_outputs=True)
        print(f"[M3] 多方法 VaR/ES 计量完成: fact_risk_metrics {len(risk_df):,} 行, 汇总 {len(var_sum)} 条, meta={meta}")
    elif args.command == "backtest":
        bt_df, es_df, _, _, ccp_sum, alerts_df = run_m4_backtest_and_ccp(cfg, save_outputs=True)
        print(f"[M4] 事后检验与 CCP 保证金完成: 检验 {len(bt_df)} 模型, ES 检验 {len(es_df)} 模型, 预警 {len(alerts_df)} 条")
    elif args.command == "stress":
        hist_df, hypo_df, rev_df = run_m5_stress_tests(cfg, save_outputs=True)
        print(f"[M5] 压力测试完成: 历史 {len(hist_df)} 情景, 假设 {len(hypo_df)} 情景, 反向压测 {len(rev_df)} 阈值")
    elif args.command == "report":
        _cmd_report(cfg, copy_docs_assets=args.copy_assets)
    elif args.command == "build-sample":
        _cmd_build_sample_db(cfg)
    elif args.command == "demo":
        # 全链路离线运行（不联网，直接基于 SQLite 样本库执行 M2 -> M3 -> M4 -> M5 -> SQL核验 -> M6 报表）
        run_daily_valuation(cfg, save_outputs=True)
        _, _, meta = run_m3_var_es(cfg, save_outputs=True)
        run_m4_backtest_and_ccp(cfg, save_outputs=True)
        run_m5_stress_tests(cfg, save_outputs=True)
        _cmd_check_sql(cfg)
        _cmd_report(cfg, meta=meta, copy_docs_assets=args.copy_assets)


if __name__ == "__main__":
    main()
