"""自动化 Markdown 风控综合报告生成器。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _df_md(df: pd.DataFrame, floatfmt: str = ".2f") -> str:
    if df is None or df.empty:
        return "_（无数据）_"
    return df.to_markdown(index=False, floatfmt=floatfmt)


def build_markdown_report(
    out_path: Path,
    portfolio_name: str,
    meta: dict,
    pricing_df: pd.DataFrame,
    krd_df: pd.DataFrame,
    reval_df: pd.DataFrame,
    var_summary_df: pd.DataFrame,
    bt_df: pd.DataFrame,
    es_df: pd.DataFrame,
    ccp_sum_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    hypo_df: pd.DataFrame,
    rev_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
) -> Path:
    lines: list[str] = []
    lines.append(f"# 固收+ 组合市场风险计量与压力测试报告 — {portfolio_name}")
    lines.append("")
    lines.append(f"- **样本外检验区间**：`{meta.get('oos_start', '')}` 至 `{meta.get('oos_end', '')}`（共 `{meta.get('oos_days', 0)}` 个交易日）")
    lines.append(f"- **组合本金**：1.00 亿元人民币（60% 关键期限国债现券 + 20% 3Y AAA 信用债 + 20% A股/红利权益 ETF）")
    lines.append(f"- **Student-t Copula 中位自由度**：`{meta.get('median_copula_df', 0):.1f}`；国债10Y-信用3Y 5% 经验下尾相依：`{meta.get('tail_dep_rates_credit_emp_5pct', 0):.3f}`；国债10Y-沪深300 5% 经验下尾相依：`{meta.get('tail_dep_rates_equity_emp_5pct', 0):.3f}`")
    lines.append("")

    lines.append("## 一、M2 债券双轨定价校验与 KRD 久期分布")
    p_show = pricing_df[["instrument_id", "tenor_years", "coupon_pct", "price_analytical", "price_quantlib", "ql_ana_rel_diff", "mod_duration", "dv01_rmb", "cs01_rmb", "convexity"]].copy()
    p_show["ql_ana_rel_diff"] = p_show["ql_ana_rel_diff"].map(lambda x: f"{x:.2e}")
    lines.append(_df_md(p_show, floatfmt=".4f"))
    lines.append("")
    lines.append("### 关键利率久期（KRD）守恒表")
    lines.append(_df_md(krd_df, floatfmt=".4f"))
    lines.append("")
    lines.append("### 一阶 Delta vs 二阶 Delta-Gamma vs 全重定价误差")
    lines.append(_df_md(reval_df, floatfmt=".2f"))
    lines.append("")

    lines.append("## 二、M3 多方法 VaR / ES 模型表现汇总")
    v99 = var_summary_df[var_summary_df["confidence_level"].isin([0.95, 0.975, 0.99])].copy()
    v99["mean_var_wan"] = v99["mean_var_rmb"] / 1e4
    v99["mean_es_wan"] = v99["mean_es_rmb"] / 1e4
    v99["obs_pct"] = v99["obs_breach_rate"] * 100.0
    v99["exp_pct"] = v99["exp_breach_rate"] * 100.0
    lines.append(_df_md(v99[["model_name", "confidence_level", "n_obs", "breaches", "obs_pct", "exp_pct", "mean_var_wan", "mean_es_wan"]], floatfmt=".3f"))
    lines.append("")

    lines.append("## 三、M4 巴塞尔事后检验与 Acerbi-Szekely ES 检验")
    b_show = bt_df[["model_name", "breaches", "obs_rate", "lr_pof", "p_value_pof", "lr_ind", "p_value_ind", "lr_cc", "p_value_cc", "latest_250_breaches", "latest_zone", "latest_multiplier_k"]].copy()
    lines.append(_df_md(b_show, floatfmt=".4f"))
    lines.append("")
    lines.append("### 97.5% ES Acerbi-Szekely 检验")
    lines.append(_df_md(es_df[["model_name", "n_obs", "n_breaches", "z1_stat", "z2_stat", "p_value_z2_lower", "pass_5pct_es"]], floatfmt=".4f"))
    lines.append("")

    lines.append("## 四、M4 模拟 CCP（上清所/中金所）动态保证金对比")
    lines.append(_df_md(ccp_sum_df, floatfmt=".4f"))
    lines.append("")

    lines.append("## 五、M5 极端情景压力测试与反向压力测试")
    h_show = hist_df[["label", "start_date", "end_date", "d_cgb_10y_bps", "d_aaa_spread_3y_bps", "eq_510300_ret_pct", "rates_pnl_rmb", "credit_pnl_rmb", "equity_pnl_rmb", "total_pnl_rmb", "total_pnl_pct"]].copy()
    for c in ["rates_pnl_rmb", "credit_pnl_rmb", "equity_pnl_rmb", "total_pnl_rmb"]:
        h_show[c] = h_show[c] / 1e4
    h_show["total_pnl_pct"] = h_show["total_pnl_pct"] * 100.0
    lines.append("### 真实历史极端情景（金额单位：万元）")
    lines.append(_df_md(h_show, floatfmt=".2f"))
    lines.append("")

    hy_show = hypo_df[["label", "d_1y_bps", "d_10y_bps", "credit_spread_shock_bps", "equity_shock_pct", "total_full_reval_rmb", "total_delta_approx_rmb", "convexity_diff_rmb"]].copy()
    for c in ["total_full_reval_rmb", "total_delta_approx_rmb", "convexity_diff_rmb"]:
        hy_show[c] = hy_show[c] / 1e4
    lines.append("### 假设利率曲线形变与联合冲击（金额单位：万元）")
    lines.append(_df_md(hy_show, floatfmt=".2f"))
    lines.append("")

    r_show = rev_df[["target_loss_pct", "single_rate_shock_bps", "single_equity_shock_pct", "joint_rate_shock_bps", "joint_spread_shock_bps", "joint_equity_shock_pct", "joint_err_bps_nav", "joint_mahalanobis_sigma"]].copy()
    r_show["target_loss_pct"] = r_show["target_loss_pct"] * 100.0
    r_show["single_equity_shock_pct"] = r_show["single_equity_shock_pct"] * 100.0
    r_show["joint_equity_shock_pct"] = r_show["joint_equity_shock_pct"] * 100.0
    lines.append("### 反向压力测试（单因子精确反解 + 联合最可能宏观冲击）")
    lines.append(_df_md(r_show, floatfmt=".2f"))
    lines.append("")

    lines.append("## 六、SQL 限额预警统计")
    if alerts_df.empty:
        lines.append("当前样本期内未触发任何风控预警规则。")
    else:
        cnt = alerts_df.groupby(["rule_code", "severity"], as_index=False).size().rename(columns={"size": "alert_days"})
        lines.append(_df_md(cnt, floatfmt=".0f"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
