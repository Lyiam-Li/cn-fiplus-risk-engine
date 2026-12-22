"""生成 6 张机构级市场风险可视化图表（中文排版优化，DPI=160）。"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 中文字体自动兼容设置
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 统一机构色板
NAVY = "#1B365D"
BLUE = "#2B6CB0"
TEAL = "#0F766E"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(LIGHT_BG)
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")


def plot_01_curve_and_spread(curve_sql_df: pd.DataFrame, out_path: Path) -> Path:
    df = curve_sql_df.copy()
    df["dt"] = pd.to_datetime(df["trade_date"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]})
    _style_ax(ax1)
    _style_ax(ax2)

    ax1.plot(df["dt"], df["cgb_1y"], label="国债 1Y", color=TEAL, lw=1.4)
    ax1.plot(df["dt"], df["cgb_3y"], label="国债 3Y", color=BLUE, lw=1.4)
    ax1.plot(df["dt"], df["cgb_5y"], label="国债 5Y", color=AMBER, lw=1.4)
    ax1.plot(df["dt"], df["cgb_10y"], label="国债 10Y", color=NAVY, lw=1.7)
    ax1.set_ylabel("到期收益率 (%)", fontsize=10)
    ax1.set_title("中债国债关键期限收益率与 AAA 3Y 信用利差演变", fontsize=13, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(loc="upper right", ncol=4, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9)

    ax2.fill_between(df["dt"], df["credit_spread_3y_bps"], 0, color=CRIMSON, alpha=0.14)
    ax2.plot(df["dt"], df["credit_spread_3y_bps"], label="AAA 3Y 信用利差 (bp)", color=CRIMSON, lw=1.4)
    ax2.plot(df["dt"], df["spread_ma20_bps"], label="20日均值 (bp)", color=SLATE, lw=1.1, ls="--")
    # 高亮 2022.11 理财赎回潮
    wmp_s, wmp_e = pd.Timestamp("2022-11-01"), pd.Timestamp("2022-12-20")
    ax2.axvspan(wmp_s, wmp_e, color=AMBER, alpha=0.22, label="2022.11 理财赎回潮")
    ax1.axvspan(wmp_s, wmp_e, color=AMBER, alpha=0.16)

    ax2.set_ylabel("信用利差 (bp)", fontsize=10)
    ax2.set_xlabel("交易日期", fontsize=10)
    ax2.legend(loc="upper right", ncol=3, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_02_krd_and_reval_error(krd_df: pd.DataFrame, reval_df: pd.DataFrame, out_path: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    _style_ax(ax1)
    _style_ax(ax2)

    port_row = krd_df[krd_df["instrument_id"] == "PORTFOLIO_TOTAL"].iloc[0]
    nodes = [c for c in krd_df.columns if c.startswith("krd_") and c.endswith("y")]
    labels = [c.replace("krd_", "").replace("y", "Y") for c in nodes]
    vals = [float(port_row[c]) for c in nodes]

    bars = ax1.bar(labels, vals, color=[TEAL, BLUE, AMBER, NAVY][: len(labels)], width=0.58, edgecolor="white")
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.set_title(
        f"组合关键利率久期（KRD）分布\nΣKRD={port_row['krd_sum']:.3f} vs 有效久期={port_row['eff_duration']:.3f}",
        fontsize=11.5, fontweight="bold", color=NAVY, pad=10,
    )
    ax1.set_ylabel("久期贡献（年，相对 1 亿元净值）", fontsize=10)
    ax1.set_xlabel("关键期限节点", fontsize=10)

    r = reval_df.sort_values("shock_bps")
    ax2.plot(r["shock_bps"], r["delta_error_bps_nav"], marker="o", lw=1.8, color=CRIMSON, label="一阶 Delta 近似误差")
    ax2.plot(r["shock_bps"], r["delta_gamma_error_bps_nav"], marker="s", lw=1.8, color=TEAL, label="二阶 Delta-Gamma 近似误差")
    ax2.axhline(0, color=SLATE, lw=0.9, ls="--")
    ax2.set_title("平行利率冲击下泰勒近似 vs 全重定价误差", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax2.set_xlabel("平行利率冲击 (bp)", fontsize=10)
    ax2.set_ylabel("相对全重定价误差 (bp of NAV)", fontsize=10)
    ax2.legend(loc="best", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_03_var_es_backtest_breaches(risk_df: pd.DataFrame, out_path: Path) -> Path:
    r99 = risk_df[(risk_df["horizon_days"] == 1) & (np.abs(risk_df["confidence_level"] - 0.99) < 1e-6)].copy()
    r99["dt"] = pd.to_datetime(r99["trade_date"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.55, 1.0]})
    _style_ax(ax1)
    _style_ax(ax2)

    g = r99[r99["model_name"] == "GARCH_EVT"].sort_values("dt")
    h = r99[r99["model_name"] == "HS_250"].sort_values("dt")
    t = r99[r99["model_name"] == "MC_t_Copula"].sort_values("dt")

    # 绘制实际每日 Clean P&L（万元）与 -VaR/-ES 防线
    ax1.bar(g["dt"], g["actual_pnl"] / 1e4, width=2.0, color="#94A3B8", alpha=0.55, label="实际 Clean P&L (万元)")
    ax1.plot(h["dt"], -h["var_amount"] / 1e4, color=BLUE, lw=1.2, alpha=0.85, label="HS_250 99% VaR")
    ax1.plot(t["dt"], -t["var_amount"] / 1e4, color=AMBER, lw=1.2, alpha=0.85, label="t-Copula MC 99% VaR")
    ax1.plot(g["dt"], -g["var_amount"] / 1e4, color=CRIMSON, lw=1.5, label="GARCH-EVT 99% VaR")
    ax1.plot(g["dt"], -g["es_amount"] / 1e4, color=NAVY, lw=1.1, ls="--", label="GARCH-EVT 99% ES")

    breach_pts = g[g["is_breach"] == 1]
    if not breach_pts.empty:
        ax1.scatter(breach_pts["dt"], breach_pts["actual_pnl"] / 1e4, color=CRIMSON, s=26, zorder=5, label=f"GARCH-EVT 穿透 ({len(breach_pts)}次)")

    ax1.set_ylabel("损益 / 风险边界 (万元)", fontsize=10)
    ax1.set_title("1 亿元固收+ 组合日度 Clean P&L、99% VaR/ES 边界与巴塞尔穿透监控", fontsize=12.5, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(loc="lower left", ncol=3, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    # 下图：滚动 250 日穿透次数与巴塞尔绿/黄/红区带
    for m_name, color, lbl in [("HS_250", BLUE, "HS_250"), ("Param_Normal", SLATE, "Param_Normal"), ("GARCH_EVT", CRIMSON, "GARCH_EVT")]:
        sub = r99[r99["model_name"] == m_name].sort_values("dt")
        roll_b = sub["is_breach"].rolling(250).sum()
        ax2.plot(sub["dt"], roll_b, lw=1.4, color=color, label=lbl)

    ax2.axhspan(0, 4.5, color="#DCFCE7", alpha=0.55, label="绿区 (0-4)")
    ax2.axhspan(4.5, 9.5, color="#FEF3C7", alpha=0.55, label="黄区 (5-9)")
    ax2.axhline(9.5, color=CRIMSON, ls=":", lw=1.2, label="红区线 (>=10)")
    ax2.set_ylabel("滚动250日穿透次数", fontsize=10)
    ax2.set_xlabel("交易日期", fontsize=10)
    ax2.legend(loc="upper right", ncol=3, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_04_risk_decomposition_euler(
    decomp_norm: pd.DataFrame,
    decomp_es: pd.DataFrame,
    portfolio_weights: dict[str, float],
    out_path: Path,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    _style_ax(ax1)
    _style_ax(ax2)

    m = decomp_norm[["instrument_id", "component_var_rmb", "pct_component_var", "standalone_var_rmb"]].merge(
        decomp_es[["instrument_id", "pct_component_es"]], on="instrument_id", how="left"
    )
    m["weight_pct"] = m["instrument_id"].map(lambda k: portfolio_weights.get(k, 0.0) * 100.0)
    m["var_share_pct"] = m["pct_component_var"] * 100.0
    m["es_share_pct"] = m["pct_component_es"] * 100.0

    x = np.arange(len(m))
    w = 0.26
    ax1.bar(x - w, m["weight_pct"], w, label="名义资金权重 (%)", color=SLATE)
    ax1.bar(x, m["var_share_pct"], w, label="99% VaR 欧拉贡献 (%)", color=BLUE)
    ax1.bar(x + w, m["es_share_pct"], w, label="97.5% ES 尾部贡献 (%)", color=CRIMSON)
    ax1.set_xticks(x)
    ax1.set_xticklabels(m["instrument_id"], rotation=20, ha="right", fontsize=9)
    ax1.set_ylabel("占比 (%)", fontsize=10)
    ax1.set_title("资金权重 vs 欧拉风险贡献反差（权益主导尾部）", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    # 右图：Standalone VaR vs Component VaR（分散化收益可视化）
    ax2.barh(m["instrument_id"], m["standalone_var_rmb"] / 1e4, height=0.38, color="#93C5FD", label="独立 99% VaR (万元)", align="edge")
    ax2.barh(m["instrument_id"], m["component_var_rmb"] / 1e4, height=-0.38, color=NAVY, label="成分 VaR / CVaR (万元)", align="edge")
    tot_standalone = float(m["standalone_var_rmb"].sum() / 1e4)
    tot_cvar = float(m["component_var_rmb"].sum() / 1e4)
    div_ben = tot_standalone - tot_cvar
    ax2.set_xlabel("人民币金额 (万元)", fontsize=10)
    ax2.set_title(
        f"独立 VaR vs 成分 VaR（分散化收益 {div_ben:.1f} 万元）\nΣCVaR = {tot_cvar:.1f}万 vs ΣStandalone = {tot_standalone:.1f}万",
        fontsize=11.0, fontweight="bold", color=NAVY, pad=10,
    )
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_05_ccp_margin_and_procyclicality(ccp_ts: pd.DataFrame, ccp_sum: pd.DataFrame, out_path: Path) -> Path:
    df = ccp_ts.copy()
    df["dt"] = pd.to_datetime(df["trade_date"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.55, 1.0]})
    _style_ax(ax1)
    _style_ax(ax2)

    ax1.fill_between(df["dt"], np.maximum(df["realized_mpor_loss_rmb"], 0) / 1e4, 0, color="#CBD5E1", alpha=0.65, label="实际2日平仓亏损 (万元)")
    ax1.plot(df["dt"], df["im_hs_rmb"] / 1e4, color=CRIMSON, lw=1.35, label="无缓冲 HS 99% IM")
    ax1.plot(df["dt"], df["im_apc_rmb"] / 1e4, color=TEAL, lw=1.6, label="APC缓冲 IM (75%当期+25%压力底)")
    ax1.set_ylabel("初始保证金 / 亏损 (万元)", fontsize=10)
    ax1.set_xlabel("交易日期", fontsize=10)
    ax1.set_title("模拟 CCP 动态初始保证金（MPOR=2日）覆盖与反顺周期平滑", fontsize=11.2, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # 右图：不同 MPOR 下 Peak-to-Trough 顺周期比值对比
    x = np.arange(len(ccp_sum))
    w = 0.34
    ax2.bar(x - w / 2, ccp_sum["hs_peak_to_trough"], w, color=CRIMSON, alpha=0.85, label="无缓冲 HS IM")
    ax2.bar(x + w / 2, ccp_sum["apc_peak_to_trough"], w, color=TEAL, alpha=0.90, label="APC缓冲 IM")
    for i, (vh, va) in enumerate(zip(ccp_sum["hs_peak_to_trough"], ccp_sum["apc_peak_to_trough"])):
        ax2.text(i - w / 2, vh + 0.08, f"{vh:.2f}x", ha="center", va="bottom", fontsize=8.5, color=CRIMSON)
        ax2.text(i + w / 2, va + 0.08, f"{va:.2f}x", ha="center", va="bottom", fontsize=8.5, color=TEAL)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"MPOR={int(d)}日" for d in ccp_sum["mpor_days"]], fontsize=9.5)
    ax2.set_ylim(0, float(ccp_sum["hs_peak_to_trough"].max()) * 1.18)
    ax2.set_ylabel("峰谷比 (Peak-to-Trough，越低越平滑)", fontsize=10)
    ax2.set_title("不同平仓风险期（MPOR）顺周期性对比", fontsize=11.2, fontweight="bold", color=NAVY, pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_06_stress_and_reverse(hist_df: pd.DataFrame, hypo_df: pd.DataFrame, rev_df: pd.DataFrame, out_path: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.4), gridspec_kw={"width_ratios": [1.15, 1.2]})
    _style_ax(ax1)
    _style_ax(ax2)

    # 左图：4 大真实历史极端情景资产分项堆叠损益
    labels_h = hist_df["label"].tolist()
    y_pos = np.arange(len(labels_h))
    r_vals = hist_df["rates_pnl_rmb"].to_numpy() / 1e4
    c_vals = hist_df["credit_pnl_rmb"].to_numpy() / 1e4
    e_vals = hist_df["equity_pnl_rmb"].to_numpy() / 1e4
    tot_vals = hist_df["total_pnl_rmb"].to_numpy() / 1e4

    # 使用正负方向独立堆叠
    pos_left = np.zeros(len(labels_h))
    neg_left = np.zeros(len(labels_h))
    for vals, color, lbl in [(r_vals, BLUE, "利率债"), (c_vals, AMBER, "AAA信用债"), (e_vals, CRIMSON, "权益ETF")]:
        lefts = np.where(vals >= 0, pos_left, neg_left)
        ax1.barh(y_pos, vals, left=lefts, height=0.52, color=color, alpha=0.88, label=lbl)
        pos_left += np.where(vals >= 0, vals, 0.0)
        neg_left += np.where(vals < 0, vals, 0.0)
    ax1.scatter(tot_vals, y_pos, color=NAVY, s=48, zorder=5, marker="D", label="组合总损益")
    for i, tv in enumerate(tot_vals):
        ax1.text(tv + (12 if tv >= 0 else -12), i + 0.30, f"{tv:+.1f}万", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
    ax1.axvline(0, color=SLATE, lw=1.0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_h, fontsize=9.5)
    ax1.set_xlabel("区间损益分解 (万元 / 1亿元本金)", fontsize=10)
    ax1.set_title("四大国内极端历史情景全重定价回放", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.2)

    # 右图：假设情景冲击（全重定价 vs 一阶 Delta）+ 反向压测红线标注
    h_sort = hypo_df.sort_values("total_full_reval_rmb")
    yh = np.arange(len(h_sort))
    full_w = h_sort["total_full_reval_rmb"].to_numpy() / 1e4
    delta_w = h_sort["total_delta_approx_rmb"].to_numpy() / 1e4
    ax2.barh(yh + 0.16, full_w, height=0.32, color=NAVY, label="全重定价 P&L")
    ax2.barh(yh - 0.16, delta_w, height=0.32, color="#93C5FD", label="一阶 Delta 近似")
    for idx_r, row in rev_df.iterrows():
        t_rmb = row["target_loss_rmb"] / 1e4
        ax2.axvline(t_rmb, color=CRIMSON if t_rmb <= -450 else AMBER, ls="--", lw=1.15, label=f"反向压测线 {t_rmb:.0f}万")
    ax2.axvline(0, color=SLATE, lw=0.9)
    ax2.set_yticks(yh)
    ax2.set_yticklabels(h_sort["label"], fontsize=8.8)
    ax2.set_xlabel("冲击损益 (万元 / 1亿元本金)", fontsize=10)
    ax2.set_title("假设曲线形变/联合危机冲击与反向压测阈值", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path
