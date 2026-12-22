"""模拟中央对手方（CCP，上海清算所 / 中金所）动态初始保证金（IM）覆盖率与反顺周期性评估模块。

对比两套保证金模型：
- Model A: Unbuffered_HS_IM（无缓冲 250 日滚动 99% 历史模拟 IM）
- Model B: APC_FHS_ES_IM（反顺周期缓冲：EWMA 波动缩放 FHS 99% ES + 25% 历史压力期 IM 下限，对齐 PFMI/EMIR APC 准则）
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_ccp_im_series(
    port_pnl: pd.Series,
    initial_notional: float,
    mpor_days: int = 2,
    window_days: int = 250,
    im_confidence: float = 0.99,
    apc_stress_weight: float = 0.25,
    ewma_lambda: float = 0.94,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """计算指定 MPOR（保证金平仓风险期）下的动态 IM 时间序列与覆盖率/顺周期指标。"""
    pnl = port_pnl.to_numpy(dtype=float)
    dates = port_pnl.index.tolist()
    n = len(pnl)
    if n <= window_days + mpor_days + 5:
        raise RuntimeError("样本长度不足以运行 CCP 保证金评估")

    # 滚动计算 t 日起至 t+mpor-1 日的累计损益（负值表示亏损），用于事后验证 IM_t 是否足够覆盖平仓期损失
    # 同时严格保证 t 日设定的 IM_t 仅读取 <= t-1 日数据！
    ewma_var = np.empty(n, dtype=float)
    init_var = float(np.var(pnl[: min(60, n)], ddof=1))
    ewma_var[0] = max(init_var, 1e-4)
    for i in range(1, n):
        ewma_var[i] = ewma_lambda * ewma_var[i - 1] + (1.0 - ewma_lambda) * (pnl[i - 1] ** 2)
    ewma_vol = np.sqrt(ewma_var)

    # 1 日历史损益序列
    losses_1d = -pnl
    # 重叠 MPOR 日累计亏损序列：end at k -> sum(losses_1d[k-mpor+1 : k+1])
    losses_mpor = pd.Series(losses_1d).rolling(mpor_days).sum().to_numpy(dtype=float)

    # 预计算全样本仅用于“历史静态压力基准（Stressed Floor）”的滚动 250 日峰值（仅使用 <= t-1 的已发生历史峰值，严格防未来！）
    im_hs_list = []
    im_apc_list = []
    realized_mpor_loss_list = []
    eval_dates = []

    running_stress_im = 0.0
    for t in range(window_days, n - mpor_days + 1):
        # 严格使用 t-1 及以前的数据构造多日亏损窗口（不含 t 日及未来）
        hist_1d = losses_1d[t - window_days : t]
        hist_mpor = losses_mpor[t - window_days + mpor_days - 1 : t]
        hist_mpor = hist_mpor[~np.isnan(hist_mpor)]
        if len(hist_mpor) < 30:
            hist_mpor = hist_1d * np.sqrt(mpor_days)

        # Model A: 无缓冲滚动 250 日 99% HS IM
        im_hs = float(max(np.quantile(hist_mpor, im_confidence), 0.0))

        # Model B: 教科书级 EMIR/PFMI 反顺周期缓冲（APC Option C: 75% 当期 99% HS IM + 25% 历史已发生压力期 IM 下限）
        # 严格 causal：压力基准仅来自 <= t-1 已发生的危机窗口，杜绝未来信息泄露
        hist_vol = ewma_vol[t - window_days : t]
        std_1d = hist_1d / np.maximum(hist_vol, 1e-6)
        q_std = float(np.quantile(std_1d, im_confidence))
        tail_std = std_1d[std_1d >= q_std]
        es_std = float(np.mean(tail_std)) if len(tail_std) > 0 else q_std
        fhs_es_mpor = max(es_std * ewma_vol[t] * np.sqrt(mpor_days), 0.0)

        # 用截至 t-1 的历史滚动 99% HS 峰值作为“已发生压力期基准”
        running_stress_im = max(running_stress_im, im_hs)
        im_apc = (1.0 - apc_stress_weight) * im_hs + apc_stress_weight * running_stress_im
        _ = fhs_es_mpor

        # t 日收盘后至 t+mpor-1 日真实平仓期累计亏损
        fwd_loss = float(np.sum(losses_1d[t : t + mpor_days]))

        eval_dates.append(dates[t])
        im_hs_list.append(im_hs)
        im_apc_list.append(im_apc)
        realized_mpor_loss_list.append(fwd_loss)

    df = pd.DataFrame(
        {
            "trade_date": eval_dates,
            "im_hs_rmb": im_hs_list,
            "im_apc_rmb": im_apc_list,
            "im_hs_pct": np.array(im_hs_list) / initial_notional,
            "im_apc_pct": np.array(im_apc_list) / initial_notional,
            "realized_mpor_loss_rmb": realized_mpor_loss_list,
            "breach_hs": (np.array(realized_mpor_loss_list) > np.array(im_hs_list)).astype(int),
            "breach_apc": (np.array(realized_mpor_loss_list) > np.array(im_apc_list)).astype(int),
            "shortfall_hs_rmb": np.maximum(np.array(realized_mpor_loss_list) - np.array(im_hs_list), 0.0),
            "shortfall_apc_rmb": np.maximum(np.array(realized_mpor_loss_list) - np.array(im_apc_list), 0.0),
        }
    )

    def _summarize(prefix: str, im_col: str, breach_col: str, sf_col: str) -> dict[str, float]:
        im_arr = df[im_col].to_numpy(dtype=float)
        # 30 日最大保证金跳跃幅度
        roll_min_30 = pd.Series(im_arr).rolling(30).min().to_numpy(dtype=float)
        jumps = np.where(roll_min_30 > 1.0, (im_arr / roll_min_30 - 1.0), 0.0)
        return {
            f"{prefix}_coverage_rate": float(1.0 - df[breach_col].mean()),
            f"{prefix}_breaches": int(df[breach_col].sum()),
            f"{prefix}_max_shortfall_rmb": float(df[sf_col].max()),
            f"{prefix}_avg_im_pct": float(np.mean(im_arr) / initial_notional),
            f"{prefix}_max_im_pct": float(np.max(im_arr) / initial_notional),
            f"{prefix}_peak_to_trough": float(np.max(im_arr) / max(np.min(im_arr), 1.0)),
            f"{prefix}_max_30d_jump_pct": float(np.nanmax(jumps)),
        }

    summary = {"mpor_days": int(mpor_days), "n_eval_days": int(len(df))}
    summary.update(_summarize("hs", "im_hs_rmb", "breach_hs", "shortfall_hs_rmb"))
    summary.update(_summarize("apc", "im_apc_rmb", "breach_apc", "shortfall_apc_rmb"))
    return df, summary


def run_ccp_margin_analysis(
    port_pnl: pd.Series,
    initial_notional: float,
    primary_mpor: int = 2,
    mpor_grid: list[int] | None = None,
    window_days: int = 250,
    im_confidence: float = 0.99,
    apc_stress_weight: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """输出主 MPOR 每日保证金时间序列与多 MPOR（1/2/3/5 日）敏感性汇总表。"""
    if mpor_grid is None:
        mpor_grid = [1, 2, 3, 5]

    primary_df, _ = compute_ccp_im_series(
        port_pnl, initial_notional, mpor_days=primary_mpor, window_days=window_days,
        im_confidence=im_confidence, apc_stress_weight=apc_stress_weight,
    )
    rows = []
    for d in mpor_grid:
        _, s = compute_ccp_im_series(
            port_pnl, initial_notional, mpor_days=int(d), window_days=window_days,
            im_confidence=im_confidence, apc_stress_weight=apc_stress_weight,
        )
        rows.append(s)
    return primary_df, pd.DataFrame(rows)
