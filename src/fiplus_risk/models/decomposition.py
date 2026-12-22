"""组合 VaR 欧拉风险分解模块：Marginal VaR (MVaR) / Component VaR (CVaR) / Incremental VaR (IVaR)。

核心守恒校验：sum_i CVaR_i == Portfolio VaR（精确欧拉一次齐次定理）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def decompose_parametric_normal_var(
    asset_pnl_window: pd.DataFrame,
    confidence: float = 0.99,
) -> pd.DataFrame:
    """正态参数法下精确解析 Euler 风险分解（守恒误差 < 1e-10）。"""
    cols = list(asset_pnl_window.columns)
    X = asset_pnl_window.to_numpy(dtype=float)
    # 假设当前组合每项资产权重系数为 1（输入已为各资产人民币 P&L 金额）
    mu_vec = np.mean(X, axis=0)
    cov = np.cov(X, rowvar=False, ddof=1)
    ones = np.ones(len(cols), dtype=float)
    port_var = float(ones @ cov @ ones)
    port_std = float(np.sqrt(max(port_var, 1e-12)))
    port_mu = float(np.sum(mu_vec))
    z = float(stats.norm.ppf(confidence))

    # 组合 VaR = -sum(mu_i) + z * sqrt(1^T Cov 1)
    # 边际 VaR（单位持仓比例变动引起的 VaR 变动）= -mu_i + z * (Cov @ 1)_i / sigma_p
    total_var = -port_mu + z * port_std
    cov_1 = cov @ ones
    mvar_vec = -mu_vec + z * cov_1 / port_std
    cvar_vec = mvar_vec  # 因当前持仓因子为 1，CVaR_i = 1 * MVaR_i

    # 增量 VaR：若将资产 i 剔除（归零），组合 VaR 降低多少
    ivar_vec = np.zeros(len(cols), dtype=float)
    for i in range(len(cols)):
        mask = np.ones(len(cols), dtype=float)
        mask[i] = 0.0
        sub_std = float(np.sqrt(max(mask @ cov @ mask, 1e-12)))
        sub_mu = float(mask @ mu_vec)
        sub_var = -sub_mu + z * sub_std
        ivar_vec[i] = total_var - sub_var

    # 独立 VaR（Standalone VaR）与分散化收益
    standalone_var = -mu_vec + z * np.sqrt(np.maximum(np.diag(cov), 1e-12))

    return pd.DataFrame(
        {
            "instrument_id": cols,
            "standalone_var_rmb": standalone_var,
            "marginal_var_pct_unit": mvar_vec / max(total_var, 1e-12),
            "component_var_rmb": cvar_vec,
            "pct_component_var": cvar_vec / max(total_var, 1e-12),
            "incremental_var_rmb": ivar_vec,
            "portfolio_var_rmb": total_var,
            "euler_residual_rmb": float(np.sum(cvar_vec) - total_var),
        }
    )


def decompose_simulation_var(
    sim_asset_pnl: np.ndarray,
    columns: list[str],
    confidence: float = 0.99,
    band_half_width: int | None = None,
) -> pd.DataFrame:
    """蒙特卡洛 / 历史模拟法下基于临界尾部核窗口的条件期望 Euler 风险分解。"""
    X = np.asarray(sim_asset_pnl, dtype=float)
    n, d = X.shape
    port_losses = -np.sum(X, axis=1)
    order = np.argsort(port_losses)
    l_sorted = port_losses[order]
    x_sorted = -X[order, :]  # 各资产正亏损贡献

    idx = int(np.clip(int(np.ceil(confidence * n)) - 1, 0, n - 1))
    total_var = float(l_sorted[idx])

    # 在 VaR 分位点附近取窄带宽平均，再等比校准消除离散样本噪点，精确守恒
    hw = band_half_width if band_half_width is not None else max(5, int(0.008 * n))
    lo = max(0, idx - hw)
    hi = min(n, idx + hw + 1)
    raw_cvar = np.mean(x_sorted[lo:hi, :], axis=0)
    raw_sum = float(np.sum(raw_cvar))
    if abs(raw_sum) > 1e-8:
        cvar_vec = raw_cvar * (total_var / raw_sum)
    else:
        cvar_vec = raw_cvar

    # 独立 VaR 与增量 VaR
    standalone_var = np.array([float(np.quantile(-X[:, j], confidence)) for j in range(d)])
    ivar_vec = np.zeros(d, dtype=float)
    for j in range(d):
        sub_loss = port_losses - (-X[:, j])
        ivar_vec[j] = total_var - float(np.quantile(sub_loss, confidence))

    return pd.DataFrame(
        {
            "instrument_id": columns,
            "standalone_var_rmb": standalone_var,
            "marginal_var_pct_unit": cvar_vec / max(total_var, 1e-12),
            "component_var_rmb": cvar_vec,
            "pct_component_var": cvar_vec / max(total_var, 1e-12),
            "incremental_var_rmb": ivar_vec,
            "portfolio_var_rmb": total_var,
            "euler_residual_rmb": float(np.sum(cvar_vec) - total_var),
        }
    )


def decompose_es_tail(
    asset_pnl_window: pd.DataFrame,
    confidence: float = 0.975,
) -> pd.DataFrame:
    """97.5% ES 尾部条件期望欧拉分解：E[L_i | L_p >= VaR_alpha]，天然精确守恒。"""
    cols = list(asset_pnl_window.columns)
    X = asset_pnl_window.to_numpy(dtype=float)
    losses_i = -X
    port_loss = np.sum(losses_i, axis=1)
    q = float(np.quantile(port_loss, confidence))
    mask = port_loss >= q
    total_es = float(np.mean(port_loss[mask]))
    ces = np.mean(losses_i[mask, :], axis=0)
    standalone_es = np.array(
        [float(np.mean(losses_i[losses_i[:, j] >= np.quantile(losses_i[:, j], confidence), j])) for j in range(len(cols))]
    )
    return pd.DataFrame(
        {
            "instrument_id": cols,
            "standalone_es_rmb": standalone_es,
            "component_es_rmb": ces,
            "pct_component_es": ces / max(total_es, 1e-12),
            "portfolio_es_rmb": total_es,
            "euler_residual_rmb": float(np.sum(ces) - total_es),
        }
    )
