"""反向压力测试（Reverse Stress Testing）：反解击穿目标亏损阈值的单因子与联合最可能宏观冲击。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

from fiplus_risk.config import InstrumentConfig
from fiplus_risk.pricing.curve import YieldCurveSnapshot
from fiplus_risk.stress.scenarios import evaluate_curve_and_equity_shock


def _full_reval_pct(
    base_curve: YieldCurveSnapshot,
    portfolio: list[InstrumentConfig],
    initial_notional: float,
    parallel_bp: float,
    spread_bp: float,
    equity_pct: float,
) -> float:
    res = evaluate_curve_and_equity_shock(
        base_curve=base_curve,
        portfolio=portfolio,
        initial_notional=initial_notional,
        rate_shocks_bps={1.0: parallel_bp, 3.0: parallel_bp, 5.0: parallel_bp, 10.0: parallel_bp},
        credit_spread_shock_bps=spread_bp,
        equity_shock_pct=equity_pct,
    )
    return float(res["total_full_reval_pct"])


def run_reverse_stress_test(
    base_curve: YieldCurveSnapshot,
    portfolio: list[InstrumentConfig],
    initial_notional: float,
    targets_pct: list[float],
    hist_factors: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """对每个目标亏损阈值（如 -3.0%, -5.0%），反解：
    1. 单因子平行利率冲击（bp）
    2. 单因子权益暴跌幅度（%）
    3. 联合最可能宏观冲击（基于马氏距离最小化的利率+信用利差+权益组合冲击）
    """
    # 若提供历史因子表（列: d_rate_bp, d_spread_bp, eq_ret），估计真实协方差矩阵
    if hist_factors is not None and len(hist_factors) >= 60:
        cov = np.cov(hist_factors[["d_rate_bp", "d_spread_bp", "eq_ret"]].to_numpy(dtype=float), rowvar=False, ddof=1)
        # 确保正定
        cov = cov + np.diag([1e-4, 1e-4, 1e-8])
    else:
        cov = np.diag([25.0 ** 2, 15.0 ** 2, 0.03 ** 2])
    inv_cov = np.linalg.inv(cov)

    rows = []
    for target in targets_pct:
        target_val = float(target)  # 负值，如 -0.03

        # 1. 单因子利率平行上移反解（brentq 精确求根）
        def f_rate(bp: float) -> float:
            return _full_reval_pct(base_curve, portfolio, initial_notional, bp, 0.0, 0.0) - target_val

        rate_star_bp = float(brentq(f_rate, 0.0, 800.0, xtol=1e-4))
        rate_verify_pct = _full_reval_pct(base_curve, portfolio, initial_notional, rate_star_bp, 0.0, 0.0)

        # 2. 单因子权益下跌反解
        def f_eq(r_eq: float) -> float:
            return _full_reval_pct(base_curve, portfolio, initial_notional, 0.0, 0.0, r_eq) - target_val

        eq_star = float(brentq(f_eq, -0.95, 0.0, xtol=1e-6))
        eq_verify_pct = _full_reval_pct(base_curve, portfolio, initial_notional, 0.0, 0.0, eq_star)

        # 3. 联合最可能冲击（最小化 Mahalanobis 距离 delta^T Sigma^{-1} delta）
        # 缩放变量提高优化器数值稳定性
        scales = np.array([100.0, 100.0, 0.10], dtype=float)

        def obj(z: np.ndarray) -> float:
            x = z * scales
            return float(x @ inv_cov @ x)

        def constraint_loss(z: np.ndarray) -> float:
            x = z * scales
            # 要求组合收益 <= target_val（即亏损达到或超过目标阈值）
            return target_val - _full_reval_pct(base_curve, portfolio, initial_notional, float(x[0]), float(x[1]), float(x[2]))

        x0 = np.array([0.4, 0.3, -0.8], dtype=float)
        bounds = [(-1.0, 5.0), (-0.5, 5.0), (-6.0, 1.0)]
        opt = minimize(
            obj,
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            constraints={"type": "ineq", "fun": constraint_loss},
            options={"ftol": 1e-10, "maxiter": 300},
        )
        joint_x = opt.x * scales
        joint_verify_pct = _full_reval_pct(
            base_curve, portfolio, initial_notional, float(joint_x[0]), float(joint_x[1]), float(joint_x[2])
        )
        mahal_dist = float(np.sqrt(max(joint_x @ inv_cov @ joint_x, 0.0)))

        rows.append(
            {
                "target_loss_pct": target_val,
                "target_loss_rmb": target_val * initial_notional,
                "single_rate_shock_bps": rate_star_bp,
                "single_rate_verify_pct": rate_verify_pct,
                "single_rate_err_bps_nav": (rate_verify_pct - target_val) * 10000.0,
                "single_equity_shock_pct": eq_star,
                "single_equity_verify_pct": eq_verify_pct,
                "single_equity_err_bps_nav": (eq_verify_pct - target_val) * 10000.0,
                "joint_rate_shock_bps": float(joint_x[0]),
                "joint_spread_shock_bps": float(joint_x[1]),
                "joint_equity_shock_pct": float(joint_x[2]),
                "joint_verify_pct": joint_verify_pct,
                "joint_err_bps_nav": (joint_verify_pct - target_val) * 10000.0,
                "joint_mahalanobis_sigma": mahal_dist,
                "joint_converged": bool(opt.success),
            }
        )

    return pd.DataFrame(rows)
