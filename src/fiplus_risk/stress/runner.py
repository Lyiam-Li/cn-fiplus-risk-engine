"""M5 压力测试与反向压力测试执行封装。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fiplus_risk.config import ProjectConfig
from fiplus_risk.data.loader import load_market_prices, load_yield_curves
from fiplus_risk.pricing.valuation import build_curve_snapshots
from fiplus_risk.stress.reverse_stress import run_reverse_stress_test
from fiplus_risk.stress.scenarios import run_historical_scenarios, run_hypothetical_scenarios


def _build_monthly_factor_changes(snaps: dict, mkt_df: pd.DataFrame) -> pd.DataFrame:
    """构造 20 日（约月度）历史因子变动序列供联合反向压测 Mahalanobis 协方差估计。"""
    dates = sorted(snaps.keys())
    adj_piv = mkt_df.pivot(index="trade_date", columns="instrument_id", values="adj_close").sort_index()
    eq_cols = [c for c in ["510300", "510880"] if c in adj_piv.columns]
    eq_weights = np.array([0.6, 0.4])[: len(eq_cols)]
    eq_weights = eq_weights / np.sum(eq_weights)

    rows = []
    for d in dates:
        s = snaps[d]
        row = {
            "trade_date": d,
            "rate_5y_bp": s.par_yield_at(5.0) * 10000.0,
            "spread_3y_bp": s.credit_spread_3y_dec * 10000.0,
        }
        if eq_cols and d in adj_piv.index:
            pxs = adj_piv.loc[d, eq_cols].to_numpy(dtype=float)
            row["eq_idx"] = float(np.sum(np.log(np.maximum(pxs, 1e-6)) * eq_weights))
        else:
            row["eq_idx"] = np.nan
        rows.append(row)

    df = pd.DataFrame(rows).set_index("trade_date").dropna()
    out = pd.DataFrame(
        {
            "d_rate_bp": df["rate_5y_bp"].diff(20),
            "d_spread_bp": df["spread_3y_bp"].diff(20),
            "eq_ret": np.exp(df["eq_idx"].diff(20)) - 1.0,
        }
    ).dropna()
    return out


def run_m5_stress_tests(cfg: ProjectConfig, save_outputs: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    curves_df = load_yield_curves(cfg.db_path)
    mkt_df = load_market_prices(cfg.db_path)
    snaps = build_curve_snapshots(curves_df, interp_method=str(cfg.pricing.get("curve_interp", "cubic_spline")))

    hist_df = run_historical_scenarios(
        snaps=snaps,
        mkt_df=mkt_df,
        portfolio=cfg.portfolio,
        initial_notional=cfg.initial_notional,
        scenarios=cfg.historical_scenarios,
    )

    latest_date = max(snaps.keys())
    base_curve = snaps[latest_date]
    hypo_df = run_hypothetical_scenarios(
        base_curve=base_curve,
        portfolio=cfg.portfolio,
        initial_notional=cfg.initial_notional,
        scenarios=cfg.hypothetical_scenarios,
    )

    hist_factors = _build_monthly_factor_changes(snaps, mkt_df)
    rev_df = run_reverse_stress_test(
        base_curve=base_curve,
        portfolio=cfg.portfolio,
        initial_notional=cfg.initial_notional,
        targets_pct=cfg.reverse_stress_targets_pct,
        hist_factors=hist_factors,
    )

    if save_outputs:
        out_dir = cfg.output_dir / "m5_stress"
        out_dir.mkdir(parents=True, exist_ok=True)
        hist_df.to_csv(out_dir / "historical_scenarios.csv", index=False, encoding="utf-8-sig")
        hypo_df.to_csv(out_dir / "hypothetical_scenarios.csv", index=False, encoding="utf-8-sig")
        rev_df.to_csv(out_dir / "reverse_stress_tests.csv", index=False, encoding="utf-8-sig")

    return hist_df, hypo_df, rev_df
