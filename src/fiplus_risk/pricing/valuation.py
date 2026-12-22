"""组合每日恒定剩余期限 Clean P&L 估值引擎（对齐巴塞尔 FRTB 假设损益口径）。"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from fiplus_risk.config import ProjectConfig
from fiplus_risk.data.db import get_connection, upsert_dataframe
from fiplus_risk.data.loader import load_market_prices, load_yield_curves
from fiplus_risk.pricing.bond_pricer import (
    build_portfolio_pricing_diagnostics,
    compute_cs01_for_bond,
    price_bond_analytical,
)
from fiplus_risk.pricing.curve import YieldCurveSnapshot

logger = logging.getLogger(__name__)


def build_curve_snapshots(curves_df: pd.DataFrame, interp_method: str = "cubic_spline") -> dict[str, YieldCurveSnapshot]:
    """将数据库长表 fact_yield_curve 转换为按交易日索引的 YieldCurveSnapshot 字典。"""
    cgb_df = curves_df[curves_df["curve_name"] == "CGB"]
    aaa_df = curves_df[(curves_df["curve_name"] == "AAA_MTN") & (curves_df["tenor_years"] == 3.0)]
    aaa_map = dict(zip(aaa_df["trade_date"], aaa_df["ytm_pct"]))

    snaps: dict[str, YieldCurveSnapshot] = {}
    for trade_date, grp in cgb_df.groupby("trade_date", sort=True):
        if len(grp) < 4:
            continue
        snaps[str(trade_date)] = YieldCurveSnapshot.from_raw(
            trade_date=str(trade_date),
            cgb_tenors=grp["tenor_years"].to_numpy(dtype=float),
            cgb_ytm_pct=grp["ytm_pct"].to_numpy(dtype=float),
            aaa_3y_pct=aaa_map.get(trade_date),
            interp_method=interp_method,
        )
    return snaps


def run_daily_valuation(cfg: ProjectConfig, save_outputs: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """执行全历史日度估值、回填 fact_position_daily，并导出 M2 定价/KRD/近似误差诊断表。"""
    curves_df = load_yield_curves(cfg.db_path)
    mkt_df = load_market_prices(cfg.db_path)
    interp_method = str(cfg.pricing.get("curve_interp", "cubic_spline"))
    snaps = build_curve_snapshots(curves_df, interp_method=interp_method)

    etf_ret_piv = mkt_df.pivot(index="trade_date", columns="instrument_id", values="daily_return").sort_index()
    etf_px_piv = mkt_df.pivot(index="trade_date", columns="instrument_id", values="adj_close").sort_index()

    common_dates = sorted(set(snaps.keys()) & set(etf_ret_piv.index))
    if len(common_dates) < 30:
        raise RuntimeError(f"有效共同交易日过少: {len(common_dates)}")

    positions_rows: list[dict] = []
    # 首日 Clean P&L 为 0，敏感度按当日曲线计算
    for idx, t_date in enumerate(common_dates):
        snap_t = snaps[t_date]
        snap_prev = snaps[common_dates[idx - 1]] if idx > 0 else snap_t

        for inst in cfg.portfolio:
            target_mv = cfg.initial_notional * inst.weight

            if inst.valuation_type in ("bond_reval", "credit_reval"):
                assert inst.tenor_years is not None and inst.coupon_freq is not None
                # 恒定剩余期限滚动：持仓为 t-1 日平价发行基准债，在 t 日曲线下全重定价
                spread_prev = snap_prev.credit_spread_3y_dec if inst.valuation_type == "credit_reval" else 0.0
                spread_curr = snap_t.credit_spread_3y_dec if inst.valuation_type == "credit_reval" else 0.0
                coupon_dec = snap_prev.par_yield_at(inst.tenor_years) + spread_prev

                p_prev = price_bond_analytical(snap_prev, inst.tenor_years, coupon_dec, inst.coupon_freq, spread_prev)
                if idx == 0:
                    daily_pnl = 0.0
                    p_curr_dirty = p_prev.dirty_price
                else:
                    p_curr = price_bond_analytical(snap_t, inst.tenor_years, coupon_dec, inst.coupon_freq, spread_curr)
                    daily_pnl = target_mv * (p_curr.dirty_price - p_prev.dirty_price) / p_prev.dirty_price
                    p_curr_dirty = p_curr.dirty_price

                # 当日收盘后的最新风险敞口（供次日监控）
                coupon_t = snap_t.par_yield_at(inst.tenor_years) + spread_curr
                p_eod = price_bond_analytical(snap_t, inst.tenor_years, coupon_t, inst.coupon_freq, spread_curr)
                scale = target_mv / p_eod.dirty_price
                dv01_rmb = p_eod.dv01_per_100 * scale
                cs01_rmb = (
                    compute_cs01_for_bond(snap_t, inst.tenor_years, coupon_t, inst.coupon_freq, spread_curr) * scale
                    if inst.valuation_type == "credit_reval"
                    else 0.0
                )

                positions_rows.append(
                    {
                        "trade_date": t_date,
                        "portfolio_id": cfg.portfolio_id,
                        "instrument_id": inst.instrument_id,
                        "quantity": target_mv,
                        "dirty_price": p_curr_dirty,
                        "market_value": target_mv,
                        "weight": inst.weight,
                        "daily_pnl": float(daily_pnl),
                        "mod_duration": float(p_eod.mod_duration),
                        "dv01": float(dv01_rmb),
                        "cs01": float(cs01_rmb),
                        "convexity": float(p_eod.convexity),
                    }
                )
            else:
                # 场内权益 ETF：采用重建后的后复权全收益日收益率
                ret = 0.0 if idx == 0 else float(etf_ret_piv.loc[t_date, inst.instrument_id])
                px = float(etf_px_piv.loc[t_date, inst.instrument_id])
                if np.isnan(ret):
                    ret = 0.0
                if np.isnan(px) or px <= 0:
                    px = 1.0
                positions_rows.append(
                    {
                        "trade_date": t_date,
                        "portfolio_id": cfg.portfolio_id,
                        "instrument_id": inst.instrument_id,
                        "quantity": target_mv / px,
                        "dirty_price": px,
                        "market_value": target_mv,
                        "weight": inst.weight,
                        "daily_pnl": target_mv * ret,
                        "mod_duration": 0.0,
                        "dv01": 0.0,
                        "cs01": 0.0,
                        "convexity": 0.0,
                    }
                )

    pos_df = pd.DataFrame(positions_rows)
    with get_connection(cfg.db_path) as conn:
        conn.execute("DELETE FROM fact_position_daily WHERE portfolio_id = ?", (cfg.portfolio_id,))
        upsert_dataframe(conn, "fact_position_daily", pos_df)

    # 最新交易日的定价交叉验证、KRD 与 Delta / Delta-Gamma / Full Reval 误差诊断
    latest_date = common_dates[-1]
    krd_nodes = tuple(float(x) for x in cfg.pricing.get("krd_nodes", [1.0, 3.0, 5.0, 10.0]))
    shock_grid = [float(x) for x in cfg.pricing.get("shock_grid_bps", [-200, -100, -50, -25, 25, 50, 100, 200])]
    pricing_df, krd_df, reval_df = build_portfolio_pricing_diagnostics(
        curve=snaps[latest_date],
        bond_instruments=cfg.bond_instruments,
        initial_notional=cfg.initial_notional,
        krd_nodes=krd_nodes,
        shock_grid_bps=shock_grid,
    )

    if save_outputs:
        out_dir = cfg.output_dir / "m2_pricing"
        out_dir.mkdir(parents=True, exist_ok=True)
        pricing_df.to_csv(out_dir / "bond_pricing_crosscheck.csv", index=False, encoding="utf-8-sig")
        krd_df.to_csv(out_dir / "krd_profile.csv", index=False, encoding="utf-8-sig")
        reval_df.to_csv(out_dir / "reval_error_comparison.csv", index=False, encoding="utf-8-sig")

    return pos_df, pricing_df, krd_df, reval_df
