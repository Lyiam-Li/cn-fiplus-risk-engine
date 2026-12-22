"""极端历史情景回放与假设利率曲线形变冲击（全重定价 vs 一阶 Delta 近似对比）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fiplus_risk.config import (
    HistoricalScenarioConfig,
    HypotheticalScenarioConfig,
    InstrumentConfig,
    ProjectConfig,
)
from fiplus_risk.pricing.bond_pricer import price_bond_analytical
from fiplus_risk.pricing.curve import YieldCurveSnapshot


def evaluate_curve_and_equity_shock(
    base_curve: YieldCurveSnapshot,
    portfolio: list[InstrumentConfig],
    initial_notional: float,
    rate_shocks_bps: dict[float, float],
    credit_spread_shock_bps: float = 0.0,
    equity_shock_pct: float = 0.0,
) -> dict[str, float]:
    """在基准曲线上施加关键期限利率形变、信用利差走阔与权益冲击，返回全重定价分项 P&L。"""
    shocked_curve = base_curve.with_node_shifts(
        rate_shocks_bps, credit_spread_shift_bps=credit_spread_shock_bps
    )

    rates_full = 0.0
    credit_full = 0.0
    equity_full = 0.0
    delta_approx = 0.0

    for inst in portfolio:
        mv = initial_notional * inst.weight
        if inst.valuation_type in ("bond_reval", "credit_reval"):
            assert inst.tenor_years is not None and inst.coupon_freq is not None
            spread0 = base_curve.credit_spread_3y_dec if inst.valuation_type == "credit_reval" else 0.0
            spread1 = shocked_curve.credit_spread_3y_dec if inst.valuation_type == "credit_reval" else 0.0
            coupon = base_curve.par_yield_at(inst.tenor_years) + spread0

            p0 = price_bond_analytical(base_curve, inst.tenor_years, coupon, inst.coupon_freq, spread0)
            p1 = price_bond_analytical(shocked_curve, inst.tenor_years, coupon, inst.coupon_freq, spread1)
            pnl_i = mv * (p1.dirty_price - p0.dirty_price) / p0.dirty_price

            # 一阶 Delta 近似（仅取对应节点插值后的利率变动 + 信用利差变动）
            nodes = sorted(rate_shocks_bps.keys())
            vals = [rate_shocks_bps[k] for k in nodes]
            dy_bp = float(np.interp(inst.tenor_years, nodes, vals))
            if inst.valuation_type == "credit_reval":
                dy_bp += credit_spread_shock_bps
            delta_approx += mv * (-p0.mod_duration * (dy_bp / 10000.0))

            if inst.asset_class == "Rates":
                rates_full += pnl_i
            else:
                credit_full += pnl_i
        else:
            eq_pnl = mv * equity_shock_pct
            equity_full += eq_pnl
            delta_approx += eq_pnl

    total_full = rates_full + credit_full + equity_full
    return {
        "rates_pnl_rmb": float(rates_full),
        "credit_pnl_rmb": float(credit_full),
        "equity_pnl_rmb": float(equity_full),
        "total_full_reval_rmb": float(total_full),
        "total_full_reval_pct": float(total_full / initial_notional),
        "total_delta_approx_rmb": float(delta_approx),
        "convexity_diff_rmb": float(total_full - delta_approx),
    }


def _nearest_date_on_or_after(dates: list[str], target: str) -> str:
    for d in dates:
        if d >= target:
            return d
    return dates[-1]


def _nearest_date_on_or_before(dates: list[str], target: str) -> str:
    for d in reversed(dates):
        if d <= target:
            return d
    return dates[0]


def run_historical_scenarios(
    snaps: dict[str, YieldCurveSnapshot],
    mkt_df: pd.DataFrame,
    portfolio: list[InstrumentConfig],
    initial_notional: float,
    scenarios: list[HistoricalScenarioConfig],
) -> pd.DataFrame:
    """回放真实国内四大极端历史区间，同时输出区间累积真实曲线变化与组合全重定价冲击。"""
    all_dates = sorted(snaps.keys())
    adj_piv = mkt_df.pivot(index="trade_date", columns="instrument_id", values="adj_close").sort_index()

    rows = []
    for s in scenarios:
        d_start = _nearest_date_on_or_before(all_dates, s.start_date)
        d_end = _nearest_date_on_or_after(all_dates, s.end_date)
        if d_start >= d_end:
            continue
        c0 = snaps[d_start]
        c1 = snaps[d_end]

        # 计算区间真实的 1Y/3Y/5Y/10Y 国债变动与 AAA 3Y 信用利差走阔（bp）
        dy_map = {t: (c1.par_yield_at(t) - c0.par_yield_at(t)) * 10000.0 for t in (1.0, 3.0, 5.0, 10.0)}
        d_spread_bp = (c1.credit_spread_3y_dec - c0.credit_spread_3y_dec) * 10000.0

        # 精确按每只资产在区间内的真实冲击重定价
        rates_pnl = 0.0
        credit_pnl = 0.0
        equity_pnl = 0.0
        eq_rets = {}

        for inst in portfolio:
            mv = initial_notional * inst.weight
            if inst.valuation_type in ("bond_reval", "credit_reval"):
                assert inst.tenor_years is not None and inst.coupon_freq is not None
                sp0 = c0.credit_spread_3y_dec if inst.valuation_type == "credit_reval" else 0.0
                sp1 = c1.credit_spread_3y_dec if inst.valuation_type == "credit_reval" else 0.0
                coupon = c0.par_yield_at(inst.tenor_years) + sp0
                p0 = price_bond_analytical(c0, inst.tenor_years, coupon, inst.coupon_freq, sp0)
                p1 = price_bond_analytical(c1, inst.tenor_years, coupon, inst.coupon_freq, sp1)
                pnl_i = mv * (p1.dirty_price - p0.dirty_price) / p0.dirty_price
                if inst.asset_class == "Rates":
                    rates_pnl += pnl_i
                else:
                    credit_pnl += pnl_i
            else:
                if inst.instrument_id in adj_piv.columns:
                    p_s = float(adj_piv.loc[adj_piv.index <= d_start, inst.instrument_id].dropna().iloc[-1])
                    p_e = float(adj_piv.loc[adj_piv.index <= d_end, inst.instrument_id].dropna().iloc[-1])
                    ret_i = p_e / p_s - 1.0
                else:
                    ret_i = 0.0
                eq_rets[inst.instrument_id] = ret_i
                equity_pnl += mv * ret_i

        total_pnl = rates_pnl + credit_pnl + equity_pnl
        rows.append(
            {
                "scenario_name": s.name,
                "label": s.label,
                "start_date": d_start,
                "end_date": d_end,
                "d_cgb_1y_bps": round(dy_map[1.0], 2),
                "d_cgb_3y_bps": round(dy_map[3.0], 2),
                "d_cgb_5y_bps": round(dy_map[5.0], 2),
                "d_cgb_10y_bps": round(dy_map[10.0], 2),
                "d_aaa_spread_3y_bps": round(d_spread_bp, 2),
                "eq_510300_ret_pct": round(eq_rets.get("510300", 0.0) * 100.0, 2),
                "eq_510880_ret_pct": round(eq_rets.get("510880", 0.0) * 100.0, 2),
                "rates_pnl_rmb": rates_pnl,
                "credit_pnl_rmb": credit_pnl,
                "equity_pnl_rmb": equity_pnl,
                "total_pnl_rmb": total_pnl,
                "total_pnl_pct": total_pnl / initial_notional,
            }
        )

    return pd.DataFrame(rows)


def run_hypothetical_scenarios(
    base_curve: YieldCurveSnapshot,
    portfolio: list[InstrumentConfig],
    initial_notional: float,
    scenarios: list[HypotheticalScenarioConfig],
) -> pd.DataFrame:
    rows = []
    for s in scenarios:
        res = evaluate_curve_and_equity_shock(
            base_curve=base_curve,
            portfolio=portfolio,
            initial_notional=initial_notional,
            rate_shocks_bps=s.rate_shocks_bps,
            credit_spread_shock_bps=s.credit_spread_shock_bps,
            equity_shock_pct=s.equity_shock_pct,
        )
        rows.append(
            {
                "scenario_name": s.name,
                "label": s.label,
                "d_1y_bps": s.rate_shocks_bps.get(1.0, 0.0),
                "d_10y_bps": s.rate_shocks_bps.get(10.0, 0.0),
                "credit_spread_shock_bps": s.credit_spread_shock_bps,
                "equity_shock_pct": s.equity_shock_pct,
                **res,
            }
        )
    return pd.DataFrame(rows)
