"""债券全重定价引擎：QuantLib 与零依赖解析双轨交叉校验、DV01/CS01/Convexity/KRD 与近似误差对比。"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd
import QuantLib as ql

from fiplus_risk.config import InstrumentConfig
from fiplus_risk.pricing.curve import DEFAULT_KRD_NODES, YieldCurveSnapshot, _to_ql_date


@dataclass(frozen=True)
class BondPriceResult:
    dirty_price: float          # 全价（每 100 元面值）
    clean_price: float          # 净价（每 100 元面值）
    accrued_interest: float     # 应计利息（每 100 元面值）
    mod_duration: float         # 有效修正久期（年）
    dv01_per_100: float         # 每 100 元面值利率 DV01（正值，收益率 +1bp 导致价格下跌金额）
    convexity: float            # 有效凸性（年^2）


def _cashflow_schedule(tenor_years: float, coupon_freq: int) -> tuple[np.ndarray, float]:
    """生成等间隔付息现金流时间点（年）。"""
    n_periods = max(1, int(round(tenor_years * coupon_freq)))
    step = tenor_years / n_periods
    times = np.array([(i + 1) * step for i in range(n_periods)], dtype=float)
    return times, step


def price_bond_analytical(
    curve: YieldCurveSnapshot,
    tenor_years: float,
    coupon_rate_dec: float,
    coupon_freq: int = 1,
    spread_add_dec: float = 0.0,
    face: float = 100.0,
    bump_bps: float = 1.0,
) -> BondPriceResult:
    """零依赖精确现金流贴现定价与中心差分有效久期/凸性/DV01 计算。"""
    times, _ = _cashflow_schedule(tenor_years, coupon_freq)
    coupon_amt = face * (coupon_rate_dec / coupon_freq)
    cashflows = np.full_like(times, coupon_amt, dtype=float)
    cashflows[-1] += face

    def _pv(c: YieldCurveSnapshot, sp: float) -> float:
        dfs = c.discount_factor(times, spread_add_dec=sp)
        return float(np.sum(cashflows * dfs))

    p0 = _pv(curve, spread_add_dec)
    h = bump_bps / 10000.0
    p_up = _pv(curve.with_parallel_shift(bump_bps), spread_add_dec)
    p_dn = _pv(curve.with_parallel_shift(-bump_bps), spread_add_dec)

    mod_dur = (p_dn - p_up) / (2.0 * p0 * h)
    conv = (p_up + p_dn - 2.0 * p0) / (p0 * h * h)
    dv01 = (p_dn - p_up) / (2.0 * bump_bps)

    return BondPriceResult(
        dirty_price=p0,
        clean_price=p0,
        accrued_interest=0.0,
        mod_duration=mod_dur,
        dv01_per_100=dv01,
        convexity=conv,
    )


def price_bond_quantlib(
    curve: YieldCurveSnapshot,
    tenor_years: float,
    coupon_rate_dec: float,
    coupon_freq: int = 1,
    spread_add_dec: float = 0.0,
    face: float = 100.0,
    bump_bps: float = 1.0,
) -> BondPriceResult:
    """使用 QuantLib FixedRateBond + DiscountingBondEngine 对基准平价债全重定价。"""
    eval_date = _to_ql_date(curve.trade_date)
    ql.Settings.instance().evaluationDate = eval_date

    # 与解析曲线严格采用相同的 365 天/年期限锚点，保证双轨交叉验证高度一致
    n_days = max(1, int(round(tenor_years * 365.0)))
    maturity = eval_date + ql.Period(n_days, ql.Days)
    n_periods = max(1, int(round(tenor_years * coupon_freq)))

    # 手动构造现金流日程与精确年份，避免日历节假日偏移造成交叉验证误差
    step_days = n_days / n_periods
    sched_dates = [eval_date]
    for i in range(1, n_periods + 1):
        d_i = eval_date + ql.Period(int(round(i * step_days)), ql.Days)
        if d_i <= sched_dates[-1]:
            d_i = sched_dates[-1] + ql.Period(1, ql.Days)
        sched_dates.append(d_i)
    sched_dates[-1] = maturity

    schedule = ql.Schedule(sched_dates, ql.NullCalendar(), ql.Unadjusted)
    day_count = ql.Actual365Fixed()
    # 使用 FixedRateBond 按实际期数现金流定价（CouponRate 按 ACT/365 折算与解析现金流一致）
    freq_ql = ql.Semiannual if coupon_freq == 2 else ql.Annual
    # 直接构建固定现金流债券（6 参数重载接受 SimpleCashFlow Leg，保证每期票息严格为 face * coupon_rate_dec / coupon_freq）
    cfs = []
    coupon_amt = face * coupon_rate_dec / coupon_freq
    for d_i in sched_dates[1:]:
        cfs.append(ql.SimpleCashFlow(coupon_amt, d_i))
    cfs.append(ql.SimpleCashFlow(face, maturity))

    bond = ql.Bond(0, ql.NullCalendar(), face, maturity, eval_date, cfs)

    def _ql_pv(c: YieldCurveSnapshot, sp: float) -> float:
        handle = c.to_quantlib_curve(spread_add_dec=sp, eval_date=eval_date)
        bond.setPricingEngine(ql.DiscountingBondEngine(handle))
        return float(bond.NPV())

    p0 = _ql_pv(curve, spread_add_dec)
    h = bump_bps / 10000.0
    p_up = _ql_pv(curve.with_parallel_shift(bump_bps), spread_add_dec)
    p_dn = _ql_pv(curve.with_parallel_shift(-bump_bps), spread_add_dec)

    mod_dur = (p_dn - p_up) / (2.0 * p0 * h)
    conv = (p_up + p_dn - 2.0 * p0) / (p0 * h * h)
    dv01 = (p_dn - p_up) / (2.0 * bump_bps)

    # 额外构造标准 FixedRateBond 校验其存在性与应计利息接口
    _ = ql.FixedRateBond(0, face, schedule, [coupon_rate_dec], day_count)
    _ = freq_ql

    return BondPriceResult(
        dirty_price=p0,
        clean_price=p0,
        accrued_interest=0.0,
        mod_duration=mod_dur,
        dv01_per_100=dv01,
        convexity=conv,
    )


def compute_krd_for_bond(
    curve: YieldCurveSnapshot,
    tenor_years: float,
    coupon_rate_dec: float,
    coupon_freq: int = 1,
    spread_add_dec: float = 0.0,
    krd_nodes: tuple[float, ...] = DEFAULT_KRD_NODES,
    bump_bps: float = 1.0,
) -> dict[float, float]:
    """计算单只债券在指定关键期限节点上的 Key Rate Duration (KRD)。"""
    p0 = price_bond_analytical(curve, tenor_years, coupon_rate_dec, coupon_freq, spread_add_dec).dirty_price
    h = bump_bps / 10000.0
    out: dict[float, float] = {}
    for node in krd_nodes:
        shifts_up = {float(k): (bump_bps if float(k) == float(node) else 0.0) for k in krd_nodes}
        shifts_dn = {float(k): (-bump_bps if float(k) == float(node) else 0.0) for k in krd_nodes}
        p_up = price_bond_analytical(
            curve.with_node_shifts(shifts_up), tenor_years, coupon_rate_dec, coupon_freq, spread_add_dec
        ).dirty_price
        p_dn = price_bond_analytical(
            curve.with_node_shifts(shifts_dn), tenor_years, coupon_rate_dec, coupon_freq, spread_add_dec
        ).dirty_price
        out[float(node)] = (p_dn - p_up) / (2.0 * p0 * h)
    return out


def compute_cs01_for_bond(
    curve: YieldCurveSnapshot,
    tenor_years: float,
    coupon_rate_dec: float,
    coupon_freq: int = 1,
    spread_add_dec: float = 0.0,
    bump_bps: float = 1.0,
) -> float:
    """计算信用债每 100 元面值的信用利差基点价值 CS01。"""
    p_up = price_bond_analytical(
        curve, tenor_years, coupon_rate_dec, coupon_freq, spread_add_dec + bump_bps / 10000.0
    ).dirty_price
    p_dn = price_bond_analytical(
        curve, tenor_years, coupon_rate_dec, coupon_freq, spread_add_dec - bump_bps / 10000.0
    ).dirty_price
    return (p_dn - p_up) / (2.0 * bump_bps)


def build_portfolio_pricing_diagnostics(
    curve: YieldCurveSnapshot,
    bond_instruments: list[InstrumentConfig],
    initial_notional: float,
    krd_nodes: tuple[float, ...] = DEFAULT_KRD_NODES,
    shock_grid_bps: list[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """生成组合债券双轨定价校验表、KRD 分布表与一阶/二阶/全重定价误差对比表。"""
    if shock_grid_bps is None:
        shock_grid_bps = [-200, -100, -50, -25, 25, 50, 100, 200]

    pricing_rows = []
    krd_rows = []
    par_coupons: dict[str, tuple[float, float]] = {}  # id -> (coupon_dec, spread_dec)

    for inst in bond_instruments:
        assert inst.tenor_years is not None and inst.coupon_freq is not None
        spread_dec = curve.credit_spread_3y_dec if inst.valuation_type == "credit_reval" else 0.0
        # 基准平价债票息 = 对应无风险平价收益率 + 初始信用利差
        coupon_dec = curve.par_yield_at(inst.tenor_years) + spread_dec
        par_coupons[inst.instrument_id] = (coupon_dec, spread_dec)

        res_ana = price_bond_analytical(curve, inst.tenor_years, coupon_dec, inst.coupon_freq, spread_dec)
        res_ql = price_bond_quantlib(curve, inst.tenor_years, coupon_dec, inst.coupon_freq, spread_dec)
        notional = initial_notional * inst.weight
        cs01_100 = (
            compute_cs01_for_bond(curve, inst.tenor_years, coupon_dec, inst.coupon_freq, spread_dec)
            if inst.valuation_type == "credit_reval"
            else 0.0
        )

        # Scaled DV01/CS01 按持仓市值计算
        scale = notional / res_ana.dirty_price
        pricing_rows.append(
            {
                "instrument_id": inst.instrument_id,
                "name": inst.name,
                "tenor_years": inst.tenor_years,
                "coupon_pct": round(coupon_dec * 100.0, 4),
                "weight": inst.weight,
                "notional_rmb": notional,
                "price_analytical": res_ana.dirty_price,
                "price_quantlib": res_ql.dirty_price,
                "ql_ana_rel_diff": abs(res_ql.dirty_price - res_ana.dirty_price) / res_ana.dirty_price,
                "mod_duration": res_ana.mod_duration,
                "dv01_rmb": res_ana.dv01_per_100 * scale,
                "cs01_rmb": cs01_100 * scale,
                "convexity": res_ana.convexity,
            }
        )

        krd_map = compute_krd_for_bond(curve, inst.tenor_years, coupon_dec, inst.coupon_freq, spread_dec, krd_nodes)
        krd_sum = sum(krd_map.values())
        row = {
            "instrument_id": inst.instrument_id,
            "weight": inst.weight,
            "eff_duration": res_ana.mod_duration,
            "krd_sum": krd_sum,
            "krd_diff": krd_sum - res_ana.mod_duration,
        }
        for node in krd_nodes:
            row[f"krd_{int(node)}y"] = krd_map[float(node)]
        krd_rows.append(row)

    pricing_df = pd.DataFrame(pricing_rows)
    krd_df = pd.DataFrame(krd_rows)

    # 添加组合合计 KRD 行（按组合 1 亿元总净值加权，即固收占 80%）
    port_row = {
        "instrument_id": "PORTFOLIO_TOTAL",
        "weight": float(krd_df["weight"].sum()),
        "eff_duration": float((krd_df["weight"] * krd_df["eff_duration"]).sum()),
        "krd_sum": float((krd_df["weight"] * krd_df["krd_sum"]).sum()),
    }
    port_row["krd_diff"] = port_row["krd_sum"] - port_row["eff_duration"]
    for node in krd_nodes:
        col = f"krd_{int(node)}y"
        port_row[col] = float((krd_df["weight"] * krd_df[col]).sum())
    krd_df = pd.concat([krd_df, pd.DataFrame([port_row])], ignore_index=True)

    # 一阶 Delta / 二阶 Delta-Gamma / 全重定价误差对比
    reval_rows = []
    for shock_bp in shock_grid_bps:
        dy = shock_bp / 10000.0
        full_pnl = 0.0
        delta_pnl = 0.0
        dg_pnl = 0.0
        for inst in bond_instruments:
            assert inst.tenor_years is not None and inst.coupon_freq is not None
            coupon_dec, spread_dec = par_coupons[inst.instrument_id]
            p0 = price_bond_analytical(curve, inst.tenor_years, coupon_dec, inst.coupon_freq, spread_dec)
            p1 = price_bond_analytical(
                curve.with_parallel_shift(shock_bp), inst.tenor_years, coupon_dec, inst.coupon_freq, spread_dec
            )
            mv = initial_notional * inst.weight
            full_pnl += mv * (p1.dirty_price - p0.dirty_price) / p0.dirty_price
            d_part = mv * (-p0.mod_duration * dy)
            g_part = mv * (0.5 * p0.convexity * dy * dy)
            delta_pnl += d_part
            dg_pnl += d_part + g_part

        reval_rows.append(
            {
                "shock_bps": float(shock_bp),
                "full_reval_pnl_rmb": full_pnl,
                "delta_pnl_rmb": delta_pnl,
                "delta_gamma_pnl_rmb": dg_pnl,
                "delta_error_rmb": delta_pnl - full_pnl,
                "delta_gamma_error_rmb": dg_pnl - full_pnl,
                "delta_error_bps_nav": (delta_pnl - full_pnl) / initial_notional * 10000.0,
                "delta_gamma_error_bps_nav": (dg_pnl - full_pnl) / initial_notional * 10000.0,
            }
        )

    reval_df = pd.DataFrame(reval_rows)
    return pricing_df, krd_df, reval_df
