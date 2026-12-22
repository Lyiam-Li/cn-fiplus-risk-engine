"""M2 单元测试：QuantLib vs 零依赖解析双轨校验、KRD 守恒与凸性近似误差验证。"""

import numpy as np
import pytest

from fiplus_risk.config import load_config
from fiplus_risk.pricing.bond_pricer import (
    build_portfolio_pricing_diagnostics,
    compute_krd_for_bond,
    price_bond_analytical,
    price_bond_quantlib,
)
from fiplus_risk.pricing.curve import YieldCurveSnapshot

from pathlib import Path

CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _sample_curve(interp: str = "cubic_spline") -> YieldCurveSnapshot:
    tenors = np.array([0.25, 0.5, 1.0, 3.0, 5.0, 7.0, 10.0, 30.0])
    ytms = np.array([1.50, 1.65, 1.80, 2.25, 2.50, 2.68, 2.75, 3.05])
    return YieldCurveSnapshot.from_raw("2024-06-28", tenors, ytms, aaa_3y_pct=2.55, interp_method=interp)


@pytest.mark.parametrize("interp", ["cubic_spline", "log_linear"])
def test_quantlib_vs_analytical_price_agreement(interp: str):
    curve = _sample_curve(interp=interp)
    for tenor, freq, spread in [(1.0, 1, 0.0), (3.0, 1, 0.003), (5.0, 1, 0.0), (10.0, 2, 0.0)]:
        coupon = curve.par_yield_at(tenor) + spread
        ana = price_bond_analytical(curve, tenor, coupon, coupon_freq=freq, spread_add_dec=spread)
        ql_res = price_bond_quantlib(curve, tenor, coupon, coupon_freq=freq, spread_add_dec=spread)
        rel_diff = abs(ql_res.dirty_price - ana.dirty_price) / ana.dirty_price
        assert rel_diff < 1e-4, f"tenor={tenor}, interp={interp}, rel_diff={rel_diff}"
        assert abs(ql_res.mod_duration - ana.mod_duration) < 0.02


def test_krd_sum_equals_effective_duration():
    curve = _sample_curve()
    cfg = load_config(CFG_PATH)
    _, krd_df, _ = build_portfolio_pricing_diagnostics(
        curve=curve,
        bond_instruments=cfg.bond_instruments,
        initial_notional=cfg.initial_notional,
        krd_nodes=(1.0, 3.0, 5.0, 10.0),
    )
    for _, row in krd_df.iterrows():
        rel_err = abs(row["krd_sum"] - row["eff_duration"]) / max(row["eff_duration"], 1e-8)
        assert rel_err < 0.01, f"{row['instrument_id']} KRD sum mismatch: {rel_err}"


def test_delta_gamma_beats_delta_under_large_shocks():
    curve = _sample_curve()
    cfg = load_config(CFG_PATH)
    pricing_df, _, reval_df = build_portfolio_pricing_diagnostics(
        curve=curve,
        bond_instruments=cfg.bond_instruments,
        initial_notional=cfg.initial_notional,
        shock_grid_bps=[-200, -100, 100, 200],
    )
    assert (pricing_df["convexity"] > 0).all()
    big = reval_df[reval_df["shock_bps"].abs() >= 100]
    assert (big["delta_gamma_error_rmb"].abs() < big["delta_error_rmb"].abs()).all()
    # 正凸性导致一阶 Delta 在大涨大跌时均低估债券价值（Delta 误差 < 0）
    assert (big["delta_error_rmb"] < 0).all()
