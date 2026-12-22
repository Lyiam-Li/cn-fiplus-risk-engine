"""M5 单元测试：熊陡 vs 熊平局部久期响应、联合危机亏损与反向压力测试反解精度。"""

from pathlib import Path

import numpy as np

from fiplus_risk.config import load_config
from fiplus_risk.pricing.curve import YieldCurveSnapshot
from fiplus_risk.stress.reverse_stress import run_reverse_stress_test
from fiplus_risk.stress.scenarios import evaluate_curve_and_equity_shock

CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _curve() -> YieldCurveSnapshot:
    t = np.array([0.25, 0.5, 1.0, 3.0, 5.0, 7.0, 10.0, 30.0])
    y = np.array([1.5, 1.65, 1.8, 2.2, 2.45, 2.6, 2.7, 3.0])
    return YieldCurveSnapshot.from_raw("2024-06-28", t, y, aaa_3y_pct=2.55)


def test_bear_steepener_hits_10y_harder_than_1y():
    cfg = load_config(CFG_PATH)
    c = _curve()
    cgb_1y = [x for x in cfg.portfolio if x.instrument_id == "CGB_1Y"]
    cgb_10y = [x for x in cfg.portfolio if x.instrument_id == "CGB_10Y"]

    steep = {1.0: 10, 3.0: 25, 5.0: 45, 10.0: 75}
    flat = {1.0: 75, 3.0: 50, 5.0: 25, 10.0: 10}

    l10_steep = evaluate_curve_and_equity_shock(c, cgb_10y, 1e8, steep)["total_full_reval_rmb"]
    l10_flat = evaluate_curve_and_equity_shock(c, cgb_10y, 1e8, flat)["total_full_reval_rmb"]
    l1_steep = evaluate_curve_and_equity_shock(c, cgb_1y, 1e8, steep)["total_full_reval_rmb"]
    l1_flat = evaluate_curve_and_equity_shock(c, cgb_1y, 1e8, flat)["total_full_reval_rmb"]

    assert l10_steep < l10_flat  # 熊陡对 10Y 伤害更大
    assert l1_flat < l1_steep    # 熊平对 1Y 伤害更大


def test_reverse_stress_reproduces_target_loss():
    cfg = load_config(CFG_PATH)
    c = _curve()
    rev = run_reverse_stress_test(c, cfg.portfolio, cfg.initial_notional, targets_pct=[-0.03, -0.05])
    assert len(rev) == 2
    assert (rev["single_rate_err_bps_nav"].abs() < 0.5).all()
    assert (rev["single_equity_err_bps_nav"].abs() < 0.5).all()
    assert (rev["joint_err_bps_nav"].abs() < 1.0).all()
    assert (rev["single_rate_shock_bps"] > 50).all()
    assert (rev["single_equity_shock_pct"] < -0.10).all()
