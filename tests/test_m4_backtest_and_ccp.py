"""M4 单元测试：手写巴塞尔检验精确恒等式、聚集穿透识别、交通灯边界与 CCP 反顺周期性验证。"""

import numpy as np
import pandas as pd

from fiplus_risk.backtest.basel_tests import (
    acerbi_szekely_es_test,
    basel_traffic_light,
    christoffersen_cc_test,
    christoffersen_independence_test,
    kupiec_pof_test,
)
from fiplus_risk.backtest.ccp_margin import compute_ccp_im_series


def test_christoffersen_additive_identity():
    rng = np.random.default_rng(123)
    breaches = (rng.random(500) < 0.015).astype(int)
    pof = kupiec_pof_test(breaches, alpha=0.99)
    ind = christoffersen_independence_test(breaches)
    cc = christoffersen_cc_test(breaches, alpha=0.99)
    assert abs(cc["lr_cc"] - (pof["lr_pof"] + ind["lr_ind"])) < 1e-10


def test_clustered_breaches_pass_kupiec_fail_independence():
    # 1000 天内恰好 10 次穿透（1.0% 完美通过 Kupiec），但全部连续集中爆发
    b = np.zeros(1000, dtype=int)
    b[500:510] = 1
    cc = christoffersen_cc_test(b, alpha=0.99)
    assert cc["p_value_pof"] > 0.90  # Kupiec 通过
    assert cc["p_value_ind"] < 0.001  # Christoffersen 独立性强烈拒绝！


def test_basel_traffic_light_boundaries():
    assert basel_traffic_light(0) == ("GREEN", 3.00)
    assert basel_traffic_light(4) == ("GREEN", 3.00)
    assert basel_traffic_light(5) == ("YELLOW", 3.40)
    assert basel_traffic_light(9) == ("YELLOW", 3.85)
    assert basel_traffic_light(10) == ("RED", 4.00)


def test_acerbi_szekely_z2_on_well_specified_normal():
    rng = np.random.default_rng(2026)
    n = 10000
    pnl = rng.normal(0.0, 1.0, size=n)
    alpha = 0.975
    var_t = np.full(n, 1.95996398)
    es_t = np.full(n, 2.33780280)
    res = acerbi_szekely_es_test(pnl, var_t, es_t, alpha=alpha, n_boot=500, seed=1)
    assert abs(res["z2_stat"]) < 0.15
    assert res["pass_5pct_es"] == 1.0


def test_acerbi_szekely_rejects_underestimated_es():
    rng = np.random.default_rng(2026)
    n = 10000
    pnl = rng.normal(0.0, 1.0, size=n)
    alpha = 0.975
    # 故意将 VaR/ES 低估 40%
    var_t = np.full(n, 1.95996398 * 0.60)
    es_t = np.full(n, 2.33780280 * 0.60)
    res = acerbi_szekely_es_test(pnl, var_t, es_t, alpha=alpha, n_boot=500, seed=1)
    assert res["z2_stat"] < -0.25
    assert res["p_value_z2_lower"] < 0.01
    assert res["pass_5pct_es"] == 0.0


def test_ccp_apc_margin_reduces_procyclicality():
    rng = np.random.default_rng(42)
    # 模拟真实多周期：历史压力 -> 平静低波 -> 新一轮危机爆发 -> 回落
    vols = np.concatenate([np.full(150, 5e5), np.full(260, 1e5), np.full(120, 6e5), np.full(260, 1e5)])
    pnl = rng.normal(0.0, vols)
    dates = pd.bdate_range("2021-01-04", periods=len(pnl)).strftime("%Y-%m-%d")
    s = pd.Series(pnl, index=dates)
    _, summary = compute_ccp_im_series(s, 1e8, mpor_days=2, window_days=250, apc_stress_weight=0.25)
    assert summary["apc_peak_to_trough"] < summary["hs_peak_to_trough"]
    assert summary["apc_coverage_rate"] >= 0.95
