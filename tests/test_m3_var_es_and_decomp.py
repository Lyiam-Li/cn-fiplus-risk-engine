"""M3 单元测试：零前视偏差检验、VaR/ES 单调性、欧拉守恒与 t-Copula 尾部相依验证。"""

import numpy as np
import pandas as pd

from fiplus_risk.models.decomposition import (
    decompose_es_tail,
    decompose_parametric_normal_var,
    decompose_simulation_var,
)
from fiplus_risk.models.var_es import (
    brw_var_es,
    copula_mc_var_es,
    hs_var_es,
    param_normal_var_es,
    param_student_t_var_es,
    run_all_var_es_models,
    theoretical_t_copula_tail_dep,
)


def _synth_pnl(n: int = 320, d: int = 5, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # 构造厚尾相关多资产日度 P&L
    cov = np.full((d, d), 0.35)
    np.fill_diagonal(cov, 1.0)
    z = rng.multivariate_normal(np.zeros(d), cov, size=n)
    chi = rng.chisquare(df=4, size=n) / 4.0
    x = z / np.sqrt(chi[:, None]) * 5e4
    dates = pd.bdate_range("2022-01-03", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame(x, index=dates, columns=[f"A{i}" for i in range(d)])


def test_var_es_monotonicity():
    df = _synth_pnl()
    arr = df.to_numpy()
    port = arr.sum(axis=1)
    alphas = [0.95, 0.975, 0.99]

    for res in [
        hs_var_es(port, alphas),
        brw_var_es(port, alphas),
        param_normal_var_es(arr, alphas),
        param_student_t_var_es(port, alphas),
    ]:
        assert res[0.99][0] >= res[0.975][0] >= res[0.95][0]
        for a in alphas:
            assert res[a][1] >= res[a][0] - 1e-8


def test_no_look_ahead_bias_in_rolling_var():
    df1 = _synth_pnl(n=290, d=4, seed=11)
    df2 = df1.copy()
    # 故意大幅篡改最后一天（第 t 天）真实损益
    target_date = df1.index[270]
    df2.loc[target_date, :] = -1e7

    r1, _ = run_all_var_es_models(
        df1, "TEST", 1e8, window_days=250, alphas=[0.95, 0.99],
        garch_refit_every=15, mc_paths=500, mc_refit_every=15, mc_seed=42,
    )
    r2, _ = run_all_var_es_models(
        df2, "TEST", 1e8, window_days=250, alphas=[0.95, 0.99],
        garch_refit_every=15, mc_paths=500, mc_refit_every=15, mc_seed=42,
    )
    # t 日自身的 VaR / ES 预测值在所有模型下必须 100% 保持不变
    s1 = r1[r1["trade_date"] == target_date].sort_values(["model_name", "confidence_level"])
    s2 = r2[r2["trade_date"] == target_date].sort_values(["model_name", "confidence_level"])
    assert np.allclose(s1["var_amount"].to_numpy(), s2["var_amount"].to_numpy(), rtol=1e-9, atol=1e-6)
    assert np.allclose(s1["es_amount"].to_numpy(), s2["es_amount"].to_numpy(), rtol=1e-9, atol=1e-6)


def test_euler_conservation_identities():
    df = _synth_pnl(n=260, d=5, seed=99)
    d_norm = decompose_parametric_normal_var(df, confidence=0.99)
    assert abs(d_norm["component_var_rmb"].sum() - d_norm["portfolio_var_rmb"].iloc[0]) < 1e-6
    assert abs(d_norm["pct_component_var"].sum() - 1.0) < 1e-9

    d_sim = decompose_simulation_var(df.to_numpy(), list(df.columns), confidence=0.99)
    assert abs(d_sim["component_var_rmb"].sum() - d_sim["portfolio_var_rmb"].iloc[0]) < 1e-4

    d_es = decompose_es_tail(df, confidence=0.975)
    assert abs(d_es["component_es_rmb"].sum() - d_es["portfolio_es_rmb"].iloc[0]) < 1e-6


def test_t_copula_positive_tail_dependence():
    assert theoretical_t_copula_tail_dep(0.5, 4.0) > 0.2
    assert theoretical_t_copula_tail_dep(0.5, float("inf")) == 0.0
    df = _synth_pnl(n=300, d=5, seed=21)
    _, _, nu_hat = copula_mc_var_es(df.to_numpy(), [0.99], copula_type="t", n_paths=1500, seed=42)
    assert 3.0 <= nu_hat <= 30.0
