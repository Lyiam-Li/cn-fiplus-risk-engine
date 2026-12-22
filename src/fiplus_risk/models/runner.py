"""M3 批量执行与数据库回填封装。"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from fiplus_risk.config import ProjectConfig
from fiplus_risk.data.db import get_connection, upsert_dataframe
from fiplus_risk.data.loader import load_portfolio_pnl_matrix
from fiplus_risk.models.decomposition import (
    decompose_es_tail,
    decompose_parametric_normal_var,
    decompose_simulation_var,
)
from fiplus_risk.models.var_es import (
    copula_mc_var_es,
    empirical_lower_tail_dependence,
    run_all_var_es_models,
    theoretical_t_copula_tail_dep,
)

logger = logging.getLogger(__name__)


def run_m3_var_es(cfg: ProjectConfig, save_outputs: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    pnl_mat = load_portfolio_pnl_matrix(cfg.db_path, cfg.portfolio_id)
    if pnl_mat.empty:
        raise RuntimeError("fact_position_daily 为空，请先运行 M2 估值引擎 (fiplus-risk price)")

    m_cfg = cfg.models
    alphas = [float(x) for x in m_cfg.get("confidence_levels", [0.95, 0.975, 0.99])]
    window_days = int(m_cfg.get("window_days", 250))

    risk_df, meta = run_all_var_es_models(
        pnl_matrix=pnl_mat,
        portfolio_id=cfg.portfolio_id,
        initial_notional=cfg.initial_notional,
        window_days=window_days,
        brw_lambda=float(m_cfg.get("brw_lambda", 0.98)),
        alphas=alphas,
        garch_refit_every=int(m_cfg.get("garch_refit_every", 20)),
        garch_model=str(m_cfg.get("garch_model", "GJR")),
        evt_threshold_q=float(m_cfg.get("evt_threshold_quantile", 0.90)),
        mc_paths=int(m_cfg.get("mc_paths", 5000)),
        mc_refit_every=int(m_cfg.get("mc_refit_every", 20)),
        mc_seed=int(m_cfg.get("mc_seed", 42)),
        copula_df_bounds=tuple(float(x) for x in m_cfg.get("copula_df_bounds", [3.0, 30.0])),
    )

    with get_connection(cfg.db_path) as conn:
        conn.execute("DELETE FROM fact_risk_metrics WHERE portfolio_id = ?", (cfg.portfolio_id,))
        upsert_dataframe(conn, "fact_risk_metrics", risk_df)

    # 最新 250 日窗口的欧拉风险分解（严格不含未来；以全样本最后 250 日作为当前报告日剖面）
    recent_win = pnl_mat.iloc[-window_days:]
    decomp_norm = decompose_parametric_normal_var(recent_win, confidence=0.99)
    decomp_hs = decompose_simulation_var(recent_win.to_numpy(dtype=float), list(recent_win.columns), confidence=0.99)
    _, sim_t_pnl, fitted_df = copula_mc_var_es(
        recent_win.to_numpy(dtype=float),
        alphas=[0.95, 0.975, 0.99],
        copula_type="t",
        n_paths=int(m_cfg.get("mc_paths", 5000)),
        seed=int(m_cfg.get("mc_seed", 42)),
        df_bounds=tuple(float(x) for x in m_cfg.get("copula_df_bounds", [3.0, 30.0])),
    )
    decomp_t_mc = decompose_simulation_var(sim_t_pnl, list(recent_win.columns), confidence=0.99)
    decomp_es = decompose_es_tail(recent_win, confidence=0.975)

    # 模型横向汇总统计
    summary_rows = []
    for (m_name, conf), grp in risk_df.groupby(["model_name", "confidence_level"], sort=True):
        expected = 1.0 - float(conf)
        obs = float(grp["is_breach"].mean())
        summary_rows.append(
            {
                "model_name": m_name,
                "confidence_level": float(conf),
                "n_obs": int(len(grp)),
                "breaches": int(grp["is_breach"].sum()),
                "obs_breach_rate": obs,
                "exp_breach_rate": expected,
                "mean_var_rmb": float(grp["var_amount"].mean()),
                "max_var_rmb": float(grp["var_amount"].max()),
                "mean_es_rmb": float(grp["es_amount"].mean()),
                "max_es_rmb": float(grp["es_amount"].max()),
                "mean_var_pct": float(grp["var_pct"].mean()),
                "mean_es_pct": float(grp["es_pct"].mean()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    # 股债尾部相依系数实证
    bond_col = "CGB_10Y" if "CGB_10Y" in pnl_mat.columns else pnl_mat.columns[0]
    credit_col = "CRED_AAA_3Y" if "CRED_AAA_3Y" in pnl_mat.columns else pnl_mat.columns[0]
    eq_col = "510300" if "510300" in pnl_mat.columns else pnl_mat.columns[-1]
    rho_bc = float(pnl_mat[bond_col].corr(pnl_mat[credit_col]))
    rho_be = float(pnl_mat[bond_col].corr(pnl_mat[eq_col]))
    meta["tail_dep_rates_credit_emp_5pct"] = empirical_lower_tail_dependence(
        pnl_mat[bond_col].to_numpy(), pnl_mat[credit_col].to_numpy(), q=0.05
    )
    meta["tail_dep_rates_equity_emp_5pct"] = empirical_lower_tail_dependence(
        pnl_mat[bond_col].to_numpy(), pnl_mat[eq_col].to_numpy(), q=0.05
    )
    meta["tail_dep_rates_credit_t_theory"] = theoretical_t_copula_tail_dep(rho_bc, fitted_df)
    meta["tail_dep_rates_equity_t_theory"] = theoretical_t_copula_tail_dep(rho_be, fitted_df)
    meta["rho_rates_credit"] = rho_bc
    meta["rho_rates_equity"] = rho_be

    if save_outputs:
        out_dir = cfg.output_dir / "m3_var_es"
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(out_dir / "var_es_model_summary.csv", index=False, encoding="utf-8-sig")
        decomp_norm.to_csv(out_dir / "decomp_param_normal_99.csv", index=False, encoding="utf-8-sig")
        decomp_hs.to_csv(out_dir / "decomp_hs_99.csv", index=False, encoding="utf-8-sig")
        decomp_t_mc.to_csv(out_dir / "decomp_t_copula_99.csv", index=False, encoding="utf-8-sig")
        decomp_es.to_csv(out_dir / "decomp_es_975.csv", index=False, encoding="utf-8-sig")
        (out_dir / "m3_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return risk_df, summary_df, meta
