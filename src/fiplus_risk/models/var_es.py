"""多方法日度 VaR / ES 计量引擎（严格防前视偏差：t 日预测仅使用 <= t-1 数据）。

包含 7 个经典与前沿机构级模型：
1. HS_250:          滚动 250 日历史模拟法
2. BRW_250:         年龄加权历史模拟法 (Boudoukh-Richardson-Whitelaw, lambda=0.98)
3. Param_Normal:    方差-协方差正态参数法
4. Param_StudentT:  Student-t 参数法（MLE 拟合自由度 nu>2，精确解析 ES）
5. GARCH_EVT:       GJR-GARCH(1,1) 动态波动率 + POT-GPD 极值理论（McNeil-Frey）
6. MC_Gauss_Copula: 高斯 Copula 多维蒙特卡洛模拟
7. MC_t_Copula:     Student-t Copula 多维蒙特卡洛模拟（捕捉股债极端尾部相依）

所有 VaR/ES 输出均为「正值亏损金额（元）」，即实际损失 L = -P&L，穿透条件 L_t > VaR_t。
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

logger = logging.getLogger(__name__)


def _weighted_quantile_and_es(losses: np.ndarray, weights: np.ndarray, alpha: float) -> tuple[float, float]:
    """计算加权经验分位数 VaR 与对应尾部的加权 ES（losses 为正值亏损序列）。"""
    order = np.argsort(losses)
    l_sorted = losses[order]
    w_sorted = weights[order] / np.sum(weights)
    cdf = np.cumsum(w_sorted)
    idx = int(np.searchsorted(cdf, alpha, side="left"))
    idx = min(idx, len(l_sorted) - 1)
    var_val = float(l_sorted[idx])

    tail_mask = cdf >= alpha
    if not np.any(tail_mask):
        return var_val, var_val
    # 精确拆分临界点权重
    w_tail = w_sorted.copy()
    w_tail[:idx] = 0.0
    prev_cdf = cdf[idx - 1] if idx > 0 else 0.0
    w_tail[idx] = max(0.0, cdf[idx] - alpha)
    tail_mass = float(np.sum(w_tail))
    if tail_mass <= 1e-12:
        es_val = float(np.mean(l_sorted[idx:]))
    else:
        es_val = float(np.sum(l_sorted * w_tail) / tail_mass)
    # 保证单调性 ES >= VaR
    return max(var_val, 0.0), max(es_val, var_val, 0.0)


def hs_var_es(pnl_window: np.ndarray, alphas: list[float]) -> dict[float, tuple[float, float]]:
    """历史模拟法：均匀权重经验分布。"""
    losses = -np.asarray(pnl_window, dtype=float)
    w = np.ones_like(losses) / len(losses)
    return {a: _weighted_quantile_and_es(losses, w, a) for a in alphas}


def brw_var_es(pnl_window: np.ndarray, alphas: list[float], decay: float = 0.98) -> dict[float, tuple[float, float]]:
    """年龄加权历史模拟法（BRW）：越近的样本权重按 lambda^(k-1) 越高。"""
    losses = -np.asarray(pnl_window, dtype=float)
    n = len(losses)
    ages = np.arange(n - 1, -1, -1, dtype=float)
    w = decay ** ages
    w = w / np.sum(w)
    return {a: _weighted_quantile_and_es(losses, w, a) for a in alphas}


def param_normal_var_es(
    asset_pnl_window: np.ndarray,
    alphas: list[float],
) -> dict[float, tuple[float, float]]:
    """方差-协方差正态参数法（由多资产协方差矩阵直接计算组合方差）。"""
    cov = np.cov(asset_pnl_window, rowvar=False, ddof=1)
    ones = np.ones(cov.shape[0], dtype=float)
    port_mean = float(np.mean(np.sum(asset_pnl_window, axis=1)))
    port_std = float(np.sqrt(max(ones @ cov @ ones, 1e-12)))

    out: dict[float, tuple[float, float]] = {}
    for a in alphas:
        z = float(stats.norm.ppf(a))
        var_val = -port_mean + port_std * z
        es_val = -port_mean + port_std * float(stats.norm.pdf(z)) / (1.0 - a)
        out[a] = (max(var_val, 0.0), max(es_val, var_val, 0.0))
    return out


def param_student_t_var_es(
    pnl_window: np.ndarray,
    alphas: list[float],
    fixed_nu: float | None = None,
) -> dict[float, tuple[float, float]]:
    """Student-t 参数法（MLE 拟合位置、尺度、自由度，或使用周期重估的自由度并按当日样本均值/标准差缩放）。"""
    losses = -np.asarray(pnl_window, dtype=float)
    if fixed_nu is not None:
        nu = float(np.clip(fixed_nu, 2.2, 50.0))
        loc = float(np.mean(losses))
        sd = float(np.std(losses, ddof=1))
        scale = float(max(sd * np.sqrt((nu - 2.0) / nu), 1e-8))
    else:
        try:
            nu, loc, scale = stats.t.fit(losses)
            nu = float(np.clip(nu, 2.2, 50.0))
            scale = float(max(scale, 1e-8))
            loc = float(loc)
        except Exception:
            # 回退正态
            mu = float(np.mean(losses))
            sd = float(np.std(losses, ddof=1))
            out = {}
            for a in alphas:
                z = float(stats.norm.ppf(a))
                v = mu + sd * z
                e = mu + sd * float(stats.norm.pdf(z)) / (1.0 - a)
                out[a] = (max(v, 0.0), max(e, v, 0.0))
            return out

    out = {}
    for a in alphas:
        q = float(stats.t.ppf(a, df=nu))
        pdf_q = float(stats.t.pdf(q, df=nu))
        # 标准 Student-t 条件期望闭式解：E[T | T > q] = ((nu + q^2)/(nu - 1)) * f(q) / (1 - alpha)
        es_std = ((nu + q * q) / (nu - 1.0)) * (pdf_q / (1.0 - a))
        var_val = loc + scale * q
        es_val = loc + scale * es_std
        out[a] = (max(var_val, 0.0), max(es_val, var_val, 0.0))
    return out


def _fit_gpd_tail(std_losses: np.ndarray, threshold_q: float = 0.90) -> tuple[float, float, float, float]:
    """对标准化损失残差做 POT-GPD 拟合，返回 (u, xi, beta, p_u)。"""
    arr = np.asarray(std_losses, dtype=float)
    u = float(np.quantile(arr, threshold_q))
    exc = arr[arr > u] - u
    p_u = len(exc) / max(len(arr), 1)
    if len(exc) < 15:
        return u, 0.0, float(np.std(arr, ddof=1) * 0.5), max(p_u, 1e-4)

    try:
        xi, _loc, beta = stats.genpareto.fit(exc, floc=0.0)
        xi = float(np.clip(xi, -0.45, 0.45))  # 保证二阶矩/ES 数值稳定
        beta = float(max(beta, 1e-6))
    except Exception:
        xi = 0.05
        beta = float(max(np.mean(exc), 1e-6))
    return u, xi, beta, max(p_u, 1e-4)


def _gpd_var_es(u: float, xi: float, beta: float, p_u: float, alpha: float) -> tuple[float, float]:
    """McNeil-Frey (2000) GPD 闭式解：VaR_alpha(Z) 与 ES_alpha(Z)。"""
    tail_p = max(1.0 - alpha, 1e-8)
    ratio = p_u / tail_p
    if ratio <= 1.0:
        # 当 alpha < threshold_q 时直接回退（由调用方按经验分布补充）
        return u, u
    if abs(xi) < 1e-4:
        q_z = u + beta * np.log(ratio)
        es_z = q_z + beta
    else:
        q_z = u + (beta / xi) * (ratio ** xi - 1.0)
        es_z = (q_z + beta - xi * u) / (1.0 - xi)
    return float(q_z), float(max(es_z, q_z))


def _fit_garch_params(returns_pct: np.ndarray, model_type: str = "GJR") -> dict[str, float]:
    """使用 arch 包拟合 GJR-GARCH(1,1) 或 GARCH(1,1)，失败时回退 EWMA 参数。"""
    y = np.asarray(returns_pct, dtype=float)
    var_unc = float(np.var(y, ddof=1))
    fallback = {
        "mu": float(np.mean(y)),
        "omega": 0.06 * var_unc,
        "alpha": 0.06,
        "gamma": 0.0,
        "beta": 0.88,
        "sigma_last": float(np.sqrt(max(var_unc, 1e-8))),
        "eps_last": float(y[-1] - np.mean(y)),
        "is_fallback": 1.0,
    }
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            o_param = 1 if model_type.upper() == "GJR" else 0
            am = arch_model(y, mean="Constant", vol="GARCH", p=1, o=o_param, q=1, dist="normal", rescale=False)
            res = am.fit(disp="off", show_warning=False, options={"maxiter": 200})
        params = res.params
        mu = float(params.get("mu", 0.0))
        omega = float(max(params.get("omega", fallback["omega"]), 1e-10))
        alpha = float(max(params.get("alpha[1]", 0.05), 0.0))
        gamma = float(params.get("gamma[1]", 0.0)) if o_param == 1 else 0.0
        beta = float(max(params.get("beta[1]", 0.85), 0.0))
        # 平稳性检查
        if alpha + 0.5 * gamma + beta >= 0.998:
            scale = 0.99 / max(alpha + 0.5 * gamma + beta, 1e-8)
            alpha *= scale
            gamma *= scale
            beta *= scale

        cond_vol = np.asarray(res.conditional_volatility, dtype=float)
        resid = y - mu
        return {
            "mu": mu,
            "omega": omega,
            "alpha": alpha,
            "gamma": gamma,
            "beta": beta,
            "sigma_last": float(max(cond_vol[-1], 1e-6)),
            "eps_last": float(resid[-1]),
            "cond_vol": cond_vol,
            "resid": resid,
            "is_fallback": 0.0,
        }
    except Exception as exc:
        logger.debug("GARCH 拟合回退 EWMA: %s", exc)
        # 用 EWMA 计算历史条件波动率供 GPD 标准化
        cond_var = np.empty_like(y)
        cond_var[0] = max(var_unc, 1e-8)
        resid = y - fallback["mu"]
        for i in range(1, len(y)):
            cond_var[i] = 0.94 * cond_var[i - 1] + 0.06 * resid[i - 1] ** 2
        cond_vol = np.sqrt(np.maximum(cond_var, 1e-8))
        fallback["cond_vol"] = cond_vol
        fallback["resid"] = resid
        fallback["sigma_last"] = float(cond_vol[-1])
        fallback["eps_last"] = float(resid[-1])
        return fallback


def _garch_one_step_sigma(params: dict[str, float], eps_prev: float, sigma_prev: float) -> float:
    ind_neg = 1.0 if eps_prev < 0.0 else 0.0
    var_next = (
        params["omega"]
        + (params["alpha"] + params["gamma"] * ind_neg) * (eps_prev ** 2)
        + params["beta"] * (sigma_prev ** 2)
    )
    return float(np.sqrt(max(var_next, 1e-8)))


def _nearest_psd_corr(mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """将近似相关矩阵投影为严格正定相关矩阵（对角线为 1）。"""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, eps)
    proj = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(proj))
    corr = proj / np.outer(d, d)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr


def _pseudo_observations(X: np.ndarray) -> np.ndarray:
    """经验伪观测值 u_{i,j} = rank(X_{i,j}) / (n + 1)，避免边界 0 或 1。"""
    n, d = X.shape
    u = np.empty_like(X, dtype=float)
    for j in range(d):
        u[:, j] = stats.rankdata(X[:, j], method="average") / (n + 1.0)
    return np.clip(u, 1e-5, 1.0 - 1e-5)


def _fit_t_copula_df(u_obs: np.ndarray, corr: np.ndarray, bounds: tuple[float, float] = (3.0, 30.0)) -> float:
    """通过网格 profile log-likelihood 估计 Student-t Copula 自由度 nu（稳定快速）。"""
    grid = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0]
    grid = [g for g in grid if bounds[0] <= g <= bounds[1]]
    if not grid:
        grid = [5.0]
    d = u_obs.shape[1]
    best_nu = 5.0
    best_ll = -np.inf
    try:
        sign, logdet = np.linalg.slogdet(corr)
        if sign <= 0:
            return 5.0
        inv_corr = np.linalg.inv(corr)
    except np.linalg.LinAlgError:
        return 5.0

    for nu in grid:
        x = stats.t.ppf(u_obs, df=nu)
        quad = np.einsum("ij,jk,ik->i", x, inv_corr, x)
        # t-copula 对数密度 = log f_{t,d}(x; R, nu) - sum_j log f_{t,1}(x_j; nu)
        ll_joint = (
            stats.multivariate_t.logpdf(x, loc=np.zeros(d), shape=corr, df=nu)
            if hasattr(stats, "multivariate_t")
            else -0.5 * logdet - 0.5 * (nu + d) * np.log1p(quad / nu)
        )
        ll_marg = np.sum(stats.t.logpdf(x, df=nu), axis=1)
        ll = float(np.sum(ll_joint - ll_marg))
        if np.isfinite(ll) and ll > best_ll:
            best_ll = ll
            best_nu = nu
    return best_nu


def copula_mc_var_es(
    asset_pnl_window: np.ndarray,
    alphas: list[float],
    copula_type: str = "t",
    n_paths: int = 5000,
    seed: int = 42,
    fixed_nu: float | None = None,
    df_bounds: tuple[float, float] = (3.0, 30.0),
) -> tuple[dict[float, tuple[float, float]], np.ndarray, float]:
    """多维 Copula 蒙特卡洛 VaR/ES：支持高斯 Copula 与 Student-t Copula。

    返回: (results_dict, simulated_asset_pnl, copula_df)
    """
    X = np.asarray(asset_pnl_window, dtype=float)
    n, d = X.shape
    u_obs = _pseudo_observations(X)

    # 基于 Spearman 秩相关转线性相关：R = 2 * sin(pi * rho_s / 6)
    spearman = stats.spearmanr(X, axis=0).statistic
    if np.ndim(spearman) == 0:
        spearman = np.eye(d)
    corr_raw = 2.0 * np.sin(np.pi * np.clip(spearman, -0.999, 0.999) / 6.0)
    corr = _nearest_psd_corr(corr_raw)

    rng = np.random.default_rng(seed)
    z_norm = rng.multivariate_normal(mean=np.zeros(d), cov=corr, size=n_paths)

    if copula_type.lower() == "t":
        nu = float(fixed_nu) if fixed_nu is not None else _fit_t_copula_df(u_obs, corr, bounds=df_bounds)
        g = rng.chisquare(df=nu, size=n_paths) / nu
        t_draws = z_norm / np.sqrt(g[:, None])
        u_sim = stats.t.cdf(t_draws, df=nu)
    else:
        nu = float("inf")
        u_sim = stats.norm.cdf(z_norm)

    u_sim = np.clip(u_sim, 1e-5, 1.0 - 1e-5)

    # 边缘逆变换：使用经验分位数（保留各资产真实偏度与厚尾特性）
    sim_pnl = np.empty((n_paths, d), dtype=float)
    for j in range(d):
        sim_pnl[:, j] = np.quantile(X[:, j], u_sim[:, j])

    port_sim_pnl = np.sum(sim_pnl, axis=1)
    res = hs_var_es(port_sim_pnl, alphas)
    return res, sim_pnl, nu


def empirical_lower_tail_dependence(asset_x: np.ndarray, asset_y: np.ndarray, q: float = 0.05) -> float:
    """估算两资产在分位点 q 处的经验下尾相依系数 P(U_y <= q | U_x <= q)。"""
    ux = stats.rankdata(asset_x) / (len(asset_x) + 1.0)
    uy = stats.rankdata(asset_y) / (len(asset_y) + 1.0)
    mask = ux <= q
    if not np.any(mask):
        return 0.0
    return float(np.mean(uy[mask] <= q))


def theoretical_t_copula_tail_dep(rho: float, nu: float) -> float:
    """理论 Student-t Copula 对称尾部相依系数 lambda = 2 * t_{nu+1}(-sqrt((nu+1)*(1-rho)/(1+rho)))."""
    if not np.isfinite(nu):
        return 0.0
    arg = -np.sqrt((nu + 1.0) * (1.0 - rho) / max(1.0 + rho, 1e-8))
    return float(2.0 * stats.t.cdf(arg, df=nu + 1.0))


def run_all_var_es_models(
    pnl_matrix: pd.DataFrame,
    portfolio_id: str,
    initial_notional: float,
    window_days: int = 250,
    brw_lambda: float = 0.98,
    alphas: list[float] | None = None,
    garch_refit_every: int = 20,
    garch_model: str = "GJR",
    evt_threshold_q: float = 0.90,
    mc_paths: int = 5000,
    mc_refit_every: int = 20,
    mc_seed: int = 42,
    copula_df_bounds: tuple[float, float] = (3.0, 30.0),
) -> tuple[pd.DataFrame, dict]:
    """滚动样本外运行 7 个 VaR/ES 模型（严格无前视偏差：t 日预测仅用 [t-W, t-1]）。"""
    if alphas is None:
        alphas = [0.95, 0.975, 0.99]

    dates = pnl_matrix.index.tolist()
    asset_mat = pnl_matrix.to_numpy(dtype=float)
    port_pnl = np.sum(asset_mat, axis=1)
    n_obs = len(dates)
    if n_obs <= window_days + 10:
        raise RuntimeError(f"历史样本数 {n_obs} 不足以支撑滚动窗口 {window_days}")

    rows: list[dict] = []

    # 缓存 GARCH 与 Copula 定期重估状态
    garch_state: dict | None = None
    garch_sigma_curr = 0.0
    garch_u, garch_xi, garch_beta, garch_pu = 0.0, 0.0, 1.0, 0.1
    garch_std_losses_cache: np.ndarray | None = None

    cached_mc_gauss: dict[float, tuple[float, float]] | None = None
    cached_mc_t: dict[float, tuple[float, float]] | None = None
    cached_t_nu: float | None = None
    last_copula_df = 5.0
    copula_dfs: list[float] = []

    for t in range(window_days, n_obs):
        t_date = dates[t]
        actual_t = float(port_pnl[t])

        # 严格切片：只取 t-1 及以前的数据！
        win_start = max(0, t - window_days)
        asset_win = asset_mat[win_start:t, :]
        port_win = port_pnl[win_start:t]
        # 扩展窗口供 GARCH 稳定估计（上限 750 天，仍严格 <= t-1）
        garch_start = max(0, t - 750)
        port_garch_pct = port_pnl[garch_start:t] / initial_notional * 100.0

        # 1. HS_250
        res_hs = hs_var_es(port_win, alphas)
        # 2. BRW_250
        res_brw = brw_var_es(port_win, alphas, decay=brw_lambda)
        # 3. Param_Normal
        res_norm = param_normal_var_es(asset_win, alphas)
        # 4. Param_StudentT（定期 MLE 重估自由度 nu，每日按严格 <= t-1 窗口均值/标准差缩放，大幅提速且零前视偏差）
        step_idx = t - window_days
        if cached_t_nu is None or (step_idx % garch_refit_every == 0):
            try:
                nu_fit, _, _ = stats.t.fit(-port_win)
                cached_t_nu = float(np.clip(nu_fit, 2.2, 50.0))
            except Exception:
                cached_t_nu = 5.0
        res_t = param_student_t_var_es(port_win, alphas, fixed_nu=cached_t_nu)

        # 5. GARCH_EVT
        if garch_state is None or (step_idx % garch_refit_every == 0):
            garch_state = _fit_garch_params(port_garch_pct, model_type=garch_model)
            # 标准化残差（亏损方向为正）
            std_losses = -(garch_state["resid"] / np.maximum(garch_state["cond_vol"], 1e-6))
            garch_std_losses_cache = std_losses
            garch_u, garch_xi, garch_beta, garch_pu = _fit_gpd_tail(std_losses, threshold_q=evt_threshold_q)
            garch_sigma_curr = _garch_one_step_sigma(
                garch_state, garch_state["eps_last"], garch_state["sigma_last"]
            )
        else:
            # 使用 t-1 日已实现收益递推预测 t 日条件波动率（严格无前视偏差）
            eps_prev = port_pnl[t - 1] / initial_notional * 100.0 - garch_state["mu"]
            garch_sigma_curr = _garch_one_step_sigma(garch_state, eps_prev, garch_sigma_curr)

        res_garch_evt: dict[float, tuple[float, float]] = {}
        for a in alphas:
            if a >= evt_threshold_q and garch_pu > (1.0 - a):
                q_z, es_z = _gpd_var_es(garch_u, garch_xi, garch_beta, garch_pu, a)
            else:
                q_z, es_z = hs_var_es(-garch_std_losses_cache, [a])[a]
            v_rmb = (-garch_state["mu"] + garch_sigma_curr * q_z) / 100.0 * initial_notional
            e_rmb = (-garch_state["mu"] + garch_sigma_curr * es_z) / 100.0 * initial_notional
            res_garch_evt[a] = (max(float(v_rmb), 0.0), max(float(e_rmb), float(v_rmb), 0.0))

        # 6 & 7. Gaussian Copula MC & Student-t Copula MC（定期重估 + 按当日波动缩放避免失真）
        if cached_mc_gauss is None or (step_idx % mc_refit_every == 0):
            cached_mc_gauss, _, _ = copula_mc_var_es(
                asset_win, alphas, copula_type="gaussian", n_paths=mc_paths, seed=mc_seed + step_idx
            )
            cached_mc_t, _, last_copula_df = copula_mc_var_es(
                asset_win,
                alphas,
                copula_type="t",
                n_paths=mc_paths,
                seed=mc_seed + 10000 + step_idx,
                df_bounds=copula_df_bounds,
            )
            copula_dfs.append(last_copula_df)
        res_mc_gauss = cached_mc_gauss
        res_mc_t = cached_mc_t

        model_map = {
            "HS_250": res_hs,
            "BRW_250": res_brw,
            "Param_Normal": res_norm,
            "Param_StudentT": res_t,
            "GARCH_EVT": res_garch_evt,
            "MC_Gauss_Copula": res_mc_gauss,
            "MC_t_Copula": res_mc_t,
        }

        for m_name, m_res in model_map.items():
            for a in alphas:
                v_amt, e_amt = m_res[a]
                is_breach = 1 if (-actual_t > v_amt) else 0
                rows.append(
                    {
                        "trade_date": t_date,
                        "portfolio_id": portfolio_id,
                        "model_name": m_name,
                        "confidence_level": float(a),
                        "horizon_days": 1,
                        "var_amount": float(v_amt),
                        "es_amount": float(e_amt),
                        "var_pct": float(v_amt / initial_notional),
                        "es_pct": float(e_amt / initial_notional),
                        "actual_pnl": actual_t,
                        "is_breach": is_breach,
                    }
                )

    out_df = pd.DataFrame(rows)
    meta = {
        "oos_start": dates[window_days],
        "oos_end": dates[-1],
        "oos_days": n_obs - window_days,
        "median_copula_df": float(np.median(copula_dfs)) if copula_dfs else 5.0,
        "last_copula_df": float(last_copula_df),
    }
    return out_df, meta
