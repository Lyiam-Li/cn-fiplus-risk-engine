"""手写巴塞尔协议市场风险事后检验引擎（无黑箱依赖，严格与 scipy.stats.chi2 对齐）。

包含：
1. Kupiec POF 失败频率似然比检验 (LR_pof ~ chi2(1))
2. Christoffersen 独立性检验 (LR_ind ~ chi2(1))
3. Christoffersen 条件覆盖联合检验 (LR_cc = LR_pof + LR_ind ~ chi2(2))
4. Basel II/2.5 交通灯分级（绿区 0-4 / 黄区 5-9 / 红区 >=10）及资本乘数 k in [3.0, 4.0]
5. Acerbi-Szekely (2014) ES 事后检验 (Z1 条件检验 & Z2 无条件联合检验 + Bootstrap p 值)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _safe_xlogy(x: float, y: float) -> float:
    if x <= 0.0:
        return 0.0
    if y <= 0.0:
        return -1e12
    return float(x * np.log(y))


def kupiec_pof_test(breaches: np.ndarray | list[int], alpha: float = 0.99) -> dict[str, float]:
    """Kupiec (1995) Proportion of Failures (POF) 似然比检验。"""
    b = np.asarray(breaches, dtype=int)
    n = int(len(b))
    x = int(np.sum(b))
    p0 = 1.0 - float(alpha)
    p_hat = x / max(n, 1)

    log_l0 = _safe_xlogy(n - x, 1.0 - p0) + _safe_xlogy(x, p0)
    log_l1 = _safe_xlogy(n - x, 1.0 - p_hat) + _safe_xlogy(x, p_hat)
    lr_pof = max(0.0, -2.0 * (log_l0 - log_l1))
    p_val = float(1.0 - stats.chi2.cdf(lr_pof, df=1))

    return {
        "n_obs": n,
        "breaches": x,
        "obs_rate": p_hat,
        "exp_rate": p0,
        "lr_pof": float(lr_pof),
        "p_value_pof": p_val,
        "pass_5pct_pof": 1.0 if p_val >= 0.05 else 0.0,
    }


def christoffersen_independence_test(breaches: np.ndarray | list[int]) -> dict[str, float]:
    """Christoffersen (1998) 马尔可夫一阶穿透独立性似然比检验。"""
    b = np.asarray(breaches, dtype=int)
    if len(b) < 2:
        return {
            "n00": 0, "n01": 0, "n10": 0, "n11": 0,
            "pi01": 0.0, "pi11": 0.0,
            "lr_ind": 0.0, "p_value_ind": 1.0, "pass_5pct_ind": 1.0,
        }

    prev = b[:-1]
    curr = b[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))

    n0 = n00 + n01
    n1 = n10 + n11
    total = n0 + n1

    pi = (n01 + n11) / max(total, 1)
    pi01 = n01 / n0 if n0 > 0 else 0.0
    pi11 = n11 / n1 if n1 > 0 else 0.0

    log_l0 = _safe_xlogy(n00 + n10, 1.0 - pi) + _safe_xlogy(n01 + n11, pi)
    log_l1 = (
        _safe_xlogy(n00, 1.0 - pi01)
        + _safe_xlogy(n01, pi01)
        + _safe_xlogy(n10, 1.0 - pi11)
        + _safe_xlogy(n11, pi11)
    )
    lr_ind = max(0.0, -2.0 * (log_l0 - log_l1))
    p_val = float(1.0 - stats.chi2.cdf(lr_ind, df=1))

    return {
        "n00": n00, "n01": n01, "n10": n10, "n11": n11,
        "pi01": float(pi01),
        "pi11": float(pi11),
        "lr_ind": float(lr_ind),
        "p_value_ind": p_val,
        "pass_5pct_ind": 1.0 if p_val >= 0.05 else 0.0,
    }


def christoffersen_cc_test(breaches: np.ndarray | list[int], alpha: float = 0.99) -> dict[str, float]:
    """Christoffersen 条件覆盖联合检验：LR_cc = LR_pof + LR_ind ~ chi2(2)。"""
    pof = kupiec_pof_test(breaches, alpha=alpha)
    ind = christoffersen_independence_test(breaches)
    lr_cc = float(pof["lr_pof"] + ind["lr_ind"])
    p_val_cc = float(1.0 - stats.chi2.cdf(lr_cc, df=2))
    out = {**pof, **ind}
    out.update(
        {
            "lr_cc": lr_cc,
            "p_value_cc": p_val_cc,
            "pass_5pct_cc": 1.0 if p_val_cc >= 0.05 else 0.0,
        }
    )
    return out


def basel_traffic_light(breaches_250: int) -> tuple[str, float]:
    """巴塞尔市场风险内部模型法（99% 单日 VaR，滚动 250 交易日）交通灯与资本乘数。"""
    x = int(breaches_250)
    if x <= 4:
        return "GREEN", 3.00
    if x == 5:
        return "YELLOW", 3.40
    if x == 6:
        return "YELLOW", 3.50
    if x == 7:
        return "YELLOW", 3.65
    if x == 8:
        return "YELLOW", 3.75
    if x == 9:
        return "YELLOW", 3.85
    return "RED", 4.00


def acerbi_szekely_es_test(
    actual_pnl: np.ndarray,
    var_series: np.ndarray,
    es_series: np.ndarray,
    alpha: float = 0.975,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Acerbi-Szekely (2014) Expected Shortfall 事后检验（Z1 条件检验与 Z2 联合无条件检验）。

    约定：actual_pnl 亏损为负，loss = -actual_pnl；var_series, es_series 均为正值亏损额。
    在原假设（模型精确刻画尾部分布）下 E[Z1] = 0、E[Z2] = 0；显著为负说明低估尾部风险。
    """
    losses = -np.asarray(actual_pnl, dtype=float)
    v = np.asarray(var_series, dtype=float)
    es = np.maximum(np.asarray(es_series, dtype=float), 1e-6)
    n = len(losses)
    exc = (losses > v).astype(float)
    n_exc = float(np.sum(exc))

    # Z1 = (sum_{t} (L_t / ES_t) * I_t) / N_exc - 1  （论文原文取负号使低估为负）
    # 这里采用标准符号：Z1 = 1 - (sum (L_t / ES_t) * I_t) / N_exc  => E[Z1]=0, Z1<0 表示实际亏损大于预测 ES
    if n_exc > 0:
        ratios = losses / es
        z1 = float(1.0 - np.sum(ratios * exc) / n_exc)
    else:
        z1 = float("nan")

    # Z2 = 1 - (1 / (N * (1 - alpha))) * sum_t (L_t / ES_t) * I_t
    p_tail = 1.0 - float(alpha)
    contrib = (losses / es) * exc / p_tail
    z2 = float(1.0 - np.mean(contrib))

    # 基于非参数 bootstrap 估计左尾（低估风险）p 值：将样本中心化到 0（H0: E[Z2] = 0）
    rng = np.random.default_rng(seed)
    centered = contrib - float(np.mean(contrib))
    boot_stats = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        # 检验 H0: E[Z2] >= 0 vs H1: E[Z2] < 0 (模型低估尾部风险)
        boot_stats[i] = -float(np.mean(centered[idx]))
    p_val_z2_lower = float(np.mean(boot_stats <= z2))

    # 简单标准正态近似供参考
    se_z2 = float(np.std(contrib, ddof=1) / np.sqrt(max(n, 1)))
    z2_tstat = z2 / se_z2 if se_z2 > 1e-12 else 0.0

    return {
        "es_alpha": float(alpha),
        "n_obs": int(n),
        "n_breaches": int(n_exc),
        "z1_stat": z1,
        "z2_stat": z2,
        "z2_se": se_z2,
        "z2_tstat": float(z2_tstat),
        "p_value_z2_lower": p_val_z2_lower,
        "pass_5pct_es": 1.0 if p_val_z2_lower >= 0.05 else 0.0,
    }


def run_all_backtests(risk_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """对全部模型执行 99% VaR 巴塞尔全套检验 + 97.5% ES Acerbi-Szekely 检验 + 滚动 250 日交通灯。"""
    bt_rows = []
    es_rows = []
    tl_rows = []

    # 1. 99% VaR Kupiec + Christoffersen + 全样本最后 250 日交通灯
    r99 = risk_df[(risk_df["horizon_days"] == 1) & (np.abs(risk_df["confidence_level"] - 0.99) < 1e-6)]
    for m_name, grp in r99.groupby("model_name", sort=True):
        grp = grp.sort_values("trade_date")
        b = grp["is_breach"].to_numpy(dtype=int)
        res = christoffersen_cc_test(b, alpha=0.99)
        last_250 = int(np.sum(b[-250:])) if len(b) >= 250 else int(np.sum(b))
        zone_latest, mult_latest = basel_traffic_light(last_250)

        # 滚动 250 日交通灯分布
        if len(b) >= 250:
            s = pd.Series(b).rolling(250).sum().dropna().to_numpy(dtype=int)
            zones = [basel_traffic_light(int(x))[0] for x in s]
            pct_green = float(np.mean([z == "GREEN" for z in zones]))
            pct_yellow = float(np.mean([z == "YELLOW" for z in zones]))
            pct_red = float(np.mean([z == "RED" for z in zones]))
            max_250 = int(np.max(s))
        else:
            pct_green, pct_yellow, pct_red, max_250 = 1.0, 0.0, 0.0, last_250

        res.update(
            {
                "model_name": m_name,
                "confidence_level": 0.99,
                "latest_250_breaches": last_250,
                "latest_zone": zone_latest,
                "latest_multiplier_k": mult_latest,
                "max_rolling_250_breaches": max_250,
                "pct_days_green": pct_green,
                "pct_days_yellow": pct_yellow,
                "pct_days_red": pct_red,
            }
        )
        bt_rows.append(res)

        # 写入滚动交通灯明细
        if len(grp) >= 250:
            roll_sum = grp["is_breach"].rolling(250).sum()
            for dt_val, val in zip(grp["trade_date"], roll_sum):
                if pd.isna(val):
                    continue
                z_val, k_val = basel_traffic_light(int(val))
                tl_rows.append(
                    {
                        "trade_date": dt_val,
                        "model_name": m_name,
                        "rolling_breaches_250": int(val),
                        "basel_zone": z_val,
                        "multiplier_k": k_val,
                    }
                )

    # 2. 97.5% ES Acerbi-Szekely 检验
    r975 = risk_df[(risk_df["horizon_days"] == 1) & (np.abs(risk_df["confidence_level"] - 0.975) < 1e-6)]
    for m_name, grp in r975.groupby("model_name", sort=True):
        grp = grp.sort_values("trade_date")
        es_res = acerbi_szekely_es_test(
            actual_pnl=grp["actual_pnl"].to_numpy(dtype=float),
            var_series=grp["var_amount"].to_numpy(dtype=float),
            es_series=grp["es_amount"].to_numpy(dtype=float),
            alpha=0.975,
        )
        es_res["model_name"] = m_name
        es_rows.append(es_res)

    return pd.DataFrame(bt_rows), pd.DataFrame(es_rows), pd.DataFrame(tl_rows)
