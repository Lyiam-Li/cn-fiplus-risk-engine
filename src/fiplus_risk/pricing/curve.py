"""中债收益率曲线构建、零息利率自举（Bootstrap）与插值引擎。

支持双轨插值校验：
1. 零依赖纯 Python：三次样条零息利率插值（CubicSpline）与对数线性折现因子插值；
2. QuantLib 引擎：ql.ZeroCurve / ql.CubicZeroCurve / ql.LogLinearZeroCurve。
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import QuantLib as ql
from scipy.interpolate import CubicSpline

# 标准关键利率久期（KRD）节点
DEFAULT_KRD_NODES = (1.0, 3.0, 5.0, 10.0)


def _to_ql_date(date_str: str) -> ql.Date:
    d = dt.datetime.strptime(date_str, "%Y-%m-%d").date()
    return ql.Date(d.day, d.month, d.year)


def par_to_zero_curve(
    tenors: np.ndarray,
    par_yields_dec: np.ndarray,
    freq: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """将平价到期收益率曲线（年化小数）近似自举转换为连续复利零息利率曲线。

    对 1Y 以内视作零息票据；对 >=1Y 使用按半年/年付息现金流逐年线性插值平价利率做精确 bootstrap。
    返回: (zero_tenors, zero_rates_cont) —— 均为 1D ndarray。
    """
    order = np.argsort(tenors)
    t_arr = np.asarray(tenors[order], dtype=float)
    y_arr = np.asarray(par_yields_dec[order], dtype=float)

    # 先插值到半年度/年度细网格用于平滑自举
    max_t = float(np.max(t_arr))
    step = 1.0 / freq
    grid_t = []
    cur = step
    while cur <= max_t + 1e-9:
        grid_t.append(round(cur, 6))
        cur += step

    # 合并短端（< step）节点
    for t_val in t_arr:
        if t_val < step - 1e-6:
            grid_t.append(float(t_val))
    grid_t = np.array(sorted(set(grid_t)), dtype=float)

    # 节点平价收益率线性插值（端外常值外推，避免过冲）
    par_grid = np.interp(grid_t, t_arr, y_arr)

    df_map: dict[float, float] = {}
    zero_map: dict[float, float] = {}

    for t_val, c_rate in zip(grid_t, par_grid):
        if t_val <= step + 1e-9:
            # 单期贴现: DF = 1 / (1 + c * t)
            df_t = 1.0 / (1.0 + c_rate * t_val)
        else:
            # 多期平价债: sum_{j=1..m-1} (c/freq)*DF(t_j) + (1 + c/freq)*DF(t) = 1
            n_periods = int(round(t_val * freq))
            pv_coupons = 0.0
            for j in range(1, n_periods):
                tj = round(j / freq, 6)
                if tj in df_map:
                    df_j = df_map[tj]
                else:
                    # 按已解折现因子对数线性插值
                    known_t = np.array(sorted(df_map.keys()))
                    known_log_df = np.log([df_map[k] for k in known_t])
                    df_j = float(np.exp(np.interp(tj, known_t, known_log_df)))
                pv_coupons += (c_rate / freq) * df_j
            df_t = (1.0 - pv_coupons) / (1.0 + c_rate / freq)
            df_t = max(df_t, 1e-6)

        df_map[float(t_val)] = df_t
        zero_map[float(t_val)] = -float(np.log(df_t)) / float(t_val)

    # 回到原始输入节点（取精确自举或对数线性插值 DF 对应的零息利率）
    known_t = np.array(sorted(df_map.keys()), dtype=float)
    known_z = np.array([zero_map[k] for k in known_t], dtype=float)
    out_z = np.interp(t_arr, known_t, known_z)
    return t_arr, out_z


@dataclass(frozen=True)
class YieldCurveSnapshot:
    """单日收益率曲线快照（含国债无风险零息曲线与 AAA 3Y 信用利差）。"""

    trade_date: str
    tenors: np.ndarray
    par_yields_dec: np.ndarray       # 中债国债平价收益率（小数，如 0.0285）
    zero_rates_cont: np.ndarray      # 连续复利零息利率（小数）
    credit_spread_3y_dec: float      # AAA_MTN(3Y) - CGB(3Y) 信用利差（小数）
    interp_method: str = "cubic_spline"

    @classmethod
    def from_raw(
        cls,
        trade_date: str,
        cgb_tenors: np.ndarray,
        cgb_ytm_pct: np.ndarray,
        aaa_3y_pct: float | None = None,
        interp_method: str = "cubic_spline",
    ) -> "YieldCurveSnapshot":
        order = np.argsort(cgb_tenors)
        t_arr = np.asarray(cgb_tenors[order], dtype=float)
        y_dec = np.asarray(cgb_ytm_pct[order], dtype=float) / 100.0
        _, z_cont = par_to_zero_curve(t_arr, y_dec, freq=1)
        cgb_3y = float(np.interp(3.0, t_arr, y_dec))
        spread_3y = (float(aaa_3y_pct) / 100.0 - cgb_3y) if aaa_3y_pct is not None else 0.0
        return cls(
            trade_date=trade_date,
            tenors=t_arr,
            par_yields_dec=y_dec,
            zero_rates_cont=z_cont,
            credit_spread_3y_dec=spread_3y,
            interp_method=interp_method,
        )

    def zero_rate(self, t: float | np.ndarray, spread_add_dec: float = 0.0) -> float | np.ndarray:
        """返回任意期限 t（年）的连续复利零息利率。"""
        t_arr = np.asarray(t, dtype=float)
        t_clip = np.clip(t_arr, float(self.tenors[0]), float(self.tenors[-1]))

        if self.interp_method == "log_linear":
            log_df_nodes = -self.zero_rates_cont * self.tenors
            # 插入 (0, 0) 锚点
            x_nodes = np.concatenate([[0.0], self.tenors])
            y_nodes = np.concatenate([[0.0], log_df_nodes])
            log_df = np.interp(t_clip, x_nodes, y_nodes)
            z = np.where(t_clip > 0, -log_df / t_clip, self.zero_rates_cont[0])
        else:
            cs = CubicSpline(self.tenors, self.zero_rates_cont, bc_type="natural")
            z = cs(t_clip)

        z = z + spread_add_dec
        return float(z) if np.ndim(t) == 0 else z

    def discount_factor(self, t: float | np.ndarray, spread_add_dec: float = 0.0) -> float | np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        z = self.zero_rate(t_arr, spread_add_dec=spread_add_dec)
        df = np.exp(-z * t_arr)
        return float(df) if np.ndim(t) == 0 else df

    def par_yield_at(self, tenor: float) -> float:
        return float(np.interp(tenor, self.tenors, self.par_yields_dec))

    def with_parallel_shift(self, shift_bps: float, credit_spread_shift_bps: float = 0.0) -> "YieldCurveSnapshot":
        shift_dec = shift_bps / 10000.0
        return YieldCurveSnapshot(
            trade_date=self.trade_date,
            tenors=self.tenors.copy(),
            par_yields_dec=self.par_yields_dec + shift_dec,
            zero_rates_cont=self.zero_rates_cont + shift_dec,
            credit_spread_3y_dec=self.credit_spread_3y_dec + credit_spread_shift_bps / 10000.0,
            interp_method=self.interp_method,
        )

    def with_node_shifts(
        self,
        node_shifts_bps: dict[float, float],
        credit_spread_shift_bps: float = 0.0,
    ) -> "YieldCurveSnapshot":
        """按关键期限分段线性帽函数（hat basis）施加曲线形变冲击。

        关键性质：当所有 KRD 节点同时施加 +1bp 时，各节点帽函数权重之和严格恒等于 1，
        即等价于整条曲线平行上移 +1bp（保证 sum(KRD) = 有效久期）。
        """
        nodes = sorted(node_shifts_bps.keys())
        shifts_dec = np.array([node_shifts_bps[k] / 10000.0 for k in nodes], dtype=float)
        # np.interp 在端外自动常值外推，因此当所有节点同为 +1bp 时，所有期限均精确 +1bp
        delta_z = np.interp(self.tenors, np.array(nodes, dtype=float), shifts_dec)
        return YieldCurveSnapshot(
            trade_date=self.trade_date,
            tenors=self.tenors.copy(),
            par_yields_dec=self.par_yields_dec + delta_z,
            zero_rates_cont=self.zero_rates_cont + delta_z,
            credit_spread_3y_dec=self.credit_spread_3y_dec + credit_spread_shift_bps / 10000.0,
            interp_method=self.interp_method,
        )

    def to_quantlib_curve(
        self,
        spread_add_dec: float = 0.0,
        eval_date: ql.Date | None = None,
    ) -> ql.YieldTermStructureHandle:
        """构造 QuantLib 零息曲线句柄（与零依赖曲线使用完全相同的折现锚点）。"""
        ref_date = eval_date or _to_ql_date(self.trade_date)
        ql.Settings.instance().evaluationDate = ref_date

        day_counter = ql.Actual365Fixed()
        dates = [ref_date]
        rates = [float(self.zero_rates_cont[0] + spread_add_dec)]

        # 以 365 天/年映射精确期限，避免闰年导致的微小差异（与解析定价器严格对齐）
        for t_val, z_val in zip(self.tenors, self.zero_rates_cont):
            n_days = max(1, int(round(float(t_val) * 365.0)))
            d_i = ref_date + ql.Period(n_days, ql.Days)
            if d_i <= dates[-1]:
                continue
            dates.append(d_i)
            rates.append(float(z_val + spread_add_dec))

        if self.interp_method == "log_linear":
            # 由零息利率直接计算折现因子构建 LogLinear DiscountCurve
            dfs = [1.0]
            for d_i, r_i in zip(dates[1:], rates[1:]):
                yf = day_counter.yearFraction(ref_date, d_i)
                dfs.append(float(np.exp(-r_i * yf)))
            ts = ql.DiscountCurve(dates, dfs, day_counter)
        else:
            ts = ql.CubicZeroCurve(dates, rates, day_counter, ql.NullCalendar(), ql.Cubic(), ql.Continuous, ql.Annual)
        ts.enableExtrapolation()
        return ql.YieldTermStructureHandle(ts)


def key_rate_hat_weights(tenors: np.ndarray, krd_nodes: tuple[float, ...] = DEFAULT_KRD_NODES) -> dict[float, np.ndarray]:
    """生成关键期限帽函数权重矩阵，保证对每个期限 t 有 sum_k w_k(t) == 1.0。"""
    nodes = np.asarray(sorted(krd_nodes), dtype=float)
    weights: dict[float, np.ndarray] = {}
    for idx, k in enumerate(nodes):
        basis = np.zeros_like(nodes)
        basis[idx] = 1.0
        weights[float(k)] = np.interp(tenors, nodes, basis)
    return weights
