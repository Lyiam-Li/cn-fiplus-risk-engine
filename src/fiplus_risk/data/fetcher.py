"""基于 AKShare 的中债国债/AAA信用债收益率曲线与 ETF 行情采集模块。

所有接口均支持本地 CSV 缓存（data/raw/），确保复现不依赖实时网络。
严格遵循防前视偏差原则：日历对齐缺失日期仅允许向前填充（ffill），绝不使用 bfill。
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import shutil
import time
from pathlib import Path
from typing import Callable

import akshare as ak
import numpy as np
import pandas as pd

from fiplus_risk.config import InstrumentConfig, ProjectConfig
from fiplus_risk.data.db import get_connection, init_db, upsert_dataframe

logger = logging.getLogger(__name__)

# 中债曲线名称 -> 标准内部编码
CURVE_NAME_MAP = {
    "中债国债收益率曲线": "CGB",
    "中债中短期票据收益率曲线(AAA)": "AAA_MTN",
}

# 中债列名称 -> 期限（年）
TENOR_COL_MAP = {
    "3月": 0.25,
    "6月": 0.50,
    "1年": 1.0,
    "3年": 3.0,
    "5年": 5.0,
    "7年": 7.0,
    "10年": 10.0,
    "30年": 30.0,
}


def _retry_call(func: Callable[[], pd.DataFrame], desc: str, retries: int = 3, delay: float = 0.8) -> pd.DataFrame:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            df = func()
            if df is None or df.empty:
                raise ValueError(f"{desc} 返回空数据")
            time.sleep(0.35)
            return df
        except Exception as exc:
            last_err = exc
            wait = delay * (2 ** (attempt - 1))
            logger.warning("%s 第 %d/%d 次请求失败 (%s)，%.1fs 后重试...", desc, attempt, retries, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"{desc} 多次请求均失败: {last_err}")


def _load_or_fetch_csv(
    cache_path: Path,
    fetch_fn: Callable[[], pd.DataFrame],
    desc: str,
    use_cache: bool = False,
    fallback_path: Path | None = None,
) -> pd.DataFrame:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if use_cache and cache_path.exists():
        return pd.read_csv(cache_path)

    if fallback_path is not None and fallback_path.exists() and not cache_path.exists():
        if use_cache:
            shutil.copy2(fallback_path, cache_path)
            logger.info("复用项目一本地缓存: %s -> %s", fallback_path, cache_path)
            return pd.read_csv(cache_path)

    try:
        df = _retry_call(fetch_fn, desc=desc)
        df.to_csv(cache_path, index=False, encoding="utf-8-sig")
        return df
    except Exception as exc:
        if cache_path.exists():
            logger.warning("%s 在线抓取失败，回退使用已有缓存 %s (%s)", desc, cache_path, exc)
            return pd.read_csv(cache_path)
        if fallback_path is not None and fallback_path.exists():
            shutil.copy2(fallback_path, cache_path)
            logger.warning("%s 在线抓取失败，回退复用项目一缓存 %s (%s)", desc, fallback_path, exc)
            return pd.read_csv(cache_path)
        raise


def build_dim_instrument_df(cfg: ProjectConfig) -> pd.DataFrame:
    rows = []
    for inst in cfg.portfolio:
        rows.append(
            {
                "instrument_id": inst.instrument_id,
                "name": inst.name,
                "asset_class": inst.asset_class,
                "valuation_type": inst.valuation_type,
                "tenor_years": inst.tenor_years,
                "coupon_freq": inst.coupon_freq,
                "target_weight": inst.weight,
                "target_notional": cfg.initial_notional * inst.weight,
                "curve_name": inst.curve_name,
                "day_count": inst.day_count,
            }
        )
    return pd.DataFrame(rows)


def fetch_trade_calendar(
    raw_dir: Path,
    fallback_dir: Path,
    start_date: str,
    end_date: str | None = None,
    use_cache: bool = False,
) -> pd.DataFrame:
    raw = _load_or_fetch_csv(
        raw_dir / "trade_calendar.csv",
        ak.tool_trade_date_hist_sina,
        desc="A股交易日历",
        use_cache=use_cache,
        fallback_path=fallback_dir / "trade_calendar.csv",
    )
    dates = pd.to_datetime(raw["trade_date"]).sort_values().drop_duplicates()
    today_str = end_date or dt.date.today().strftime("%Y-%m-%d")
    dates = dates[(dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(today_str))]

    df = pd.DataFrame({"dt": dates}).reset_index(drop=True)
    df["trade_date"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["is_open"] = 1

    iso = df["dt"].dt.isocalendar()
    df["yw"] = iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)
    df["ym"] = df["dt"].dt.to_period("M").astype(str)
    df["yq"] = df["dt"].dt.to_period("Q").astype(str)

    df["is_week_end"] = (df["yw"] != df["yw"].shift(-1)).astype(int)
    df["is_month_end"] = (df["ym"] != df["ym"].shift(-1)).astype(int)
    df["is_quarter_end"] = (df["yq"] != df["yq"].shift(-1)).astype(int)
    df["prev_trade_date"] = df["trade_date"].shift(1)
    df["next_trade_date"] = df["trade_date"].shift(-1)

    return df[
        ["trade_date", "is_open", "is_week_end", "is_month_end", "is_quarter_end", "prev_trade_date", "next_trade_date"]
    ]


def fetch_chinabond_curves(
    raw_dir: Path,
    trade_dates: pd.Series,
    start_date: str,
    end_date: str | None = None,
    use_cache: bool = False,
) -> pd.DataFrame:
    """按年分段拉取中债国债与 AAA 中短票收益率曲线，并严格前向填充对齐交易日历。"""
    s_dt = dt.datetime.strptime(start_date, "%Y-%m-%d").date()
    e_dt = dt.datetime.strptime(end_date, "%Y-%m-%d").date() if end_date else dt.date.today()

    chunks: list[pd.DataFrame] = []
    for year in range(s_dt.year, e_dt.year + 1):
        y_start = max(s_dt, dt.date(year, 1, 1))
        y_end = min(e_dt, dt.date(year, 12, 31))
        if y_start > y_end:
            continue
        cache_path = raw_dir / f"chinabond_yield_{year}.csv"
        s_str = y_start.strftime("%Y%m%d")
        e_str = y_end.strftime("%Y%m%d")
        df_y = _load_or_fetch_csv(
            cache_path,
            lambda s=s_str, e=e_str: ak.bond_china_yield(start_date=s, end_date=e),
            desc=f"中债收益率曲线 {year}",
            use_cache=use_cache,
        )
        chunks.append(df_y)

    raw = pd.concat(chunks, ignore_index=True)
    # 兼容不同 akshare 版本的列名
    curve_col = "曲线名称" if "曲线名称" in raw.columns else raw.columns[0]
    date_col = "日期" if "日期" in raw.columns else raw.columns[1]

    raw["trade_date"] = pd.to_datetime(raw[date_col]).dt.strftime("%Y-%m-%d")
    raw["curve_name"] = raw[curve_col].astype(str).str.strip().map(CURVE_NAME_MAP)
    raw = raw.dropna(subset=["curve_name"])

    records: list[pd.DataFrame] = []
    for col_name, tenor in TENOR_COL_MAP.items():
        if col_name not in raw.columns:
            continue
        sub = raw[["trade_date", "curve_name", col_name]].copy()
        sub = sub.rename(columns={col_name: "ytm_pct"})
        sub["ytm_pct"] = pd.to_numeric(sub["ytm_pct"], errors="coerce")
        sub["tenor_years"] = float(tenor)
        sub = sub.dropna(subset=["ytm_pct"])
        records.append(sub)

    if not records:
        raise RuntimeError("未能从 ak.bond_china_yield 解析出任何有效收益率曲线数据")

    long_df = pd.concat(records, ignore_index=True)
    long_df = long_df.drop_duplicates(subset=["trade_date", "curve_name", "tenor_years"], keep="last")

    # 按交易日历对齐：仅向前填充（严禁 bfill 未来信息），并剔除首次有效曲线之前的日期
    cal_dates = sorted(trade_dates.astype(str).unique().tolist())
    aligned_parts: list[pd.DataFrame] = []

    for curve_name in ["CGB", "AAA_MTN"]:
        c_df = long_df[long_df["curve_name"] == curve_name]
        if c_df.empty:
            logger.warning("曲线 %s 缺失数据", curve_name)
            continue
        piv = c_df.pivot(index="trade_date", columns="tenor_years", values="ytm_pct").sort_index()
        # 联合交易日与银行间日后再 ffill，最后截取 A 股交易日，避免跨周末/长假丢失最新值
        full_idx = sorted(set(piv.index).union(cal_dates))
        piv_ff = piv.reindex(full_idx).ffill().reindex(cal_dates)
        # 保留至少有一个期限有效的值
        piv_ff = piv_ff.dropna(how="all")

        melted = piv_ff.reset_index().rename(columns={"index": "trade_date"}).melt(
            id_vars=["trade_date"], var_name="tenor_years", value_name="ytm_pct"
        )
        melted = melted.dropna(subset=["ytm_pct"])
        melted["curve_name"] = curve_name
        melted["tenor_years"] = melted["tenor_years"].astype(float)
        melted["source"] = "akshare_chinabond"
        aligned_parts.append(melted[["trade_date", "curve_name", "tenor_years", "ytm_pct", "source"]])

    out = pd.concat(aligned_parts, ignore_index=True)
    out = out.sort_values(["trade_date", "curve_name", "tenor_years"]).reset_index(drop=True)
    return out


def _sina_symbol(etf_code: str) -> str:
    prefix = "sz" if etf_code.startswith(("15", "16")) else "sh"
    return f"{prefix}{etf_code}"


def _extract_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"无法在列 {list(df.columns)} 中找到 {candidates}")


def fetch_etf_daily(
    inst: InstrumentConfig,
    raw_dir: Path,
    fallback_dir: Path,
    trade_dates: pd.Series,
    use_cache: bool = False,
) -> pd.DataFrame:
    """采集单只 ETF 场内行情与官方净值，并用累计单位净值/净值日涨幅重建无分红跳空全收益 adj_close。"""
    code = inst.instrument_id

    px = _load_or_fetch_csv(
        raw_dir / f"etf_px_{code}.csv",
        lambda: ak.fund_etf_hist_sina(symbol=_sina_symbol(code)),
        desc=f"ETF行情 {code}",
        use_cache=use_cache,
        fallback_path=fallback_dir / f"etf_px_{code}.csv",
    )
    px_date_col = _extract_col(px, ["date", "日期"])
    px["trade_date"] = pd.to_datetime(px[px_date_col]).dt.strftime("%Y-%m-%d")
    for col in ["open", "high", "low", "close", "volume"]:
        if col in px.columns:
            px[col] = pd.to_numeric(px[col], errors="coerce")
    if "amount" in px.columns:
        px["amount"] = pd.to_numeric(px["amount"], errors="coerce")
    else:
        px["amount"] = px["close"] * px["volume"]
    px = px.sort_values("trade_date").drop_duplicates("trade_date", keep="last")

    nav = _load_or_fetch_csv(
        raw_dir / f"etf_nav_{code}.csv",
        lambda: ak.fund_open_fund_info_em(symbol=code, indicator="单位净值走势"),
        desc=f"ETF单位净值 {code}",
        use_cache=use_cache,
        fallback_path=fallback_dir / f"etf_nav_{code}.csv",
    )
    nav_date_col = _extract_col(nav, ["净值日期", "date"])
    nav_val_col = _extract_col(nav, ["单位净值", "unit_nav"])
    nav_ret_col = next((c for c in ["日增长率", "daily_return"] if c in nav.columns), None)
    nav["trade_date"] = pd.to_datetime(nav[nav_date_col]).dt.strftime("%Y-%m-%d")
    nav["unit_nav"] = pd.to_numeric(nav[nav_val_col], errors="coerce")
    if nav_ret_col is not None:
        nav["nav_pct"] = pd.to_numeric(
            nav[nav_ret_col].astype(str).str.replace("%", "", regex=False), errors="coerce"
        ) / 100.0
    else:
        nav["nav_pct"] = np.nan
    nav = nav.sort_values("trade_date").drop_duplicates("trade_date", keep="last")

    acc = _load_or_fetch_csv(
        raw_dir / f"etf_acc_{code}.csv",
        lambda: ak.fund_open_fund_info_em(symbol=code, indicator="累计净值走势"),
        desc=f"ETF累计净值 {code}",
        use_cache=use_cache,
        fallback_path=fallback_dir / f"etf_acc_{code}.csv",
    )
    acc_date_col = _extract_col(acc, ["净值日期", "date"])
    acc_val_col = _extract_col(acc, ["累计净值", "acc_nav"])
    acc["trade_date"] = pd.to_datetime(acc[acc_date_col]).dt.strftime("%Y-%m-%d")
    acc["acc_nav"] = pd.to_numeric(acc[acc_val_col], errors="coerce")
    acc = acc.sort_values("trade_date").drop_duplicates("trade_date", keep="last")

    # 合并到交易日历，仅向前填充
    cal = pd.DataFrame({"trade_date": sorted(trade_dates.astype(str).unique().tolist())})
    m = cal.merge(px[["trade_date", "close", "volume", "amount"]], on="trade_date", how="left")
    m = m.merge(nav[["trade_date", "unit_nav", "nav_pct"]], on="trade_date", how="left")
    m = m.merge(acc[["trade_date", "acc_nav"]], on="trade_date", how="left")

    # 对缺失的场内/净值数据仅做 ffill
    for col in ["close", "unit_nav", "acc_nav"]:
        m[col] = m[col].ffill()
    m["volume"] = m["volume"].fillna(0.0)
    m["amount"] = m["amount"].fillna(0.0)

    # 优先使用官方单位净值日增长率重建向后累乘的全收益净值序列（避免拆份和分红跳空）
    raw_ret = m["nav_pct"].copy()
    fallback_ret = m["close"].pct_change(fill_method=None)
    use_ret = raw_ret.where(raw_ret.notna() & (raw_ret.abs() < 0.25), fallback_ret)
    # 极端异常值防御（如未复权拆份）
    use_ret = use_ret.fillna(0.0).clip(-0.20, 0.20)
    # 首日收益设为 0
    if not use_ret.empty:
        use_ret.iloc[0] = 0.0

    m["daily_return"] = use_ret
    m["adj_close"] = (1.0 + m["daily_return"]).cumprod()
    if m["unit_nav"].notna().any():
        first_nav = float(m["unit_nav"].dropna().iloc[0])
        m["adj_close"] = m["adj_close"] * first_nav

    m["instrument_id"] = code
    return m[["trade_date", "instrument_id", "close", "adj_close", "unit_nav", "acc_nav", "daily_return", "volume", "amount"]]


def fetch_and_load_all(cfg: ProjectConfig, use_cache: bool = False) -> dict[str, int]:
    """初始化数据库并完成全部基础维度与市场事实表的采集落库。"""
    init_db(cfg.db_path, cfg.schema_path)
    counts: dict[str, int] = {}

    dim_inst = build_dim_instrument_df(cfg)
    cal_df = fetch_trade_calendar(
        raw_dir=cfg.raw_dir,
        fallback_dir=cfg.fallback_project1_raw_dir,
        start_date=cfg.start_date,
        end_date=cfg.end_date,
        use_cache=use_cache,
    )
    curves_df = fetch_chinabond_curves(
        raw_dir=cfg.raw_dir,
        trade_dates=cal_df["trade_date"],
        start_date=cfg.start_date,
        end_date=cfg.end_date,
        use_cache=use_cache,
    )

    # 截取曲线与交易日历的共同起点（杜绝首日曲线缺失造成的 bfill 诱惑）
    cgb_dates = set(curves_df[curves_df["curve_name"] == "CGB"]["trade_date"])
    aaa_dates = set(curves_df[curves_df["curve_name"] == "AAA_MTN"]["trade_date"])
    common_start = min(cgb_dates & aaa_dates)
    cal_df = cal_df[cal_df["trade_date"] >= common_start].reset_index(drop=True)
    # 刷新前后交易日指针
    cal_df["prev_trade_date"] = cal_df["trade_date"].shift(1)
    cal_df["next_trade_date"] = cal_df["trade_date"].shift(-1)
    curves_df = curves_df[curves_df["trade_date"] >= common_start].reset_index(drop=True)

    etf_parts = []
    for inst in cfg.equity_instruments:
        etf_df = fetch_etf_daily(
            inst=inst,
            raw_dir=cfg.raw_dir,
            fallback_dir=cfg.fallback_project1_raw_dir,
            trade_dates=cal_df["trade_date"],
            use_cache=use_cache,
        )
        etf_parts.append(etf_df)
    market_df = pd.concat(etf_parts, ignore_index=True)

    with get_connection(cfg.db_path) as conn:
        counts["dim_instrument"] = upsert_dataframe(conn, "dim_instrument", dim_inst)
        counts["dim_trade_calendar"] = upsert_dataframe(conn, "dim_trade_calendar", cal_df)
        counts["fact_yield_curve"] = upsert_dataframe(conn, "fact_yield_curve", curves_df)
        counts["fact_market_price"] = upsert_dataframe(conn, "fact_market_price", market_df)

    return counts
