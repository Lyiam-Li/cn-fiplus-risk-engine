"""YAML 配置解析与强类型数据类。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class InstrumentConfig:
    instrument_id: str
    name: str
    asset_class: str
    valuation_type: str
    tenor_years: float | None
    coupon_freq: int | None
    weight: float
    curve_name: str | None
    day_count: str | None


@dataclass(frozen=True)
class HistoricalScenarioConfig:
    name: str
    label: str
    start_date: str
    end_date: str


@dataclass(frozen=True)
class HypotheticalScenarioConfig:
    name: str
    label: str
    rate_shocks_bps: dict[float, float]
    credit_spread_shock_bps: float
    equity_shock_pct: float


@dataclass(frozen=True)
class ProjectConfig:
    root_dir: Path
    name: str
    portfolio_id: str
    portfolio_name: str
    initial_notional: float
    db_path: Path
    raw_dir: Path
    fallback_project1_raw_dir: Path
    schema_path: Path
    queries_dir: Path
    output_dir: Path
    start_date: str
    end_date: str | None
    portfolio: list[InstrumentConfig]
    pricing: dict[str, Any]
    models: dict[str, Any]
    risk_limits: dict[str, float]
    ccp_margin: dict[str, Any]
    historical_scenarios: list[HistoricalScenarioConfig] = field(default_factory=list)
    hypothetical_scenarios: list[HypotheticalScenarioConfig] = field(default_factory=list)
    reverse_stress_targets_pct: list[float] = field(default_factory=lambda: [-0.03, -0.05])

    @property
    def bond_instruments(self) -> list[InstrumentConfig]:
        return [x for x in self.portfolio if x.valuation_type in ("bond_reval", "credit_reval")]

    @property
    def equity_instruments(self) -> list[InstrumentConfig]:
        return [x for x in self.portfolio if x.valuation_type == "etf_mtm"]

    @property
    def instrument_ids(self) -> list[str]:
        return [x.instrument_id for x in self.portfolio]


def _resolve_path(base_dir: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def load_config(config_path: str | Path) -> ProjectConfig:
    cfg_path = Path(config_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {cfg_path}")

    # 如果配置在 configs/*.yaml 下，项目根目录为其父目录的父目录
    root_dir = cfg_path.parent.parent if cfg_path.parent.name == "configs" else cfg_path.parent

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    proj = raw["project"]
    portfolio = [
        InstrumentConfig(
            instrument_id=str(item["instrument_id"]),
            name=str(item["name"]),
            asset_class=str(item["asset_class"]),
            valuation_type=str(item["valuation_type"]),
            tenor_years=float(item["tenor_years"]) if item.get("tenor_years") is not None else None,
            coupon_freq=int(item["coupon_freq"]) if item.get("coupon_freq") is not None else None,
            weight=float(item["weight"]),
            curve_name=str(item["curve_name"]) if item.get("curve_name") is not None else None,
            day_count=str(item["day_count"]) if item.get("day_count") is not None else None,
        )
        for item in raw["portfolio"]
    ]

    total_w = sum(x.weight for x in portfolio)
    if abs(total_w - 1.0) > 1e-6:
        raise ValueError(f"组合权重之和必须为 1.0，当前为 {total_w:.6f}")

    stress_raw = raw.get("stress", {})
    hist_scenarios = [
        HistoricalScenarioConfig(
            name=str(s["name"]),
            label=str(s["label"]),
            start_date=str(s["start_date"]),
            end_date=str(s["end_date"]),
        )
        for s in stress_raw.get("historical_scenarios", [])
    ]
    hypo_scenarios = [
        HypotheticalScenarioConfig(
            name=str(s["name"]),
            label=str(s["label"]),
            rate_shocks_bps={float(k): float(v) for k, v in s.get("rate_shocks_bps", {}).items()},
            credit_spread_shock_bps=float(s.get("credit_spread_shock_bps", 0.0)),
            equity_shock_pct=float(s.get("equity_shock_pct", 0.0)),
        )
        for s in stress_raw.get("hypothetical_scenarios", [])
    ]

    return ProjectConfig(
        root_dir=root_dir,
        name=str(proj["name"]),
        portfolio_id=str(proj["portfolio_id"]),
        portfolio_name=str(proj["portfolio_name"]),
        initial_notional=float(proj["initial_notional"]),
        db_path=_resolve_path(root_dir, proj["db_path"]),
        raw_dir=_resolve_path(root_dir, proj["raw_dir"]),
        fallback_project1_raw_dir=_resolve_path(root_dir, proj.get("fallback_project1_raw_dir", "../project1_etf_allocation/data/raw")),
        schema_path=_resolve_path(root_dir, proj["schema_path"]),
        queries_dir=_resolve_path(root_dir, proj["queries_dir"]),
        output_dir=_resolve_path(root_dir, proj["output_dir"]),
        start_date=str(proj["start_date"]),
        end_date=str(proj["end_date"]) if proj.get("end_date") else None,
        portfolio=portfolio,
        pricing=dict(raw.get("pricing", {})),
        models=dict(raw.get("models", {})),
        risk_limits={k: float(v) for k, v in raw.get("risk_limits", {}).items()},
        ccp_margin=dict(raw.get("ccp_margin", {})),
        historical_scenarios=hist_scenarios,
        hypothetical_scenarios=hypo_scenarios,
        reverse_stress_targets_pct=[float(x) for x in stress_raw.get("reverse_stress_targets_pct", [-0.03, -0.05])],
    )
