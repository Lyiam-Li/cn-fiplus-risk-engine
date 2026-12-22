-- ============================================================================
-- 固收+ 组合市场风险计量（VaR/ES）与极端情景压力测试引擎 - SQLite 7表 Schema
-- ============================================================================

PRAGMA foreign_keys = ON;

-- 1. 维度表：金融工具元数据表
CREATE TABLE IF NOT EXISTS dim_instrument (
    instrument_id   TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    asset_class     TEXT NOT NULL,        -- Rates / Credit / Equity
    valuation_type  TEXT NOT NULL,        -- bond_reval / credit_reval / etf_mtm
    tenor_years     REAL,
    coupon_freq     INTEGER,
    target_weight   REAL NOT NULL,
    target_notional REAL NOT NULL,
    curve_name      TEXT,
    day_count       TEXT
);

-- 2. 维度表：交易日历表
CREATE TABLE IF NOT EXISTS dim_trade_calendar (
    trade_date      TEXT PRIMARY KEY,     -- YYYY-MM-DD
    is_open         INTEGER NOT NULL DEFAULT 1,
    is_week_end     INTEGER NOT NULL DEFAULT 0,
    is_month_end    INTEGER NOT NULL DEFAULT 0,
    is_quarter_end  INTEGER NOT NULL DEFAULT 0,
    prev_trade_date TEXT,
    next_trade_date TEXT
);

-- 3. 事实表：中债收益率曲线与信用债曲线表
-- curve_name: CGB (中债国债收益率曲线) / AAA_MTN (中债中短期票据收益率曲线 AAA)
CREATE TABLE IF NOT EXISTS fact_yield_curve (
    trade_date  TEXT NOT NULL,
    curve_name  TEXT NOT NULL,
    tenor_years REAL NOT NULL,
    ytm_pct     REAL NOT NULL,            -- 百分比数值，如 2.8500 表示 2.85%
    source      TEXT NOT NULL DEFAULT 'akshare_chinabond',
    PRIMARY KEY (trade_date, curve_name, tenor_years)
);

CREATE INDEX IF NOT EXISTS idx_fact_yield_curve_lookup
    ON fact_yield_curve (curve_name, tenor_years, trade_date);

-- 4. 事实表：场内 ETF 每日行情与复权全收益表
CREATE TABLE IF NOT EXISTS fact_market_price (
    trade_date    TEXT NOT NULL,
    instrument_id TEXT NOT NULL,
    close         REAL,
    adj_close     REAL,
    unit_nav      REAL,
    acc_nav       REAL,
    daily_return  REAL,
    volume        REAL,
    amount        REAL,
    PRIMARY KEY (trade_date, instrument_id),
    FOREIGN KEY (instrument_id) REFERENCES dim_instrument(instrument_id)
);

CREATE INDEX IF NOT EXISTS idx_fact_market_price_lookup
    ON fact_market_price (instrument_id, trade_date);

-- 5. 事实表：每日持仓估值、Clean P&L 与敏感度表
CREATE TABLE IF NOT EXISTS fact_position_daily (
    trade_date    TEXT NOT NULL,
    portfolio_id  TEXT NOT NULL,
    instrument_id TEXT NOT NULL,
    quantity      REAL NOT NULL,          -- 债券面值(元) 或 ETF 模拟份额
    dirty_price   REAL NOT NULL,          -- 债券全价(元/百元面值) 或 ETF 价格
    market_value  REAL NOT NULL,          -- 市值(元)
    weight        REAL NOT NULL,          -- 权重
    daily_pnl     REAL NOT NULL,          -- 恒定剩余期限 Clean P&L (元)
    mod_duration  REAL,                   -- 修正久期(年)
    dv01          REAL,                   -- 利率基点价值 (元/bp，正值表示收益率上行亏损)
    cs01          REAL,                   -- 信用利差基点价值 (元/bp)
    convexity     REAL,                   -- 凸性
    PRIMARY KEY (trade_date, portfolio_id, instrument_id),
    FOREIGN KEY (instrument_id) REFERENCES dim_instrument(instrument_id)
);

CREATE INDEX IF NOT EXISTS idx_fact_position_date
    ON fact_position_daily (portfolio_id, trade_date);

-- 6. 事实表：每日组合 VaR / ES 计量结果与穿透标记表
CREATE TABLE IF NOT EXISTS fact_risk_metrics (
    trade_date       TEXT NOT NULL,
    portfolio_id     TEXT NOT NULL,
    model_name       TEXT NOT NULL,
    confidence_level REAL NOT NULL,
    horizon_days     INTEGER NOT NULL DEFAULT 1,
    var_amount       REAL NOT NULL,       -- 正值亏损金额(元)
    es_amount        REAL NOT NULL,       -- 正值尾部期望亏损金额(元)
    var_pct          REAL NOT NULL,       -- 占组合净值比例
    es_pct           REAL NOT NULL,       -- 占组合净值比例
    actual_pnl       REAL NOT NULL,       -- 当日实际 Clean P&L (元，亏损为负)
    is_breach        INTEGER NOT NULL,    -- 1: -actual_pnl > var_amount
    PRIMARY KEY (trade_date, portfolio_id, model_name, confidence_level, horizon_days)
);

CREATE INDEX IF NOT EXISTS idx_fact_risk_metrics_lookup
    ON fact_risk_metrics (portfolio_id, model_name, confidence_level, trade_date);

-- 7. 事实表：限额监控与巴塞尔风险预警日志表
CREATE TABLE IF NOT EXISTS fact_risk_alert (
    alert_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date      TEXT NOT NULL,
    portfolio_id    TEXT NOT NULL,
    rule_code       TEXT NOT NULL,        -- VAR_LIMIT / DV01_LIMIT / DRAWDOWN_STOP / BASEL_TRAFFIC_LIGHT
    severity        TEXT NOT NULL,        -- GREEN / YELLOW / RED
    metric_value    REAL,
    threshold_value REAL,
    message         TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fact_risk_alert_date
    ON fact_risk_alert (portfolio_id, trade_date, severity);
