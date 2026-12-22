-- ============================================================================
-- 01_daily_portfolio_pnl.sql
-- 每日组合总市值、恒定剩余期限 Clean P&L、大类资产损益贡献与动态水下回撤
-- ============================================================================

WITH daily_agg AS (
    SELECT
        p.trade_date,
        p.portfolio_id,
        SUM(p.market_value)                                                       AS total_mv,
        SUM(p.daily_pnl)                                                          AS total_pnl,
        SUM(CASE WHEN i.asset_class = 'Rates'  THEN p.daily_pnl ELSE 0.0 END)     AS rates_pnl,
        SUM(CASE WHEN i.asset_class = 'Credit' THEN p.daily_pnl ELSE 0.0 END)     AS credit_pnl,
        SUM(CASE WHEN i.asset_class = 'Equity' THEN p.daily_pnl ELSE 0.0 END)     AS equity_pnl,
        SUM(COALESCE(p.dv01, 0.0))                                                AS total_dv01,
        SUM(COALESCE(p.cs01, 0.0))                                                AS total_cs01
    FROM fact_position_daily p
    JOIN dim_instrument i
      ON p.instrument_id = i.instrument_id
    GROUP BY p.trade_date, p.portfolio_id
),
with_cum AS (
    SELECT
        trade_date,
        portfolio_id,
        total_mv,
        total_pnl,
        rates_pnl,
        credit_pnl,
        equity_pnl,
        total_dv01,
        total_cs01,
        SUM(total_pnl) OVER (
            PARTITION BY portfolio_id
            ORDER BY trade_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS cum_pnl,
        -- 假定基准期初本金 1 亿元，计算累积净值（strictly causal: 只用到当前行及以前）
        1.0 + SUM(total_pnl) OVER (
            PARTITION BY portfolio_id
            ORDER BY trade_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) / 100000000.0 AS synthetic_nav
    FROM daily_agg
)
SELECT
    trade_date,
    portfolio_id,
    ROUND(total_mv, 2)       AS total_mv,
    ROUND(total_pnl, 2)      AS total_pnl,
    ROUND(rates_pnl, 2)      AS rates_pnl,
    ROUND(credit_pnl, 2)     AS credit_pnl,
    ROUND(equity_pnl, 2)     AS equity_pnl,
    ROUND(total_dv01, 2)     AS total_dv01,
    ROUND(total_cs01, 2)     AS total_cs01,
    ROUND(cum_pnl, 2)        AS cum_pnl,
    ROUND(synthetic_nav, 6)  AS synthetic_nav,
    ROUND(
        synthetic_nav / MAX(synthetic_nav) OVER (
            PARTITION BY portfolio_id
            ORDER BY trade_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) - 1.0,
        6
    ) AS drawdown
FROM with_cum
ORDER BY trade_date;
