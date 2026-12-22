-- ============================================================================
-- 04_limit_breach_alerts.sql
-- 联合每日持仓敏感度、水下回撤、99% VaR 与巴塞尔交通灯生成标准化风控预警清单
-- 限额口径：99% VaR <= 0.80% NAV | 组合 DV01 <= 45,000 元/bp | 回撤预警 -2.5% / 止损 -3.5%
-- ============================================================================

WITH daily_port AS (
    SELECT
        trade_date,
        portfolio_id,
        SUM(daily_pnl)             AS total_pnl,
        SUM(COALESCE(dv01, 0.0))   AS total_dv01
    FROM fact_position_daily
    GROUP BY trade_date, portfolio_id
),
port_nav AS (
    SELECT
        trade_date,
        portfolio_id,
        total_pnl,
        total_dv01,
        1.0 + SUM(total_pnl) OVER (
            PARTITION BY portfolio_id ORDER BY trade_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) / 100000000.0 AS synthetic_nav
    FROM daily_port
),
port_dd AS (
    SELECT
        trade_date,
        portfolio_id,
        total_pnl,
        total_dv01,
        synthetic_nav,
        synthetic_nav / MAX(synthetic_nav) OVER (
            PARTITION BY portfolio_id ORDER BY trade_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) - 1.0 AS drawdown
    FROM port_nav
),
risk_99 AS (
    SELECT
        trade_date,
        portfolio_id,
        model_name,
        var_pct,
        COUNT(*) OVER (
            PARTITION BY portfolio_id, model_name
            ORDER BY trade_date
            ROWS BETWEEN 249 PRECEDING AND CURRENT ROW
        ) AS window_obs,
        SUM(is_breach) OVER (
            PARTITION BY portfolio_id, model_name
            ORDER BY trade_date
            ROWS BETWEEN 249 PRECEDING AND CURRENT ROW
        ) AS breaches_250
    FROM fact_risk_metrics
    WHERE horizon_days = 1
      AND ABS(confidence_level - 0.99) < 1e-6
      AND model_name = 'GARCH_EVT'
)
-- 规则 1：单日 99% VaR 超限
SELECT
    r.trade_date,
    r.portfolio_id,
    'VAR_LIMIT' AS rule_code,
    CASE WHEN r.var_pct >= 0.010 THEN 'RED' ELSE 'YELLOW' END AS severity,
    ROUND(r.var_pct, 6) AS metric_value,
    0.0080 AS threshold_value,
    'GARCH_EVT 99% 单日 VaR 占比突破 0.80% 限额' AS message
FROM risk_99 r
WHERE r.var_pct > 0.0080

UNION ALL

-- 规则 2：组合总利率 DV01 超限
SELECT
    p.trade_date,
    p.portfolio_id,
    'DV01_LIMIT' AS rule_code,
    'YELLOW' AS severity,
    ROUND(p.total_dv01, 2) AS metric_value,
    45000.0 AS threshold_value,
    '组合总利率 DV01 超过 45,000 元/bp 限额' AS message
FROM port_dd p
WHERE ABS(p.total_dv01) > 45000.0

UNION ALL

-- 规则 3：组合水下回撤预警 / 止损
SELECT
    p.trade_date,
    p.portfolio_id,
    'DRAWDOWN_STOP' AS rule_code,
    CASE WHEN p.drawdown <= -0.035 THEN 'RED' ELSE 'YELLOW' END AS severity,
    ROUND(p.drawdown, 6) AS metric_value,
    CASE WHEN p.drawdown <= -0.035 THEN -0.035 ELSE -0.025 END AS threshold_value,
    CASE
        WHEN p.drawdown <= -0.035 THEN '组合累计回撤触及 -3.5% 止损红线'
        ELSE '组合累计回撤触及 -2.5% 预警黄线'
    END AS message
FROM port_dd p
WHERE p.drawdown <= -0.025

UNION ALL

-- 规则 4：巴塞尔交通灯黄/红区预警
SELECT
    r.trade_date,
    r.portfolio_id,
    'BASEL_TRAFFIC_LIGHT' AS rule_code,
    CASE WHEN r.breaches_250 >= 10 THEN 'RED' ELSE 'YELLOW' END AS severity,
    CAST(r.breaches_250 AS REAL) AS metric_value,
    CASE WHEN r.breaches_250 >= 10 THEN 10.0 ELSE 5.0 END AS threshold_value,
    'GARCH_EVT 滚动 250 日穿透进入巴塞尔' ||
        CASE WHEN r.breaches_250 >= 10 THEN '红区(>=10次)' ELSE '黄区(5-9次)' END AS message
FROM risk_99 r
WHERE r.window_obs >= 250
  AND r.breaches_250 >= 5

ORDER BY trade_date, rule_code;
