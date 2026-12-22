-- ============================================================================
-- 03_rolling_var_traffic_light.sql
-- 滚动 250 日 VaR 穿透次数统计、穿透率与巴塞尔交通灯（绿/黄/红区）分级
-- 仅对 99% 单日 VaR 映射巴塞尔正式交通灯标准：绿区 0-4 / 黄区 5-9 / 红区 >=10
-- ============================================================================

WITH rolling_stats AS (
    SELECT
        trade_date,
        portfolio_id,
        model_name,
        confidence_level,
        horizon_days,
        var_amount,
        es_amount,
        actual_pnl,
        is_breach,
        COUNT(*) OVER (
            PARTITION BY portfolio_id, model_name, confidence_level, horizon_days
            ORDER BY trade_date
            ROWS BETWEEN 249 PRECEDING AND CURRENT ROW
        ) AS window_obs,
        SUM(is_breach) OVER (
            PARTITION BY portfolio_id, model_name, confidence_level, horizon_days
            ORDER BY trade_date
            ROWS BETWEEN 249 PRECEDING AND CURRENT ROW
        ) AS rolling_breaches_250
    FROM fact_risk_metrics
    WHERE horizon_days = 1
      AND ABS(confidence_level - 0.99) < 1e-6
)
SELECT
    trade_date,
    portfolio_id,
    model_name,
    confidence_level,
    window_obs,
    rolling_breaches_250,
    ROUND(1.0 * rolling_breaches_250 / NULLIF(window_obs, 0), 4) AS rolling_breach_rate,
    CASE
        WHEN window_obs < 250 THEN 'WARMUP'
        WHEN rolling_breaches_250 <= 4 THEN 'GREEN'
        WHEN rolling_breaches_250 <= 9 THEN 'YELLOW'
        ELSE 'RED'
    END AS basel_zone,
    CASE
        WHEN window_obs < 250 THEN NULL
        WHEN rolling_breaches_250 <= 4 THEN 3.00
        WHEN rolling_breaches_250 = 5  THEN 3.40
        WHEN rolling_breaches_250 = 6  THEN 3.50
        WHEN rolling_breaches_250 = 7  THEN 3.65
        WHEN rolling_breaches_250 = 8  THEN 3.75
        WHEN rolling_breaches_250 = 9  THEN 3.85
        ELSE 4.00
    END AS basel_multiplier_k
FROM rolling_stats
ORDER BY model_name, trade_date;
