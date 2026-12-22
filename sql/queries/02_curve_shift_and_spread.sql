-- ============================================================================
-- 02_curve_shift_and_spread.sql
-- 中债关键期限收益率日度变动(bp)、10Y-1Y斜率变化与AAA 3Y信用利差及20日滚动特征
-- ============================================================================

WITH pivoted AS (
    SELECT
        trade_date,
        MAX(CASE WHEN curve_name = 'CGB'     AND tenor_years = 1.0  THEN ytm_pct END) AS cgb_1y,
        MAX(CASE WHEN curve_name = 'CGB'     AND tenor_years = 3.0  THEN ytm_pct END) AS cgb_3y,
        MAX(CASE WHEN curve_name = 'CGB'     AND tenor_years = 5.0  THEN ytm_pct END) AS cgb_5y,
        MAX(CASE WHEN curve_name = 'CGB'     AND tenor_years = 10.0 THEN ytm_pct END) AS cgb_10y,
        MAX(CASE WHEN curve_name = 'AAA_MTN' AND tenor_years = 3.0  THEN ytm_pct END) AS aaa_3y
    FROM fact_yield_curve
    GROUP BY trade_date
),
with_spreads AS (
    SELECT
        trade_date,
        cgb_1y,
        cgb_3y,
        cgb_5y,
        cgb_10y,
        aaa_3y,
        (cgb_10y - cgb_1y) * 100.0 AS slope_10y_1y_bps,
        (aaa_3y - cgb_3y) * 100.0  AS credit_spread_3y_bps
    FROM pivoted
    WHERE cgb_1y IS NOT NULL
      AND cgb_3y IS NOT NULL
      AND cgb_5y IS NOT NULL
      AND cgb_10y IS NOT NULL
      AND aaa_3y IS NOT NULL
)
SELECT
    trade_date,
    ROUND(cgb_1y, 4)                                                          AS cgb_1y,
    ROUND(cgb_3y, 4)                                                          AS cgb_3y,
    ROUND(cgb_5y, 4)                                                          AS cgb_5y,
    ROUND(cgb_10y, 4)                                                         AS cgb_10y,
    ROUND(aaa_3y, 4)                                                          AS aaa_3y,
    ROUND((cgb_1y  - LAG(cgb_1y)  OVER (ORDER BY trade_date)) * 100.0, 2)     AS d_cgb_1y_bps,
    ROUND((cgb_3y  - LAG(cgb_3y)  OVER (ORDER BY trade_date)) * 100.0, 2)     AS d_cgb_3y_bps,
    ROUND((cgb_5y  - LAG(cgb_5y)  OVER (ORDER BY trade_date)) * 100.0, 2)     AS d_cgb_5y_bps,
    ROUND((cgb_10y - LAG(cgb_10y) OVER (ORDER BY trade_date)) * 100.0, 2)     AS d_cgb_10y_bps,
    ROUND(slope_10y_1y_bps, 2)                                                AS slope_10y_1y_bps,
    ROUND(slope_10y_1y_bps - LAG(slope_10y_1y_bps) OVER (ORDER BY trade_date), 2) AS d_slope_bps,
    ROUND(credit_spread_3y_bps, 2)                                            AS credit_spread_3y_bps,
    ROUND(credit_spread_3y_bps - LAG(credit_spread_3y_bps) OVER (ORDER BY trade_date), 2) AS d_spread_bps,
    ROUND(
        AVG(credit_spread_3y_bps) OVER (
            ORDER BY trade_date
            ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
        ),
        2
    ) AS spread_ma20_bps,
    ROUND(
        credit_spread_3y_bps - AVG(credit_spread_3y_bps) OVER (
            ORDER BY trade_date
            ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
        ),
        2
    ) AS spread_vs_ma20_bps
FROM with_spreads
ORDER BY trade_date;
