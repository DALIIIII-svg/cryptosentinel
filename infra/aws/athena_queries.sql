-- Athena queries for the report. Run them all with `make athena` (or paste one in the Athena console).
-- Each query starts with a "-- name:" line. Database: cryptosentinel.

-- name: 1. Data completeness: candles per coin over the 12 months
SELECT symbol,
       count(*)                                        AS candles,
       from_unixtime(min(open_time) / 1000)            AS first_minute,
       from_unixtime(max(open_time) / 1000)            AS last_minute,
       round(100.0 * count(*) / (date_diff('minute', from_unixtime(min(open_time) / 1000),
             from_unixtime(max(open_time) / 1000)) + 1), 3) AS coverage_pct
FROM klines
GROUP BY symbol
ORDER BY symbol;

-- name: 2. The 10 biggest 5-minute moves of the year
SELECT symbol,
       from_unixtime(open_time / 1000)                 AS minute_utc,
       round(100 * (exp(ret_5m) - 1), 2)               AS move_5m_pct,
       round(100 * (exp(mkt_ret_5m) - 1), 2)           AS market_5m_pct
FROM features
ORDER BY abs(ret_5m) DESC
LIMIT 10;

-- name: 3. Average hourly volatility per month (BTC, ETH, PEPE)
SELECT month,
       round(100 * avg(CASE WHEN symbol = 'BTCUSDT'  THEN rv_60 END), 3) AS btc_pct,
       round(100 * avg(CASE WHEN symbol = 'ETHUSDT'  THEN rv_60 END), 3) AS eth_pct,
       round(100 * avg(CASE WHEN symbol = 'PEPEUSDT' THEN rv_60 END), 3) AS pepe_pct
FROM features
GROUP BY month
ORDER BY month;

-- name: 4. News per coin (an article can mention several coins)
SELECT coin, count(*) AS articles
FROM news CROSS JOIN UNNEST(coins) AS t(coin)
GROUP BY coin
ORDER BY articles DESC;

-- name: 5. News per month
SELECT month, count(*) AS articles
FROM news
GROUP BY month
ORDER BY month;

-- name: 6. Live data processed by the Lambda function
SELECT symbol, count(*) AS candles,
       from_unixtime(min(open_time) / 1000) AS first_minute,
       from_unixtime(max(open_time) / 1000) AS last_minute
FROM live_klines
GROUP BY symbol
ORDER BY symbol;
