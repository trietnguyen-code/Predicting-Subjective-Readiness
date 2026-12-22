-- Model table: one row per usable transition (day t -> day t+1).
-- Input view `days`: one row per person and day, `recorded` marks days present in the source.
-- Personal baselines average the reports of days 1 ... t-1.
WITH ordered AS (
    SELECT *,
           LEAD(readiness) OVER w AS y,
           LEAD(date) OVER w AS next_date,
           SUM(recorded) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS day_no,
           AVG(load) OVER (w ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS load_7d,
           AVG(load) OVER (w ROWS BETWEEN 27 PRECEDING AND CURRENT ROW) AS load_28d,
           AVG(sleep_min) OVER (w ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS sleep_7d,
           AVG(readiness) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS ready_base,
           AVG(rhr) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS rhr_base,
           AVG(steps) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS steps_base,
           AVG(readiness) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS mean_to_today
    FROM days
    WINDOW w AS (PARTITION BY pid ORDER BY date)
)
SELECT *,
       load_7d / NULLIF(load_28d, 0) AS load_ratio,
       readiness - ready_base AS ready_dev,
       rhr - rhr_base AS rhr_dev,
       steps - steps_base AS steps_dev,
       DAYOFWEEK(date) AS dow
FROM ordered
WHERE y IS NOT NULL
  AND readiness IS NOT NULL
  AND next_date = date + INTERVAL 1 DAY
  AND day_no > {MIN_DAYS}
ORDER BY pid, date;
