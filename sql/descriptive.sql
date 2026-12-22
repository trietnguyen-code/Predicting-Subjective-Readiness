-- name: per_person
SELECT pid, COUNT(readiness) AS reports, AVG(readiness) AS readiness, STDDEV(readiness) AS sd,
       AVG(steps) AS steps, AVG(load) AS load
FROM daily GROUP BY pid ORDER BY pid;

-- name: training_day_type
-- Readiness on the next calendar day after rest, light and hard days.
WITH paired AS (
    SELECT *, LEAD(readiness) OVER w AS next_readiness, LEAD(date) OVER w AS next_date
    FROM daily WINDOW w AS (PARTITION BY pid ORDER BY date)
)
SELECT CASE WHEN load = 0 THEN 'rest' WHEN load < 400 THEN 'light' ELSE 'hard' END AS day_type,
       COUNT(*) AS n, AVG(next_readiness) AS next_readiness, AVG(sleep_min) AS sleep_min
FROM paired
WHERE next_readiness IS NOT NULL AND next_date = date + INTERVAL 1 DAY
GROUP BY day_type ORDER BY next_readiness;

-- name: hourly_steps
SELECT HOUR(ts) AS hour,
       CASE WHEN DAYOFWEEK(ts) IN (0, 6) THEN 'weekend' ELSE 'weekday' END AS part,
       AVG(steps) AS steps
FROM hourly GROUP BY hour, part ORDER BY hour, part;
