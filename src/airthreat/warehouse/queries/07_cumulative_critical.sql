-- Наростальний підсумок: критичні оновлення за 300-секундними вікнами сценарію (розбиття test).
WITH w AS (
    SELECT s.scenario_id,
           CAST(floor(f.time_s / 300) AS INTEGER) AS window_idx,
           count(*) AS n_updates,
           count(*) FILTER (WHERE f.level_true = 3) AS n_critical
    FROM fact_track_update f
    JOIN dim_scenario s ON s.scenario_key = f.scenario_key
    WHERE s.split = 'test'
    GROUP BY s.scenario_id, window_idx
)
SELECT scenario_id, window_idx, n_updates, n_critical,
       sum(n_critical) OVER (PARTITION BY scenario_id ORDER BY window_idx
                             ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_critical
FROM w
ORDER BY scenario_id, window_idx;
