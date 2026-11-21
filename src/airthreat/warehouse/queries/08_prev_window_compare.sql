-- Порівняння з попереднім періодом: середня істинна загроза вікна проти попереднього вікна (розбиття test).
WITH w AS (
    SELECT s.scenario_id,
           CAST(floor(f.time_s / 300) AS INTEGER) AS window_idx,
           avg(f.threat_true) AS mean_threat
    FROM fact_track_update f
    JOIN dim_scenario s ON s.scenario_key = f.scenario_key
    WHERE s.split = 'test'
    GROUP BY s.scenario_id, window_idx
)
SELECT scenario_id, window_idx, mean_threat,
       lag(mean_threat) OVER (PARTITION BY scenario_id ORDER BY window_idx) AS prev_mean_threat,
       mean_threat - lag(mean_threat) OVER (PARTITION BY scenario_id ORDER BY window_idx) AS delta
FROM w
ORDER BY scenario_id, window_idx;
