-- Slice: лише тестове розбиття — кількість оновлень і середня загроза за класом.
SELECT c.class_code, count(*) AS n_updates, avg(f.threat_true) AS mean_threat
FROM fact_track_update f
JOIN dim_target t ON t.target_key = f.target_key
JOIN dim_scenario s ON s.scenario_key = f.scenario_key
JOIN dim_target_class c ON c.class_key = t.class_key
WHERE s.split = 'test'
GROUP BY c.class_code
ORDER BY c.class_code;
