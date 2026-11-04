-- Dice: дрони й крилаті ракети нижче 1000 м у розбиттях train і val.
SELECT s.split, c.family, count(*) AS n_updates,
       avg(f.speed_mps) AS mean_speed_mps, avg(f.threat_true) AS mean_threat
FROM fact_track_update f
JOIN dim_target t ON t.target_key = f.target_key
JOIN dim_scenario s ON s.scenario_key = f.scenario_key
JOIN dim_target_class c ON c.class_key = t.class_key
WHERE c.family IN ('drone', 'cruise') AND f.altitude_m < 1000 AND s.split IN ('train', 'val')
GROUP BY s.split, c.family
ORDER BY s.split, c.family;
