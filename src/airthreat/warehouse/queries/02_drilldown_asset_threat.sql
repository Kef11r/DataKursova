-- Drill-down: істинна загроза за типом об'єкта удару → конкретним об'єктом.
SELECT ty.type_code, a.code AS asset_code, count(*) AS n_updates,
       avg(f.threat_true) AS mean_threat, max(f.threat_true) AS max_threat
FROM fact_track_update f
JOIN dim_target t ON t.target_key = f.target_key
JOIN dim_asset a ON a.asset_key = t.true_asset_key
JOIN dim_asset_type ty ON ty.asset_type_key = a.asset_type_key
GROUP BY GROUPING SETS ((ty.type_code), (ty.type_code, a.code))
ORDER BY ty.type_code, a.code NULLS FIRST;
