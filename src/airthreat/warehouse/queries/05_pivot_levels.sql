-- Pivot: кількість оновлень кожного рівня загрози (стовпці) за класами (рядки).
SELECT c.class_code,
       count(*) FILTER (WHERE f.level_true = 0) AS low,
       count(*) FILTER (WHERE f.level_true = 1) AS medium,
       count(*) FILTER (WHERE f.level_true = 2) AS high,
       count(*) FILTER (WHERE f.level_true = 3) AS critical
FROM fact_track_update f
JOIN dim_target t ON t.target_key = f.target_key
JOIN dim_target_class c ON c.class_key = t.class_key
GROUP BY c.class_code
ORDER BY c.class_code;
