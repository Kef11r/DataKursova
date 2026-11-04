-- Roll-up: частка видимих для РЛС точок істини за родиною → класом цілі.
SELECT c.family, c.class_code, count(*) AS n_points,
       avg(CASE WHEN p.visible THEN 1.0 ELSE 0.0 END) AS visible_share
FROM fact_truth_point p
JOIN dim_target t ON t.target_key = p.target_key
JOIN dim_target_class c ON c.class_key = t.class_key
GROUP BY ROLLUP (c.family, c.class_code)
ORDER BY c.family NULLS LAST, c.class_code NULLS LAST;
