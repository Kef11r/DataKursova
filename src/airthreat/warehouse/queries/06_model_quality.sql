-- Якість моделей: MAE і точність рівнів за моделлю × розбиттям × класом (вітрина).
SELECT * FROM mart_model_quality ORDER BY model, split, class_code;
