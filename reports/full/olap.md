# Результати OLAP-запитів сховища

## 01_rollup_visibility.sql

Roll-up: частка видимих для РЛС точок істини за родиною → класом цілі.

Рядків у результаті: 13; показано 13.

| family | class_code | n_points | visible_share |
| --- | --- | --- | --- |
| ballistic | aeroballistic | 712 | 0.8680 |
| ballistic | ballistic | 2619 | 0.7457 |
| ballistic |  | 3331 | 0.7718 |
| cruise | cruise | 16632 | 0.0846 |
| cruise |  | 16632 | 0.0846 |
| decoy | decoy | 458814 | 0.8133 |
| decoy |  | 458814 | 0.8133 |
| drone | geran2 | 606898 | 0.6119 |
| drone | geran_jet | 112933 | 0.6695 |
| drone |  | 719831 | 0.6209 |
| friendly | friendly | 11211 | 0.9861 |
| friendly |  | 11211 | 0.9861 |
|  |  | 1209819 | 0.6903 |

## 02_drilldown_asset_threat.sql

Drill-down: істинна загроза за типом об'єкта удару → конкретним об'єктом.

Рядків у результаті: 18; показано 15.

| type_code | asset_code | n_updates | mean_threat | max_threat |
| --- | --- | --- | --- | --- |
| gas_oil |  | 50990 | 0.0372 | 0.2716 |
| gas_oil | gas_station | 26356 | 0.0455 | 0.2716 |
| gas_oil | oil_depot | 24634 | 0.0283 | 0.2037 |
| military |  | 165355 | 0.0064 | 0.2717 |
| military | airfield | 165355 | 0.0064 | 0.2717 |
| power_generation |  | 101423 | 0.1506 | 0.9998 |
| power_generation | tec_city | 57516 | 0.1391 | 0.8999 |
| power_generation | tes_north | 43907 | 0.1658 | 0.9998 |
| residential |  | 187960 | 0.0323 | 0.9973 |
| residential | city_a | 122200 | 0.0372 | 0.9973 |
| residential | city_b | 65760 | 0.0233 | 0.6978 |
| substation |  | 105805 | 0.0738 | 0.5902 |
| substation | ps330_south | 34028 | 0.0657 | 0.4722 |
| substation | ps330_west | 43598 | 0.0607 | 0.4711 |
| substation | ps750_east | 28179 | 0.1039 | 0.5902 |

## 03_slice_test_split.sql

Slice: лише тестове розбиття — кількість оновлень і середня загроза за класом.

Рядків у результаті: 7; показано 7.

| class_code | n_updates | mean_threat |
| --- | --- | --- |
| aeroballistic | 36 | 0.4796 |
| ballistic | 152 | 0.5103 |
| cruise | 170 | 0.4152 |
| decoy | 48438 | 0.0065 |
| friendly | 1783 | 0.0000 |
| geran2 | 45148 | 0.0699 |
| geran_jet | 9625 | 0.1656 |

## 04_dice_low_drones.sql

Dice: дрони й крилаті ракети нижче 1000 м у розбиттях train і val.

Рядків у результаті: 4; показано 4.

| split | family | n_updates | mean_speed_mps | mean_threat |
| --- | --- | --- | --- | --- |
| train | cruise | 1017 | 225.1978 | 0.4325 |
| train | drone | 80455 | 69.0602 | 0.0999 |
| val | cruise | 162 | 230.5605 | 0.5184 |
| val | drone | 20865 | 68.4334 | 0.1024 |

## 05_pivot_levels.sql

Pivot: кількість оновлень кожного рівня загрози (стовпці) за класами (рядки).

Рядків у результаті: 7; показано 7.

| class_code | low | medium | high | critical |
| --- | --- | --- | --- | --- |
| aeroballistic | 11 | 60 | 60 | 77 |
| ballistic | 19 | 268 | 197 | 274 |
| cruise | 326 | 331 | 134 | 604 |
| decoy | 303149 | 0 | 0 | 0 |
| friendly | 11060 | 0 | 0 | 0 |
| geran2 | 243106 | 40095 | 3033 | 0 |
| geran_jet | 30142 | 20785 | 6330 | 0 |

## 06_model_quality.sql

Якість моделей: MAE і точність рівнів за моделлю × розбиттям × класом (вітрина).

Рядків у результаті: 168; показано 15.

| model | split | class_code | n_updates | mae | level_accuracy |
| --- | --- | --- | --- | --- | --- |
| flat_anfis | ood | aeroballistic | 5 | 0.0424 | 1.0000 |
| flat_anfis | ood | ballistic | 28 | 0.0748 | 0.8571 |
| flat_anfis | ood | cruise | 44 | 0.0436 | 0.7045 |
| flat_anfis | ood | decoy | 7724 | 0.0275 | 0.9760 |
| flat_anfis | ood | friendly | 486 | 0.0021 | 1.0000 |
| flat_anfis | ood | geran2 | 9391 | 0.0421 | 0.8925 |
| flat_anfis | ood | geran_jet | 5226 | 0.1007 | 0.5498 |
| flat_anfis | test | aeroballistic | 36 | 0.0762 | 0.8333 |
| flat_anfis | test | ballistic | 152 | 0.0736 | 0.8750 |
| flat_anfis | test | cruise | 170 | 0.1161 | 0.6765 |
| flat_anfis | test | decoy | 48438 | 0.0283 | 0.9766 |
| flat_anfis | test | friendly | 1783 | 0.0022 | 1.0000 |
| flat_anfis | test | geran2 | 45148 | 0.0433 | 0.8773 |
| flat_anfis | test | geran_jet | 9625 | 0.0709 | 0.6822 |
| flat_anfis | val | aeroballistic | 39 | 0.1282 | 0.7179 |

## 07_cumulative_critical.sql

Наростальний підсумок: критичні оновлення за 300-секундними вікнами сценарію (розбиття test).

Рядків у результаті: 656; показано 15.

| scenario_id | window_idx | n_updates | n_critical | cum_critical |
| --- | --- | --- | --- | --- |
| 70 | 1 | 2 | 0 | 0.0000 |
| 70 | 2 | 2 | 0 | 0.0000 |
| 70 | 3 | 5 | 0 | 0.0000 |
| 70 | 4 | 18 | 0 | 0.0000 |
| 70 | 5 | 25 | 0 | 0.0000 |
| 70 | 6 | 37 | 0 | 0.0000 |
| 70 | 7 | 57 | 0 | 0.0000 |
| 70 | 8 | 84 | 0 | 0.0000 |
| 70 | 9 | 118 | 0 | 0.0000 |
| 70 | 10 | 133 | 0 | 0.0000 |
| 70 | 11 | 163 | 0 | 0.0000 |
| 70 | 12 | 159 | 0 | 0.0000 |
| 70 | 13 | 156 | 0 | 0.0000 |
| 70 | 14 | 174 | 0 | 0.0000 |
| 70 | 15 | 180 | 0 | 0.0000 |

## 08_prev_window_compare.sql

Порівняння з попереднім періодом: середня істинна загроза вікна проти попереднього вікна (розбиття test).

Рядків у результаті: 656; показано 15.

| scenario_id | window_idx | mean_threat | prev_mean_threat | delta |
| --- | --- | --- | --- | --- |
| 70 | 1 | 0.0038 |  |  |
| 70 | 2 | 0.0004 | 0.0038 | -0.0034 |
| 70 | 3 | 0.0087 | 0.0004 | 0.0083 |
| 70 | 4 | 0.0089 | 0.0087 | 0.0003 |
| 70 | 5 | 0.0097 | 0.0089 | 0.0008 |
| 70 | 6 | 0.0122 | 0.0097 | 0.0025 |
| 70 | 7 | 0.0203 | 0.0122 | 0.0081 |
| 70 | 8 | 0.0412 | 0.0203 | 0.0210 |
| 70 | 9 | 0.0618 | 0.0412 | 0.0206 |
| 70 | 10 | 0.0717 | 0.0618 | 0.0099 |
| 70 | 11 | 0.0780 | 0.0717 | 0.0062 |
| 70 | 12 | 0.0749 | 0.0780 | -0.0031 |
| 70 | 13 | 0.0722 | 0.0749 | -0.0027 |
| 70 | 14 | 0.0511 | 0.0722 | -0.0211 |
| 70 | 15 | 0.0584 | 0.0511 | 0.0073 |
