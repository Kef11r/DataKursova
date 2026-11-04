"""Перехресна перевірка плоскої ANFIS проти незалежної реалізації xanfis (опційно).

Встановлення: uv pip install --python .venv/Scripts/python.exe "xanfis==1.0.0"
(xanfis 1.1.0 вимагає numpy<=1.26 і pandas<2.2, тому на Python 3.13 не ставиться).
Запуск: .venv/Scripts/python.exe scripts/xanfis_check.py --dataset full [--rows 5000]

Обидві моделі вчаться на одній підвибірці train без ваг класів, на тих самих ознаках у [0, 1],
з 24 гаусовими правилами Такагі–Сугено 1-го порядку і батчем 128; кількість епох та умови зупинки
різні (див. примітку в звіті). Порівнюються MAE на test і час навчання.
xanfis навчає висновки правил методом найменших квадратів (гібридне навчання) і без вихідної
сигмоїди (з нею він падає), тому його прогноз обрізається до [0, 1].
Результат: reports/<dataset>/xanfis_check.md.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np

from airthreat.columns import LABEL_COLUMN, WEIGHT_COLUMN
from airthreat.config import load_config
from airthreat.models.anfis import FlatAnfisModel
from airthreat.models.preprocess import FeaturePipeline
from airthreat.models.training import prepare_frames
from airthreat.warehouse.etl import connect

BATCH = 128


def _mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, dtype=float) - np.asarray(p, dtype=float))))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Плоска ANFIS проти xanfis на тих самих даних")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--dataset", default="smoke")
    parser.add_argument("--dw-dir", default="data/warehouse")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--rows", type=int, default=5000, help="розмір підвибірки train (xanfis повільний)")
    args = parser.parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):  # mealpy друкує список оптимізаторів під час імпорту
        from xanfis import AnfisRegressor

    cfg = load_config(args.config_dir).with_training(batch_size=BATCH)
    tcfg = cfg.experiment.training
    rng = np.random.default_rng(tcfg.seed)
    con = connect(Path(args.dw_dir) / f"{args.dataset}.duckdb", read_only=True)
    try:
        frames = prepare_frames(con, cfg, rng)
    finally:
        con.close()
    train = frames["train"].drop(columns=WEIGHT_COLUMN)
    if len(train) > args.rows:
        train = train.iloc[np.sort(rng.choice(len(train), args.rows, replace=False))]
    val, test = frames["val"].drop(columns=WEIGHT_COLUMN), frames["test"]
    y_test = test[LABEL_COLUMN].to_numpy(dtype=float)
    n_rules = int(cfg.experiment.models["flat_anfis"]["n_rules"])

    t0 = time.perf_counter()
    ours = FlatAnfisModel(cfg).fit(train, val)
    ours_s = time.perf_counter() - t0
    ours_mae = _mae(y_test, ours.predict(test))

    pipe = FeaturePipeline(cfg.experiment.features).fit(train)
    xa = AnfisRegressor(num_rules=n_rules, mf_class="Gaussian", act_output=None, epochs=tcfg.max_epochs,
                        batch_size=BATCH, optim="Adam", optim_params={"lr": tcfg.lr_anfis}, early_stopping=False,
                        seed=tcfg.seed, verbose=False)
    t0 = time.perf_counter()
    xa.fit(pipe.transform(train), train[LABEL_COLUMN].to_numpy(dtype=np.float32))
    xa_s = time.perf_counter() - t0
    xa_pred = np.clip(np.asarray(xa.predict(pipe.transform(test)), dtype=float).ravel(), 0.0, 1.0)
    xa_mae = _mae(y_test, xa_pred)
    xa_params = sum(p.numel() for p in xa.network.parameters())
    const_mae = _mae(y_test, np.full(len(y_test), train[LABEL_COLUMN].mean()))
    median_mae = _mae(y_test, np.full(len(y_test), train[LABEL_COLUMN].median()))

    rows = [("Плоска ANFIS (власна)", ours.complexity()["n_params"], ours_s, ours_mae),
            ("xanfis AnfisRegressor 1.0.0", xa_params, xa_s, xa_mae)]
    lines = [f"# Перехресна перевірка плоскої ANFIS: набір {args.dataset}", "",
             f"Навчання без ваг класів: рядків train — {len(train)}, епох — до {tcfg.max_epochs}, батч — {BATCH}, "
             f"правил — {n_rules}. Оцінка: рядків test — {len(test)}. MAE сталого прогнозу: середнього train — "
             f"{const_mae:.4f}, медіани train (оптимум MAE серед сталих) — {median_mae:.4f}.", "",
             "| Модель | Параметрів | Навчання, с | MAE test | MAE / середнє | MAE / медіана |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {name} | {n} | {s:.1f} | {mae:.4f} | {mae / const_mae:.3f} | {mae / median_mae:.3f} |"
              for name, n, s, mae in rows]
    lines += ["", f"Умови не цілком однакові: власна ANFIS зупиняється рано за MAE на val і має вихідну сигмоїду; "
              f"xanfis навчається рівно {tcfg.max_epochs} епох без val, її вихід лінійний і обрізається до [0, 1]. "
              "Власна ANFIS тут навчається без ваг класів, тому її MAE відрізняється від наведеного в metrics.md. "
              "Відношення MAE до сталого прогнозу, близьке до 1 або більше за 1, означає, що модель не краща "
              "за сталий прогноз."]
    out = Path(args.reports_dir) / args.dataset / "xanfis_check.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
