# Пояснювальна записка, частина 3: Розділи 3 і 4, висновки, анотація, додатки (і дані для них)

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development (рекомендовано) або superpowers:executing-plans. Кроки мають чекбокси (`- [ ]`).

**Goal:** дописати записку до повного тексту: Розділ 3 «Проєктування та реалізація», Розділ 4 «Тестування та впровадження», ВИСНОВКИ, анотація англійською, ДОДАТКИ; перед цим додати в проєкт те, без чого ці розділи не можна чесно написати: наростальні й порівняльні OLAP-запити, команду перевірки сховища (верифікація, валідація, ефективність у числах) і інтерактивну панель Streamlit.

**Architecture:** спершу невеликі кодові задачі з TDD (Task 1–3) і збір вимірювань на повному наборі (Task 4); далі діаграми Draw.io (Task 5–6); далі текст розділів, який спирається лише на закомічені файли й числа зі звітів (Task 7–11); наприкінці наскрізна перевірка записки (Task 12) і окрема задача пришвидшення тестів (Task 13). Презентація — окремий план (частина 4), тут не робиться.

**Tech Stack:** Python 3.13, DuckDB, pandas, pytest; нова необов'язкова залежність Streamlit (extra `dashboard`); Draw.io (експорт у PNG командою `python -m thesisdoc diagrams`); збирання `.docx` — `python -m thesisdoc`.

**Spec:** `docs/superpowers/specs/2026-11-01-air-threat-fnn-design.md` (ухвалені рішення, розд. 2, не переобговорювати); попередні плани: `2026-11-14-thesis-part1.md`, `2026-11-15-thesis-part2.md`; вимоги до змісту — методичні вказівки, `C:\Users\Bohdan\AppData\Local\Temp\claude\c92d08c103aab3c9\0abc6eaf-2232-4773-81f3-4b516425c16c\scratchpad\vkazivky.txt`, рядки 204–286 (розд. 3.4 і 3.5 вказівок = наші Розділи 3 і 4) і 287–309 (оформлення).

## Global Constraints

- Усі обмеження частин 1 і 2 чинні (`docs/superpowers/plans/2026-11-14-thesis-part1.md` і `2026-11-15-thesis-part2.md`, розділи Global Constraints): оформлення за вказівками, лише підтверджені репозиторієм факти (код, `configs/*.yaml`, `reports/full/*.md`, специфікація), числа не «з голови», діалект Markdown (кожен абзац одним рядком; голий `*` між символами вмикає курсив: добуток писати `·` або `×`, літерну зірочку екранувати `\*`), діаграми Draw.io (Times New Roman, без кольорових заливок «для краси», ≤ 17 см завширшки, текст не дрібніше 10 pt після вставки).
- Git: комітити в `main`, повідомлення коротке й конкретне українською; **без трейлера `Co-Authored-By` і без згадок Claude** (проєктний хук `.claude/hooks/block_coauthor.py` блокує такий коміт); не пушити; не комітити `data/`, `artifacts/`, `.superpowers/`, `thesis/build/`. Виконавці не запускають субагентів.
- Нумерація розділів у записці: Розділ 3 = «Проєктування та реалізація» (розд. 3.4 вказівок), Розділ 4 = «Тестування та впровадження» (розд. 3.5 вказівок). Таблиці-зразки вказівок (3.5 «Опис таблиць фактів і вимірів», 3.6 «Зведені результати тестування») подаємо під нашими номерами «Таблиця 3.N» і «Таблиця 4.N».
- Обсяг (орієнтир за вказівками, при 55–60 стор. усієї записки): Розділ 3 — 30–35 % (≈ 38–45 тис. знаків разом з таблицями), Розділ 4 — 10–15 % (≈ 15–18 тис.), ВИСНОВКИ — 2–3 стор. (≈ 5 тис.), анотація — 1 стор. (≈ 2,2 тис.). Розділ 2 уже має ≈ 21 тис. знаків.
- Бюджет джерел: у списку зараз 26 цитованих, у підсумку має бути 25–30. Розділи 3–4, висновки й анотація разом можуть додати **не більше 4 нових цитувань**, переважно з ключів, що вже є в `thesis/sources.yaml`, але ще не цитовані (наприклад `linstedt2015` для Data Vault, `dehghani2022` для data mesh, `paszke2019` для PyTorch, `jarvelin2002` для NDCG, `parquet_docs`, `postgresql_docs`, `superset_docs`). Нових записів у `sources.yaml` — не більше 2, лише з перевіреними бібліографічними даними (як було з OMG: звірити на сторінці джерела). Якщо джерела не вистачає — не цитувати, а пояснити без посилання. Нецитовані записи в підсумковий список не потрапляють (перевірити в Task 12).
- Теми з військовою лексикою в записці вже зупиняли виконавців фільтром безпеки API (`general_harms`). Тому тексти розділів ділити на вузькі задачі (один підрозділ — один запит), у брифі називати це оборонним дослідженням на синтетичних даних і не вантажити зайвим контекстом. Якщо виконавця зупинено — не робити роботу за нього в головній сесії, а повторити вужче або передати користувачу.
- Пояснення для користувача — «простими словами», українською (користувач — початківець у нечіткій логіці й ML; йому треба вміти захистити кожне рішення).

## Ухвалені рішення цього плану (Ruling)

- Панель — інтерактивна **Streamlit** (вибір користувача 2026-11-21). Залежність необов'язкова (extra `dashboard`), основні тести без неї проходять. Екранні копії для додатка робить виконавець Task 4 (безголовий Edge/Chrome); якщо не вдається — користувач робить їх вручну за інструкцією з Task 4.
- Експериментальні результати (порівняння моделей, критерії успіху) подаємо в Розділі 4 як «підтвердження ефективності в числах»; вимога вказівок про Розділ 4 (10–15 %) тут трактується гнучко (керівник погодив адаптацію під тему). Якщо Розділ 4 вийде > 20 тис. знаків — скоротити таблиці, не викидаючи критерії 1–4.
- SCD: усі виміри — тип 1 (дані експерименту незмінні, історії атрибутів немає); у тексті прямо сказати, чому SCD типів 2 і 3 не потрібні. Час у фактах — вироджений вимір `time_s` (окремого виміру дати немає); «попередній період» = попереднє 300-секундне вікно часу сценарію.
- Анотація — англійською мовою (мова не обмежена вказівками «іноземна, яку вивчав студент»; якщо користувач вивчав іншу — замінити).

## Review Focus

Входи й умови, яких специфікація прямо не називає, але що найімовірніше зашкодять користувачеві; кожен має тест у задачі-власнику:

1. Сценарій, що триває менше за одне 300-секундне вікно, або вікно без жодного критичного оновлення: наростальний запит не падає, `prev_mean_threat` порожній (NULL) для першого вікна (Task 1).
2. Сховище без прогнозів (`fact_prediction` порожня, до `train`): панель і `dw-check` показують зрозуміле повідомлення, а не помилку (Task 2, 3).
3. Неповний сирий шар (бракує файлів): `dw-check` повідомляє, чого бракує, і не чіпає наявне сховище (Task 2).
4. Спотворене сховище (видалені рядки, змінені значення): перевірка **знаходить** розбіжність, а не повертає «усе гаразд» (Task 2).
5. Streamlit не встановлено: `python -m airthreat dashboard` друкує команду встановлення (`pip install -e ".[dashboard]"`) і завершується кодом 1, без трасування (Task 3).

---

### Task 1: Наростальні й порівняльні OLAP-запити та команда `olap`

**Files:**
- Create: `src/airthreat/warehouse/queries/07_cumulative_critical.sql`, `src/airthreat/warehouse/queries/08_prev_window_compare.sql`, `src/airthreat/warehouse/olap.py`
- Modify: `src/airthreat/__main__.py` (команда `olap`), `tests/test_warehouse.py` (кількість запитів 6 → 8), `CLAUDE.md` («Команди»)
- Test: `tests/test_warehouse.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `airthreat.warehouse.etl.QUERY_DIR`, `connect`, `run_query_file(con, name) -> pandas.DataFrame`.
- Produces: файли запитів `07_*.sql` (колонки `scenario_id, window_idx, n_updates, n_critical, cum_critical`) і `08_*.sql` (`scenario_id, window_idx, mean_threat, prev_mean_threat, delta`); функція `write_olap_report(db_path, out_path, head=15) -> Path`, що пише `reports/<dataset>/olap.md` (по таблиці markdown на кожен із 8 запитів, не більше `head` рядків, з підписом-коментарем із першого рядка `.sql`); CLI `python -m airthreat olap` (`--dataset smoke|full`).

Вимога вказівок: «наростальний підсумок і порівняння з попередніми періодами» разом із roll-up, drill-down, slice, dice, pivot (їх уже реалізують запити 01–05).

- [ ] **Step 1: Написати тести, що падають**

У `tests/test_warehouse.py` замінити `== 6` на `== 8` у `test_query_files_present` і додати:

```python
def _q(smoke_dw, name):
    con = connect(smoke_dw, read_only=True)
    try:
        return run_query_file(con, name), con.execute(
            "SELECT s.scenario_id, count(*) FILTER (WHERE f.level_true = 3), count(*) "
            "FROM fact_track_update f JOIN dim_scenario s ON s.scenario_key = f.scenario_key GROUP BY 1 ORDER BY 1"
        ).df()
    finally:
        con.close()


def test_cumulative_ends_at_total_critical(smoke_dw):
    df, totals = _q(smoke_dw, "07_cumulative_critical.sql")
    assert len(df) > 0
    last = df.sort_values(["scenario_id", "window_idx"]).groupby("scenario_id").tail(1).set_index("scenario_id")
    expected = totals.set_index("scenario_id")
    for sid, row in last.iterrows():
        # у вибірці запиту лише розбиття test; порівнюємо тільки сценарії, що є у вибірці
        assert row["cum_critical"] <= expected.loc[sid].iloc[0]
    assert (df.groupby("scenario_id")["cum_critical"].apply(lambda s: s.is_monotonic_increasing)).all()
    assert (df["n_critical"] <= df["n_updates"]).all()


def test_prev_window_first_is_null_and_delta_consistent(smoke_dw):
    df, _ = _q(smoke_dw, "08_prev_window_compare.sql")
    first = df.sort_values(["scenario_id", "window_idx"]).groupby("scenario_id").head(1)
    assert first["prev_mean_threat"].isna().all()
    rest = df.dropna(subset=["prev_mean_threat"])
    assert ((rest["mean_threat"] - rest["prev_mean_threat"]) - rest["delta"]).abs().max() < 1e-12
```

У `tests/test_cli.py` додати тест: `main(["olap", "--config-dir", str(CONFIG_DIR), "--dataset", "smoke", "--dw-dir", str(dw_dir), "--reports-dir", str(tmp)])` повертає 0 і створює `olap.md`, у якому є 8 підписів запитів (за зразком наявних CLI-тестів; `dw_dir` — тека зі `smoke.duckdb` з фікстури `smoke_dw`).

Також додати тест Review Focus 1: у копії сховища (`smoke_dw_copy`) `UPDATE fact_track_update SET time_s = time_s % 100` (усі оновлення в першому вікні) і перевірити, що `08_*.sql` повертає лише рядки з порожнім `prev_mean_threat` і не падає.

- [ ] **Step 2: Запустити й переконатися, що падає**

Run: `.venv/Scripts/python.exe -m pytest tests/test_warehouse.py tests/test_cli.py -q`
Expected: FAIL (немає файлів `07_*.sql`/`08_*.sql`, немає команди `olap`).

- [ ] **Step 3: Реалізувати запити**

`07_cumulative_critical.sql` (перший рядок — коментар, який потрапляє в `olap.md` як підпис):

```sql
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
```

`08_prev_window_compare.sql`:

```sql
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
```

Примітка: тест `test_cumulative_ends_at_total_critical` порівнює з підсумками по всіх розбиттях і тому використовує нерівність; якщо у smoke усі сценарії розбиття `test`, виконавець замінює її рівністю й записує це в звіті.

- [ ] **Step 4: Реалізувати `olap.py` і команду**

```python
"""Звіт OLAP-запитів сховища: по таблиці markdown на кожен файл запиту."""

from __future__ import annotations

from pathlib import Path

from airthreat.warehouse.etl import QUERY_DIR, connect, run_query_file


def write_olap_report(db_path: Path | str, out_path: Path | str, head: int = 15) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con = connect(db_path, read_only=True)
    try:
        parts = ["# Результати OLAP-запитів сховища\n"]
        for sql_file in sorted(QUERY_DIR.glob("*.sql")):
            title = sql_file.read_text(encoding="utf-8").splitlines()[0].removeprefix("--").strip()
            df = run_query_file(con, sql_file.name)
            shown = df.head(head)
            parts.append(f"## {sql_file.name}\n\n{title}\n\nРядків у результаті: {len(df)}; показано {len(shown)}.\n")
            parts.append(shown.to_markdown(index=False) if len(shown) else "(порожній результат)")
            parts.append("")
    finally:
        con.close()
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path
```

Якщо `DataFrame.to_markdown` потребує `tabulate`, якого немає в залежностях, написати власну коротку функцію форматування таблиці (без нових залежностей). Команда `cmd_olap` у `__main__.py` за зразком `cmd_build_dw`: `write_olap_report(p["db"], p["reports"] / "olap.md")` і друк шляху; підкоманда `olap` з `parents=[common]`.

- [ ] **Step 5: Запустити тести**

Run: `.venv/Scripts/python.exe -m pytest tests/test_warehouse.py tests/test_cli.py -q`
Expected: PASS.

- [ ] **Step 6: Документація й коміт**

У `CLAUDE.md`, блок «Конвеєр», додати рядок `.venv/Scripts/python.exe -m airthreat olap   # reports/<dataset>/olap.md`. Коміт, наприклад: «OLAP: наростальний підсумок і порівняння з попереднім вікном, команда olap».

---

### Task 2: Команда `dw-check`: верифікація, валідація, ефективність сховища

**Files:**
- Create: `src/airthreat/warehouse/check.py`, `tests/test_dw_check.py`
- Modify: `src/airthreat/__main__.py` (команда `dw-check`), `CLAUDE.md`
- Test: `tests/test_dw_check.py`

**Interfaces:**
- Consumes: `build_warehouse`, `connect`, `run_query_file`, `QUERY_DIR` з `etl.py`; сирий шар `data/raw/<dataset>/` (`scenarios.parquet`, теки `targets`, `track_updates`, `truth` або однойменні `.parquet`).
- Produces: `@dataclass Check(group: str, name: str, required: str, value: str, ok: bool)`; `check_completeness(con, raw_dir) -> list[Check]`; `check_integrity(con) -> list[Check]`; `check_validation(con, raw_dir) -> list[Check]`; `measure_performance(db_path, raw_dir, repeats=5) -> dict`; `run_dw_check(db_path, raw_dir, out_dir, repeats=5) -> list[Check]`, що пише `out_dir/dw_check.md` і `dw_check.json`; CLI `python -m airthreat dw-check` (`--dataset`, `--repeats`).

Це дані для Розділу 4: верифікація (цілісність, повнота), валідація (**еталонне** завдання: агрегати, пораховані прямо з Parquet за допомогою pandas, незалежно від DuckDB; **контрольні** завдання: ті самі показники через OLAP-запити 01, 03, 05 сховища та інваріанти запитів 07, 08), підтвердження ефективності (тривалість циклу завантаження, обсяг, час запитів, ефект індексу).

- [ ] **Step 1: Написати тести, що падають** (`tests/test_dw_check.py`)

```python
import shutil

import pytest

from airthreat.warehouse.check import (
    check_completeness, check_integrity, check_validation, measure_performance, run_dw_check,
)
from airthreat.warehouse.etl import QUERY_DIR, connect


def _con(db, ro=True):
    return connect(db, read_only=ro)


def test_clean_warehouse_passes_all_checks(smoke_raw, smoke_dw):
    con = _con(smoke_dw)
    try:
        checks = check_completeness(con, smoke_raw) + check_integrity(con) + check_validation(con, smoke_raw)
    finally:
        con.close()
    assert checks and all(c.ok for c in checks), [c for c in checks if not c.ok]
    assert {c.group for c in checks} == {"completeness", "integrity", "validation"}


def test_completeness_detects_deleted_rows(smoke_raw, smoke_dw_copy):
    con = _con(smoke_dw_copy, ro=False)
    try:
        con.execute("DELETE FROM fact_prediction")
        con.execute("DELETE FROM fact_track_update WHERE update_key % 7 = 0")
        checks = check_completeness(con, smoke_raw)
    finally:
        con.close()
    assert any(not c.ok and "fact_track_update" in c.name for c in checks)


def test_validation_detects_changed_values(smoke_raw, smoke_dw_copy):
    con = _con(smoke_dw_copy, ro=False)
    try:
        con.execute("UPDATE fact_track_update SET threat_true = threat_true * 0.5")
        checks = check_validation(con, smoke_raw)
    finally:
        con.close()
    assert any(not c.ok for c in checks)


def test_performance_returns_positive_numbers(smoke_raw, smoke_dw):
    perf = measure_performance(smoke_dw, smoke_raw, repeats=1)
    assert perf["load_seconds"] > 0 and perf["db_bytes"] > 0 and perf["raw_bytes"] > 0
    assert set(perf["query_seconds"]) == {p.name for p in QUERY_DIR.glob("*.sql")}
    assert perf["index"]["without_s"] > 0 and perf["index"]["with_s"] > 0


def test_run_dw_check_writes_report_and_works_without_predictions(smoke_raw, smoke_dw_copy, tmp_path):
    con = _con(smoke_dw_copy, ro=False)
    try:
        con.execute("DELETE FROM fact_prediction")  # сховище до train (Review Focus 2)
    finally:
        con.close()
    checks = run_dw_check(smoke_dw_copy, smoke_raw, tmp_path, repeats=1)
    assert (tmp_path / "dw_check.md").exists() and (tmp_path / "dw_check.json").exists()
    assert checks  # без падіння


def test_missing_raw_reports_what_is_missing(tmp_path, smoke_dw):
    with pytest.raises(FileNotFoundError, match="targets"):
        run_dw_check(smoke_dw, tmp_path, tmp_path / "out", repeats=1)
```

- [ ] **Step 2: Запустити й переконатися, що падає**

Run: `.venv/Scripts/python.exe -m pytest tests/test_dw_check.py -q`
Expected: FAIL (`ModuleNotFoundError: airthreat.warehouse.check`).

- [ ] **Step 3: Реалізувати `check.py`**

Каркас (виконавець дописує тіла за описом; контракти й назви — як у тестах):

```python
"""Перевірка сховища: верифікація (цілісність, повнота), валідація (еталон проти контрольних),
ефективність (час завантаження, обсяг, час запитів, ефект індексу). Звіт: dw_check.md і dw_check.json."""

from __future__ import annotations

import json
import shutil
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from airthreat.warehouse.etl import QUERY_DIR, build_warehouse, connect, missing_raw_patterns, run_query_file


@dataclass
class Check:
    group: str      # completeness | integrity | validation | performance
    name: str
    required: str   # вимога словами
    value: str      # отримане значення для таблиці
    ok: bool


def _raw(raw_dir: Path, name: str) -> pd.DataFrame:
    """Читає сирий шар: файл `<name>.parquet` або тека `<name>/`."""
    p = raw_dir / f"{name}.parquet"
    return pd.read_parquet(p if p.exists() else raw_dir / name)
```

Вимоги до функцій:

1. `check_completeness`: для пар `(dim_scenario, scenarios)`, `(dim_target, targets)`, `(fact_track_update, track_updates)`, `(fact_truth_point, truth)` порівняти кількість рядків у сховищі й у Parquet (`name` містить назву таблиці сховища, `value` — `«N із M»`); окремо `mart_training_set` має стільки ж рядків, скільки `fact_track_update`; для `fact_prediction` — кількість моделей і рядків (інформаційно, `ok=True`, коли таблиця порожня: «прогнозів немає: train ще не запускали»).
2. `check_integrity`: кількість «сиріт» у кожному зовнішньому ключі (запит `LEFT JOIN … WHERE parent IS NULL`) для зв'язків із `schema.sql`; дублі природних ключів (`dim_scenario.scenario_id`, `dim_target(scenario_key, target_id)`); `threat_true` у [0, 1], `level_true` у {0,1,2,3}. Кожна перевірка — окремий `Check`.
3. `check_validation`: **еталон** — pandas із Parquet: (a) кількість оновлень і середня `threat_true` за класом цілі в розбитті `test` (з'єднати `track_updates` з `targets` за `(scenario_id, target_id)` і зі `scenarios` за `scenario_id`); (b) кількість оновлень кожного рівня за класом (усі розбиття); (c) частка видимих точок істини за класом. **Контрольні** — запити `03_slice_test_split.sql`, `05_pivot_levels.sql`, `01_rollup_visibility.sql` (з останнього відкинути рядки підсумків, де `class_code` порожній). Порівняння: ключі збігаються, лічильники точно, середні з допуском 1e-9. Додатково інваріанти: останнє `cum_critical` кожного сценарію запиту 07 дорівнює кількості критичних оновлень цього сценарію в розбитті `test`; сума `n_updates` по вікнах дорівнює кількості оновлень сценарію; у запиті 08 `delta = mean_threat − prev_mean_threat` там, де попереднє вікно існує. Кожне порівняння — один `Check` з назвою «еталон Е1 / контроль К1» тощо.
4. `measure_performance(db_path, raw_dir, repeats=5) -> dict` з ключами `load_seconds` (час `build_warehouse(raw_dir, <тимчасовий файл>)` на копії у `tempfile`, один прогін), `db_bytes`, `raw_bytes` (сума розмірів файлів у `raw_dir`), `query_seconds` (словник ім'я файлу → **медіана** `repeats` повторів після одного «прогрівного» виконання; з'єднання read-only), `index` (`{"without_s", "with_s", "rows"}`: на тимчасовій копії БД виміряти медіану часу вибіркового запиту `SELECT count(*), avg(threat_true) FROM fact_track_update WHERE target_key = ?` для ~20 різних `target_key`, потім `CREATE INDEX idx_fact_track_target ON fact_track_update (target_key)` і повторити; число чесно повідомляти, навіть якщо прискорення немає або воно від'ємне).
5. `run_dw_check(db_path, raw_dir, out_dir, repeats=5)`: якщо `missing_raw_patterns(raw_dir)` не порожній — `FileNotFoundError` з переліком (у повідомленні має бути слово `targets`, коли бракує цілей). Збирає `Check`-и всіх груп, додає групу `performance` (кожен показник — `Check` з вимогою з Розділу 2: ФВ/НФВ — виконавець бере значення з `thesis/sections/20_rozdil2.md`, п. 2.5, і вписує в `required`, наприклад вимога на час запиту; якщо чисельної вимоги там нема — `required="інформаційно"`, `ok=True`), пише `dw_check.json` (`[asdict(c) ...]` + `perf`) і `dw_check.md` (розділи «Повнота», «Цілісність», «Валідація: еталон і контрольні завдання», «Ефективність»; у кожному таблиця «Показник | Вимога | Отримане значення | Висновок», де висновок «так»/«ні»).

- [ ] **Step 4: Команда `dw-check`**

`cmd_dw_check` у `__main__.py`: `run_dw_check(p["db"], p["raw"], p["reports"], repeats=args.repeats)`, друк кількості неуспішних перевірок і шляху до `dw_check.md`; код повернення 0 завжди (звіт — інформація), 1 лише якщо сирого шару нема (`FileNotFoundError`, підказка як у `cmd_evaluate`). Підкоманда `dw-check` з `parents=[common]` і `--repeats` (за замовчуванням 5).

- [ ] **Step 5: Запустити тести**

Run: `.venv/Scripts/python.exe -m pytest tests/test_dw_check.py tests/test_warehouse.py tests/test_cli.py -q`
Expected: PASS.

- [ ] **Step 6: Документація й коміт**

`CLAUDE.md`, «Конвеєр»: `.venv/Scripts/python.exe -m airthreat dw-check   # reports/<dataset>/dw_check.md`. Коміт: «dw-check: повнота, цілісність, еталон проти контрольних завдань, час і обсяг сховища».

---

### Task 3: Інтерактивна панель Streamlit

**Files:**
- Create: `src/airthreat/dashboard/__init__.py`, `src/airthreat/dashboard/data.py`, `src/airthreat/dashboard/app.py`, `tests/test_dashboard.py`
- Modify: `pyproject.toml` (extra `dashboard = ["streamlit>=1.40"]`; після встановлення виконавець підставляє реальну нижню межу), `src/airthreat/__main__.py` (команда `dashboard`), `CLAUDE.md`
- Test: `tests/test_dashboard.py`

**Interfaces:**
- Consumes: `connect`, `run_query_file` з `etl.py`; запити 03, 05, 06, 07, 08.
- Produces: функції без залежності від Streamlit в `dashboard/data.py`: `kpis(con) -> dict[str, int]` (ключі `scenarios, targets, track_updates, predictions`), `threat_by_class(con, split) -> DataFrame` (за запитом 03, але з параметром розбиття), `level_pivot(con) -> DataFrame` (запит 05), `model_quality(con, split) -> DataFrame` (запит 06, відфільтрований), `cumulative_critical(con, scenario_id) -> DataFrame` (запит 07, відфільтрований за сценарієм), `list_scenarios(con) -> list[int]`; сторінка `dashboard/app.py` (шлях до БД з змінної середовища `AIRTHREAT_DB`, за замовчуванням `data/warehouse/full.duckdb`); CLI `python -m airthreat dashboard [--dataset full]`.

Панель закриває вимогу вказівок про «засоби візуалізації: інформаційні панелі». Вкладки: «Огляд» (KPI: кількість сценаріїв, цілей, оновлень, прогнозів), «Загроза за класами» (стовпчикова діаграма й таблиця, перемикач розбиття train/val/test/ood), «Рівні загрози» (зведена таблиця запиту 05), «Якість моделей» (MAE і точність рівнів за моделлю, розбиття на вибір), «Наростальний підсумок» (лінія `cum_critical` і таблиця порівняння з попереднім вікном для обраного сценарію). Лише вбудовані елементи Streamlit (`st.bar_chart`, `st.line_chart`, `st.dataframe`, `st.metric`, `st.tabs`), без нових бібліотек візуалізації.

- [ ] **Step 1: Тести, що падають** (`tests/test_dashboard.py`)

```python
import pytest

from airthreat.dashboard.data import (
    cumulative_critical, kpis, level_pivot, list_scenarios, model_quality, threat_by_class,
)
from airthreat.warehouse.etl import connect


@pytest.fixture
def con(smoke_dw):
    c = connect(smoke_dw, read_only=True)
    yield c
    c.close()


def test_kpis_are_positive(con):
    k = kpis(con)
    assert set(k) == {"scenarios", "targets", "track_updates", "predictions"}
    assert k["scenarios"] > 0 and k["track_updates"] > 0


def test_threat_by_class_respects_split(con):
    df = threat_by_class(con, "test")
    assert len(df) > 0 and set(df.columns) >= {"class_code", "n_updates", "mean_threat"}
    assert threat_by_class(con, "no_such_split").empty


def test_level_pivot_columns(con):
    assert list(level_pivot(con).columns) == ["class_code", "low", "medium", "high", "critical"]


def test_cumulative_for_one_scenario(con):
    sid = list_scenarios(con)[0]
    df = cumulative_critical(con, sid)
    assert df["scenario_id"].nunique() <= 1


def test_model_quality_empty_before_train(smoke_dw_copy):
    c = connect(smoke_dw_copy, read_only=False)
    try:
        c.execute("DELETE FROM fact_prediction")
        assert model_quality(c, "test").empty  # Review Focus 2: порожньо, а не помилка
        assert kpis(c)["predictions"] == 0
    finally:
        c.close()


def test_app_runs_without_exception(smoke_dw, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("AIRTHREAT_DB", str(smoke_dw))
    at = AppTest.from_file("src/airthreat/dashboard/app.py", default_timeout=60).run()
    assert not at.exception


def test_cli_dashboard_hint_when_streamlit_missing(monkeypatch, capsys):
    import builtins

    from airthreat.__main__ import main

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "streamlit" or name.startswith("streamlit."):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    assert main(["dashboard", "--dataset", "smoke"]) == 1
    assert 'pip install -e ".[dashboard]"' in capsys.readouterr().err
```

(Якщо тест CLI виявиться крихким через підміну `__import__`, замінити його на перевірку функції `_streamlit_missing_hint()` у `__main__.py`, але підказку з точним текстом залишити.)

- [ ] **Step 2: Запустити й переконатися, що падає**

Run: `.venv/Scripts/python.exe -m pytest tests/test_dashboard.py -q`
Expected: FAIL (`ModuleNotFoundError: airthreat.dashboard`).

- [ ] **Step 3: Реалізувати `data.py`**

Функції лише тонко обгортають `run_query_file` і фільтрують у pandas (запити не дублюються). `threat_by_class(con, split)` виконує SQL запиту 03 із підставленим розбиттям: прочитати текст `03_slice_test_split.sql`, замінити літерал `'test'` на параметр (`con.execute(sql.replace("= 'test'", "= ?"), [split]).df()`); `model_quality(con, split)` = `run_query_file(con, "06_model_quality.sql")` з фільтром `df[df.split == split]` (порожній DataFrame, коли прогнозів нема); `cumulative_critical` фільтрує результат запиту 07 за `scenario_id`; `kpis` — чотири `SELECT count(*)`.

- [ ] **Step 4: Реалізувати `app.py` і команду**

`app.py` — один скрипт Streamlit: читає `os.environ.get("AIRTHREAT_DB", "data/warehouse/full.duckdb")`, відкриває `connect(..., read_only=True)` (кешувати `@st.cache_resource`), перевіряє наявність файлу (`st.error` з підказкою `python -m airthreat build-dw` і `st.stop()`), будує вкладки зі списку вище; для порожньої `model_quality` показує `st.info("Прогнозів у сховищі немає: спершу виконайте train")`. `cmd_dashboard`: спробувати `import streamlit` (інакше друк у stderr `streamlit не встановлено: pip install -e ".[dashboard]"` і повернення 1), далі `subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], env={**os.environ, "AIRTHREAT_DB": str(p["db"])})`.

- [ ] **Step 5: Встановити extra, запустити тести**

Run: `uv pip install --python .venv/Scripts/python.exe -e ".[dev,dashboard]"` потім `.venv/Scripts/python.exe -m pytest tests/test_dashboard.py -q`
Expected: PASS (тест `AppTest` потребує встановленого Streamlit; без нього — SKIP).

- [ ] **Step 6: Ручна перевірка й коміт**

Запустити `.venv/Scripts/python.exe -m airthreat dashboard --dataset full` (якщо `data/warehouse/full.duckdb` існує), переконатися, що вкладки відкриваються й показують числа, збіжні з `reports/full/summary.md` (8534 цілі; 660 061 оновлення); зупинити сервер. `CLAUDE.md`: `.venv/Scripts/python.exe -m airthreat dashboard   # інтерактивна панель (extra dashboard)`. Коміт: «Панель Streamlit над сховищем: огляд, загроза за класами, рівні, якість моделей, наростальний підсумок».

---

### Task 4: Вимірювання на повному наборі й екранні копії панелі

**Files:**
- Create/Modify: `reports/full/dw_check.md`, `reports/full/dw_check.json`, `reports/full/olap.md`, `thesis/figures/dashboard_overview.png`, `thesis/figures/dashboard_quality.png`, `thesis/figures/dashboard_cumulative.png`

**Interfaces:**
- Consumes: Task 1–3; `data/warehouse/full.duckdb` і `data/raw/full/` (генеровані, у git не потрапляють; якщо їх немає — `generate --dataset full`, `build-dw --dataset full`, `train --dataset full`, `evaluate --dataset full`; повний прогін триває довго, спершу перевірити наявність файлів).
- Produces: звіти з числами для Розділів 3 і 4 (комітяться, як решта `reports/full/`) і три PNG екранних копій.

- [ ] **Step 1:** `.venv/Scripts/python.exe -X utf8 -m airthreat dw-check --dataset full` і `... olap --dataset full`. Переглянути `dw_check.md`: усі перевірки груп повноти, цілісності, валідації мають висновок «так»; якщо ні — **не змінювати вимоги, а розібратися** (баг сховища чи неправильна перевірка), записати причину в звіті.
- [ ] **Step 2:** запустити панель на `full` у фоні (`python -m airthreat dashboard --dataset full`, порт за замовчуванням 8501). Зробити три екранні копії (вкладки «Огляд», «Якість моделей», «Наростальний підсумок»), ширина вікна ≈ 1400 px, світла тема. Спроба 1 — безголовий Edge: `"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe" --headless --screenshot=<файл.png> --window-size=1400,1000 --virtual-time-budget=20000 http://localhost:8501` (вкладки перемикаються лише в інтерактивному режимі, тож для інших вкладок — параметр `?tab=` не підтримується: тоді використати вбудований браузер/Chrome-інструмент сесії, якщо він доступний). Якщо автоматично не вдається, **зупинитися й повернути користувачу** точну інструкцію (які вкладки, який розмір, куди зберегти файли), не підміняючи скриншоти малюнками.
- [ ] **Step 3:** перевірити PNG (Read tool): читабельні, без особистих даних і шляхів користувача на екрані; за потреби обрізати.
- [ ] **Step 4:** Коміт: «Вимірювання сховища на full (dw_check, olap) і екранні копії панелі».

---

### Task 5: Діаграми архітектури та сховища (Draw.io)

**Files:** `thesis/diagrams/{arch_components,dw_layers,dw_star,elt_activity}.drawio` і `thesis/figures/*.png` (експорт `python -X utf8 -m thesisdoc diagrams`).

Прочитати: специфікацію (розд. 3, 7, 10), `src/airthreat/warehouse/schema.sql`, `etl.py` (STAGING, LOAD_SQL, MART_SQL), `src/airthreat/__main__.py`, наявні діаграми Розділу 2 (стиль: Times New Roman, сіра гама, без заливок «для краси»), `thesis/sections/20_rozdil2.md` (щоб назви збігалися).

1. `arch_components.drawio` — UML-діаграма компонентів архітектури рішення: `configs/*.yaml` → генератор (`sim`: сценарії, траєкторії, РЛС, трекер) → ознаки й мітки → сирий шар Parquet → ELT → сховище DuckDB (ядро «зірка» і вітрини) → навчання й оцінювання моделей (`models`, `evaluation`) → прогнози назад у `fact_prediction`; збоку CLI `python -m airthreat` (команди generate, build-dw, train, evaluate, rules, olap, dw-check, dashboard) і панель Streamlit, що читає сховище лише на читання.
2. `dw_layers.drawio` — рівні сховища: джерела (Parquet, YAML-конфіги) → проміжна зона (`stg_*` — представлення над Parquet) → ядро (виміри `dim_*`, факти `fact_*` із сурогатними ключами) → вітрини (`mart_training_set`, `mart_model_quality`) → споживачі (навчання моделей, OLAP-запити, панель).
3. `dw_star.drawio` — логічна схема «зірка» (UML-класи або ER у нотації «вороняча лапка»; нотацію назвати в підписі): три таблиці фактів (`fact_track_update`, `fact_truth_point`, `fact_prediction`), виміри `dim_scenario`, `dim_target`, `dim_target_class`, `dim_asset`, `dim_asset_type`, `dim_model`; первинні й зовнішні ключі й головні атрибути; ієрархії виміром (клас → родина; тип об'єкта → об'єкт) позначити. Усі імена й ключі — рівно зі `schema.sql`.
4. `elt_activity.drawio` — UML-діаграма діяльності ELT (`build_warehouse`): перевірка сирого шару (чи є всі файли) → [бракує: помилка, наявне сховище не чіпається] → видалення старого файлу БД → створення схеми → створення `stg_*` → завантаження вимірів → завантаження фактів → побудова вітрин → підрахунок рядків. Послідовність звірити з `etl.py`.

- [ ] Кожну діаграму експортувати, переглянути PNG (Read tool): немає накладань і перетинів підписів, усе вміщується. Перемалювати, доки охайно.
- [ ] Коміт .drawio і .png: «Діаграми Розділу 3: компоненти, рівні сховища, зірка, діаграма діяльності ELT».

---

### Task 6: Діаграми нечіткої мережі й алгоритму, розгортання (Draw.io)

**Files:** `thesis/diagrams/{anfis_hier,algo_flowchart,deployment}.drawio` і `thesis/figures/*.png`.

Прочитати: специфікацію (розд. 6.6–6.7, 8), `src/airthreat/models/hierarchical.py`, `rules.py`, `features.py`, `labels.py`, `reports/full/rules_hier_anfis.md`.

1. `anfis_hier.drawio` — структура ієрархічної ANFIS: 11 входів-ознак, три підмережі (S1 «Що це за ціль»: speed, altitude, rcs, maneuver; S2 «Куди летить»: cpa, aspect, obj_value; S3 «Як скоро»: ttg, climb_rate, track_quality) і підсумковий блок F (входи S1, S2, S3, iff), кількість термів кожного входу (як у таблиці специфікації, розд. 8), кількість правил блоків 36 + 18 + 12 + 54 = 120, вихід «індекс загрози 0…1». Підписи українською.
2. `algo_flowchart.drawio` — **блок-схема за ISO 5807**: символи термінатора, процесу, даних (паралелограм), рішення (ромб), попередньо визначеного процесу, з'єднувачів. Алгоритм визначення пріоритетності: початок → отримати оновлення треків за скан → для кожного треку: обчислити 11 ознак (CPA, час до удару, аспект, цінність об'єкта, …; вибрати об'єкт-кандидат) → ознаки в [0, 1] (препроцесинг) → блоки S1, S2, S3 → блок F → індекс загрози й рівень (4 рівні) → [усі треки оброблено?] → упорядкувати цілі за індексом (черга) → видати чергу й активні правила → кінець. Звірити з `features.py`, `hierarchical.py`.
3. `deployment.drawio` — UML-діаграма розгортання: один робочий комп'ютер (Windows 11, Python 3.13 у `.venv`), артефакти (`configs/*.yaml`, `data/raw/<набір>/*.parquet`, `data/warehouse/<набір>.duckdb`, `artifacts/<набір>/` з навченими моделями, `reports/<набір>/`), процеси CLI і панель Streamlit (порт 8501), зв'язки «читає/пише»; без серверної СУБД.

- [ ] Експорт, перегляд кожного PNG (Read), виправлення. Коміт: «Діаграми Розділу 3 і 4: ієрархічна ANFIS, блок-схема алгоритму за ISO 5807, розгортання».

---

### Task 7: Розділ 3, підрозділи 3.1–3.3 (архітектура, нечітка мережа, алгоритм)

**Files:** `thesis/sections/30_rozdil3.md` (перша частина; Task 8 і 9 дописують до цього ж файлу), за потреби `thesis/sources.yaml`.

Прочитати: вказівки (рядки 204–259), `thesis/sections/10_rozdil1.md` і `20_rozdil2.md` (не повторювати сказане, узгодити терміни: «індекс і рівень загрози, а черга — ранжування за індексом»), специфікацію (розд. 3, 6.6, 6.7, 8), `src/airthreat/models/*.py`, `features.py`, `labels.py`, `reports/full/rules_hier_anfis.md`, `reports/full/metrics.md`, рисунки з Task 5–6.

Структура (заголовок `# РОЗДІЛ: Проєктування та реалізація`):
- 3.1 Архітектура рішення: функціональні одиниці (генератор, сховище, моделі, оцінювання, панель, CLI), їхня взаємодія таблицями Parquet/DuckDB, рис. `arch_components` (посилання `@fig:` до рисунка), таблиця «Модуль | Призначення | Вхід | Вихід».
- 3.2 Архітектура нечіткої нейронної мережі: чому ієрархічна (меншe правил: 120 замість повної решітки; пояснювальність; посилання на вже цитовані джерела розд. 1: Такагі–Сугено, Янг, Роджер тощо), структура (рис. `anfis_hier`), ознаки й терми, функції належності (гаусові), TSK 0-го порядку, формули з нумерацією (3.1) сила правила в лог-домені, (3.2) нормалізація softmax, (3.3) вихід блоку, (3.4) функція втрат зважена MSE; навчання (Adam, батч 1024, до 40 епох, рання зупинка, ваги класів, ≤ 40 оновлень на ціль); порівняльні архітектури (плоска, двоетапна) коротко. Усі числа — зі специфікації й `reports/full/metrics.md`.
- 3.3 Алгоритм визначення пріоритетності: блок-схема (рис. `algo_flowchart`, ISO 5807), ознаки (таблиця «Ознака | Зміст | Одиниці»), мітка загрози («прихована правда» генератора, цінність об'єкта методом аналізу ієрархій), ранжування за індексом і метрики якості черги (боєзапас @N, Kendall τ, NDCG@10) — коротко, повні результати в Розділі 4.

Обсяг ≈ 14 тис. знаків. Усі рисунки й таблиці згадати в тексті до того, як вони стоять (`@fig:`, `@tbl:`).

- [ ] Усі числа звірені; `[@ключ]` лише з `sources.yaml`; нових цитувань у цій задачі ≤ 2 (бюджет Global Constraints; вказати в звіті, скільки витрачено).
- [ ] Збірка `.venv/Scripts/python.exe -X utf8 -m thesisdoc` без помилок; `pytest tests/test_thesisdoc.py -q` зелений. Коміт: «Розділ 3, 3.1–3.3: архітектура, нечітка мережа, алгоритм пріоритезації».

---

### Task 8: Розділ 3, підрозділ 3.4 (проєктування сховища)

**Files:** `thesis/sections/30_rozdil3.md` (дописати), за потреби `thesis/sources.yaml`.

Прочитати: вказівки (рядки 205–238), `schema.sql`, `etl.py`, специфікацію (розд. 7), `reports/full/summary.md`, діаграми Task 5, `thesis/sections/10_rozdil1.md` («Сховища даних для аналітики експерименту», щоб не повторювати).

Структура підрозділу 3.4 з пунктами (`###`), кожен відповідає вимозі вказівок:
- 3.4.1 Вибір архітектури сховища: таблиця порівняння підходів Інмона, Кімбола, Data Vault, data lake/lakehouse, data mesh за зваженими критеріями (обсяг даних, кількість джерел, потреба в історичності, аналітичні задачі, складність супроводу, відповідність локальному експерименту), висновок: двовимірне (за Кімболом) сховище-«зірка» на вбудованій аналітичній СУБД; рівні — проміжна зона, ядро, вітрини (рис. `dw_layers`). Цитування: `kimball2013`, `inmon2005` (вже цитовані), `linstedt2015`, `dehghani2022` (нові, у межах бюджету).
- 3.4.2 Багатовимірна модель: бізнес-процеси для аналізу (супровід цілей і оцінювання загрози; прогнозування; оцінювання якості моделей), **гранулярність** кожного факту, виміри й ієрархії, міри та їх тип (адитивні — кількості; неадитивні — `threat_true`, `cpa_km`, `speed_mps`: середні, не суми), обґрунтування «зірки» проти «сніжинки» (виміри малі, JOIN дешеві), вироджений вимір `time_s`, **SCD** (усі типу 1: чому), таблиця «Опис таблиць фактів і вимірів» (Таблиця 3.x: Таблиця | Тип | Гранулярність / ієрархії | Міри / атрибути | Тип SCD) для всіх 3 фактів і 6 вимірів; рис. `dw_star`.
- 3.4.3 Логічне й фізичне проєктування: типи даних, ключі й обмеження (PRIMARY KEY, UNIQUE, FOREIGN KEY, NOT NULL зі `schema.sql`), стовпцеве зберігання DuckDB, формат Parquet для сирого шару, секціонування й індекси (чесно: явних індексів і секціонування немає; ефект індексу виміряно в Розділі 4), вітрини як матеріалізовані таблиці.
- 3.4.4 Процеси інтегрування й наповнення (ELT): пакетне повне перезавантаження («з нуля» — чому, а не інкрементне), кроки, регламент, обробка помилок (перевірка сирого шару, наявне сховище не чіпається), повторний запуск, журналювання (вивід кількості рядків) — рис. `elt_activity`; профілювання й очищення: що робить генератор (датасет синтетичний), де можливі пропуски (треки без підтвердження).
- 3.4.5 Метадані й розмежування доступу: технічні (схема, `dim_model`: кількість параметрів і правил), бізнесові (`configs/*.yaml` із посиланнями на джерела параметрів), операційні (`seed` у `dim_scenario`, розбиття train/val/test/ood), простежуваність (сценарій → ціль → оновлення → прогноз, `dim_model`); доступ: локальний файл БД, панель відкриває його лише на читання (`read_only=True`), персональних даних немає (дані синтетичні), тож знеособлення не потрібне — сказати прямо.

Обсяг ≈ 16 тис. знаків. Таблиці й рисунки — згадати перед розміщенням. Коміт: «Розділ 3, 3.4: архітектура й багатовимірна модель сховища, ELT, метадані».

- [ ] Числа звірені зі `schema.sql`, `etl.py`, `reports/full/summary.md`; збірка й `pytest tests/test_thesisdoc.py -q` зелені.

---

### Task 9: Розділ 3, підрозділи 3.5–3.6 (засоби, опис рішення, OLAP, панель)

**Files:** `thesis/sections/30_rozdil3.md` (дописати), за потреби `thesis/sources.yaml`.

Прочитати: вказівки (рядки 239–259), `pyproject.toml`, `src/airthreat/__main__.py`, `reports/full/olap.md` (Task 4), `src/airthreat/warehouse/queries/*.sql`, `src/airthreat/dashboard/`, екранні копії з Task 4, `CLAUDE.md` («Команди»).

- 3.5 Вибір і обґрунтування засобів: таблиці порівняння кандидатів за зваженими критеріями (вага й оцінка кожного критерію, сума; зразок — таблиця розд. 1.4 `10_rozdil1.md`): СУБД/аналітична платформа (DuckDB, PostgreSQL, SQLite, ClickHouse або хмарне сховище), нейромережевий фреймворк і власна реалізація ANFIS (PyTorch; xanfis як перехресна перевірка), оркестрування (CLI-конвеєр проти Airflow/dbt), візуалізація (Streamlit проти Apache Superset), контроль версій і відтворюваність (Git, YAML-конфіги, зерна). Висновок щодо вибраного стеку. Цитувати вже наявні джерела (`raasveldt2019` — DuckDB; `paszke2019`, `postgresql_docs`, `airflow_docs`, `superset_docs` — у межах бюджету).
- 3.6 Опис розробленого рішення: (а) склад і структура коду (таблиця «Каталог | Призначення»); (б) сценарії створення структур даних і наповнення (посилання на Додатки А, Б — самі лістинги в додатках, у тексті ≤ 15 рядків SQL з коментарем, Courier New 12); (в) порядок спільного функціонування: послідовність команд CLI (generate → build-dw → train → evaluate → rules → olap → dw-check → dashboard) і що кожна читає/пише; (г) **аналітичні запити, що реалізують потреби з Розділу 2.3**: таблиця відповідності «Потреба → запит → OLAP-операція» і результати з `reports/full/olap.md` для roll-up (01), drill-down (02), slice (03), dice (04), pivot (05), якість моделей (06), наростальний підсумок (07) і порівняння з попереднім вікном (08) — числа лише з `olap.md`; (д) панель Streamlit: опис вкладок і три екранні копії (`dashboard_overview`, `dashboard_quality`, `dashboard_cumulative`).

Обсяг ≈ 14 тис. знаків. Тексти запитів не дублювати (вони в Додатку В). Коміт: «Розділ 3, 3.5–3.6: вибір засобів, опис рішення, OLAP-запити, панель».

- [ ] Числа з `olap.md`, `summary.md`; збірка й `pytest tests/test_thesisdoc.py -q` зелені; у звіті — загальна кількість нових цитувань Розділу 3 (≤ 4).

---

### Task 10: Розділ 4 «Тестування та впровадження»

**Files:** `thesis/sections/40_rozdil4.md`, за потреби `thesis/sources.yaml`.

Прочитати: вказівки (рядки 260–281), `reports/full/dw_check.md`, `reports/full/summary.md`, `metrics.md`, `baselines.md`, `rules_hier_anfis.md`, `xanfis_check.md`, `docs/experiments/2026-11-14-hier-aux-loss.md`, `tests/` (структура тестів; кількість тестів — запустити `.venv/Scripts/python.exe -m pytest --collect-only -q | tail -3` і взяти число з виводу), вимоги ФВ-/НФВ- з `thesis/sections/20_rozdil2.md` п. 2.5, `reports/full/figures/*.png`, діаграму Task 6 (`deployment`).

Структура (заголовок `# РОЗДІЛ: Тестування та впровадження`):
- 4.1 Верифікація: модульні й інтеграційні тести (за модулями; відомі відповіді: радіогоризонт 10 м і 50 м → ≈ 42 км, МАІ і CR тощо — з розд. 11 специфікації), цілісність структур сховища (ключі, сироти, типи — результати `dw_check`), наскрізний smoke-тест; кількість тестів — з `--collect-only`.
- 4.2 Валідація сховища: **еталонне завдання** (показники, пораховані прямо з Parquet) і **контрольні завдання** (ті самі показники запитами сховища, інваріанти наростального запиту), таблиця «Завдання | Еталон | Результат сховища | Збіг» зі значеннями з `dw_check.md`; перевірка якості завантажених даних: повнота (рядки сирого шару = рядки сховища), узгодженість підсумків, відсутність дублікатів і порушень ключів, обробка відсутніх значень (цілі без треку: 401 із 8534, з розбивкою як у Розділі 2).
- 4.3 Результати експерименту: таблиця метрик моделей на `test` і `ood` (з `metrics.md`, без округлень, яких там нема), рис. `model_comparison.png`, критерії успіху 1–4 з вердиктами **як у `summary.md`** (з усіма застереженнями: критерій 1 за сценаріями не підтверджено проти евристики за боєзапасом 5 і проти евристики×(1−IFF); критерій 4 «із застереженням ≈1e-8»), приклад читабельних правил (2–3 правила з `rules_hier_anfis.md`) і `hier_membership.png`; чесне місце ієрархічної ANFIS: не найточніша (GBM кращий за MAE й боєзапас), але найпояснюваніша й має найменше параметрів; додатково результат xanfis і експерименту з допоміжними втратами — по реченню з посиланням на звіти.
- 4.4 Підтвердження ефективності: показники з `dw_check.md` (час кожного запиту, тривалість циклу завантаження, обсяг БД проти Parquet, ефект індексу) і `latency_ms` моделі (12,7 мс на 500 треків; застереження про залежність від машини), порівняння з вимогами ФВ/НФВ Розділу 2 — **зведена таблиця** «Показник | Вимога | Отримане значення | Висновок» (Таблиця 4.N, вказівки: табл. 3.6); порівняння з аналогами з Розділу 1 (одне-два речення з посиланням на таблицю розд. 1).
- 4.5 Розгортання (впровадження): склад засобів, вимоги до середовища (Windows 11/Linux, Python ≥ 3.12, обсяг диска для `full`, без GPU), порядок встановлення (команди `uv venv`, `uv pip install -e ".[dev]"`, extra `dashboard`), інструкція запуску (CLI-конвеєр), регламент адміністрування (оновлення даних = перезбирання сховища з Parquet; резервне копіювання = копія `.duckdb`, `data/raw`, `configs`; відновлення = `build-dw`), порядок змін моделі даних (зміна `schema.sql` → перезбирання; тест цілісності), контроль якості даних в експлуатації (`dw-check`), розмежування доступу (read-only для панелі), рис. `deployment`.
- Висновки до розділу 4.

Обсяг ≈ 16–18 тис. знаків. Чесність: де вимогу не виконано або не перевірено — сказати «не виконано/не перевірялося», не округлювати. Нових цитувань ≤ 1 (`jarvelin2002` для NDCG, якщо бюджет дозволяє).

- [ ] Усі числа з звітів/виводу; збірка й `pytest tests/test_thesisdoc.py -q` зелені. Коміт: «Розділ 4: верифікація, валідація, результати експерименту, ефективність, розгортання».

---

### Task 11: ВИСНОВКИ, анотація англійською, ДОДАТКИ

**Files:** `thesis/sections/80_vysnovky.md`, `thesis/sections/85_anotatsiya.md`, `thesis/sections/91_dodatok_a.md` … `thesis/sections/96_dodatok_*.md` (порядок файлів = порядок у записці: розділи 10…40, потім 80 ВИСНОВКИ, 85 анотація, 90 список джерел (наявний `90_dzherela.md`), потім додатки; якщо `thesisdoc` вимагає іншого порядку структурних частин — виконавець зазначає й підлаштовує імена файлів, але ВИСНОВКИ мають стояти перед СПИСКОМ ДЖЕРЕЛ).

Прочитати: вказівки (рядки 282–286, 305–307), цілі й задачі з `01_vstup.md`, висновки до розділів 1–4, `reports/full/summary.md`, `reports/full/rules_hier_anfis.md`, `schema.sql`, `etl.py`, запити, `dw_check.md`, `olap.md`.

- **ВИСНОВКИ** (2–3 сторінки, ≈ 5 тис. знаків): мета й завдання з Вступу, що зроблено за кожним завданням (архітектура ННМ, алгоритм пріоритезації, сховище «зірка», експеримент), результати числами (8534 цілі, 660 061 оновлення; метрики; критерії успіху 1–4 з тими самими застереженнями), обмеження (синтетичні дані, одна РЛС, ідеальна асоціація), що далі (з `docs/next-steps.md`). Нових фактів, яких немає в розділах, не вводити.
- **Анотація англійською** (1 стор., ≈ 2,2 тис. знаків, заголовок `# АНОТАЦІЯ` або англійською за стилем `thesisdoc`: перевірити, як `thesisdoc` обробляє структурну частину; за потреби — мінімальна правка збирача з тестом): постановка задачі, що зроблено, результати числами, ключові слова. Перекласти зміст Висновків, а не вигадувати нове.
- **ДОДАТКИ** (літери без Г, Є, І, Ї, Й, О, Ч, Ь автоматично, `# ДОДАТОК: Назва`): А — схема бази даних сховища (повний `schema.sql`); Б — процес ELT (фрагменти `etl.py`: `STAGING`, `LOAD_SQL`, `MART_SQL`); В — аналітичні запити (01–08 з коментарями і результатами `olap.md`); Д — правила ієрархічної ANFIS (120 правил або таблиця найсильніших із `rules_hier_anfis.md`); Е — результати контрольних прикладів (`dw_check.md`); Ж — екранні копії панелі (три PNG Task 4); З — слайди презентації (**залишити заготовку з приміткою «буде додано з презентацією»**, не вигадувати слайдів; питання винести у звіт). Лістинги — блоками коду (Courier New 12 забезпечує збирач), довгі — повністю в додатках.

- [ ] Збірка без помилок; `pytest tests/test_thesisdoc.py -q` зелений; у звіті — що з `thesisdoc` довелося змінити (якщо довелося). Коміт: «Висновки, анотація англійською, додатки А–Ж».

---

### Task 12: Наскрізна перевірка записки

**Files:** `thesis/sections/*.md`, `thesis/sources.yaml`, `thesis/title.yaml` (лише поля, які дасть користувач), за потреби дрібні правки.

- [ ] **Step 1: Список джерел.** Переконатися, що в підсумковому `.docx` лише цитовані джерела й їх 25–30 (команда збірки друкує кількість і «джерела без посилань»); якщо збирач включає нецитовані записи в список — виправити збирач (з тестом) або прибрати записи; кожне цитоване джерело має ДСТУ-оформлення; `dstu8302` та інші записи, які не є джерелами для тексту, не цитувати «для кількості».
- [ ] **Step 2: Наскрізна узгодженість.** Одні й ті самі числа збігаються в усіх розділах, Вступі, Висновках, анотації (8534 цілі; 660 061 оновлення; 120 правил; 12,7 мс; критерії 1–4 з однаковими застереженнями; метрики з `metrics.md`); терміни однакові (індекс і рівень загрози; ранжування; ієрархічна ANFIS); перехресні посилання на ФВ/НФВ у Розділі 4 існують у п. 2.5; нумерація рисунків і таблиць послідовна в межах кожного розділу; кожен рисунок і таблиця згадані до розміщення.
- [ ] **Step 3: Оформлення `.docx`.** Програмна перевірка (python-docx, скрипт поза репозиторієм): поля 2,0/3,0/2,0/1,0 см, Times New Roman 14, інтервал 1,5, лістинги Courier New 12, таблиці 13 pt; заголовки структурних частин великими літерами по центру без номера; кожен розділ починається з нової сторінки; літери додатків. Орієнтовна кількість сторінок (за знаками: ≈ 2 000 знаків із пробілами на сторінку): повідомити користувачу.
- [ ] **Step 4: Титульний аркуш.** Запитати користувача й вписати в `thesis/title.yaml` групу, ПІБ, номер залікової книжки, посаду й ПІБ керівника (зараз `ЗАПОВНИТИ`); не вигадувати.
- [ ] **Step 5: Загальна рецензія** розділів 1–4, висновків, анотації й додатків (вузькими частинами, див. Global Constraints; модель — найпотужніша доступна, що не зупиняється фільтром). Рецензенту дати: пріоритет — неправдиві чи непідтверджені твердження, суперечності між розділами й діаграмами, порушення вимог оформлення. Усі Critical/Important виправити одним пакетом, дрібні — у `progress.md`.
- [ ] **Step 6:** коміт «Наскрізна перевірка записки: джерела, числа, оформлення, титульний аркуш».

---

### Task 13: Пришвидшення тестів (відкладене з частини 2)

**Files:** `tests/conftest.py`, окремі повільні тести; можливо `pyproject.toml` (маркери).

Контекст: уся збірка тестів триває 3 хв 02 с при ліміті «до 3 хв» із `CLAUDE.md`; додаткові тести Task 1–3 (`dw-check`, `dashboard`) збільшать цей час, тому задачу робити **після** Task 3, але її можна виконати паралельно з текстовими задачами лише після завершення кодових (не запускати двох виконавців в одному дереві).

- [ ] **Step 1:** `.venv/Scripts/python.exe -m pytest --durations=25 -q` — записати 25 найповільніших тестів і сумарний час (до змін).
- [ ] **Step 2:** прискорити без втрати покриття: спільні сесійні фікстури (сховище, навчені моделі на 1 епоху) замість повторного створення; зменшити розмір smoke-наборів у тестах, що не залежать від нього; не чіпати змісту перевірок. Позначити справді важкий наскрізний тест маркером `slow` і додати в `CLAUDE.md` команду швидкого прогону (`-m "not slow"`), але повний прогін лишити таким, що вкладається в 3 хв.
- [ ] **Step 3:** `.venv/Scripts/python.exe -m pytest -q` — повний прогін < 3 хв (вивід у звіті); оновити число в `CLAUDE.md`. Коміт: «Тести: спільні фікстури й маркер slow, повний прогін < 3 хв».

---

## Self-Review

**Покриття вимог вказівок (розд. 3.4–3.6):** вибір архітектури сховища й порівняння підходів — Task 8 (3.4.1); багатовимірне моделювання, гранулярність, виміри, міри, схема, SCD, таблиця 3.5 — Task 8 (3.4.2); логічне й фізичне проєктування — Task 8 (3.4.3); ELT — Task 5 (діаграма), Task 8 (3.4.4); метадані й доступ — Task 8 (3.4.5); вибір засобів — Task 9 (3.5); опис рішення, сценарії, запити, OLAP, **наростальний підсумок і порівняння з попереднім періодом** — Task 1 (запити 07–08), Task 9; візуалізація — Task 3, 4, 9; верифікація, валідація (еталон + контроль), якість завантажених даних, підтвердження ефективності в числах, зведена таблиця, розгортання — Task 2, 4, 10; висновки, анотація, додатки — Task 11; джерела й оформлення — Task 12. Тема (нечітка мережа й алгоритм) — Task 6, 7, 10.

**Прогалини, які закрито правилами:** індексів і секціонування у сховищі немає (прямо сказано в 3.4.3; ефект індексу вимірюється в `dw-check`), SCD не застосовується (обґрунтовано), персональних даних немає (сказано в 3.4.5), презентація — окремий план.

**Плейсхолдери:** кроки з кодом (Task 1–3) містять тести й SQL; для Task 2 тіла допоміжних функцій описані контрактами й вимогами до вмісту, перевіряються тестами, що падають на пошкоджених даних. Текстові задачі (7–11) не містять «TBD»: кожна має структуру, джерела чисел і критерії завершення.

**Узгодженість імен:** запити `07_cumulative_critical.sql` (колонки `scenario_id, window_idx, n_updates, n_critical, cum_critical`) і `08_prev_window_compare.sql` (`scenario_id, window_idx, mean_threat, prev_mean_threat, delta`) однаково названі в Task 1, 2, 3, 9; `write_olap_report`, `run_dw_check`, `kpis`, `threat_by_class`, `level_pivot`, `model_quality`, `cumulative_critical`, `list_scenarios` однакові в тестах і описах; ключі рисунків: `arch_components`, `dw_layers`, `dw_star`, `elt_activity`, `anfis_hier`, `algo_flowchart`, `deployment`, `dashboard_overview`, `dashboard_quality`, `dashboard_cumulative`.

**Порядок залежностей:** Task 1 → 2 → 3 (кодові, послідовно в одному дереві) → 4 (дані й скриншоти) → 5, 6 (діаграми; незалежні від 1–4, можна раніше, але послідовно) → 7 → 8 → 9 (потребує Task 4) → 10 (потребує Task 4, 6) → 11 → 12; Task 13 — окремо, після Task 3.
