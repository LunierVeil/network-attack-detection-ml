# Обнаружение сетевых атак

В репозитории два эксперимента. Ноутбук производственной практики сравнивает три модели на CIC‑IDS2017. Бакалаврский пайплайн объединяет CIC‑IDS2017 и CIC‑DDoS2019.

## Быстрый запуск практики

1. Распакуйте восемь CSV из архива `MachineLearningCSV.zip` прямо в `data/raw/cic_ids_2017_pcap/`. [Источник CIC‑IDS2017 в Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html).
2. Из **корня репозитория** настройте окружение Python 3.12 и откройте JupyterLab.

   ```bash
   python3.12 -m venv .venv-practice
   source .venv-practice/bin/activate
   python -m pip install -r requirements-practice.txt
   jupyter lab
   ```

3. Откройте [notebooks/01_practice_baselines.ipynb](notebooks/01_practice_baselines.ipynb), перезапустите ядро и выполните ячейки сверху вниз. Ячейки разбиения, обучения и оценки можно запускать последовательно во время защиты.

В режиме `DEMO` по умолчанию берётся фиксированная подвыборка из 12 000 строк до дедупликации. XGBoost и оба варианта CatBoost заново обучаются на CPU по 24 итерации и оцениваются на общем test. После установки зависимостей для запуска достаточно локальных CSV. В первой ячейке можно изменить `DEMO_ROWS`, `DEMO_MIN_ROWS_PER_CLASS` и `DEMO_ITERATIONS`. `MODE = "FULL"` загружает весь CIC‑IDS2017.

В том же окружении можно выполнить ноутбук из терминала.

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/01_practice_baselines.ipynb
```

## Структура и результаты

| Путь | Содержимое |
|---|---|
| `notebooks/01_practice_baselines.ipynb` | Ноутбук защиты. Состав выборок, метрики, матрицы ошибок и время прогона сохраняются в выводах ячеек. |
| `src/` | Подготовка данных, обучение, оценка и вспомогательные команды. `flow_csv.py` содержит общее чтение CSV и сопоставление колонок. |
| `config.yaml` | Пути к данным и артефактам, сопоставление признаков и настройки бакалаврского пайплайна. |
| `data/raw/`, `data/processed/` | Исходные CSV и промежуточные train/test в Parquet для бакалаврского пайплайна. |
| `models/`, `reports/`, `logs/` | Модели, метрики, предсказания и журналы бакалаврского пайплайна. |

## Бакалаврский пайплайн

Для этого запуска нужны оба набора. Разместите исходные CSV в `data/raw/cic_ids_2017_pcap/` и `data/raw/cic_ddos_2019/`. Команды выполняются из корня репозитория в активном окружении.

```bash
pip install -r requirements.txt
python src/preprocess.py
python src/train_catboost.py
python src/test_catboost.py
```

`preprocess.py` объединяет наборы и балансирует train по настройкам `config.yaml`. Для XGBoost, LightGBM и Random Forest используйте соответствующие пары `src/train_<model>.py` и `src/test_<model>.py`, где `<model>` — `xgboost`, `lightgbm` или `random_forest`. Обучайте модель перед запуском её оценки.

`python src/check_labels.py` проверяет метки в Parquet и сохраняет графики в `img/`. `python src/generate_comparison.py` собирает имеющиеся отчёты в `reports/comparison.csv`. Для обеих утилит также действуют прежние команды из корня, `python check_labels.py` и `python generate_comparison.py`.
