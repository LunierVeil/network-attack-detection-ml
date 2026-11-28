# Обнаружение сетевых атак

В репозитории два эксперимента. Ноутбук производственной практики сравнивает три модели на CIC‑IDS2017. Бакалаврский пайплайн объединяет CIC‑IDS2017 и CIC‑DDoS2019.

## Быстрый запуск практики

### Google Colab

1. Откройте [ноутбук в Colab](https://colab.research.google.com/drive/1uMr7kTCLyzXZR2iEB8bgGHAtCarz3qmj) или [версию из ветки magistracy/practice-baselines](https://colab.research.google.com/github/LunierVeil/network-attack-detection-ml/blob/magistracy/practice-baselines/notebooks/01_practice_baselines.ipynb). Подключите среду CPU.
2. Выберите **Среда выполнения → Выполнить все**. Первая ячейка получает код, готовит зависимости и, если проверенных CSV ещё нет, скачивает полный ZIP (224 МиБ) в сессионное хранилище. Распаковка создаёт восемь CSV в `data/raw/cic_ids_2017_pcap/`. Для первого запуска нужен интернет.

Источник данных — [CIC / University of New Brunswick](https://www.unb.ca/cic/datasets/ids-2017.html). Страница CIC ведёт на форму, поэтому для автономного запуска используется [публичное зеркало оригинального ZIP на Hugging Face](https://huggingface.co/datasets/bencorn/CICIDS2017/tree/811c007f08d693a8a8b4226c197c138391806ce6/csvs). Ревизия и SHA-256 архива зафиксированы. SHA-256 каждого CSV сверяется с файлами, использованными в исходном эксперименте.

### Локальный JupyterLab

1. Подготовьте восемь CSV CIC‑IDS2017 в `data/raw/cic_ids_2017_pcap/` либо положите туда `MachineLearningCSV.zip`. Первая ячейка также ищет архив рядом с ноутбуком, в корне проекта и в `data/raw/`. Локальный запуск использует файлы на диске. [Источник CIC‑IDS2017 в Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html).
2. Для JupyterLab из **корня репозитория** настройте окружение Python 3.12 и запустите приложение.

   ```bash
   python3.12 -m venv .venv-practice
   source .venv-practice/bin/activate
   python -m pip install -r requirements-practice.txt
   jupyter lab
   ```

3. Откройте [notebooks/01_practice_baselines.ipynb](notebooks/01_practice_baselines.ipynb) с ядром из этого окружения и выполните ячейки сверху вниз. Первая ячейка находит проект, устанавливает недостающие зависимости в окружение ядра и проверяет CSV. Если библиотека была обновлена после импорта, перезапустите ядро по подсказке.

В режиме `DEMO` по умолчанию берётся фиксированная подвыборка из 12 000 строк до дедупликации. XGBoost и оба варианта CatBoost заново обучаются на CPU по 24 итерации и оцениваются на общем test. После установки зависимостей для запуска достаточно локальных CSV. В первой ячейке можно изменить `DEMO_ROWS`, `DEMO_MIN_ROWS_PER_CLASS` и `DEMO_ITERATIONS`. `MODE = "FULL"` загружает весь CIC‑IDS2017.

Для подготовки к защите используйте [построчный разбор](docs/practice_notebook_walkthrough.md). В конце ноутбука находится раздел **«Проверка моделей на отдельных сетевых потоках»**. После обучения и оценки меняйте класс или индекс и повторно запускайте только ячейку стенда.

В ноутбуке видны разбиение, параметры, три вызова обучения и формулы оценки. Подготовку ядра и данных выполняет `src/practice_setup.py`, оформление таблиц, аудит и графики — `src/practice_reports.py`.

Для устной защиты в ноутбуке есть оглавление, пояснения рядом с кодом, разбор фактических матриц ошибок и 70 вопросов с ответами. В [построчном разборе](docs/practice_notebook_walkthrough.md) приведены номера строк с учётом комментариев. Все вычислительные ячейки проверены на совпадение AST с исходной версией.

В том же окружении можно выполнить ноутбук из терминала.

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/01_practice_baselines.ipynb
```

## Проверка типов

В VS Code выберите один и тот же интерпретатор для проекта и ноутбука. Для существующего проектного окружения это `.venv` в корне. В списке ядер ноутбука выберите Python из этого окружения.

Для отдельной проверки Pyright установите аннотации библиотек в выбранное окружение и передайте ему этот интерпретатор.

```bash
.venv/bin/python -m pip install pandas-stubs==3.1.0.261029 scikit-learn-stubs==0.0.3
pyright --pythonpath .venv/bin/python
```

Pyright CLI проверяет Python-файлы. Для проверки ячеек ему можно передать временный `.py`, где ячейки собраны в порядке исполнения. Панель Problems в VS Code проверяет открытый ноутбук отдельно. В Colab редактор может подчёркивать импорты из `src` до запуска, потому что каталог репозитория добавляется в путь поиска во время выполнения первой ячейки.

## Структура и результаты

| Путь | Содержимое |
|---|---|
| `notebooks/01_practice_baselines.ipynb` | Ноутбук защиты. Состав выборок, размеры моделей, метрики, матрицы ошибок и время прогона сохраняются в выводах ячеек. |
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
