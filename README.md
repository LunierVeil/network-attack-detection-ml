# Network IDS Pipeline

ETL-пайплайн и ML-модели для обнаружения сетевых атак на основе CIC-IDS2017 и CIC-DDoS2019.

## 🛠️ Стек
- **Язык/Библиотеки:** Python, pandas, NumPy, scikit-learn, imbalanced-learn
- **Модели:** XGBoost, CatBoost, LightGBM, Random Forest
- **Инфраструктура:** Docker (официальный образ RAPIDS), GPU, YAML-конфиги, Parquet

## 📊 Датасеты
- CIC-IDS2017 + CIC-DDoS2019
- Объём: >6 ГБ, >15 млн строк, 19 классов атак

## ✅ Что сделано
- ETL-пайплайн с почанковой обработкой и конвертацией в Parquet (~60% экономии памяти)
- Полное управление через `config.yaml` + детальное логирование каждого этапа
- Обучение и сравнение 4 моделей с GPU-ускорением в Docker-контейнере
- Балансировка 19 классов через SMOTE + кастомный undersampling
- **CatBoost** показал лучшие результаты по F1-macro и устойчивости к шуму

## 📁 Структура проекта
- `src/` — скрипты предобработки, обучения и тестирования
- `config/` — конфигурационные файлы (YAML)
- `data/` — директории для данных (не коммитятся)
- `models/`, `reports/`, `logs/` — артефакты (игнорируются в `.gitignore`)

## 🚀 Запуск
```bash
pip install -r requirements.txt
python src/preprocess.py
python src/train_catboost.py
