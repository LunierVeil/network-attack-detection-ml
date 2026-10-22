import os
import time
import logging
import yaml
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split

# --- Настройка логирования ---
# Создаём папку для логов
log_dir = "E:/diplom/logs"
os.makedirs(log_dir, exist_ok=True)

# Настройка логгера
logger = logging.getLogger('LightGBM Trainer')
logger.setLevel(logging.INFO)

# Форматтер для логов
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

# Консольный обработчик
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# Файловый обработчик
file_handler = logging.FileHandler(os.path.join(log_dir, "train_lightgbm.log"), mode='a', encoding='utf-8')
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

def _save_training_time(config, model_name, seconds):
    """Сохраняет реальное время обучения в reports/<model>/training_time.json."""
    import json
    report_dir = config["paths"]["reports"][model_name]
    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, "training_time.json"), "w") as f:
        json.dump({"model": model_name, "training_time_s": round(seconds, 2)}, f)
    logger.info(f" Время обучения {model_name}: {seconds/60:.1f} мин")


# --- Загрузка конфигурации из config.yaml ---
try:
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
        logger.info(" Конфигурация успешно загружена")
except FileNotFoundError:
    logger.error("❌ Файл config.yaml не найден")
    exit(1)
except yaml.YAMLError as e:
    logger.error(f"❌ Ошибка парсинга YAML: {e}")
    exit(1)

# --- Получаем параметры из конфига ---
try:
    # Пути
    x_train_path = config["paths"]["data_paths"]["x_train"]
    y_train_path = config["paths"]["data_paths"]["y_train"]
    model_save_dir = config["paths"]["models"]["lightgbm"]

    # Обучение
    train_config = config["training"]["lightgbm"]

    # Фичи
    cat_features = config["features"].get("categorical_features", [])
    expected_features = config["features"]["common_features"] + cat_features

    # Предобработка
    random_state = config["preprocessing"]["random_state"]

    logger.info(" Параметры из конфига успешно загружены")
except KeyError as e:
    logger.error(f"❌ Отсутствует обязательный ключ в конфиге: {e}")
    exit(1)

# --- Создание директории для модели ---
os.makedirs(model_save_dir, exist_ok=True)
model_save_path = os.path.join(model_save_dir, "model.txt")

# --- Загрузка данных из Parquet ---
try:
    logger.info(f" Загрузка данных из {x_train_path} и {y_train_path}")
    X = pd.read_parquet(x_train_path)
    y = pd.read_parquet(y_train_path).squeeze()
    logger.info(f" Загружено {X.shape[0]} образцов с {X.shape[1]} признаками")
except Exception as e:
    logger.error(f"❌ Ошибка загрузки данных: {e}")
    exit(1)

# --- Проверка данных на пропуски и бесконечные значения ---
logger.info(" Проверка данных на пропуски и бесконечные значения")
if X.isna().sum().sum() > 0:
    logger.warning(f" Найдены пропуски в данных: {X.isna().sum()}")
    for col in X.select_dtypes(include=['float32', 'float64']).columns:
        X[col] = X[col].fillna(X[col].mean())
    for col in X.select_dtypes(include=['int8', 'int16', 'int32', 'int64']).columns:
        X[col] = X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else 0)

if (X == np.inf).sum().sum() > 0 or (X == -np.inf).sum().sum() > 0:
    logger.warning(f" Найдены бесконечные значения в данных: {(X == np.inf).sum()}")
    for col in X.select_dtypes(include=['float32', 'float64']).columns:
        X[col] = X[col].replace([np.inf, -np.inf], np.nan)
        X[col] = X[col].fillna(X[col].mean())

# --- Проверка соответствия признаков ---
logger.info(" Проверка соответствия признаков")
X.columns = X.columns.str.replace(' ', '_')  # Замена пробелов на подчеркивания
missing_features = [feat for feat in expected_features if feat.replace(' ', '_') not in X.columns]
if missing_features:
    logger.warning(f" Следующие ожидаемые признаки отсутствуют в данных: {missing_features}")
else:
    logger.info("✅ Все ожидаемые признаки присутствуют в данных")

# --- Проверка распределения классов ---
logger.info(" Распределение классов перед обучением:")
class_counts = pd.Series(y).value_counts().sort_index()
logger.info(class_counts.to_string())

# --- Проверка категориальных признаков ---
# Пропускаем преобразование в category, так как Protocol уже закодирован в числа
if cat_features:
    for col in cat_features:
        col_clean = col.replace(' ', '_')
        if col_clean not in X.columns:
            logger.warning(f" Категориальный признак '{col}' отсутствует в данных")

# --- Получаем индексы категориальных признаков ---
cat_indices = [i for i, col in enumerate(X.columns) if col.replace(' ', '_') in [feat.replace(' ', '_') for feat in cat_features]]
logger.info(f" Категориальные признаки: {cat_features} (индексы: {cat_indices})")

# --- Разделение на train и validation ---
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,           # 20% данных на валидацию
    stratify=y,              # Сохраняем пропорции классов
    random_state=random_state
)
logger.info(f" Данные разделены: train={X_train.shape[0]} записей, val={X_val.shape[0]} записей")

# --- Проверка распределения классов после разделения ---
logger.info(" Распределение классов в train после разделения:")
train_class_counts = pd.Series(y_train).value_counts().sort_index()
logger.info(train_class_counts.to_string())

# --- Вычисление весов для классов ---
class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum() * len(class_counts)  # Нормализация
sample_weights = class_weights[y_train].values

# --- Параметры модели из конфига ---
try:
    params = {
        "objective": train_config["objective"],
        "num_class": train_config["num_class"],
        "max_depth": train_config["max_depth"],
        "learning_rate": train_config["learning_rate"],
        "n_estimators": train_config["n_estimators"],
        "random_state": train_config.get("random_state", random_state),
        "verbosity": train_config.get("verbose", 1),
        "device": train_config["device"],
        "num_leaves": train_config["num_leaves"],
        "min_gain_to_split": train_config["min_gain_to_split"],
        "n_jobs": train_config["n_jobs"],
        "force_row_wise": train_config["force_row_wise"],
        "max_bin": train_config["max_bin"],
    }
    logger.info(" Параметры модели успешно подготовлены")
except KeyError as e:
    logger.error(f"❌ Отсутствует обязательный параметр модели: {e}")
    exit(1)

# --- Подготовка данных для LightGBM с весами ---
train_data = lgb.Dataset(X_train, label=y_train, weight=sample_weights, categorical_feature=cat_indices)
val_data = lgb.Dataset(X_val, label=y_val, reference=train_data, categorical_feature=cat_indices)

# --- Обучение модели с early stopping ---
logger.info(" Начало обучения модели LightGBM")
try:
    _t0 = time.perf_counter()
    model = lgb.train(
        params,
        train_data,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'val'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=train_config.get("early_stopping_round", 50), verbose=True),
            lgb.log_evaluation(period=10)  # Вывод логов каждые 10 итераций
        ]
    )
    logger.info("✅ Обучение успешно завершено")
    _save_training_time(config, "lightgbm", time.perf_counter() - _t0)
except Exception as e:
    logger.error(f"❌ Ошибка обучения модели: {e}")
    exit(1)

# --- Сохранение модели ---
try:
    model.save_model(model_save_path)
    logger.info(f" Модель сохранена в {model_save_path}")
except Exception as e:
    logger.error(f"❌ Ошибка сохранения модели: {e}")
    exit(1)

# --- Вывод важности признаков ---
logger.info(" Важность признаков:")
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importance(importance_type='gain')
}).sort_values(by='Importance', ascending=False)
logger.info(feature_importance.to_string(index=False))