import os
import time
import logging
import yaml
import pandas as pd
from catboost import CatBoostClassifier, Pool
from catboost.utils import get_gpu_device_count

# --- Настройка логирования ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('CatBoost Trainer')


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
    model_save_path = config["paths"]["models"]["catboost"]

    # Обучение
    train_config = config["training"]["catboost"]

    # Фичи
    cat_features = config["features"].get("categorical_features", [])

    # Предобработка
    random_state = config["preprocessing"]["random_state"]

    logger.info(" Параметры из конфига успешно загружены")
except KeyError as e:
    logger.error(f"❌ Отсутствует обязательный ключ в конфиге: {e}")
    exit(1)

# --- Создание директории для модели ---
os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

# --- Загрузка данных из Parquet ---
try:
    logger.info(f" Загрузка данных из {x_train_path} и {y_train_path}")
    X = pd.read_parquet(x_train_path)
    y = pd.read_parquet(y_train_path).squeeze()  # Превращаем в Series
    logger.info(f" Загружено {X.shape[0]} образцов с {X.shape[1]} признаками")
except Exception as e:
    logger.error(f"❌ Ошибка загрузки данных: {e}")
    exit(1)

# --- Проверка типа данных категориального признака ---
if cat_features:
    protocol_col = cat_features[0]
    logger.info(f" Тип данных для '{protocol_col}': {X[protocol_col].dtype}")
    if not (X[protocol_col].dtype == object or X[protocol_col].dtype.name == 'category'):
        logger.warning(f" Преобразование '{protocol_col}' в тип str")
        X[protocol_col] = X[protocol_col].fillna('unknown').astype(str)

# --- Проверка наличия GPU ---
try:
    gpu_count = get_gpu_device_count()
    if gpu_count > 0:
        logger.info(f" Доступно GPU: {gpu_count} устройств")
    else:
        logger.warning(" GPU не обнаружен. Используется CPU.")
        train_config["task_type"] = "CPU"
except Exception as e:
    logger.error(f"❌ Ошибка проверки GPU: {e}")
    train_config["task_type"] = "CPU"

# --- Создание Pool с категориальными признаками ---
try:
    logger.info(" Создание обучающего Pool")
    cat_indices = [i for i, col in enumerate(X.columns) if col in cat_features]
    train_pool = Pool(X, y, cat_features=cat_indices)
except Exception as e:
    logger.error(f"❌ Ошибка создания Pool: {e}")
    exit(1)

# --- Параметры модели ---
try:
    # Убираем параметры, требующие валидации
    params = {
        "iterations": train_config["iterations"],
        "depth": train_config["depth"],
        "learning_rate": train_config["learning_rate"],
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "task_type": train_config["task_type"],
        "devices": train_config.get("devices", "0"),
        "random_seed": train_config.get("random_seed", random_state),
        "verbose": train_config.get("verbose", 100)
    }

    # Удаляем параметры, требующие валидационной выборки
    if "early_stopping_rounds" in params:
        del params["early_stopping_rounds"]

    logger.info(" Параметры модели успешно подготовлены")
except KeyError as e:
    logger.error(f"❌ Отсутствует обязательный параметр модели: {e}")
    exit(1)

# --- Обучение модели ---
logger.info(" Начало обучения модели CatBoost")
try:
    model = CatBoostClassifier(**params)
    _t0 = time.perf_counter()
    model.fit(train_pool)  # Без eval_set
    logger.info("✅ Обучение успешно завершено")
    _save_training_time(config, "catboost", time.perf_counter() - _t0)
except Exception as e:
    logger.error(f"❌ Ошибка обучения модели: {e}")
    exit(1)

# --- Сохранение модели ---
try:
    if train_config.get("save_model", True):
        model.save_model(model_save_path)
        logger.info(f" Модель сохранена в {model_save_path}")
except Exception as e:
    logger.error(f"❌ Ошибка сохранения модели: {e}")
    exit(1)