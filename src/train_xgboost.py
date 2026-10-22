import os
import time
import logging
import yaml
import pandas as pd
import xgboost as xgb
import numpy as np
import subprocess

# --- Настройка логирования ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('XGBoost Trainer')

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
    model_save_path = os.path.join(config["paths"]["models"]["xgboost"], "xgboost_model.json")

    # Параметры XGBoost из конфига
    train_config = config["training"]["xgboost"]

    # Фичи
    cat_features = config["features"].get("categorical_features", [])

    # Предобработка
    random_state = config["preprocessing"]["random_state"]

    # Количество классов
    num_class = train_config["num_class"]

    logger.info(" Параметры из конфига успешно загружены")
except KeyError as e:
    logger.error(f"❌ Отсутствует обязательный ключ в конфиге: {e}")
    exit(1)

# --- Создание директории для модели ---
os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

# --- Загрузка обучающих данных ---
try:
    logger.info(f" Загрузка обучающих данных из {x_train_path}, {y_train_path}")
    X_train = pd.read_parquet(x_train_path)
    y_train = pd.read_parquet(y_train_path).squeeze()  # Превращаем в Series

    logger.info(f" Загружено {X_train.shape[0]} обучающих образцов с {X_train.shape[1]} признаками")
    logger.info(f" Уникальные классы: {sorted(y_train.unique())}")
    logger.info(f" Распределение классов:")
    class_counts = y_train.value_counts().sort_index()
    for class_id, count in class_counts.items():
        logger.info(f" Класс {class_id}: {count} образцов")

except Exception as e:
    logger.error(f"❌ Ошибка загрузки данных: {e}")
    exit(1)

# --- Обработка категориальных признаков ---
if cat_features:
    for col in cat_features:
        if col in X_train.columns:
            logger.info(f" Обработка категориального признака '{col}': {X_train[col].dtype}")
            X_train[col] = X_train[col].fillna('unknown').astype('category')
            logger.info(f"✅ Категориальный признак '{col}' обработан: {X_train[col].nunique()} уникальных значений")

# --- Настройка GPU ---
try:
    if train_config.get("device") == "cuda":
        logger.info(" Настройка GPU для обучения XGBoost")
        try:
            result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                logger.info("✅ GPU обнаружен и доступен")
                device = "cuda"
                tree_method = "hist"
                gpu_info = result.stdout.split('\n')
                for line in gpu_info:
                    if 'GeForce' in line or 'RTX' in line or 'GTX' in line or 'Quadro' in line:
                        logger.info(f" GPU: {line.strip()}")
                        break
                for line in gpu_info:
                    if 'MiB' in line and 'N/A' not in line:
                        memory = line.split('|')[2].strip()
                        logger.info(f" Использование памяти GPU: {memory}")
                        break
                subprocess.run(['nvidia-smi', '--gpu-reset'], capture_output=True, text=True)
                logger.info(" Очищена память GPU")
            else:
                raise Exception("nvidia-smi недоступен")
        except Exception as gpu_error:
            logger.warning(f" Не удалось проверить GPU: {gpu_error}")
            logger.warning(" Переключаемся на CPU")
            device = "cpu"
            tree_method = "hist"
    else:
        device = "cpu"
        tree_method = "hist"
    logger.info(f" Устройство для обучения: {device.upper()}")
    logger.info(f" Метод построения деревьев: {tree_method}")
except Exception as e:
    logger.warning(f" Ошибка настройки устройства: {e}, используем CPU")
    device = "cpu"
    tree_method = "hist"

# --- Создание DMatrix для XGBoost ---
try:
    logger.info(" Создание DMatrix для обучения")
    train_dmatrix = xgb.DMatrix(
        X_train,
        label=y_train,
        enable_categorical=True if cat_features else False
    )
    logger.info("✅ DMatrix для обучения успешно создана")
    logger.info(f" Размер DMatrix: {train_dmatrix.num_row()} строк, {train_dmatrix.num_col()} столбцов")
except Exception as e:
    logger.error(f"❌ Ошибка создания DMatrix: {e}")
    exit(1)

# --- Параметры модели ---
try:
    params = {
        "objective": "multi:softprob",
        "num_class": num_class,
        "max_depth": train_config.get("max_depth", 7),
        "learning_rate": train_config.get("learning_rate", 0.1),
        "min_child_weight": train_config.get("min_child_weight", 50),
        "gamma": train_config.get("gamma", 0),
        "subsample": train_config.get("subsample", 0.8),
        "colsample_bytree": train_config.get("colsample_bytree", 0.8),
        "colsample_bylevel": train_config.get("colsample_bylevel", 0.8),
        "reg_lambda": train_config.get("reg_lambda", 1.0),
        "reg_alpha": train_config.get("reg_alpha", 1.0),
        "tree_method": tree_method,
        "device": device,
        "random_state": train_config.get("random_state", random_state),
        "eval_metric": "mlogloss",
        "verbosity": min(max(train_config.get("verbosity", 2), 0), 3),
        "nthread": -1 if device == "cpu" else 1,
    }
    logger.info(" Параметры модели успешно подготовлены")
    logger.info(f" Ключевые параметры:")
    logger.info(f" - Objective: {params['objective']}")
    logger.info(f" - Num classes: {params['num_class']}")
    logger.info(f" - Max depth: {params['max_depth']}")
    logger.info(f" - Learning rate: {params['learning_rate']}")
    logger.info(f" - Device: {device.upper()}")
    logger.info(f" - Tree method: {tree_method}")
    logger.info(f" - Verbosity: {params['verbosity']}")
except Exception as e:
    logger.error(f"❌ Ошибка подготовки параметров модели: {e}")
    exit(1)

# --- Обучение модели с оптимизацией на GPU ---
try:
    logger.info(" Начало обучения модели XGBoost на GPU")
    logger.info(f" Количество итераций: {train_config.get('n_estimators', 1000)}")
    
    # Оптимизация гиперпараметров с xgb.cv на GPU
    param_grid = {
        "max_depth": [5, 7, 10],
        "learning_rate": [0.01, 0.1, 0.2],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0]
    }
    
    best_params = params.copy()
    _t0 = time.perf_counter()
    # Перебор гиперпараметров (81 комбинация x 3 фолда) очень долгий,
    # поэтому включается флагом training.xgboost.grid_search в config.yaml
    if train_config.get("grid_search", False):
        logger.info(" Перебор гиперпараметров включён (grid_search: true)")
        best_score = float("inf")
        best_params = params.copy()
    
        for max_depth in param_grid["max_depth"]:
            for learning_rate in param_grid["learning_rate"]:
                for subsample in param_grid["subsample"]:
                    for colsample_bytree in param_grid["colsample_bytree"]:
                        # Обновляем параметры для текущей итерации
                        current_params = params.copy()
                        current_params.update({
                            "max_depth": max_depth,
                            "learning_rate": learning_rate,
                            "subsample": subsample,
                            "colsample_bytree": colsample_bytree
                        })
                    
                        # Выполняем кросс-валидацию на GPU
                        cv_results = xgb.cv(
                            params=current_params,
                            dtrain=train_dmatrix,
                            num_boost_round=train_config.get("n_estimators", 1000),
                            nfold=3,
                            metrics="mlogloss",
                            early_stopping_rounds=50,
                            verbose_eval=False
                        )
                    
                        # Средняя ошибка на последней итерации
                        mean_mlogloss = cv_results["test-mlogloss-mean"].iloc[-1]
                        logger.info(f" Параметры: max_depth={max_depth}, learning_rate={learning_rate}, subsample={subsample}, colsample_bytree={colsample_bytree}")
                        logger.info(f" Средний mlogloss на кросс-валидации: {mean_mlogloss:.4f}")
                    
                        # Обновляем лучшие параметры, если текущий результат лучше
                        if mean_mlogloss < best_score:
                            best_score = mean_mlogloss
                            best_params = current_params.copy()
                            logger.info(f"✅ Новый лучший mlogloss: {best_score:.4f}")
                            logger.info(f"✅ Лучшие параметры: {best_params}")
    
    else:
        logger.info(" Перебор гиперпараметров выключен, используются параметры из config.yaml")

    # Обучение финальной модели на GPU с лучшими параметрами
    logger.info(" Обучение финальной модели на GPU")
    model = xgb.train(
        params=best_params,
        dtrain=train_dmatrix,
        num_boost_round=train_config.get("n_estimators", 1000),
        evals=[(train_dmatrix, "train")],
        verbose_eval=50,  # прогресс каждые 50 деревьев, чтобы было видно, что обучение идёт
    )
    logger.info("✅ Обучение успешно завершено")
    logger.info(f" Обучено {model.num_boosted_rounds()} деревьев")
    _save_training_time(config, "xgboost", time.perf_counter() - _t0)
    
except Exception as e:
    logger.error(f"❌ Ошибка обучения модели: {e}")
    logger.error(" Обучение остановлено. Раньше здесь был тихий переход на CPU с другими параметрами,")
    logger.error(" из-за чего было непонятно, какая модель сохранилась. Проверь GPU / драйвер и запусти снова.")
    exit(1)

# --- Сохранение модели ---
try:
    model.save_model(model_save_path)
    logger.info(f" Модель сохранена в {model_save_path}")

    import pickle
    pickle_path = model_save_path.replace('.json', '.pkl')
    with open(pickle_path, 'wb') as f:
        pickle.dump(model, f)
    logger.info(f" Модель также сохранена в {pickle_path}")

    feature_names_path = os.path.join(os.path.dirname(model_save_path), "feature_names.txt")
    with open(feature_names_path, 'w') as f:
        for feature in X_train.columns:
            f.write(f"{feature}\n")
    logger.info(f" Названия признаков сохранены в {feature_names_path}")

    params_path = os.path.join(os.path.dirname(model_save_path), "training_params.yaml")
    with open(params_path, 'w') as f:
        yaml.dump(best_params, f, default_flow_style=False)
    logger.info(f" Параметры обучения сохранены в {params_path}")

except Exception as e:
    logger.error(f"❌ Ошибка сохранения модели: {e}")
    exit(1)

logger.info(" Скрипт обучения XGBoost успешно завершен!")
logger.info(f" Модель сохранена в: {model_save_path}")
logger.info(f" Использовалось устройство: {device.upper()}")
logger.info(f" Количество деревьев: {model.num_boosted_rounds()}")

