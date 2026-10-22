import os
import time
import logging
import yaml
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder
import joblib

# --- Настройка логирования ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('Random Forest Trainer')


def _save_training_time(config, model_name, seconds):
    """Сохраняет реальное время обучения в reports/<model>/training_time.json."""
    import json
    report_dir = config["paths"]["reports"][model_name]
    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, "training_time.json"), "w") as f:
        json.dump({"model": model_name, "training_time_s": round(seconds, 2)}, f)
    logger.info(f" Время обучения {model_name}: {seconds/60:.1f} мин")


def main():
    try:
        # --- Загрузка конфигурации из config.yaml ---
        with open("config.yaml", "r") as f:
            config = yaml.safe_load(f)
            logger.info(" Конфигурация успешно загружена")
        
        # --- Получаем параметры из конфига ---
        # Пути
        x_train_path = config["paths"]["data_paths"]["x_train"]
        y_train_path = config["paths"]["data_paths"]["y_train"]
        model_save_dir = config["paths"]["models"]["random_forest"]

        # Параметры Random Forest
        train_config = config["training"]["random_forest"]

        # Фичи
        cat_features = config["features"].get("categorical_features", [])

        # Предобработка
        random_state = config["preprocessing"]["random_state"]

        logger.info(" Параметры из конфига успешно загружены")
        
        # --- Создание директории для модели ---
        os.makedirs(model_save_dir, exist_ok=True)
        logger.info(f" Создана директория для модели: {model_save_dir}")
        
        # --- Загрузка обучающих данных ---
        logger.info(f" Загрузка обучающих данных из {x_train_path}, {y_train_path}")
        X_train = pd.read_parquet(x_train_path)
        y_train = pd.read_parquet(y_train_path).squeeze()

        logger.info(f" Загружено {X_train.shape[0]} обучающих образцов с {X_train.shape[1]} признаками")
        logger.info(f" Уникальные классы: {sorted(y_train.unique())}")
        logger.info(f" Распределение классов:")
        class_counts = y_train.value_counts().sort_index()
        for class_id, count in class_counts.items():
            logger.info(f" Класс {class_id}: {count} образцов")
        
        # --- Обработка категориальных признаков ---
        if cat_features:
            for col in cat_features:
                if col in X_train.columns:
                    logger.info(f" Обработка категориального признака '{col}': {X_train[col].dtype}")

                    # Сохраняем оригинальное значение для обработки пропусков
                    original_type = X_train[col].dtype

                    # Заполняем пропуски
                    X_train[col] = X_train[col].fillna('unknown')

                    # Применяем Ordinal Encoding
                    oe = OrdinalEncoder()
                    X_train[col] = oe.fit_transform(X_train[[col]])

                    # Сохраняем encoder для тестовой фазы
                    encoder_path = os.path.join(model_save_dir, f"{col}_encoder.joblib")
                    joblib.dump(oe, encoder_path)
                    logger.info(f"✅ Категориальный признак '{col}' обработан и сохранен encoder в {encoder_path}")
        
        # --- Обучение модели ---
        logger.info(" Начало обучения модели Random Forest")

        # Подготовка параметров
        params = {
            'n_estimators': train_config['n_estimators'],
            'max_depth': train_config.get('max_depth'),
            'random_state': train_config['random_state'],
            'n_jobs': train_config['n_jobs'],
            'verbose': train_config['verbose']
        }

        logger.info(" Параметры модели:")
        for key, value in params.items():
            logger.info(f" {key}: {value}")

        # Создание и обучение модели
        model = RandomForestClassifier(**params)
        _t0 = time.perf_counter()
        model.fit(X_train, y_train)
        _save_training_time(config, "random_forest", time.perf_counter() - _t0)
        logger.info("✅ Обучение успешно завершено")
        logger.info(f" Количество деревьев: {model.n_estimators}")

        # --- Сохранение модели ---
        model_save_path = os.path.join(model_save_dir, "random_forest_model.joblib")
        joblib.dump(model, model_save_path)
        logger.info(f" Модель сохранена в {model_save_path}")

        # Сохраняем параметры обучения
        params_path = os.path.join(model_save_dir, "training_params.yaml")
        with open(params_path, 'w') as f:
            yaml.dump(params, f, default_flow_style=False)
            logger.info(f" Параметры обучения сохранены в {params_path}")

        # Сохраняем информацию о фичах
        feature_names_path = os.path.join(model_save_dir, "feature_names.txt")
        with open(feature_names_path, 'w') as f:
            for feature in X_train.columns:
                f.write(f"{feature}\n")
            logger.info(f" Названия признаков сохранены в {feature_names_path}")
        
        logger.info(" Скрипт обучения Random Forest успешно завершен!")
        logger.info(f" Модель сохранена в: {model_save_path}")
        logger.info(f" Использовано ядер CPU: {train_config['n_jobs']}")
        logger.info(f" Количество деревьев: {model.n_estimators}")
        
    except Exception as e:
        logger.error(f"❌ Ошибка в процессе обучения: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()