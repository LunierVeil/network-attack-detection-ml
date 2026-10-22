# ==================== IMPORTS ====================
import os
import sys
import logging
import yaml
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

# ==================== PROJECT CONFIG ====================
from pathlib import Path

# Корень проекта — директория, где лежит этот скрипт
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def resolve_config_paths(config, base_dir=PROJECT_ROOT):
    """Рекурсивно преобразует относительные пути в конфиге в абсолютные."""
    if isinstance(config, dict):
        return {k: resolve_config_paths(v, base_dir) for k, v in config.items()}
    elif isinstance(config, list):
        return [resolve_config_paths(item, base_dir) for item in config]
    elif isinstance(config, str):
        # Не трогаем URL и шаблоны, резолвим только локальные пути
        if not config.startswith(('http://', 'https://', '{', '/')) and ('/' in config or '.' in config):
            return str(base_dir / config)
    return config
# ==================== LOGGING SETUP ====================
LOG_DIR = PROJECT_ROOT / "logs"
os.makedirs(LOG_DIR, exist_ok=True)


class ColoredFormatter(logging.Formatter):
    """Кастомный форматтер с цветами и эмодзи для консоли."""
    
    COLORS = {
        'DEBUG': '\033[94m',
        'INFO': '\033[92m',
        'WARNING': '\033[93m',
        'ERROR': '\033[91m',
        'CRITICAL': '\033[95m'
    }
    
    EMOJIS = {
        'DEBUG': '🔍',
        'INFO': '✅',
        'WARNING': '⚠️',
        'ERROR': '❌',
        'CRITICAL': '💥'
    }

    def format(self, record):
        log_color = self.COLORS.get(record.levelname, '')
        emoji = self.EMOJIS.get(record.levelname, '')
        message = super().format(record)
        return f"{log_color}{emoji} {message}\033[0m"


# Настройка логгера
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Консольный обработчик
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(ColoredFormatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(console_handler)

# Файловый обработчик — используем резолвленный путь
file_handler = logging.FileHandler(LOG_DIR / "preprocess.log", mode='a', encoding='utf-8')
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(file_handler)


# ==================== HELPER FUNCTIONS ====================
def load_config(config_path: str = "config.yaml") -> dict:
    """Загружает конфигурацию из YAML-файла и резолвит пути."""
    try:
        # Если путь относительный — ищем от корня проекта
        if not os.path.isabs(config_path):
            config_path = PROJECT_ROOT / config_path
            
        with open(config_path, "r", encoding="utf-8") as f:
            raw_config = yaml.safe_load(f)
        
        # Абсолютными делаем только пути из секции paths.
        # Раньше резолвился весь конфиг, и признаки со слэшем ("Flow Bytes/s")
        # превращались в пути и молча выкидывались из данных.
        raw_config["paths"] = resolve_config_paths(raw_config["paths"])
        return raw_config
    except Exception as e:
        logger.error(f"Ошибка загрузки конфига: {e}")
        raise


def map_column_names(df: pd.DataFrame, feature_mapping: dict) -> pd.DataFrame:
    """Приводит названия колонок к единому формату, игнорируя пробелы."""
    column_map = {}
    df_columns_clean = [col.strip() for col in df.columns]
    
    for unified_name, variants in feature_mapping.items():
        for variant in variants:
            variant_clean = variant.strip()
            if variant_clean in df_columns_clean:
                original_col = df.columns[df_columns_clean.index(variant_clean)]
                column_map[original_col] = unified_name
    
    df.rename(columns=column_map, inplace=True)
    return df


def find_label_column(df: pd.DataFrame) -> str | None:
    """Ищет столбец с метками, учитывая возможные варианты написания."""
    possible_names = {'label', 'class'}
    
    for col in df.columns:
        col_clean = col.strip().lower()
        if col_clean in possible_names:
            return col
        if 'label' in col_clean or 'class' in col_clean:
            return col
    return None


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Оптимизирует типы данных для уменьшения потребления памяти."""
    # Float -> float32/float16
    for col in df.select_dtypes(include=['float64']).columns:
        df[col] = pd.to_numeric(df[col], downcast='float', errors='coerce')
    
    # Int -> int32/int16/int8
    for col in df.select_dtypes(include=['int64']).columns:
        df[col] = pd.to_numeric(df[col], downcast='integer', errors='coerce')
    
    # Object -> category
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype('category')
    
    return df


def drop_columns(df: pd.DataFrame, columns_to_drop: list) -> pd.DataFrame:
    """Удаляет ненужные колонки с защитой от некорректных данных."""
    valid_columns = [col for col in columns_to_drop if isinstance(col, str)]
    return df.drop(columns=valid_columns, errors='ignore')


def clean_numeric_column(series: pd.Series) -> pd.Series:
    """Заменяет inf на NaN и заполняет пропуски (mean для float, mode для int)."""
    series = series.replace([np.inf, -np.inf], np.nan)
    
    if series.dtype in ['float32', 'float64']:
        return series.fillna(series.mean())
    else:
        mode_val = series.mode()
        return series.fillna(mode_val[0] if not mode_val.empty else 0)


def process_file(path: str, config: dict) -> pd.DataFrame:
    """Обрабатывает один CSV-файл чанками для экономии памяти."""
    try:
        chunksize = 100_000
        chunks = pd.read_csv(
            path, 
            chunksize=chunksize, 
            low_memory=False,
            encoding='utf-8', 
            on_bad_lines='skip'
        )
        
        processed_chunks = []
        
        for chunk in chunks:
            # Стандартизация колонок
            chunk = map_column_names(chunk, config["features"]["feature_mapping"])
            chunk = drop_columns(chunk, config.get("columns_to_drop", []))
            chunk = optimize_dtypes(chunk)
            
            # Удаление дубликатов
            if config["preprocessing"].get("drop_duplicates", False):
                chunk = chunk.drop_duplicates()
            
            # Обработка пропусков и inf
            float_cols = chunk.select_dtypes(include=['float32', 'float64']).columns
            int_cols = chunk.select_dtypes(include=['int8', 'int16', 'int32', 'int64']).columns
            
            for col in float_cols:
                chunk[col] = clean_numeric_column(chunk[col])
            for col in int_cols:
                chunk[col] = clean_numeric_column(chunk[col])
            
            processed_chunks.append(chunk)
        
        df = pd.concat(processed_chunks, ignore_index=True)
        
        # Логирование
        na_count = df.isna().sum().sum()
        inf_count = (df == np.inf).sum().sum() + (df == -np.inf).sum().sum()
        logger.info(f"Обработан файл {path} | Пропуски: {na_count} | Inf: {inf_count}")
        logger.debug(f"Столбцы после обработки: {df.columns.tolist()}")
        
        return df
        
    except Exception as e:
        logger.error(f"Ошибка обработки файла {path}: {e}")
        return pd.DataFrame()


def balance_classes(
    X: pd.DataFrame, 
    y: pd.Series, 
    smote_strategy: dict, 
    undersample_strategy: dict = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Балансирует классы с помощью SMOTE и/или RandomUnderSampler."""
    try:
        # Валидация данных
        if X.isna().sum().sum() > 0:
            raise ValueError(f"NaN values found in X: {X.isna().sum()[X.isna().sum() > 0]}")
        
        if (X == np.inf).any().any() or (X == -np.inf).any().any():
            raise ValueError("Infinite values found in X")
        
        non_numeric = X.select_dtypes(include=['object', 'category']).columns
        if len(non_numeric) > 0:
            raise ValueError(f"Non-numeric columns found: {list(non_numeric)}")
        
        class_counts = pd.Series(y).value_counts().to_dict()
        logger.info(f"Распределение до балансировки: {class_counts}")

        X_resampled, y_resampled = X, y

        # 1) RandomUnderSampler: сначала урезаем крупные классы (меньше памяти и быстрее для SMOTE)
        if undersample_strategy:
            under = {
                cls: min(int(target), class_counts[cls])
                for cls, target in undersample_strategy.items() if cls in class_counts
            }
            under.update({c: n for c, n in class_counts.items() if c not in under})
            undersampler = RandomUnderSampler(sampling_strategy=under, random_state=42)
            X_resampled, y_resampled = undersampler.fit_resample(X_resampled, y_resampled)
            logger.info(f"После undersampling: {pd.Series(y_resampled).value_counts().to_dict()}")

        # 2) SMOTE: только присутствующие классы, цель не меньше текущего размера
        counts_now = pd.Series(y_resampled).value_counts().to_dict()
        absent = [c for c in smote_strategy if c not in counts_now]
        if absent:
            logger.warning(f"Классы из конфига отсутствуют в данных, пропущены: {absent}")
        # Классы, которые только что урезали, SMOTE не трогает
        # (иначе цели из smote_ratio, например 4 млн для DrDoS_DNS, раздули бы их обратно)
        undersampled = set(undersample_strategy or {})
        smote_target = {
            cls: counts_now[cls] if cls in undersampled else max(int(target), counts_now[cls])
            for cls, target in smote_strategy.items() if cls in counts_now
        }
        missing_cfg = [c for c in counts_now if c not in smote_target]
        if missing_cfg:
            logger.warning(f"Классы без цели SMOTE в конфиге (оставлены как есть): {missing_cfg}")
            smote_target.update({c: counts_now[c] for c in missing_cfg})

        smote = SMOTE(sampling_strategy=smote_target, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X_resampled, y_resampled)
        logger.info(f"После SMOTE: {pd.Series(y_resampled).value_counts().to_dict()}")

        return X_resampled, y_resampled
        
    except Exception as e:
        # Раньше ошибка глоталась и пайплайн молча шёл без балансировки
        logger.error(f"Балансировка упала: {e}")
        raise


# ==================== MAIN PIPELINE ====================
def main():
    # Загрузка конфигурации
    config = load_config("config.yaml")
    logger.info("Конфигурация загружена")
    
    # Пути и настройки
    temp_dir = str(PROJECT_ROOT / "tmp" / "processed")
    os.makedirs(temp_dir, exist_ok=True)
    
    expected_features = (
        config["features"]["common_features"] + 
        config["features"]["categorical_features"]
    )
    
    data_dirs = [
        config["paths"]["raw_data"]["cic_ddos_2019"],
        config["paths"]["raw_data"]["cic_ids_2017_pcap"]
    ]
    
    # Сбор данных
    all_X, all_y = [], []
    web_attack_patterns = [
        'Web Attack-Brute Force', 'Web Attack-XSS', 'Web Attack-Sql Injection',
        'Web Attack - Brute Force', 'Web Attack - XSS', 'Web Attack - Sql Injection',
        'Web Attack Brute Force', 'Web Attack XSS', 'Web Attack Sql Injection'
    ]
    
    for data_dir in data_dirs:
        if not os.path.exists(data_dir):
            logger.error(f"Директория не найдена: {data_dir}")
            continue
            
        for file_name in os.listdir(data_dir):
            if not file_name.endswith(".csv"):
                continue
                
            path = os.path.join(data_dir, file_name)
            logger.info(f"Обработка: {path}")
            
            df = process_file(path, config)
            if df.empty:
                continue
            
            # Поиск и очистка label-колонки
            label_col = find_label_column(df)
            if label_col is None:
                logger.warning(f"Метка не найдена в {file_name}")
                continue
            
            # Нормализация меток
            df[label_col] = (
                df[label_col]
                .astype(str)
                .str.strip()
                .str.replace(r'[^\x00-\x7F]+', '-', regex=True)
                .str.replace(r'\s+', ' ', regex=True)
            )
            
            # Объединение веб-атак
            df[label_col] = df[label_col].map(
                lambda x: 'Web Attack' if any(p in str(x) for p in web_attack_patterns) else x
            )
            
            # Альтернативные названия меток -> каноничные
            label_aliases = config["features"].get("label_aliases", {}) or {}
            if label_aliases:
                df[label_col] = df[label_col].replace(label_aliases)

            # Метки, которые явно выкидываем
            drop_labels = config["features"].get("drop_labels", []) or []
            drop_mask = df[label_col].isin(drop_labels)
            if drop_mask.any():
                logger.info(f"Удалены строки с метками {drop_labels} в {file_name}: {int(drop_mask.sum())}")
                df = df[~drop_mask]

            # Неизвестные метки: логируем с количеством и удаляем (раньше молча уходили в 'Web Attack')
            label_mapping = config["features"]["label_mapping"]
            unknown_mask = ~df[label_col].isin(label_mapping.keys())
            if unknown_mask.any():
                unknown_counts = df.loc[unknown_mask, label_col].value_counts().to_dict()
                logger.warning(f"Неизвестные метки в {file_name} удалены: {unknown_counts}")
                df = df[~unknown_mask]

            if df.empty:
                logger.warning(f"После фильтрации меток {file_name} пуст, пропускаем")
                continue

            # Применение маппинга и разделение X/y
            y = df[label_col].map(label_mapping).astype(int)
            X = df.drop(columns=[label_col])
            X = X[[col for col in X.columns if col in expected_features]]
            
            logger.debug(f"Пропуски в X ({file_name}): {X.isna().sum().sum()}")
            
            all_X.append(X)
            all_y.append(y)
    
    # Проверка наличия данных
    if not all_X or not all_y:
        logger.error("Нет данных для обработки. Проверьте файлы и наличие меток.")
        exit(1)
    
    # Объединение
    X_full = pd.concat(all_X, ignore_index=True)
    y_full = pd.concat(all_y, ignore_index=True)
    logger.info(f"Объединено записей: {len(X_full)}")
    
    # Feature Engineering
    if "Total Length of Fwd Packets" in X_full.columns and "Total Length of Bwd Packets" in X_full.columns:
        logger.info("Создание признака: Inbound/Outbound Ratio")
        X_full["Inbound/Outbound Ratio"] = (
            X_full["Total Length of Bwd Packets"] / 
            (X_full["Total Length of Fwd Packets"] + 1e-6)
        ).replace([np.inf, -np.inf], np.nan).fillna(0)
    
    if all(col in X_full.columns for col in ["Total Fwd Packets", "Total Backward Packets", "Flow Duration"]):
        logger.info("Создание признака: Packet Frequency")
        X_full["Packet Frequency"] = (
            (X_full["Total Fwd Packets"] + X_full["Total Backward Packets"]) / 
            (X_full["Flow Duration"] + 1e-6)
        ).replace([np.inf, -np.inf], np.nan).fillna(0)
    
    # Проверка полноты признаков
    missing = [f for f in expected_features if f not in X_full.columns]
    if missing:
        logger.warning(f"Отсутствуют признаки: {missing}")
    else:
        logger.info("Все ожидаемые признаки присутствуют")
    
    # Кодирование Protocol
    if 'Protocol' in X_full.columns:
        le = LabelEncoder()
        X_full['Protocol'] = le.fit_transform(X_full['Protocol'].astype(str))
        logger.info("Protocol закодирован")
    
    # Финальная очистка данных
    for col in X_full.select_dtypes(include=['float32', 'float64']).columns:
        X_full[col] = clean_numeric_column(X_full[col])
    for col in X_full.select_dtypes(include=['int8', 'int16', 'int32', 'int64']).columns:
        X_full[col] = clean_numeric_column(X_full[col])
    
    logger.info(f"Пропуски после финальной обработки: {X_full.isna().sum().sum()}")
    
    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y_full,
        test_size=config["preprocessing"]["test_size"],
        stratify=y_full,
        random_state=config["preprocessing"]["random_state"]
    )
    logger.info("Данные разделены на train/test")
    
    # Удаление артефактных колонок
    for col in ["simillarhttp"]:
        if col in X_train.columns:
            X_train = X_train.drop(columns=[col])
            X_test = X_test.drop(columns=[col])
            logger.info(f"Удалён столбец: {col}")
    
    # Балансировка (только train)
    if config["preprocessing"].get("balance_classes", False):
        smote_cfg = config["preprocessing"]["smote_ratio"]
        under_cfg = config["preprocessing"].get("undersample_ratio")
        X_train, y_train = balance_classes(X_train, y_train, smote_cfg, under_cfg)
        logger.info("Классы сбалансированы")
    
    # Сохранение
    train_dir = config["paths"]["processed"]["train"]
    test_dir = config["paths"]["processed"]["test"]
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    use_parquet = config["preprocessing"].get("use_parquet", True)
    ext, save_func = ("parquet", "to_parquet") if use_parquet else ("csv", "to_csv")
    csv_kwargs = {} if use_parquet else {"index": False}
    
    for name, data in [("X_train", X_train), ("y_train", y_train), ("X_test", X_test), ("y_test", y_test)]:
        path = os.path.join(train_dir if "train" in name else test_dir, f"{name}.{ext}")
        if name.startswith("y_"):
            data = data.to_frame(name='Label')
        getattr(data, save_func)(path, **csv_kwargs)
    
    logger.info(f"Данные сохранены в {ext.upper()} формате")
    
    # Очистка temp
    for f in os.listdir(temp_dir):
        os.remove(os.path.join(temp_dir, f))
    os.rmdir(temp_dir)
    logger.info("Временные файлы удалены")


if __name__ == "__main__":
    main()