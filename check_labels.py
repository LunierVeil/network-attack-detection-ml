import os
import pandas as pd
import logging
import matplotlib.pyplot as plt

# --- Настройка логирования ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Обновлённое label_mapping ---
label_mapping = {
    'BENIGN': 0,
    'DrDoS_DNS': 1,
    'DrDoS_LDAP': 2,
    'DrDoS_NTP': 3,
    'Syn': 4,
    'DDoS': 5,
    'Bot': 6,
    'FTP-Patator': 7,
    'SSH-Patator': 8,
    'DoS slowloris': 9,
    'DoS Slowhttptest': 10,
    'DoS Hulk': 11,
    'DoS GoldenEye': 12,
    'Heartbleed': 13,
    'PortScan': 14,
    'UDPLag': 15,
    'UDP': 16,
    'Web Attack': 17,
    'Infiltration': 18
}

# --- Обратное маппинг для отладки ---
id_to_label = {v: k for k, v in label_mapping.items()}

# --- Пути к данным ---
base_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "processed")
train_path = os.path.join(base_path, "train", "y_train.parquet")
test_path = os.path.join(base_path, "test", "y_test.parquet")

# --- Путь для сохранения графиков ---
img_dir = "img"
os.makedirs(img_dir, exist_ok=True)


def check_labels_in_file(file_path):
    """Проверяет метки в Parquet-файле."""
    try:
        # Чтение файла
        df = pd.read_parquet(file_path)

        # Если Series, преобразуем в DataFrame
        if isinstance(df, pd.Series):
            df = df.to_frame(name='Label')

        # Получение столбца с метками
        label_col = df.columns[0]  # Например, 'Label'
        labels = df[label_col]

        # Преобразуем в int, если не так
        if not pd.api.types.is_integer_dtype(labels):
            labels = pd.to_numeric(labels, errors='coerce').fillna(17).astype(int)
        
        # Уникальные ID
        unique_ids = labels.unique()

        # Подсчет количества
        label_counts = pd.Series(labels).value_counts().sort_index()
        
        # Проверка на наличие неожидаемых меток
        expected_ids = set(label_mapping.values())
        unexpected_ids = [lbl for lbl in unique_ids if lbl not in expected_ids]
        if unexpected_ids:
            logger.warning(f" Найдены неожидаемые ID в {file_path}: {unexpected_ids}")
        
        # Проверка на отсутствующие ожидаемые метки
        missing_ids = [lbl for lbl in expected_ids if lbl not in label_counts.index]
        if missing_ids:
            logger.info(f"ℹ️ Отсутствующие ожидаемые ID в {file_path}: {missing_ids}")
        
        # Вывод меток в виде таблицы
        logger.info(f"\n Метки в {file_path} (кол-во записей):")
        print("ID | Класс | Количество")
        print("-" * 40)
        for idx, count in label_counts.items():
            label_name = id_to_label.get(idx, "Unknown")
            print(f"{idx:2} | {label_name:15} | {count:8}")

        return label_counts
    except Exception as e:
        logger.error(f"❌ Ошибка при чтении {file_path}: {e}")
        return None


def plot_class_distribution(label_counts, title, filename):
    """Строит и сохраняет гистограмму распределения классов"""
    plt.figure(figsize=(12, 6))
    label_names = [id_to_label.get(i, "Unknown") for i in label_counts.index]
    plt.bar(label_names, label_counts.values, color='skyblue', edgecolor='black')
    plt.xticks(rotation=45, ha='right')
    plt.title(title)
    plt.ylabel('Количество образцов')
    plt.xlabel('Класс')
    plt.tight_layout()

    save_path = os.path.join(img_dir, filename)
    plt.savefig(save_path)
    plt.close()
    logger.info(f" График сохранен: {save_path}")


def compare_with_original(y_balanced, y_original_path):
    """Сравнивает сбалансированные данные с оригинальным распределением классов."""
    try:
        # Исходное распределение классов до балансировки
        original_distribution = {
            1: 4056809, 4: 3913200, 0: 1865867, 2: 1743944, 3: 962113,
            11: 184858, 14: 127144, 5: 102422, 16: 89980, 12: 8234,
            7: 6350, 8: 4718, 9: 4637, 10: 4399, 17: 1744, 6: 1573,
            15: 1498, 18: 29, 13: 9
        }
        
        # Подсчет сбалансированных данных
        # y_balanced уже является Series с подсчетом классов (результат check_labels_in_file)
        balanced_counts = y_balanced
        
        # Проверка, что индексы в пределах 0–18
        balanced_counts = balanced_counts[balanced_counts.index.isin(range(19))]
        
        # Используем исходное распределение, если файл недоступен или совпадает с y_train
        if os.path.exists(y_original_path) and "y_train.parquet" not in y_original_path:
            y_original = pd.read_parquet(y_original_path).squeeze()
            original_counts = pd.Series(y_original).value_counts().sort_index()
            logger.info(f"ℹ️ Используется распределение из файла {y_original_path}")
        else:
            original_counts = pd.Series(original_distribution)
            logger.info("ℹ️ Используется предопределённое исходное распределение классов")
        
        # Создание таблицы сравнения
        comparison = pd.DataFrame(index=range(19))
        comparison["Оригинал"] = [original_counts.get(i, 0) for i in range(19)]
        comparison["Сбалансированные"] = [balanced_counts.get(i, 0) for i in range(19)]
        
        # Логирование таблицы сравнения
        logger.info(f"\n Сравнение распределения классов:")
        print("\nID | Класс | Оригинал | Сбалансированные")
        print("-" * 50)
        for idx in range(19):
            label_name = id_to_label.get(idx, "Unknown")
            orig_count = comparison.loc[idx, "Оригинал"]
            bal_count = comparison.loc[idx, "Сбалансированные"]
            print(f"{idx:2} | {label_name:15} | {orig_count:8} | {bal_count:8}")
    except Exception as e:
        logger.error(f"❌ Ошибка при сравнении с оригиналом: {e}")


def main():
    # --- Пути к данным ---
    y_train_path = os.path.join(base_path, "train", "y_train.parquet")
    y_test_path = os.path.join(base_path, "test", "y_test.parquet")
    y_train_original_path = os.path.join(base_path, "train", "y_train_original.parquet")

    logger.info(" Проверка train данных")
    if os.path.exists(y_train_path):
        y_train = check_labels_in_file(y_train_path)
        if y_train is not None:
            plot_class_distribution(y_train, "Распределение классов в y_train", "class_distribution_train.png")
            compare_with_original(y_train, y_train_original_path)
    else:
        logger.error(f"❌ Файл {y_train_path} не найден")

    logger.info(" Проверка test данных")
    if os.path.exists(y_test_path):
        y_test = check_labels_in_file(y_test_path)
        if y_test is not None:
            plot_class_distribution(y_test, "Распределение классов в y_test", "class_distribution_test.png")
    else:
        logger.error(f"❌ Файл {y_test_path} не найден")


if __name__ == "__main__":
    main()