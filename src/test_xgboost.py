import os
import yaml
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    log_loss,
    balanced_accuracy_score,
    roc_curve,
    auc
)
from pathlib import Path
import json
import time
from pandas.api.types import CategoricalDtype

if __package__:
    from .project_io import read_parquet_labels, read_yaml_mapping
else:
    from project_io import read_parquet_labels, read_yaml_mapping

# --- Настройка логирования ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- Загрузка конфигурации ---
config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config.yaml')
try:
    with open(config_path, "r") as f:
        config = read_yaml_mapping(f)
        logger.info(f" Конфигурация успешно загружена из {config_path}")
except FileNotFoundError:
    logger.error(f"❌ Файл {config_path} не найден")
    exit(1)
except yaml.YAMLError as e:
    logger.error(f"❌ Ошибка парсинга YAML: {e}")
    exit(1)

# --- Извлечение параметров из конфига ---
try:
    x_test_path = config["paths"]["data_paths"]["x_test"]
    y_test_path = config["paths"]["data_paths"]["y_test"]
    model_path = os.path.join(config["paths"]["models"]["xgboost"], "xgboost_model.json")
    report_dir = config["paths"]["reports"]["xgboost"]
    test_config = config["testing"]["xgboost"]
    metrics_config = {metric: True for metric in config["testing"]["metrics"]}
    common_config = config["testing"]["common"]
    label_mapping = config["features"]["label_mapping"]
    inv_label_mapping = {v: k for k, v in label_mapping.items()}
    batch_size = test_config.get("batch_size", 4096)
    save_plots = common_config.get("save_plots", True)
    plot_format = common_config.get("plot_format", "png")
    save_raw = common_config.get("save_raw_predictions", True)
    save_proba = common_config.get("save_prediction_proba", True)
    output_formats = common_config.get("output_formats", ["yaml", "json", "html"])
    save_feature_importance = common_config.get("save_feature_importance", True)
    logger.info(" Параметры из конфига успешно загружены")
except KeyError as e:
    logger.error(f"❌ Отсутствует обязательный ключ в конфиге: {e}")
    exit(1)

# --- Создание директорий для отчетов ---
os.makedirs(report_dir, exist_ok=True)
for key in ["confusion_matrix_path", "feature_importance_path", "metrics_path", "detailed_report"]:
    path = Path(test_config[key]).parent
    os.makedirs(path, exist_ok=True)

# --- Загрузка тестовых данных ---
try:
    logger.info(f" Загрузка тестовых данных из {x_test_path} и {y_test_path}")
    X_test = pd.read_parquet(x_test_path)
    y_test = read_parquet_labels(y_test_path)

    logger.info(f" Загружено {X_test.shape[0]} тестовых образцов с {X_test.shape[1]} признаками")
    logger.info(f" Реальные признаки в X_test: {X_test.columns.tolist()}")
except Exception as e:
    logger.error(f"❌ Ошибка загрузки тестовых данных: {e}")
    exit(1)

# --- Проверка наличия всех классов в тестовом наборе ---
unique_classes = np.unique(y_test)
logger.info(f" Обнаружены классы в тестовом наборе: {unique_classes}")
if len(unique_classes) < len(label_mapping):
    missing_classes = set(range(len(label_mapping))) - set(unique_classes)
    logger.warning(f" Отсутствуют классы в тестовом наборе: {missing_classes}")

# --- Загрузка модели ---
try:
    logger.info(f" Загрузка модели из {model_path}")
    booster = xgb.Booster()
    booster.load_model(model_path)
    logger.info("✅ Модель XGBoost успешно загружена")
except Exception as e:
    logger.error(f"❌ Ошибка загрузки модели: {e}")
    exit(1)

# --- Предсказания ---
try:
    logger.info(" Выполнение предсказаний")

    # Проверка наличия всех признаков
    expected_features = config["features"]["common_features"]
    missing_features = [feat for feat in expected_features if feat not in X_test.columns]
    if missing_features:
        logger.error(f"❌ Отсутствуют следующие признаки в тестовом наборе: {missing_features}")
        exit(1)
    
    # Обработка категориального признака
    if "Protocol" in X_test.columns:
        if not isinstance(X_test["Protocol"].dtype, CategoricalDtype):
            logger.info(" Преобразование 'Protocol' в категориальный тип")
            X_test["Protocol"] = X_test["Protocol"].fillna("unknown").astype("category")
            logger.info(f" Тип данных для 'Protocol': {X_test['Protocol'].dtype}")
    
    n_threads = os.cpu_count() or 1
    batch_size = test_config.get("batch_size", 4096)
    y_pred = []
    y_proba_data = []
    inference_time = 0
    feature_names = X_test.columns.tolist()
    
    logger.info(f" Используемые признаки: {feature_names}")
    start_time = time.time()
    
    for i in range(0, len(X_test), batch_size):
        batch_df = X_test[i:i + batch_size]
        dmatrix = xgb.DMatrix(
            batch_df,
            feature_names=feature_names,
            enable_categorical=True
        )
        pred_batch = booster.predict(dmatrix)
        y_pred.extend(np.argmax(pred_batch, axis=1))
        if save_proba:
            y_proba_data.append(pred_batch)
    
    inference_time = time.time() - start_time
    y_pred = np.array(y_pred)
    y_proba = np.vstack(y_proba_data) if save_proba else None
    logger.info(f"✅ Предсказания выполнены, время предсказания: {inference_time:.2f} секунд")
except Exception as e:
    logger.error(f"❌ Ошибка предсказаний: {e}")
    exit(1)

# --- Вычисление метрик ---
def calculate_metrics(y_true, y_pred, y_proba=None):
    metrics = {}
    average_method = common_config.get("average_method", "weighted")

    if "accuracy" in metrics_config:
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
    if "precision" in metrics_config:
        metrics["precision"] = precision_score(y_true, y_pred, average=average_method, zero_division=0)
    if "recall" in metrics_config:
        metrics["recall"] = recall_score(y_true, y_pred, average=average_method, zero_division=0)
    if "f1_score" in metrics_config:
        metrics["f1_score"] = f1_score(y_true, y_pred, average=average_method, zero_division=0)
    if "balanced_accuracy" in metrics_config:
        metrics["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
    if "macro_precision" in metrics_config:
        metrics["macro_precision"] = precision_score(y_true, y_pred, average="macro", zero_division=0)
    if "macro_recall" in metrics_config:
        metrics["macro_recall"] = recall_score(y_true, y_pred, average="macro", zero_division=0)
    if "macro_f1" in metrics_config:
        metrics["macro_f1"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    if "weighted_precision" in metrics_config:
        metrics["weighted_precision"] = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    if "weighted_recall" in metrics_config:
        metrics["weighted_recall"] = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    if "weighted_f1" in metrics_config:
        metrics["weighted_f1"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    if "log_loss" in metrics_config and y_proba is not None:
        try:
            metrics["log_loss"] = log_loss(y_true, y_proba)
        except Exception as e:
            logger.warning(f" Ошибка вычисления log_loss: {e}")

    metrics["inference_time"] = inference_time
    return {k: float(v) for k, v in metrics.items()}

try:
    logger.info(" Расчёт метрик")
    metrics = calculate_metrics(y_test, y_pred, y_proba)
    logger.info("✅ Метрики рассчитаны")
except Exception as e:
    logger.error(f"❌ Ошибка расчёта метрик: {e}")
    exit(1)

# --- Сохранение метрик ---
try:
    logger.info(" Сохранение метрик")
    metrics_path = test_config["metrics_path"]
    for fmt in output_formats:
        if fmt == "yaml":
            with open(metrics_path, "w") as f:
                yaml.dump(metrics, f)
                logger.info(f" Метрики сохранены в YAML: {metrics_path}")
        elif fmt == "json":
            with open(metrics_path.replace(".yaml", ".json"), "w") as f:
                json.dump(metrics, f)
                logger.info(f" Метрики сохранены в JSON: {metrics_path.replace('.yaml', '.json')}")
        elif fmt == "html":
            with open(metrics_path.replace(".yaml", ".html"), "w") as f:
                html_content = "<html><body><h1>XGBoost Test Metrics</h1><ul>"
                for metric, value in metrics.items():
                    html_content += f"<li>{metric}: {value}</li>"
                html_content += "</ul></body></html>"
                f.write(html_content)
                logger.info(f" Метрики сохранены в HTML: {metrics_path.replace('.yaml', '.html')}")
except Exception as e:
    logger.error(f"❌ Ошибка сохранения метрик: {e}")

# --- Матрица ошибок (Heatmap) ---
if "confusion_matrix" in metrics_config and save_plots:
    try:
        logger.info(" Построение матрицы ошибок")
        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(label_mapping))))
        plt.figure(figsize=(14, 12))
        class_names = [inv_label_mapping[i] for i in range(len(inv_label_mapping))]
        sns.heatmap(pd.DataFrame(cm, index=class_names, columns=class_names), annot=True, fmt="d", cmap="Blues")
        plt.title("Confusion Matrix Heatmap for XGBoost")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        plt.savefig(test_config["confusion_matrix_path"], format=plot_format, dpi=300)
        plt.close()
        logger.info(f"✅ Heatmap матрицы ошибок сохранена в {test_config['confusion_matrix_path']}")
    except Exception as e:
        logger.error(f"❌ Ошибка построения матрицы ошибок: {e}")

# --- ROC-кривые ---
if save_plots and y_proba is not None:
    try:
        logger.info(" Построение ROC-кривых")
        classes = ['UDPLag', 'DrDoS_DNS', 'Web Attack']  # Измененные классы
        class_ids = [label_mapping[c] for c in classes]
        plt.figure(figsize=(10, 8))
        for class_id, class_name in zip(class_ids, classes):
            fpr, tpr, _ = roc_curve(y_test == class_id, y_proba[:, class_id], drop_intermediate=False)
            roc_auc = auc(fpr, tpr)
            logger.info(f" ROC для {class_name}: fpr={fpr}, tpr={tpr}, AUC={roc_auc}")
            plt.plot(fpr, tpr, label=f'{class_name} (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves for XGBoost')
        plt.legend(loc='lower right')
        roc_path = os.path.join(report_dir, "roc_curve.png")
        plt.savefig(roc_path, format=plot_format, dpi=300)
        plt.close()
        logger.info(f"✅ ROC-кривые сохранены в {roc_path}")
    except Exception as e:
        logger.error(f"❌ Ошибка построения ROC-кривых: {e}")

# --- Примеры предсказаний ---
try:
    logger.info(" Сохранение примеров предсказаний")
    classes = ['UDPLag', 'DrDoS_DNS', 'Web Attack']  # Синхронизация с ROC
    class_ids = [label_mapping[c] for c in classes]
    examples = []
    for class_id in class_ids:
        # Проверка наличия класса в y_test
        mask = y_test == class_id
        if mask.any():
            for pos in np.flatnonzero(np.asarray(mask))[:5]:
                examples.append({
                    'true_label': inv_label_mapping[int(y_test.to_numpy()[pos])],
                    'predicted_label': inv_label_mapping[y_pred[pos]],
                    'features': X_test.iloc[pos].to_dict()
                })
    examples_path = os.path.join(report_dir, "predictions_examples.json")
    with open(examples_path, 'w') as f:
        json.dump(examples, f, indent=4)
        logger.info(f"✅ Примеры предсказаний сохранены в {examples_path}")
except Exception as e:
    logger.error(f"❌ Ошибка сохранения примеров предсказаний: {e}")

# --- Отчёт по классификации ---
if "classification_report" in metrics_config and common_config.get("generate_classification_report", True):
    try:
        logger.info(" Генерация отчета по классификации")
        report_dict = classification_report(
            y_test, y_pred,
            labels=list(range(len(label_mapping))),
            target_names=[inv_label_mapping[i] for i in range(len(inv_label_mapping))],
            digits=4, output_dict=True, zero_division=0
        )
        report_text = classification_report(
            y_test, y_pred,
            labels=list(range(len(label_mapping))),
            target_names=[inv_label_mapping[i] for i in range(len(inv_label_mapping))],
            digits=4, output_dict=False, zero_division=0
        )

        assert isinstance(report_dict, dict) and isinstance(report_text, str)

        for fmt in output_formats:
            if fmt == "txt":
                with open(test_config["detailed_report"].replace(".html", ".txt"), "w") as f:
                    f.write(report_text)
                    logger.info(f" Отчёт по классификации сохранён в TXT: {test_config['detailed_report'].replace('.html', '.txt')}")
            elif fmt == "yaml":
                with open(test_config["detailed_report"].replace(".html", ".yaml"), "w") as f:
                    yaml.dump(report_dict, f)
                    logger.info(f" Отчёт по классификации сохранён в YAML: {test_config['detailed_report'].replace('.html', '.yaml')}")
            elif fmt == "json":
                with open(test_config["detailed_report"].replace(".html", ".json"), "w") as f:
                    json.dump(report_dict, f)
                    logger.info(f" Отчёт по классификации сохранён в JSON: {test_config['detailed_report'].replace('.html', '.json')}")
            elif fmt == "html":
                df_report = pd.DataFrame.from_dict(report_dict).T
                styled = df_report.style.set_caption("Classification Report").format(precision=4)
                with open(test_config["detailed_report"], "w") as f:
                    f.write(styled.to_html())
                    logger.info(f" Отчёт по классификации сохранён в HTML: {test_config['detailed_report']}")
    except Exception as e:
        logger.error(f"❌ Ошибка генерации отчета по классификации: {e}")

# --- Важность признаков ---
if "feature_importance" in metrics_config and save_feature_importance:
    try:
        logger.info(" Построение графика важности признаков")
        feature_importance = booster.get_score(importance_type='gain')
        top_k = common_config.get("top_k_features", 20)
        sorted_idx = np.argsort(list(feature_importance.values()))[::-1][:top_k]
        top_features = [list(feature_importance.keys())[i] for i in sorted_idx]
        top_values = [list(feature_importance.values())[i] for i in sorted_idx]
        plt.figure(figsize=(10, 8))
        sns.barplot(x=top_values, y=top_features)
        plt.title("Feature Importance (Gain)")
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(test_config["feature_importance_path"], format=plot_format, dpi=300)
        plt.close()
        logger.info(f"✅ График важности признаков сохранён в {test_config['feature_importance_path']}")
    except Exception as e:
        logger.error(f"❌ Ошибка построения графика важности признаков: {e}")

# --- Сохранение сырых предсказаний ---
if save_raw:
    try:
        logger.info(" Сохранение сырых предсказаний")
        pd.DataFrame({"true": y_test, "predicted": y_pred}).to_parquet(os.path.join(report_dir, "predictions.parquet"))
        logger.info("✅ Сырые предсказания сохранены")
    except Exception as e:
        logger.error(f"❌ Ошибка сохранения сырых предсказаний: {e}")

# --- Сохранение вероятностей предсказаний ---
if save_proba and y_proba is not None:
    try:
        logger.info(" Сохранение вероятностей предсказаний")
        pd.DataFrame(y_proba, columns=[f"proba_class_{i}" for i in range(y_proba.shape[1])]).to_parquet(os.path.join(report_dir, "probabilities.parquet"))
        logger.info("✅ Вероятности предсказаний сохранены")
    except Exception as e:
        logger.error(f"❌ Ошибка сохранения вероятностей предсказаний: {e}")

# --- Завершение ---
logger.info(" Тестирование XGBoost завершено успешно")