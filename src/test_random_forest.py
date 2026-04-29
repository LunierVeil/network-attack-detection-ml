import os
import logging
import yaml
import json
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, balanced_accuracy_score,
    roc_auc_score, log_loss, roc_curve, auc
)
from sklearn.preprocessing import OrdinalEncoder
import time

# --- Настройка логирования ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('Random Forest Tester')


def main():
    try:
        # --- Загрузка конфигурации ---
        with open("config.yaml", "r") as f:
            config = yaml.safe_load(f)
            logger.info(" Конфигурация успешно загружена")
        
        # --- Получаем параметры из конфига ---
        try:
            # Пути
            x_test_path = config["paths"]["data_paths"]["x_test"]
            y_test_path = config["paths"]["data_paths"]["y_test"]
            model_dir = config["paths"]["models"]["random_forest"]
            model_path = os.path.join(model_dir, "random_forest_model.joblib")

            # Пути для отчетов
            test_config = config["testing"]["random_forest"]
            report_dir = config["paths"]["reports"]["random_forest"]
            metrics_path = test_config["metrics_path"]
            cm_path = test_config["confusion_matrix_path"]
            fi_path = test_config["feature_importance_path"]
            report_path = test_config["detailed_report"]

            # Общие настройки тестирования
            common_config = config["testing"]["common"]
            top_k = common_config["top_k_features"]
            save_plots = common_config["save_plots"]
            plot_format = common_config.get("plot_format", "png")
            save_feature_importance = common_config["save_feature_importance"]
            generate_report = common_config["generate_classification_report"]
            label_mapping = config["features"]["label_mapping"]
            inv_label_mapping = {v: k for k, v in label_mapping.items()}

            logger.info(" Параметры из конфига успешно загружены")
        except KeyError as e:
            logger.error(f"❌ Отсутствует обязательный ключ в конфиге: {e}")
            exit(1)
        
        # --- Создание директорий для отчетов ---
        os.makedirs(report_dir, exist_ok=True)
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
        os.makedirs(os.path.dirname(cm_path), exist_ok=True)
        os.makedirs(os.path.dirname(fi_path), exist_ok=True)
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        logger.info(" Созданы директории для отчетов")
        
        # --- Загрузка тестовых данных ---
        logger.info(f" Загрузка тестовых данных из {x_test_path}, {y_test_path}")
        try:
            X_test = pd.read_parquet(x_test_path)
            y_test = pd.read_parquet(y_test_path).squeeze()
            logger.info(f" Загружено {X_test.shape[0]} тестовых образцов с {X_test.shape[1]} признаками")
        except Exception as e:
            logger.error(f"❌ Ошибка загрузки данных: {e}")
            exit(1)
        
        # --- Проверка наличия всех классов в тестовом наборе ---
        unique_classes = np.unique(y_test)
        logger.info(f" Обнаружены классы в тестовом наборе: {unique_classes}")
        if len(unique_classes) < len(label_mapping):
            missing_classes = set(range(len(label_mapping))) - set(unique_classes)
            logger.warning(f" Отсутствуют классы в тестовом наборе: {missing_classes}")
        
        # --- Загрузка модели ---
        logger.info(f" Загрузка модели из {model_path}")
        try:
            model = joblib.load(model_path)
            logger.info("✅ Модель успешно загружена")
        except Exception as e:
            logger.error(f"❌ Ошибка загрузки модели: {e}")
            exit(1)
        
        # --- Загрузка имен признаков ---
        feature_names_path = os.path.join(model_dir, "feature_names.txt")
        try:
            with open(feature_names_path, 'r') as f:
                feature_names = [line.strip() for line in f.readlines()]
            
            # Убедимся, что признаки в правильном порядке
            X_test = X_test[feature_names]
            logger.info("✅ Признаки проверены и упорядочены")
        except Exception as e:
            logger.error(f"❌ Ошибка загрузки имен признаков: {e}")
            exit(1)
        
        # --- Обработка категориальных признаков ---
        cat_features = config["features"].get("categorical_features", [])
        if cat_features:
            for col in cat_features:
                if col in X_test.columns:
                    logger.info(f" Обработка категориального признака '{col}'")
                    try:
                        # Загрузка энкодера
                        encoder_path = os.path.join(model_dir, f"{col}_encoder.joblib")
                        oe = joblib.load(encoder_path)

                        # Заполнение пропусков и кодирование
                        X_test[col] = X_test[col].fillna('unknown')
                        X_test[col] = oe.transform(X_test[[col]])
                        logger.info(f"✅ Категориальный признак '{col}' обработан")
                    except Exception as e:
                        logger.error(f"❌ Ошибка обработки '{col}': {e}")
                        exit(1)
        
        # --- Предсказание модели ---
        logger.info(" Выполнение предсказаний")
        try:
            start_time = time.time()
            y_pred = model.predict(X_test)

            # Для вероятностей (если модель обучена с probability=True)
            y_proba = None
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)
                logger.info("✅ Вероятности предсказаний получены")
            else:
                logger.warning(" Модель не поддерживает predict_proba, ROC-кривые не будут построены")

            inference_time = time.time() - start_time
            logger.info(f"✅ Предсказания выполнены успешно, время инференса: {inference_time:.2f} секунд")
        except Exception as e:
            logger.error(f"❌ Ошибка предсказания: {e}")
            exit(1)
        
        # --- Вычисление метрик ---
        logger.info(" Вычисление метрик")
        try:
            metrics = {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
                "precision": {},
                "recall": {},
                "f1_score": {},
                "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
                "inference_time": float(inference_time)
            }
            # Вычисление метрик по классам
            average_methods = ["macro", "weighted"]
            for avg in average_methods:
                metrics["precision"][avg] = float(precision_score(y_test, y_pred, average=avg, zero_division=0))
                metrics["recall"][avg] = float(recall_score(y_test, y_pred, average=avg, zero_division=0))
                metrics["f1_score"][avg] = float(f1_score(y_test, y_pred, average=avg, zero_division=0))
            
            # Для многоклассовой задачи (ROC-AUC с подходом one-vs-rest)
            if y_proba is not None:
                try:
                    roc_auc_dict = {}
                    for class_id in np.unique(y_test):
                        class_name = inv_label_mapping[class_id]
                        roc_auc_dict[class_name] = float(roc_auc_score(y_test == class_id, y_proba[:, class_id]))
                    metrics["roc_auc"] = roc_auc_dict
                except Exception as e:
                    logger.warning(f" Ошибка вычисления ROC-AUC: {e}")
                metrics["log_loss"] = float(log_loss(y_test, y_proba))
            logger.info("✅ Метрики успешно вычислены")
        except Exception as e:
            logger.error(f"❌ Ошибка вычисления метрик: {e}")
            exit(1)
        
        # --- Сохранение метрик ---
        logger.info(f" Сохранение метрик в {metrics_path}")
        try:
            # Сохранение в YAML
            with open(metrics_path, 'w') as f:
                yaml.dump(metrics, f, default_flow_style=False)

            # Сохранение в JSON
            json_path = metrics_path.replace('.yaml', '.json')
            with open(json_path, 'w') as f:
                json.dump(metrics, f, indent=2)

            # Сохранение в HTML
            html_path = metrics_path.replace('.yaml', '.html')
            with open(html_path, 'w') as f:
                html_content = "<html><body><h1>Random Forest Test Metrics</h1><ul>"
                for metric, value in metrics.items():
                    if isinstance(value, dict):
                        html_content += f"<li>{metric}: <ul>"
                        for sub_key, sub_value in value.items():
                            html_content += f"<li>{sub_key}: {sub_value}</li>"
                        html_content += "</ul></li>"
                    else:
                        html_content += f"<li>{metric}: {value}</li>"
                html_content += "</ul></body></html>"
                f.write(html_content)

            logger.info("✅ Метрики сохранены в YAML, JSON и HTML форматах")
        except Exception as e:
            logger.error(f"❌ Ошибка сохранения метрик: {e}")
            exit(1)
        
        # --- Матрица ошибок ---
        if save_plots:
            logger.info(f" Генерация матрицы ошибок: {cm_path}")
            try:
                cm = confusion_matrix(y_test, y_pred, labels=list(range(len(label_mapping))))
                plt.figure(figsize=(12, 10))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                            xticklabels=[inv_label_mapping[i] for i in range(len(inv_label_mapping))],
                            yticklabels=[inv_label_mapping[i] for i in range(len(inv_label_mapping))])
                plt.title('Confusion Matrix for Random Forest')
                plt.xlabel('Predicted')
                plt.ylabel('True')
                plt.tight_layout()
                plt.savefig(cm_path, format=plot_format, dpi=300)
                plt.close()
                logger.info("✅ Матрица ошибок успешно сохранена")
            except Exception as e:
                logger.warning(f" Ошибка генерации матрицы ошибок: {e}")
        
        # --- ROC-кривые ---
        if save_plots and y_proba is not None:
            try:
                logger.info(" Построение ROC-кривых")
                classes = ['UDPLag', 'DrDoS_DNS', 'Web Attack']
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
                plt.title('ROC Curves for Random Forest')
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
            classes = ['UDPLag', 'DrDoS_DNS', 'Web Attack']
            class_ids = [label_mapping[c] for c in classes]
            examples = []
            for class_id in class_ids:
                mask = y_test == class_id
                if mask.any():
                    idx = y_test[mask].index[:5]
                    for i in range(len(idx)):
                        pos = y_test.index.get_loc(idx[i])
                        examples.append({
                            'true_label': inv_label_mapping[int(y_test.iloc[pos])],
                            'predicted_label': inv_label_mapping[y_pred[pos]],
                            'features': X_test.iloc[pos].to_dict()
                        })
            examples_path = os.path.join(report_dir, "predictions_examples.json")
            with open(examples_path, 'w') as f:
                json.dump(examples, f, indent=4)
            logger.info(f"✅ Примеры предсказаний сохранены в {examples_path}")
        except Exception as e:
            logger.error(f"❌ Ошибка сохранения примеров предсказаний: {e}")
        
        # --- Важность признаков ---
        if save_feature_importance:
            logger.info(f" Генерация важности признаков: {fi_path}")
            try:
                importance = model.feature_importances_
                feature_importance = pd.DataFrame({
                    'feature': feature_names,
                    'importance': importance
                }).sort_values(by='importance', ascending=False).head(top_k)

                plt.figure(figsize=(10, 8))
                sns.barplot(x='importance', y='feature', data=feature_importance)
                plt.title('Top Feature Importances for Random Forest')
                plt.tight_layout()
                plt.savefig(fi_path, format=plot_format, dpi=300)
                plt.close()
                logger.info("✅ Важность признаков успешно сохранена")
            except Exception as e:
                logger.warning(f" Ошибка генерации важности признаков: {e}")
        
        # --- Детализированный отчет ---
        if generate_report:
            logger.info(f" Генерация детализированного отчета: {report_path}")
            try:
                report = classification_report(
                    y_test, y_pred,
                    labels=list(range(len(label_mapping))),
                    target_names=[inv_label_mapping[i] for i in range(len(inv_label_mapping))],
                    digits=4, output_dict=True
                )
                report_df = pd.DataFrame(report).transpose()
                styled = report_df.style.set_caption("Classification Report for Random Forest").format(precision=4)
                report_df.to_html(report_path)
                logger.info("✅ Детализированный отчет успешно сохранен")
            except Exception as e:
                logger.warning(f" Ошибка генерации отчета: {e}")
        
        # --- Сохранение сырых предсказаний ---
        try:
            logger.info(" Сохранение сырых предсказаний")
            pd.DataFrame({"true": y_test, "predicted": y_pred}).to_parquet(os.path.join(report_dir, "predictions.parquet"))
            logger.info("✅ Сырые предсказания сохранены")
        except Exception as e:
            logger.error(f"❌ Ошибка сохранения сырых предсказаний: {e}")
        
        # --- Сохранение вероятностей предсказаний ---
        if y_proba is not None:
            try:
                logger.info(" Сохранение вероятностей предсказаний")
                pd.DataFrame(y_proba, columns=[f"proba_class_{i}" for i in range(y_proba.shape[1])]).to_parquet(os.path.join(report_dir, "probabilities.parquet"))
                logger.info("✅ Вероятности предсказаний сохранены")
            except Exception as e:
                logger.error(f"❌ Ошибка сохранения вероятностей предсказаний: {e}")
        
        logger.info(" Тестирование модели Random Forest успешно завершено!")
        logger.info(f" Точность: {metrics['accuracy']:.4f}")
        logger.info(f" Взвешенная F1-мера: {metrics['f1_score']['weighted']:.4f}")
        logger.info(f" Отчеты сохранены в: {os.path.dirname(metrics_path)}")
        
    except Exception as e:
        logger.error(f"❌ Ошибка в процессе тестирования: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()