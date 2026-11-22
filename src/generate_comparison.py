import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

if __package__:
    from .project_io import read_yaml_mapping
else:
    from project_io import read_yaml_mapping

# Путь к директории с отчетами
reports_base_dir = Path(__file__).resolve().parents[1] / "reports"

# Список моделей
models = ["xgboost", "lightgbm", "catboost", "random_forest"]

# Время обучения берётся из reports/<model>/training_time.json,
# который пишет каждый train-скрипт.
def load_training_time(model):
    path = os.path.join(reports_base_dir, model, "training_time.json")
    try:
        with open(path) as f:
            return json.load(f)["training_time_s"]
    except FileNotFoundError:
        print(f"Training time for {model} not found at {path}")
        return None


def main():
    # Инициализация списка для хранения результатов
    results = []

    # Сбор данных
    for model in models:
        report_dir = os.path.join(reports_base_dir, model)
        metrics_path = os.path.join(report_dir, "test_metrics.yaml")
        predictions_path = os.path.join(report_dir, "predictions.parquet")
        probabilities_path = os.path.join(report_dir, "probabilities.parquet")

        # Загрузка метрик
        try:
            with open(metrics_path, "r") as f:
                metrics = read_yaml_mapping(f)
        except FileNotFoundError:
            print(f"Metrics file for {model} not found at {metrics_path}")
            continue

        # Загрузка предсказаний
        try:
            predictions_df = pd.read_parquet(predictions_path)
            y_true = predictions_df["true"].to_numpy()
            y_pred = predictions_df["predicted"].to_numpy()
        except FileNotFoundError:
            print(f"Predictions file for {model} not found at {predictions_path}")
            y_true = y_pred = None

        # Загрузка вероятностей
        try:
            y_proba = pd.read_parquet(probabilities_path).to_numpy()
        except FileNotFoundError:
            print(f"Probabilities file for {model} not found at {probabilities_path}")
            y_proba = None

        # Извлечение метрик
        accuracy = metrics.get("accuracy", 0)

        # Пересчет Macro F1, если он равен 0
        macro_f1 = metrics.get("macro_f1", 0)
        if macro_f1 == 0 and y_true is not None and y_pred is not None:
            macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

        # Расчет ROC AUC (OVR)
        roc_auc_ovr = 0
        if y_true is not None and y_proba is not None:
            try:
                # One-vs-Rest ROC AUC для многоклассовой задачи
                roc_auc_scores = []
                for class_id in np.unique(y_true):
                    y_true_binary = (y_true == class_id).astype(int)
                    y_score = y_proba[:, class_id]
                    roc_auc_scores.append(roc_auc_score(y_true_binary, y_score))
                roc_auc_ovr = np.mean(roc_auc_scores)
            except Exception as e:
                print(f"Error calculating ROC AUC for {model}: {e}")

        # Пересчет времени инференса
        inference_time = metrics.get("inference_time", 0)
        if inference_time == 0 and y_true is not None and y_proba is not None:
            # Эмулируем инференс для оценки времени
            start_time = time.time()
            np.argmax(y_proba, axis=1)  # Эмуляция предсказания
            inference_time = time.time() - start_time

        # Добавление результатов
        results.append({
            "model": model,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "roc_auc_ovr": roc_auc_ovr,
            "training_time (s)": load_training_time(model),
            "inference_time (s)": inference_time
        })

    # Создание DataFrame
    results_df = pd.DataFrame(results)
    print(results_df)

    # Сохранение результатов
    results_df.to_csv(os.path.join(reports_base_dir, "comparison.csv"), index=False)


if __name__ == "__main__":
    main()
