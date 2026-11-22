"""
Поправка вероятностей моделей на реальную частоту классов (prior shift correction).

Зачем: после undersampling + SMOTE частоты классов в train сильно отличаются от реальных
(например, Bot ~3% в train против ~0.01% в исходных данных). Модель переоценивает редкие
классы, отсюда много ложных срабатываний (низкий precision у Bot, Web Attack, Infiltration).

Метод: p_adj(c|x) ∝ p(c|x) * π_orig(c) / π_train(c), где
  π_train - частоты классов в сбалансированном train (data/processed/train/y_train.parquet),
  π_orig  - частоты классов в train ДО балансировки (из logs/preprocess.log).
Тестовые метки для поправки не используются, только для подсчёта метрик.

Запуск из корня репозитория:
    python src/prior_correction.py
Результат: reports/prior_correction_summary.csv и reports/<model>/prior_correction.json
"""
import ast
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

if __package__:
    from .project_io import read_parquet_labels, read_yaml_mapping
else:
    from project_io import read_parquet_labels, read_yaml_mapping

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = ["catboost", "xgboost", "lightgbm", "random_forest"]


def load_original_priors(n_classes):
    """Берёт последнее 'Распределение до балансировки' из лога препроцессинга."""
    log_path = os.path.join(ROOT, "logs", "preprocess.log")
    if not os.path.exists(log_path):
        sys.exit(f"Не найден {log_path}. Запусти src/preprocess.py ещё раз.")
    last = None
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            m = re.search(r"Распределение до балансировки: (\{.*\})", line)
            if m:
                last = m.group(1)
    if last is None:
        sys.exit("В логе нет строки 'Распределение до балансировки'.")
    counts = ast.literal_eval(last)
    arr = np.array([counts.get(c, 0) for c in range(n_classes)], dtype=float)
    return arr / arr.sum()


def per_class(y_true, y_pred, labels):
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    assert s is not None
    return np.asarray(p), np.asarray(r), np.asarray(f), np.asarray(s)


def main():
    with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as f:
        config = read_yaml_mapping(f)
    label_mapping = config["features"]["label_mapping"]
    id_to_name = {v: k for k, v in label_mapping.items()}
    n_classes = len(label_mapping)
    labels = list(range(n_classes))

    y_train = read_parquet_labels(os.path.join(ROOT, config["paths"]["data_paths"]["y_train"]))
    train_counts = np.bincount(y_train.astype(int), minlength=n_classes).astype(float)
    pi_train = train_counts / train_counts.sum()
    pi_orig = load_original_priors(n_classes)

    weights = np.divide(pi_orig, pi_train, out=np.zeros(n_classes), where=pi_train > 0)

    print("Класс                 π_train   π_orig    вес")
    for c in labels:
        print(f"{id_to_name[c]:<20} {pi_train[c]:8.4%} {pi_orig[c]:8.4%} {weights[c]:8.4f}")
    print()

    summary = []
    for model in MODELS:
        report_dir = os.path.join(ROOT, config["paths"]["reports"][model])
        pred_path = os.path.join(report_dir, "predictions.parquet")
        proba_path = os.path.join(report_dir, "probabilities.parquet")
        if not (os.path.exists(pred_path) and os.path.exists(proba_path)):
            print(f"[{model}] нет predictions/probabilities, пропускаю")
            continue

        y_true = pd.read_parquet(pred_path)["true"].to_numpy().astype(int)
        proba = pd.read_parquet(proba_path).to_numpy(dtype=np.float64)
        if proba.shape[1] != n_classes:
            print(f"[{model}] в probabilities {proba.shape[1]} колонок, ожидалось {n_classes}, пропускаю")
            continue

        y_before = proba.argmax(axis=1)
        adj = proba * weights
        adj /= adj.sum(axis=1, keepdims=True)
        y_after = adj.argmax(axis=1)

        row: dict[str, str | float] = {"model": model}
        for tag, y_pred in (("before", y_before), ("after", y_after)):
            row[f"accuracy_{tag}"] = float(accuracy_score(y_true, y_pred))
            row[f"macro_f1_{tag}"] = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
            row[f"weighted_f1_{tag}"] = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
        summary.append(row)

        pb, rb, fb, s = per_class(y_true, y_before, labels)
        pa, ra, fa, _ = per_class(y_true, y_after, labels)
        details = {
            id_to_name[c]: {
                "support": int(s[i]),
                "precision_before": round(float(pb[i]), 4), "precision_after": round(float(pa[i]), 4),
                "recall_before": round(float(rb[i]), 4), "recall_after": round(float(ra[i]), 4),
                "f1_before": round(float(fb[i]), 4), "f1_after": round(float(fa[i]), 4),
            }
            for i, c in enumerate(labels)
        }
        with open(os.path.join(report_dir, "prior_correction.json"), "w", encoding="utf-8") as f:
            json.dump({"summary": row, "per_class": details}, f, ensure_ascii=False, indent=2)

        print(f"=== {model} ===")
        print(f"accuracy  {row['accuracy_before']:.4f} -> {row['accuracy_after']:.4f}")
        print(f"macro F1  {row['macro_f1_before']:.4f} -> {row['macro_f1_after']:.4f}")
        print(f"{'класс':<20} {'P до':>7} {'P после':>8} {'R до':>7} {'R после':>8} {'F1 до':>7} {'F1 после':>9}")
        for i, c in enumerate(labels):
            print(f"{id_to_name[c]:<20} {pb[i]:7.3f} {pa[i]:8.3f} {rb[i]:7.3f} {ra[i]:8.3f} {fb[i]:7.3f} {fa[i]:9.3f}")
        print()

    if summary:
        out = os.path.join(ROOT, "reports", "prior_correction_summary.csv")
        pd.DataFrame(summary).to_csv(out, index=False)
        print(pd.DataFrame(summary).round(4).to_string(index=False))
        print(f"\nСводка сохранена: {out}")


if __name__ == "__main__":
    main()
