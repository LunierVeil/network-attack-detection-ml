"""Чтение конфигурации и форматов меток, общих для скриптов проекта."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING:
    from pandas import Series


def read_yaml_mapping(stream: TextIO) -> dict[str, Any]:
    """Читает открытый поток stream как YAML; возвращает словарь со строковыми ключами.
    Неверная структура верхнего уровня вызывает YAMLError."""
    import yaml

    # Безопасно читаем YAML без создания произвольных объектов Python.
    content = yaml.safe_load(stream)
    # Проверяем словарь верхнего уровня и строковые ключи перед обращением к настройкам.
    if not isinstance(content, dict) or not all(isinstance(key, str) for key in content):
        raise yaml.YAMLError("Ожидается YAML-словарь со строковыми ключами.")
    return content


def read_parquet_labels(path: str | Path) -> Series:
    import pandas as pd

    frame = pd.read_parquet(path)
    if frame.shape[1] != 1:
        raise ValueError(f"Ожидается один столбец меток в {path}.")
    labels = frame.iloc[:, 0]
    assert isinstance(labels, pd.Series)
    return labels
