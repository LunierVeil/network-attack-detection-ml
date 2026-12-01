from pathlib import Path
from typing import Any, overload

import pandas as pd
from pandas.io.parsers import TextFileReader


@overload
def read_flow_csv(path: str | Path, *, chunksize: int, **options: Any) -> TextFileReader: ...


@overload
def read_flow_csv(path: str | Path, *, chunksize: None = None, **options: Any) -> pd.DataFrame: ...


def read_flow_csv(
    path: str | Path, *, chunksize: int | None = None, **options: Any,
) -> pd.DataFrame | TextFileReader:
    """Читает path в UTF-8 с дополнительными options.
    Возвращает таблицу или итератор порций при заданном chunksize."""
    # Единая кодировка и параметры чтения используются во всех режимах эксперимента.
    return pd.read_csv(path, encoding="utf-8", chunksize=chunksize, **options)


def read_flow_chunks(path: str | Path, *, on_bad_lines="error") -> TextFileReader:
    """Возвращает итератор CSV path порциями по 100 000 строк.
    on_bad_lines задаёт обработку некорректных строк; по умолчанию это ошибка."""
    return read_flow_csv(
        path,
        # Порционное чтение ограничивает объём одной загружаемой части CSV.
        chunksize=100_000,
        # Типы внутри порции определяются без дополнительного внутреннего дробления.
        low_memory=False,
        # Ошибочные строки по умолчанию останавливают чтение, а не теряются молча.
        on_bad_lines=on_bad_lines,
    )


def map_column_names(df: pd.DataFrame, feature_mapping: dict) -> pd.DataFrame:
    """Приводит названия колонок к единому формату, игнорируя пробелы."""
    column_map = {}
    # Сопоставляем имена без краевых пробелов, сохраняя исходные колонки до переименования.
    df_columns_clean = [col.strip() for col in df.columns]

    for unified_name, variants in feature_mapping.items():
        for variant in variants:
            variant_clean = variant.strip()
            if variant_clean in df_columns_clean:
                original_col = df.columns[df_columns_clean.index(variant_clean)]
                # Связываем фактическое имя колонки с единым именем из конфигурации.
                column_map[original_col] = unified_name

    # Переименовываем переданную таблицу на месте и возвращаем тот же объект.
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
    # Отсутствие подходящего имени метки явно передаём вызывающему загрузчику.
    return None
