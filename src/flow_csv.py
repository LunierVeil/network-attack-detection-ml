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
    """Read CIC flow CSV with the shared source encoding."""
    return pd.read_csv(path, encoding="utf-8", chunksize=chunksize, **options)


def read_flow_chunks(path: str | Path, *, on_bad_lines="error") -> TextFileReader:
    return read_flow_csv(
        path,
        chunksize=100_000,
        low_memory=False,
        on_bad_lines=on_bad_lines,
    )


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
