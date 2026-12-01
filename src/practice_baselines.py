"""Подготовка данных CIC-IDS2017 для исследовательского ноутбука."""
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .project_io import read_yaml_mapping
from .flow_csv import find_label_column, map_column_names, read_flow_chunks, read_flow_csv


WEB_LABEL = re.compile(r"Web Attack\s*[^\w]*\s*(Brute Force|XSS|SQL Injection)", re.I)
WEB_NAMES = {"brute force": "Brute Force", "xss": "XSS", "sql injection": "SQL Injection"}


def normalize_labels(series):
    """Принимает столбец меток и возвращает единые названия, сохраняя пропуски."""
    # Сохраняем пропуски и убираем пробелы по краям меток.
    labels = series.astype("string").str.strip()
    # Унифицируем варианты разделителя в названиях веб-атак.
    return labels.str.replace(
        WEB_LABEL, lambda match: "Web Attack - " + WEB_NAMES[match[1].lower()], regex=True
    )


def label_counts(labels):
    """Возвращает частоты классов labels и отдельный счётчик пустых меток."""
    # Не учитываем пустые метки как отдельный класс атак.
    valid = labels.notna() & labels.ne("")
    counts = labels[valid].value_counts()
    # Пустые метки считаем отдельно для аудита полноты исходных данных.
    counts.loc["<пустая метка>"] = int((~valid).sum())
    return counts


def prepare_flows(chunk, features, labels, capture):
    """Собирает числовые features из chunk, добавляет labels и имя захвата capture.
    Возвращает таблицу потоков с пропусками вместо бесконечных значений."""
    # Берём только разрешённые признаки и сокращаем память типом float32.
    frame = chunk.loc[:, features].astype("float32")
    # Бесконечные статистики заменяем пропусками, не подгоняя значения по test.
    frame.replace([np.inf, -np.inf], np.nan, inplace=True)
    # Метки записываем по порядку строк, без выравнивания по старым индексам.
    frame["label"] = labels.array
    frame["capture"] = capture
    return frame


def demo_indices(labels, rows, minimum_per_class, seed):
    """По labels распределяет бюджет rows с минимумом minimum_per_class на класс.
    Возвращает отсортированные индексы случайного отбора без возвращения с seed."""
    # Не учитываем пустые метки как отдельный класс атак.
    valid = labels.notna() & labels.ne("")
    labeled = labels[valid]
    if labeled.empty:
        raise ValueError("В исходных CSV нет строк с метками.")
    # Фиксируем порядок классов для воспроизводимого распределения квот.
    by_class = labeled.groupby(labeled, sort=True).groups
    counts = np.array([len(indices) for indices in by_class.values()], dtype=np.int64)
    # Резервируем минимум на класс, но не больше доступного числа строк.
    base = np.minimum(counts, minimum_per_class)
    # Бюджет ограничен числом фактически размеченных строк.
    target = min(rows, counts.sum())
    # Если минимумы не помещаются в бюджет, прекращаем отбор вместо потери классов.
    if target < base.sum():
        raise ValueError(
            f"В DEMO_ROWS нужно хотя бы {base.sum()} строк при текущем "
            "DEMO_MIN_ROWS_PER_CLASS. Увеличьте бюджет или уменьшите минимум."
        )
    # Если бюджет покрывает весь набор, возвращаем все размеченные позиции.
    if target == counts.sum():
        return np.flatnonzero(valid.to_numpy(dtype=bool))

    # После минимальных квот остаток бюджета распределяем пропорционально доступным строкам.
    capacity = counts - base
    exact = (target - base.sum()) * (capacity / capacity.sum())
    # Сначала выдаём целые части квот, затем распределяем остаток без изменения бюджета.
    extra = np.floor(exact).astype(np.int64)
    remaining = target - base.sum() - extra.sum()
    # Прибавляем строки классам с наибольшими дробными остатками; порядок равенств стабилен.
    extra[np.argsort(extra - exact, kind="stable")[:remaining]] += 1

    # Фиксированный seed делает случайный отбор или разбиение воспроизводимым.
    rng = np.random.default_rng(seed)
    selected = [
        # Каждую исходную позицию внутри класса выбираем не более одного раза.
        rng.choice(indices.to_numpy(), size=count, replace=False)
        for indices, count in zip(by_class.values(), base + extra, strict=True)
    ]
    # Объединяем классы и возвращаем позиции в исходном порядке файлов.
    return np.sort(np.concatenate(selected))


def read_demo(
    paths: list[Path], candidates: list[str], mapping: dict,
    rows: int, minimum_per_class: int, seed: int,
) -> tuple[list[pd.DataFrame], list[str], list[pd.Series]]:
    # Сначала читаем только метки; числовые признаки загрузим лишь для выбранных строк.
    """Читает из paths воспроизводимую подвыборку с бюджетом rows и квотами классов.
    Возвращает список таблиц потоков, общие признаки и частоты исходных меток."""
    labels, headers = [], []
    common = set(candidates)
    for path in paths:
        # Читаем только заголовок, чтобы сопоставить исходные и единые имена колонок.
        columns = read_flow_csv(path, nrows=0).columns
        header = map_column_names(pd.DataFrame(columns=columns), mapping)
        label_col = find_label_column(header)
        if label_col is None:
            raise ValueError(f"Столбец с меткой отсутствует в {path.name}")
        # Сохраняем обратное соответствие единого имени исходному заголовку CSV.
        source_columns = dict(zip(header.columns, columns, strict=True))
        # Для всех файлов оставляем лишь общие признаки из конфигурации.
        common.intersection_update(source_columns)
        headers.append((source_columns, label_col))
        raw_label = source_columns[label_col]
        column = read_flow_csv(
            # Первый проход читает только метки; пустые строки не сдвигают нумерацию.
            path, usecols=[raw_label], dtype="string", skip_blank_lines=False,
        )[raw_label]
        labels.append(normalize_labels(column))

    features = [name for name in candidates if name in common]
    if not features:
        raise ValueError("У исходных CSV нет общих числовых признаков из config.yaml")
    # Отбираем позиции по меткам всего набора, а не отдельно по каждому CSV.
    selected = demo_indices(pd.concat(labels, ignore_index=True), rows, minimum_per_class, seed)
    frames, inventory = [], []
    offset = 0
    for path, file_labels, (source_columns, label_col) in zip(paths, labels, headers, strict=True):
        inventory.append(label_counts(file_labels).rename(path.name))
        # Находим выбранные глобальные позиции, относящиеся к текущему файлу.
        start, end = selected.searchsorted([offset, offset + len(file_labels)])
        # Переводим глобальные позиции в номера строк внутри текущего CSV.
        local = selected[start:end] - offset
        offset += len(file_labels)
        if not len(local):
            continue

        # В skiprows заголовок имеет номер 0, первая строка данных — номер 1.
        keep = {0, *(local + 1).tolist()}
        columns = [source_columns[name] for name in [*features, label_col]]
        raw_label = source_columns[label_col]
        chunk = read_flow_csv(
            # Второй проход читает только выбранные строки и нужные колонки.
            path, usecols=columns, skiprows=lambda row: row not in keep,
            dtype={raw_label: "string"}, skip_blank_lines=False,
        )
        chunk = map_column_names(chunk, mapping)
        actual = normalize_labels(chunk[label_col])
        expected = file_labels.iloc[local].reset_index(drop=True)
        # Проверяем, что пропуск строк CSV не нарушил соответствие выбранным меткам.
        if not actual.equals(expected):
            raise ValueError(f"Не удалось подтвердить номера выбранных записей в {path.name}")
        frames.append(prepare_flows(chunk, features, actual, path.name))

    # Возвращаем порции данных, порядок общих признаков и полный инвентарь классов.
    return frames, features, inventory


def load_cic2017(
    root: Path, *, demo_rows: int | None = None, demo_min_rows: int = 64, seed: int = 42,
) -> tuple[pd.DataFrame, list[str], pd.DataFrame, Path]:
    """Читает CIC-IDS2017 по конфигурации root; demo_rows=None означает полный набор.
    Возвращает данные, имена признаков, частоты классов по CSV и папку источника."""
    with (root / "config.yaml").open(encoding="utf-8") as stream:
        config = read_yaml_mapping(stream)
    directory = root / config["paths"]["raw_data"]["cic_ids_2017_pcap"]
    paths = sorted(directory.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"Поместите CSV из MachineLearningCSV.zip в {directory}")

    settings = config["features"]
    # Сохраняем порядок разрешённых признаков, убирая повторяющиеся имена.
    candidates = list(dict.fromkeys(settings["common_features"]))
    # Оставляем числовые статистики потока, исключая адреса, идентификаторы и время.
    excluded = set(settings["categorical_features"]) | set(config["columns_to_drop"])
    candidates = [name for name in candidates if name not in excluded]

    mapping = settings["feature_mapping"]
    # Ограничение объёма применяется только в DEMO; FULL читает все размеченные строки.
    if demo_rows is not None:
        if demo_rows < 2 or demo_min_rows < 1:
            raise ValueError("DEMO_ROWS должно быть не меньше 2, DEMO_MIN_ROWS_PER_CLASS — не меньше 1.")
        frames, features, inventory = read_demo(
            paths, candidates, mapping, demo_rows, demo_min_rows, seed
        )
    else:
        frames, features, inventory = read_full(paths, candidates, mapping)
    # Объединяем порции с единым порядком признаков, меткой и происхождением потока.
    data = pd.concat([frame[[*features, "label", "capture"]] for frame in frames], ignore_index=True)
    counts = pd.DataFrame(inventory).fillna(0).astype("int64")
    # Возвращаем данные эксперимента и сведения об исходном наборе для аудита.
    return data, features, counts, directory


def read_full(paths, candidates, mapping):
    """Читает все размеченные строки paths по кандидатам признаков и словарю mapping.
    Возвращает таблицы потоков, общие имена признаков и частоты классов по CSV."""
    frames, common, inventory = [], set(candidates), []
    for path in paths:
        file_counts = pd.Series(dtype="int64")
        # FULL читает файлы порциями, чтобы не держать лишнюю полную копию CSV.
        for chunk in read_flow_chunks(path):
            chunk = map_column_names(chunk, mapping)
            label_col = find_label_column(chunk)
            if label_col is None:
                raise ValueError(f"Столбец с меткой отсутствует в {path.name}")
            labels = normalize_labels(chunk[label_col])
            # Накапливаем исходные частоты, включая пустые метки, до фильтрации строк.
            file_counts = file_counts.add(label_counts(labels), fill_value=0)
            # Не учитываем пустые метки как отдельный класс атак.
            valid = labels.notna() & labels.ne("")
            available = [name for name in candidates if name in chunk.columns]
            # Для всех файлов оставляем лишь общие признаки из конфигурации.
            common.intersection_update(available)
            frames.append(prepare_flows(chunk.loc[valid], available, labels[valid], path.name))
        inventory.append(file_counts.rename(path.name))

    features = [name for name in candidates if name in common]
    if not features:
        raise ValueError("У исходных CSV нет общих числовых признаков из config.yaml")
    # Возвращаем порции данных, порядок общих признаков и полный инвентарь классов.
    return frames, features, inventory


def remove_duplicates(data, features):
    """Для data оставляет один вектор features на метку и исключает конфликты меток.
    Возвращает очищенную таблицу и аудит удалений по классам."""
    # Сначала схлопываем одинаковые признаки с одинаковой меткой.
    distinct = data.drop_duplicates([*features, "label"])
    # Одинаковые оставшиеся признаки с разными метками считаем противоречивыми.
    conflicting = distinct.duplicated(features, keep=False)
    # Исключаем все конфликтующие варианты и создаём новые последовательные индексы.
    clean = distinct.loc[~conflicting].reset_index(drop=True)
    # Считаем повторения и конфликты отдельно по каждому классу.
    audit = pd.DataFrame({
        "CSV с меткой": data["label"].value_counts(),
        "Повторы в пределах класса": data["label"].value_counts() - distinct["label"].value_counts(),
        "Строки с конфликтом после удаления повторов": distinct.loc[conflicting, "label"].value_counts(),
        "После очистки": clean["label"].value_counts(),
    }).fillna(0).astype("int64")
    # Возвращаем очищенные потоки и аудит с устойчивым порядком классов.
    return clean, audit.sort_index()


def capture_day(name):
    """Из имени захвата name возвращает день недели в нижнем регистре."""
    return name.split("-", 1)[0].lower()


def group_holdout(coverage, test_fraction):
    """По таблице coverage ищет группы test ближе всего к доле test_fraction.
    Возвращает кортеж групп с покрытием всех классов в обеих частях или None."""
    # Класс только в одной группе нельзя представить в обеих частях группового разбиения.
    if coverage.gt(0).sum().lt(2).any():
        return None
    total = coverage.sum()
    best = None
    for size in range(1, len(coverage)):
        # Перебираем наборы целых групп без разделения связанных строк внутри группы.
        for groups in combinations(coverage.index, size):
            test = coverage.loc[list(groups)].sum()
            # Отбрасываем варианты, где хотя бы один класс отсутствует в train или test.
            if (test.eq(0) | test.eq(total)).any():
                continue
            # Среди допустимых вариантов минимизируем отклонение от заданной доли test.
            distance = abs(test.sum() / total.sum() - test_fraction)
            if best is None or distance < best[0]:
                best = (distance, groups)
    # None означает, что подходящего группового разбиения нет.
    return None if best is None else best[1]


def split_data(data, seed, test_fraction):
    """Делит data по дням или захватам, а при невозможности — по строкам с seed.
    Возвращает индексы train, test и описание стратегии; test_fraction задаёт долю test."""
    # Фиксированный seed делает случайный отбор или разбиение воспроизводимым.
    rng = np.random.default_rng(seed)
    # Сначала пытаемся разделить по целым дням, затем по отдельным захватам.
    for level, groups in [("дни", data["capture"].map(capture_day)), ("захваты", data["capture"])]:
        coverage = pd.crosstab(groups, data["label"])
        test_groups = group_holdout(coverage, test_fraction)
        if test_groups is not None:
            mask = groups.isin(test_groups)
            # Группы test целиком исключаем из train и сообщаем фактическую стратегию.
            return data.index[~mask], data.index[mask], f"{level}; test = {', '.join(test_groups)}"

    # При невозможности группового разделения стратифицируем по строкам каждого класса.
    train, test = [], []
    for indices in data.groupby("label", sort=True).indices.values():
        shuffled = rng.permutation(indices)
        # Оставляем хотя бы одну строку каждого класса в каждой части.
        n_test = min(len(indices) - 1, max(1, round(test_fraction * len(indices))))
        test.append(shuffled[:n_test])
        train.append(shuffled[n_test:])
    # Связанные потоки одного захвата могут оказаться в обеих частях: это ограничение оценки.
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(test)), "стратификация по строкам"

