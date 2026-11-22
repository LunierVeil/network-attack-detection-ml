"""Data preparation for the CIC-IDS2017 practice notebook."""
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
    labels = series.astype("string").str.strip()
    return labels.str.replace(
        WEB_LABEL, lambda match: "Web Attack - " + WEB_NAMES[match[1].lower()], regex=True
    )


def label_counts(labels):
    valid = labels.notna() & labels.ne("")
    counts = labels[valid].value_counts()
    counts.loc["<пустая метка>"] = int((~valid).sum())
    return counts


def prepare_flows(chunk, features, labels, capture):
    frame = chunk.loc[:, features].astype("float32")
    frame.replace([np.inf, -np.inf], np.nan, inplace=True)
    frame["label"] = labels.array
    frame["capture"] = capture
    return frame


def demo_indices(labels, rows, minimum_per_class, seed):
    """Allocate the sample across classes and draw without replacement."""
    valid = labels.notna() & labels.ne("")
    labeled = labels[valid]
    if labeled.empty:
        raise ValueError("В исходных CSV нет строк с метками.")
    by_class = labeled.groupby(labeled, sort=True).groups
    counts = np.array([len(indices) for indices in by_class.values()], dtype=np.int64)
    base = np.minimum(counts, minimum_per_class)
    target = min(rows, counts.sum())
    if target < base.sum():
        raise ValueError(
            f"В DEMO_ROWS нужно хотя бы {base.sum()} строк при текущем "
            "DEMO_MIN_ROWS_PER_CLASS. Увеличьте бюджет или уменьшите минимум."
        )
    if target == counts.sum():
        return np.flatnonzero(valid.to_numpy(dtype=bool))

    capacity = counts - base
    exact = (target - base.sum()) * (capacity / capacity.sum())
    extra = np.floor(exact).astype(np.int64)
    remaining = target - base.sum() - extra.sum()
    extra[np.argsort(extra - exact, kind="stable")[:remaining]] += 1

    rng = np.random.default_rng(seed)
    selected = [
        rng.choice(indices.to_numpy(), size=count, replace=False)
        for indices, count in zip(by_class.values(), base + extra, strict=True)
    ]
    return np.sort(np.concatenate(selected))


def read_demo(
    paths: list[Path], candidates: list[str], mapping: dict,
    rows: int, minimum_per_class: int, seed: int,
) -> tuple[list[pd.DataFrame], list[str], list[pd.Series]]:
    # Scan only labels first. The second pass parses statistics only for selected records.
    labels, headers = [], []
    common = set(candidates)
    for path in paths:
        columns = read_flow_csv(path, nrows=0).columns
        header = map_column_names(pd.DataFrame(columns=columns), mapping)
        label_col = find_label_column(header)
        if label_col is None:
            raise ValueError(f"Столбец с меткой отсутствует в {path.name}")
        source_columns = dict(zip(header.columns, columns, strict=True))
        common.intersection_update(source_columns)
        headers.append((source_columns, label_col))
        raw_label = source_columns[label_col]
        column = read_flow_csv(
            path, usecols=[raw_label], dtype="string", skip_blank_lines=False,
        )[raw_label]
        labels.append(normalize_labels(column))

    features = [name for name in candidates if name in common]
    if not features:
        raise ValueError("У исходных CSV нет общих числовых признаков из config.yaml")
    selected = demo_indices(pd.concat(labels, ignore_index=True), rows, minimum_per_class, seed)
    frames, inventory = [], []
    offset = 0
    for path, file_labels, (source_columns, label_col) in zip(paths, labels, headers, strict=True):
        inventory.append(label_counts(file_labels).rename(path.name))
        start, end = selected.searchsorted([offset, offset + len(file_labels)])
        local = selected[start:end] - offset
        offset += len(file_labels)
        if not len(local):
            continue

        # read_csv numbers the header as zero and the first data record as one.
        keep = {0, *(local + 1).tolist()}
        columns = [source_columns[name] for name in [*features, label_col]]
        raw_label = source_columns[label_col]
        chunk = read_flow_csv(
            path, usecols=columns, skiprows=lambda row: row not in keep,
            dtype={raw_label: "string"}, skip_blank_lines=False,
        )
        chunk = map_column_names(chunk, mapping)
        actual = normalize_labels(chunk[label_col])
        expected = file_labels.iloc[local].reset_index(drop=True)
        if not actual.equals(expected):
            raise ValueError(f"Не удалось подтвердить номера выбранных записей в {path.name}")
        frames.append(prepare_flows(chunk, features, actual, path.name))

    return frames, features, inventory


def load_cic2017(
    root: Path, *, demo_rows: int | None = None, demo_min_rows: int = 64, seed: int = 42,
) -> tuple[pd.DataFrame, list[str], pd.DataFrame, Path]:
    """Read only the configured CIC-IDS2017 files, retaining their provenance."""
    with (root / "config.yaml").open(encoding="utf-8") as stream:
        config = read_yaml_mapping(stream)
    directory = root / config["paths"]["raw_data"]["cic_ids_2017_pcap"]
    paths = sorted(directory.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"Поместите CSV из MachineLearningCSV.zip в {directory}")

    settings = config["features"]
    candidates = list(dict.fromkeys(settings["common_features"]))
    # Use numeric flow statistics. The allowlist also excludes addresses, IDs and timestamps.
    excluded = set(settings["categorical_features"]) | set(config["columns_to_drop"])
    candidates = [name for name in candidates if name not in excluded]

    mapping = settings["feature_mapping"]
    if demo_rows is not None:
        if demo_rows < 2 or demo_min_rows < 1:
            raise ValueError("DEMO_ROWS должно быть не меньше 2, DEMO_MIN_ROWS_PER_CLASS — не меньше 1.")
        frames, features, inventory = read_demo(
            paths, candidates, mapping, demo_rows, demo_min_rows, seed
        )
    else:
        frames, features, inventory = read_full(paths, candidates, mapping)
    data = pd.concat([frame[[*features, "label", "capture"]] for frame in frames], ignore_index=True)
    counts = pd.DataFrame(inventory).fillna(0).astype("int64")
    return data, features, counts, directory


def read_full(paths, candidates, mapping):
    frames, common, inventory = [], set(candidates), []
    for path in paths:
        file_counts = pd.Series(dtype="int64")
        for chunk in read_flow_chunks(path):
            chunk = map_column_names(chunk, mapping)
            label_col = find_label_column(chunk)
            if label_col is None:
                raise ValueError(f"Столбец с меткой отсутствует в {path.name}")
            labels = normalize_labels(chunk[label_col])
            file_counts = file_counts.add(label_counts(labels), fill_value=0)
            valid = labels.notna() & labels.ne("")
            available = [name for name in candidates if name in chunk.columns]
            common.intersection_update(available)
            frames.append(prepare_flows(chunk.loc[valid], available, labels[valid], path.name))
        inventory.append(file_counts.rename(path.name))

    features = [name for name in candidates if name in common]
    if not features:
        raise ValueError("У исходных CSV нет общих числовых признаков из config.yaml")
    return frames, features, inventory


def remove_duplicates(data, features):
    """Keep one row per identical vector; discard vectors with conflicting labels."""
    distinct = data.drop_duplicates([*features, "label"])
    conflicting = distinct.duplicated(features, keep=False)
    clean = distinct.loc[~conflicting].reset_index(drop=True)
    audit = pd.DataFrame({
        "CSV с меткой": data["label"].value_counts(),
        "Повторы в пределах класса": data["label"].value_counts() - distinct["label"].value_counts(),
        "Строки с конфликтом после удаления повторов": distinct.loc[conflicting, "label"].value_counts(),
        "После очистки": clean["label"].value_counts(),
    }).fillna(0).astype("int64")
    return clean, audit.sort_index()


def capture_day(name):
    return name.split("-", 1)[0].lower()


def group_holdout(coverage, test_fraction):
    """Find the group subset nearest to the target fraction with full class coverage."""
    if coverage.gt(0).sum().lt(2).any():
        return None
    total = coverage.sum()
    best = None
    for size in range(1, len(coverage)):
        for groups in combinations(coverage.index, size):
            test = coverage.loc[list(groups)].sum()
            if (test.eq(0) | test.eq(total)).any():
                continue
            distance = abs(test.sum() / total.sum() - test_fraction)
            if best is None or distance < best[0]:
                best = (distance, groups)
    return None if best is None else best[1]


def split_data(data, seed, test_fraction):
    rng = np.random.default_rng(seed)
    for level, groups in [("дни", data["capture"].map(capture_day)), ("захваты", data["capture"])]:
        coverage = pd.crosstab(groups, data["label"])
        test_groups = group_holdout(coverage, test_fraction)
        if test_groups is not None:
            mask = groups.isin(test_groups)
            return data.index[~mask], data.index[mask], f"{level}; test = {', '.join(test_groups)}"

    train, test = [], []
    for indices in data.groupby("label", sort=True).indices.values():
        shuffled = rng.permutation(indices)
        n_test = min(len(indices) - 1, max(1, round(test_fraction * len(indices))))
        test.append(shuffled[:n_test])
        train.append(shuffled[n_test:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(test)), "стратификация по строкам"

