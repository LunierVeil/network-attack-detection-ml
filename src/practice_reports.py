"""Таблицы, проверки и графики для ноутбука производственной практики."""

import hashlib
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from IPython.display import Markdown, display
from numpy.typing import NDArray
from pandas.util import hash_pandas_object
from sklearn.metrics import ConfusionMatrixDisplay
from xgboost import XGBClassifier

from .practice_baselines import capture_day
from .practice_colab import sha256_file


def display_capture_tables(
    inventory: pd.DataFrame, directory: Path, *, show_checksums: bool = True,
) -> pd.DataFrame:
    """Показывает классы по CSV inventory и дням; directory задаёт папку файлов.
    show_checksums включает хеши; возвращает счётчики захватов без пустых меток."""
    if show_checksums:
        checksums = {name: sha256_file(directory / str(name)) for name in inventory.index}
        display(pd.Series(checksums, name="SHA-256").to_frame())
    # Убираем техническую категорию пустых меток из таблицы распределений классов.
    capture_counts = inventory.drop(columns="<пустая метка>").sort_index(axis=1)
    with pd.option_context("display.max_columns", None):
        display(capture_counts.T)
        display(capture_counts.groupby(capture_day).sum().T)
    return capture_counts


def sample_checksum(raw: pd.DataFrame) -> str:
    """Возвращает SHA-256 строк таблицы raw без индекса и с фиксированным порядком байтов."""
    # Фиксируем порядок байтов хешей строк и не учитываем индекс DataFrame.
    row_hashes = hash_pandas_object(raw, index=False).to_numpy(dtype="<u8")
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


def display_cleanup(audit: pd.DataFrame, capture_counts: pd.DataFrame) -> list[str]:
    """Показывает аудит audit и исключения по исходным счётчикам capture_counts.
    Возвращает классы, в которых после очистки осталось меньше двух строк."""
    display(audit)
    print(f"Удалено однотипных повторов: {audit['Повторы в пределах класса'].sum():,}")
    print(
        f"Удалено оставшихся строк с конфликтом меток: {audit['Строки с конфликтом после удаления повторов'].sum():,}"
    )
    reference_labels = {
        "BENIGN",
        "Bot",
        "DDoS",
        "DoS GoldenEye",
        "DoS Hulk",
        "DoS Slowhttptest",
        "DoS slowloris",
        "FTP-Patator",
        "Heartbleed",
        "Infiltration",
        "PortScan",
        "SSH-Patator",
        "Web Attack - Brute Force",
        "Web Attack - SQL Injection",
        "Web Attack - XSS",
    }
    # Отличаем отсутствующие в исходных CSV классы от исключённых после очистки.
    absent = sorted(reference_labels - set(capture_counts.columns))
    # Один вектор нельзя распределить одновременно в train и test.
    too_rare = [str(label) for label in audit.index[audit["После очистки"] < 2]]
    legacy_labels = (
        "DrDoS_DNS",
        "DrDoS_LDAP",
        "DrDoS_NTP",
        "Syn",
        "UDPLag",
        "UDP",
        "WebDDoS",
    )
    # Метки другого датасета не подмешиваются в эксперимент CIC-IDS2017.
    exclusions = [
        (label, "Метка CIC-DDoS2019 отсутствует в исходных CSV CIC-IDS2017.")
        for label in legacy_labels
        if label not in audit.index
    ]
    exclusions.extend((label, "Нет строк в исходных CSV.") for label in absent)
    exclusions.extend(
        (label, "После очистки осталось меньше двух строк.") for label in too_rare
    )
    with pd.option_context("display.max_colwidth", None):
        display(pd.DataFrame(exclusions, columns=["Класс", "Причина исключения"]))
    return too_rare

def audit_split(
    clean: pd.DataFrame, X_train: pd.DataFrame, X_test: pd.DataFrame,
    y_train: pd.Series, y_test: pd.Series,
) -> int:
    """Проверяет полноту разбиения clean, индексы X_train/X_test и метки y_train/y_test.
    Возвращает число повторяющихся векторов; проверки требуют нулевых пересечений."""
    # Проверяем сохранение общего числа строк очищенной выборки.
    assert len(X_train) + len(X_test) == len(clean)
    # Индексы train и test не должны пересекаться.
    assert np.intersect1d(X_train.index, X_test.index).size == 0
    # Обе части должны содержать один и тот же набор классов.
    assert set(y_train) == set(y_test)
    # Считаем все повторы в объединённых признаках, включая повторы внутри каждой части.
    duplicate_rows = int(pd.concat([X_train, X_test]).duplicated(keep=False).sum())
    # Проверка точных векторов не исключает другие утечки, например связанные потоки.
    assert duplicate_rows == 0
    return duplicate_rows


def display_split(
    clean: pd.DataFrame, y_train: pd.Series, y_test: pd.Series, capture_counts: pd.DataFrame,
    duplicate_rows: int, *, show_checksums: bool = True,
) -> None:
    """Показывает распределения clean, y_train/y_test, захваты и число duplicate_rows.
    show_checksums включает хеши индексов; возвращает None."""
    # Классы только из одного захвата объясняют ограничение группового разбиения.
    single_capture = capture_counts.columns[capture_counts.gt(0).sum().eq(1)]
    print("Классы из одного CSV:", ", ".join(single_capture))
    print(f"Строки с совпадающими векторами в train/test: {duplicate_rows}")
    distribution = pd.DataFrame(
        {
            "После очистки": clean["label"].value_counts(),
            "Train моделей": y_train.value_counts(),
            "Test моделей": y_test.value_counts(),
        }
    ).sort_index()
    display(
        pd.concat(
            [distribution, distribution.sum().to_frame().T.rename(index={0: "Всего"})]
        )
    )
    if show_checksums:
        for name, indices in [("Train моделей", y_train.index), ("Test моделей", y_test.index)]:
            # Контрольные суммы индексов нужны для аудита воспроизводимости, а не как признаки.
            checksum = hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()
            print(f"{name}, SHA-256 индексов: {checksum}")

def measure_model_sizes(models: Mapping[str, XGBClassifier | CatBoostClassifier]) -> pd.DataFrame:
    """Принимает обученные models по именам; возвращает таблицу деревьев, листьев и узлов.
    Размер штатного файла модели измеряет временным экспортом."""
    model_sizes = []
    with TemporaryDirectory() as temporary:
        for name, model in models.items():
            if isinstance(model, XGBClassifier):
                # В таблице XGBoost одна строка на каждый узел, включая листья.
                nodes_table = model.get_booster().trees_to_dataframe()
                trees = nodes_table["Tree"].nunique()
                leaves = int(nodes_table["Feature"].eq("Leaf").sum())
                nodes = len(nodes_table)
                extension = ".ubj"
            else:
                # Для полного бинарного дерева с L листьями число узлов равно 2L − 1.
                leaf_counts = model.get_tree_leaf_counts()
                trees = model.tree_count_
                leaves = int(leaf_counts.sum())
                nodes = int((2 * leaf_counts - 1).sum())
                extension = ".cbm"

            model_path = Path(temporary) / f"model{extension}"
            # Экспортируем фактически обученный ансамбль в штатном формате во временный файл.
            model.save_model(str(model_path))
            model_sizes.append({
                "Модель": name,
                "Деревья": trees,
                "Листья": leaves,
                "Узлы": nodes,
                "Формат": extension,
                # Измеряем реальный файл модели, не оцениваем размер по числу итераций.
                "Размер, байт": model_path.stat().st_size,
            })
    # Возвращаем таблицу измерений с названиями моделей в индексе.
    return pd.DataFrame(model_sizes).set_index("Модель")

def metric_table(
    scores: pd.Series, fit_seconds: Mapping[str, float], predict_seconds: Mapping[str, float],
) -> pd.DataFrame:
    """Объединяет оценки scores и времена fit_seconds/predict_seconds по именам моделей.
    Возвращает таблицу в порядке scores с округлением до четырёх знаков."""
    # Собираем таблицу из уже рассчитанных величин, не меняя обученные модели.
    return pd.DataFrame(
        {"Macro-F1": scores, "fit(), с": pd.Series(fit_seconds), "predict(), с": pd.Series(predict_seconds)}
    # Сохраняем порядок рейтинга; округление затрагивает только отображаемую таблицу.
    ).loc[scores.index].round(4)


def plot_confusion_matrix(name: str, matrix: NDArray, classes: NDArray) -> None:
    """Для name рисует абсолютные счётчики matrix в порядке classes; возвращает None.
    Цвет показывает долю в строке истинного класса, подпись — число потоков."""
    # Сумма строки — число тестовых потоков соответствующего истинного класса.
    support = matrix.sum(axis=1)
    fig, ax = plt.subplots(figsize=(11, 8))
    # Цвет кодирует долю в строке, а подписи ниже показывают исходные количества.
    shares = matrix / support[:, None]
    plot = ConfusionMatrixDisplay(shares, display_labels=classes)
    plot.plot(
        ax=ax, cmap="Blues", xticks_rotation=60, include_values=False, colorbar=False
    )
    # Одинаковая шкала от 0 до 1 позволяет сравнивать цвета трёх матриц.
    plot.im_.set_clim(0, 1)
    fig.colorbar(plot.im_, ax=ax, fraction=0.046, pad=0.03, label="Доля в строке")
    for i, j in zip(*np.nonzero(matrix)):
        # Ненулевые ячейки подписываем абсолютными числами, а не нормированными долями.
        ax.text(
            j,
            i,
            str(matrix[i, j]),
            ha="center",
            va="center",
            fontsize=6.5,
            color="white" if shares[i, j] > 0.55 else "black",
        )
    ax.set(title=name, xlabel="Предсказанный класс", ylabel="Истинный класс")
    plt.tight_layout()
    plt.show()

def display_summary(
    scores: pd.Series, recalls: pd.DataFrame, matrices: Mapping[str, NDArray], strategy: str,
) -> None:
    """По scores, recalls, matrices и стратегии strategy формирует вывод текущего прогона.
    Сравнивает CatBoost и ложные тревоги BENIGN; возвращает None."""
    support = recalls["Потоков в test"].to_numpy()
    classes = recalls.index
    best = scores.index[0]
    # Разность Macro-F1 показывает фактический эффект весов при общей методике.
    delta = scores["CatBoost с весами"] - scores["CatBoost"]
    # Сравниваем полноту классов; это разность долей, не относительный процентный рост.
    recall_delta = recalls["CatBoost с весами"] - recalls["CatBoost"]
    gain, loss = str(recall_delta.idxmax()), str(recall_delta.idxmin())
    # Выделяем малые поддержки: оценка редких классов чувствительна к единичным ошибкам.
    low = recalls["Потоков в test"].nsmallest(3)

    observations = []
    if recall_delta[gain] > 0:
        observations.append(
            f"Наибольший прирост полноты у **{gain}** ({recall_delta[gain] * 100:+.1f} п. п.)"
        )
    if recall_delta[loss] < 0:
        observations.append(
            f"Наибольшее снижение у **{loss}** ({recall_delta[loss] * 100:+.1f} п. п.)"
        )
    changes = ". ".join(observations) + ". " if observations else ""
    rare = ", ".join(f"{label} — {count}" for label, count in low.items())
    rare += ". "
    if "BENIGN" in classes:
        benign = classes.to_list().index("BENIGN")
        # Ложные тревоги — все потоки BENIGN за вычетом верно распознанных на диагонали.
        errors_plain = support[benign] - matrices["CatBoost"][benign, benign]
        errors_weighted = support[benign] - matrices["CatBoost с весами"][benign, benign]
        changes += (
            f"Без весов CatBoost пометил **{errors_plain:,}** нормальных потоков как атаки, "
            f"с весами — **{errors_weighted:,}**. "
        )

    display(
        Markdown(
            f"### Вывод по этому прогону\n"
            f"Наибольший macro-F1 показал **{best}**, {scores[best]:.4f}. "
            f"Изменение macro-F1 CatBoost после добавления весов составило **{delta:+.4f}**. "
            f"{changes}Меньше всего примеров в test у классов {rare}"
            f"Их полнота чувствительна к единичным ошибкам. "
            f"Полученные значения относятся к общему разбиению ({strategy}) и выбранному объёму train."
        )
    )

def display_timings(timings: dict[str, float]) -> None:
    """Показывает секунды timings по этапам в исходном порядке; возвращает None.
    При пошаговом запуске общий замер включает паузы между ячейками."""
    display(pd.Series(timings, name="Секунд").to_frame().round(2))
    print("При пошаговом запуске итоговое время включает паузы между ячейками.")


def select_examples(
    labels: pd.Series, predictions: pd.DataFrame, classes: NDArray,
    example_class: str | None, example_count: int, row_index: int | None,
    *, compare_catboost: bool = False,
) -> dict[int, str]:
    """По labels, predictions и classes возвращает словарь «индекс test → сценарий».
    Приоритет: row_index, затем example_class с example_count, затем автоматический выбор."""
    # Выбор по исходному индексу test имеет приоритет над выбором по классу.
    if row_index is not None:
        if row_index not in labels.index:
            raise ValueError("Укажите индекс, который присутствует в X_test.index.")
        selected = {row_index: "Выбор по индексу"}
    elif example_class is not None:
        if example_count < 1:
            raise ValueError("EXAMPLE_COUNT должно быть не меньше 1.")
        matches = labels.index[labels.eq(example_class)]
        if matches.empty:
            raise ValueError(f"Такого класса в test нет. Доступны: {', '.join(classes)}")
        # Берём первые доступные строки заданного класса без случайного переотбора.
        selected = dict.fromkeys(matches[:example_count], "Выбор по классу")
    elif compare_catboost:
        # Для парного анализа сравниваем готовые прогнозы двух CatBoost на общем test.
        different = predictions["CatBoost"].ne(predictions["CatBoost с весами"])
        disagreements = predictions.index[different]
        selected = {disagreements[0]: "CatBoost разошлись"} if not disagreements.empty else {}
    else:
        selected = {}
        benign_rows = labels.index[labels.eq("BENIGN")]
        if not benign_rows.empty:
            selected[benign_rows[0]] = "Обычный трафик"

        attacks = labels[labels.ne("BENIGN")]
        if not attacks.empty:
            # Выбираем самую редкую атаку в test; равные частоты разрешаем порядком имён.
            rare_class = str(attacks.value_counts().sort_index().idxmin())
            rare_rows = attacks.index[attacks.eq(rare_class)]
            selected[rare_rows[0]] = "Редкая атака"

        # Ищем разногласие по ответам на общий test, рассчитанным при оценке.
        disagreements = predictions.index[predictions.nunique(axis=1).gt(1)]
        # Сначала ищем расхождение на потоке, ещё не включённом в стенд.
        fresh = disagreements[~disagreements.isin(list(selected))]
        if not fresh.empty:
            selected[fresh[0]] = "Модели разошлись"
        elif not disagreements.empty:
            selected[disagreements[0]] += " / Модели разошлись"
    # Возвращаем только индексы test и сценарии; подбор параметров здесь не выполняется.
    return selected

def example_table(selected: dict[int, str], labels: pd.Series) -> pd.DataFrame:
    """По индексам selected и меткам labels возвращает таблицу сценариев и истинных классов.
    Сохраняет порядок индексов; прогнозы добавляются в основном ноутбуке."""
    # Собираем таблицу из уже рассчитанных величин, не меняя обученные модели.
    return pd.DataFrame(
        {"Сценарий": pd.Series(selected), "Фактическая метка": labels.loc[list(selected)]},
        index=list(selected),
    )
