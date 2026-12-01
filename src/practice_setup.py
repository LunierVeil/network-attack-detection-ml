"""Подготовка текущего ядра и локальных данных CIC-IDS2017."""

import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from .practice_colab import CIC2017_CSV_SHA256, download_cic2017_zip, sha256_file
from .project_io import read_yaml_mapping


def setup_notebook(root: Path, *, colab: bool) -> Path:
    """Готовит зависимости и CSV для root; colab включает загрузку и проверку SHA-256.
    Возвращает абсолютный корень проекта; ошибки подготовки оформляет как подсказки IPython."""
    from IPython.core.error import UsageError

    # Нормализуем корень перед поиском конфигурации и требований.
    root = root.resolve()
    requirements = root / "requirements-practice.txt"
    if not requirements.is_file() or not (root / "config.yaml").is_file():
        raise UsageError(f"В {root} не найдены настройки практики. Проверьте PROJECT_ROOT.")
    try:
        # Устанавливаем зависимости текущего Python только при несовпадении версий.
        installed = ensure_requirements(requirements, colab=colab)
        # В Colab включаем автоматическое получение и строгую проверку исходных CSV.
        data_source = prepare_cic2017(root, download=colab)
    except subprocess.CalledProcessError:
        raise UsageError("Не удалось установить зависимости. Проверьте вывод pip и доступ к PyPI.") from None
    except (OSError, RuntimeError, ValueError) as error:
        raise UsageError(str(error)) from None
    status = "установлены" if installed else "уже готовы"
    print(f"Зависимости {status}. Данные — {data_source}.")
    # Сообщение о целостности относится к режиму со строгой проверкой CSV.
    if colab:
        print("Проверка полноты и целостности CSV CIC-IDS2017 пройдена.")
    return root


def show_runtime(mode: str, seed: int, threads: int, iterations: int, depth: int) -> None:
    """Показывает режим, seed, потоки, раунды, глубину и версии пакетов.
    Включает встроенный вывод графиков в IPython; возвращает None."""
    from IPython import get_ipython

    # Настраиваем вывод графиков только при наличии оболочки IPython.
    shell = get_ipython()
    if shell is not None:
        shell.run_line_magic("matplotlib", "inline")
    print(f"Python {sys.version.split()[0]} | режим {mode} | seed={seed} | потоков CPU={threads}")
    print(f"Итераций на модель: {iterations} | глубина: {depth}")
    for package in ("numpy", "pandas", "scikit-learn", "xgboost", "catboost", "matplotlib", "PyYAML", "ipykernel"):
        print(f"{package}: {version(package)}")


def ensure_requirements(requirements: Path, *, colab: bool = False) -> bool:
    """Проверяет требования requirements в текущем Python; colab сохраняет пакеты ядра.
    Возвращает True, если запускалась установка, иначе False."""
    # Убираем комментарии и пустые строки из файла требований.
    specs = [line.split("#", 1)[0].strip() for line in requirements.read_text().splitlines()]
    # Разделяем имя пакета и закреплённую версию для проверки текущей среды.
    pins = [spec.partition("==") for spec in specs if spec]

    def installed(name):
        """Возвращает версию установленного пакета name или None, если пакет не найден."""
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    runtime_versions = {}
    # Сообщение о целостности относится к режиму со строгой проверкой CSV.
    if colab:
        from packaging.version import Version

        # Эти пакеты уже загружены ядром Colab до выполнения первой ячейки.
        runtime_versions = {
            name: current
            for name in ("numpy", "matplotlib", "ipykernel")
            if (current := installed(name)) is not None
        }
        # Разделяем имя пакета и закреплённую версию для проверки текущей среды.
        pins = [
            (name, operator, pin)
            for name, operator, pin in pins
            if name not in runtime_versions and name not in {"jupyterlab", "nbconvert"}
        ]
        # pandas 3.1 ожидает Bottleneck 1.5+. Обновляем только имеющуюся копию Colab.
        bottleneck = installed("bottleneck")
        if bottleneck is not None and Version(bottleneck) < Version("1.5.0"):
            pins.append(("bottleneck", "==", "1.5.0"))

    # Не вызываем pip повторно, если все нужные версии уже установлены.
    needs_install = any(not operator or installed(name) != pin for name, operator, pin in pins)
    if needs_install:
        if find_spec("pip") is None:
            subprocess.run([sys.executable, "-m", "ensurepip"], check=True)
        command = [sys.executable, "-m", "pip", "--disable-pip-version-check", "install"]
        # Сообщение о целостности относится к режиму со строгой проверкой CSV.
        if colab:
            # Ограничения версий защищают пакеты ядра и при установке зависимостей других пакетов.
            with TemporaryDirectory() as staging:
                constraints = Path(staging) / "colab-constraints.txt"
                # Закрепляем уже загруженные пакеты ядра при установке остальных зависимостей.
                constraints.write_text("".join(f"{name}=={pin}\n" for name, pin in runtime_versions.items()))
                subprocess.run(
                    [*command, "-c", str(constraints), *(name + op + pin for name, op, pin in pins)],
                    check=True,
                )
        else:
            subprocess.run([*command, "-r", str(requirements)], check=True)

    # Установка на диск не обновляет модули, уже загруженные в память текущего ядра.
    import_names = {"scikit-learn": "sklearn", "PyYAML": "yaml"}
    # Ищем модули в памяти, чья версия не соответствует установленным требованиям.
    stale = [
        name
        for name, operator, pin in pins
        if operator and getattr(sys.modules.get(import_names.get(name, name)), "__version__", pin) != pin
    ]
    if stale:
        raise RuntimeError("Перезапустите ядро после обновления " + ", ".join(stale) + ".")
    return needs_install


def prepare_cic2017(root: Path, *, download: bool = False) -> str:
    """Готовит CSV по настройкам root; download включает загрузку и проверку SHA-256.
    Возвращает описание источника; при неполном или повреждённом наборе выдаёт ошибку."""
    with (root / "config.yaml").open(encoding="utf-8") as stream:
        config = read_yaml_mapping(stream)
    directory = root / config["paths"]["raw_data"]["cic_ids_2017_pcap"]
    # Список обязательных CSV берём из config.yaml без учёта регистра имён.
    expected = {name.casefold() for name in config["files"]["cic_ids_2017"]}
    # В сетевом режиме набор файлов должен совпасть с проверенным эталоном.
    if download and expected != CIC2017_CSV_SHA256.keys():
        raise ValueError("Список CSV в config.yaml не совпадает с эталоном CIC-IDS2017.")
    # Локально проверяем наличие непустых файлов; в сетевом режиме также сверяем SHA-256.
    present = {
        path.name.casefold()
        for path in directory.glob("*.csv")
        if path.name.casefold() in expected
        and path.is_file()
        and path.stat().st_size
        and (not download or sha256_file(path) == CIC2017_CSV_SHA256[path.name.casefold()])
    }
    # Готовые проверенные CSV используем повторно, загружая только при нехватке файлов.
    missing = expected - present
    if not missing:
        return "локальные CSV"

    archive_name = "MachineLearningCSV.zip"
    if download:
        directory.mkdir(parents=True, exist_ok=True)
        # Загружаем архив во временную папку; после распаковки она будет удалена.
        with TemporaryDirectory(dir=directory) as temporary:
            archive = Path(temporary) / archive_name
            download_cic2017_zip(archive)
            _extract_cic2017(archive, directory, missing, verify=True)
        return "публичное зеркало Hugging Face (ZIP и CSV проверены по SHA-256)"

    # Без сети ищем готовый ZIP в стандартных локальных папках проекта.
    archive = next(
        (folder / archive_name for folder in (directory, directory.parent, root, root / "notebooks")
         if (folder / archive_name).is_file()),
        None,
    )
    if archive is None:
        raise FileNotFoundError(f"Положите архив в {directory / archive_name}.")

    _extract_cic2017(archive, directory, missing)
    return f"распакован {archive}"


def _extract_cic2017(archive: Path, directory: Path, missing: set[str], *, verify: bool = False) -> None:
    """Извлекает недостающие CSV missing из archive в directory; verify включает SHA-256.
    Сначала проверяет файлы во временной папке, затем размещает их; возвращает None."""
    try:
        with ZipFile(archive) as source:
            members = {}
            for item in source.infolist():
                # Берём только имя файла, исключая пути внутри ZIP и выход за папку данных.
                filename = Path(item.filename.replace("\\", "/")).name
                key = filename.casefold()
                if key in missing and not item.is_dir() and item.file_size:
                    members[key] = (item, Path(filename).with_suffix(".csv").name)
            # Требуем полный комплект недостающих CSV до начала распаковки.
            if missing - members.keys():
                raise ValueError(f"В архиве {archive} нет полного комплекта CSV CIC‑IDS2017.")

            # Полностью читаем выбранные файлы и проверяем их до переноса в папку данных.
            directory.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=directory) as staging:
                for key, (item, filename) in members.items():
                    staged_file = Path(staging) / filename
                    with source.open(item) as content, staged_file.open("wb") as output:
                        # Чтение потока до конца также проверяет CRC файла средствами zipfile.
                        shutil.copyfileobj(content, output)
                    # При строгой проверке сравниваем содержимое каждого CSV с эталоном.
                    if verify and sha256_file(staged_file) != CIC2017_CSV_SHA256[key]:
                        raise ValueError(f"SHA-256 файла {filename} не совпал с эталоном.")
                for _, filename in members.values():
                    # Переносим проверенные файлы из временной папки в окончательное расположение.
                    (Path(staging) / filename).replace(directory / filename)
    except BadZipFile:
        raise ValueError(f"Замените повреждённый архив {archive}.") from None
