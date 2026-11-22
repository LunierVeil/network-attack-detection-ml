"""Prepare the kernel and local CIC-IDS2017 data for the practice notebook."""

import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from .project_io import read_yaml_mapping


def ensure_requirements(requirements: Path) -> bool:
    """Install the pinned requirements only when the active interpreter needs them."""
    specs = [line.split("#", 1)[0].strip() for line in requirements.read_text().splitlines()]
    pins = [spec.partition("==") for spec in specs if spec]

    def installed(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    needs_install = any(not operator or installed(name) != pin for name, operator, pin in pins)
    if needs_install:
        if find_spec("pip") is None:
            subprocess.run([sys.executable, "-m", "ensurepip"], check=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "--disable-pip-version-check", "install", "-r", str(requirements)],
            check=True,
        )

    # A new wheel on disk doesn't replace modules already loaded by this kernel.
    import_names = {"scikit-learn": "sklearn", "PyYAML": "yaml"}
    stale = [
        name
        for name, operator, pin in pins
        if operator and getattr(sys.modules.get(import_names.get(name, name)), "__version__", pin) != pin
    ]
    if stale:
        raise RuntimeError("Перезапустите ядро после обновления " + ", ".join(stale) + ".")
    return needs_install


def prepare_cic2017(root):
    """Use complete local CSVs or unpack missing files from a nearby ZIP."""
    with (root / "config.yaml").open(encoding="utf-8") as stream:
        config = read_yaml_mapping(stream)
    directory = root / config["paths"]["raw_data"]["cic_ids_2017_pcap"]
    expected = {name.casefold() for name in config["files"]["cic_ids_2017"]}
    present = {path.name.casefold() for path in directory.glob("*.csv") if path.is_file() and path.stat().st_size}
    missing = expected - present
    if not missing:
        return "локальные CSV"

    archive_name = "MachineLearningCSV.zip"
    archive = next(
        (folder / archive_name for folder in (directory, directory.parent, root, root / "notebooks")
         if (folder / archive_name).is_file()),
        None,
    )
    if archive is None:
        raise FileNotFoundError(f"Положите архив в {directory / archive_name}.")

    try:
        with ZipFile(archive) as source:
            members = {}
            for item in source.infolist():
                filename = Path(item.filename.replace("\\", "/")).name
                key = filename.casefold()
                if key in missing and not item.is_dir() and item.file_size:
                    members[key] = (item, Path(filename).with_suffix(".csv").name)
            if missing - members.keys():
                raise ValueError(f"В архиве {archive} нет полного комплекта CSV CIC‑IDS2017.")

            # Validate every selected stream before publishing any file to the data folder.
            directory.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=directory) as staging:
                for item, filename in members.values():
                    with source.open(item) as content, (Path(staging) / filename).open("wb") as output:
                        shutil.copyfileobj(content, output)
                for _, filename in members.values():
                    (Path(staging) / filename).replace(directory / filename)
    except BadZipFile:
        raise ValueError(f"Замените повреждённый архив {archive}.") from None

    return f"распакован {archive}"
