"""Загрузка фиксированного архива CIC-IDS2017 для новой среды Colab."""

import hashlib
import shutil
from http.client import HTTPException
from pathlib import Path
from time import sleep
from urllib.request import urlopen

# Фиксированная ревизия зеркала защищает источник от незаметной смены данных.
CIC2017_ZIP_URL = (
    "https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/"
    "811c007f08d693a8a8b4226c197c138391806ce6/csvs/MachineLearningCSV.zip"
)
CIC2017_ZIP_SHA256 = "c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928"

# Хеши исходных CSV из проверенного эксперимента. Имена приведены к нижнему регистру.
CIC2017_CSV_SHA256 = {
    "friday-workinghours-afternoon-ddos.pcap_iscx.csv": "6ff1580f5f81c0ae28a26f7631721018577f5f7c5e0feac28b795fcfe7b411ee",
    "friday-workinghours-afternoon-portscan.pcap_iscx.csv": "ca1824c51bfbb7b3c72290a11be04366ba8815878c6a1cc5c44cb1cee269e99b",
    "friday-workinghours-morning.pcap_iscx.csv": "53a41c24d570ea83b7ac55b2e94df94e7a8216aeb80a2af0246b6bc8bb543000",
    "monday-workinghours.pcap_iscx.csv": "852c4beb34eda186f32561fa79df7a0747e92e1a6535b01270820dd9ffe17f34",
    "thursday-workinghours-afternoon-infilteration.pcap_iscx.csv": "6bcda3857c2504676034e3ea57762d38393cc734cb377a726bd5cb153961b1b5",
    "thursday-workinghours-morning-webattacks.pcap_iscx.csv": "d67066211fb1689c78406f1506f4c44704ecb92088353d5c96d96d6474eb819d",
    "tuesday-workinghours.pcap_iscx.csv": "52b8692ae8c7d2ed04671fe2b98335693c0a92c7ab157d8c8b534d6523080851",
    "wednesday-workinghours.pcap_iscx.csv": "893c27dc968bf7a8adef1689f90be55ca4a4dc3088fb63d6ff247ac56856df2a",
}


def sha256_file(path: Path) -> str:
    """Возвращает SHA-256 содержимого файла path в виде шестнадцатеричной строки."""
    with path.open("rb") as stream:
        # Хешируем поток файла без загрузки всего содержимого в память.
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_cic2017_zip(destination: Path) -> None:
    """Скачивает архив в destination и проверяет SHA-256 перед использованием.
    Возвращает None при успехе; после трёх неудач выдаёт ошибку."""
    print("Скачиваю полный CIC-IDS2017 (224 МиБ) из публичного зеркала Hugging Face.", flush=True)
    # Повторяем получение архива не более трёх раз при временных сбоях.
    for attempt in range(3):
        try:
            with urlopen(CIC2017_ZIP_URL, timeout=30) as response, destination.open("wb") as output:
                # Передаём данные блоками по 1 МиБ, не удерживая ZIP целиком в памяти.
                shutil.copyfileobj(response, output, length=1024 * 1024)
            # Проверяем исходный архив перед распаковкой и использованием в эксперименте.
            if sha256_file(destination) != CIC2017_ZIP_SHA256:
                raise ValueError("SHA-256 загруженного ZIP CIC-IDS2017 не совпал с эталоном.")
            return
        except (OSError, HTTPException, ValueError) as error:
            if attempt == 2:
                raise RuntimeError(f"Не удалось получить проверенный архив CIC-IDS2017: {error}") from error
            # Между повторными попытками ждём одну, затем две секунды.
            sleep(2 ** attempt)
