"""Сборка переносимой (portable) версии: Python и зависимости внутри папки.

Запуск: make_portable.bat (или python build_portable.py).
Результат: dist\\Transcriber-Portable\\ и dist\\Transcriber-Portable-<версия>.zip.
Модели, llama.cpp, config.json и ключи в архив не попадают — программа
скачает модели при первом запуске.
"""
from __future__ import annotations

import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
STAGE_NAME = "Transcriber-Portable"
PY_DIR_NAME = "cpython-3.12.15-windows-x86_64-none"

# что не нужно переносить из Python (экономия ~2 ГБ: CUDA-библиотеки NVIDIA)
PY_IGNORE = shutil.ignore_patterns(
    "nvidia", "__pycache__", "*.pyc", "test", "idlelib", "turtledemo", "ensurepip",
    "*.pdb", "*.lib",
)


def version() -> str:
    text = (ROOT / "app" / "gui.py").read_text(encoding="utf-8")
    match = re.search(r'VERSION\s*=\s*"([^"]+)"', text)
    return match.group(1) if match else "dev"


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def build_stage() -> Path:
    stage = DIST / STAGE_NAME
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    shutil.copytree(ROOT / "app", stage / "app",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("transcribe.bat", "gui.bat", "unblock.bat", "README.md", "LICENSE",
                 "CHANGELOG.md", "config.example.json"):
        if (ROOT / name).exists():
            copy_file(ROOT / name, stage / name)

    # код onnx-asr (нужен для GigaAM v4 RNN-T)
    shutil.copytree(ROOT / "vendor" / "onnx_asr", stage / "vendor" / "onnx_asr",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for info in (ROOT / "vendor").glob("onnx_asr-*.dist-info"):
        shutil.copytree(info, stage / "vendor" / info.name)

    demo = ROOT / "samples" / "demo_dialogue_2_speakers.wav"
    if demo.exists():
        copy_file(demo, stage / "samples" / demo.name)

    # Python с установленными зависимостями; CUDA-библиотеки не нужны (CPU-работа)
    py_src = ROOT / ".python" / PY_DIR_NAME
    if not py_src.is_dir():
        raise SystemExit(f"Не найден портативный Python: {py_src}")
    py_dst = stage / ".python" / PY_DIR_NAME
    print("Копирую Python с зависимостями (без CUDA, это ~300 МБ)…")
    shutil.copytree(py_src, py_dst, ignore=PY_IGNORE)

    banner = DIST / "README-PORTABLE.txt"
    banner.write_text(
        "Transcriber-Portable\n"
        "====================\n\n"
        "Переносимая версия: Python и все зависимости уже внутри папки.\n"
        "Python в системе не нужен, ничего не устанавливается.\n\n"
        "Запуск: transcribe.bat (окно без аргументов) или gui.bat.\n"
        "Модели распознавания в архив не входят — при первом запуске\n"
        "программа предложит их скачать (~240 МБ).\n\n"
        "Если Windows пишет, что файл скачан из интернета — уберите метку:\n"
        "правый клик по папке -> Свойства -> Разблокировать, или запустите unblock.bat.\n",
        encoding="utf-8")
    copy_file(banner, stage / "README-PORTABLE.txt")
    return stage


def make_zip(stage: Path, ver: str) -> Path:
    zip_path = DIST / f"Transcriber-Portable-{ver}.zip"
    if zip_path.exists():
        zip_path.unlink()
    print("Упаковываю ZIP…")
    total = 0
    count = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                arc = path.relative_to(DIST).as_posix()
                zf.write(path, arc)
                total += path.stat().st_size
                count += 1
    print(f"файлов: {count}, исходный размер: {total / 1e6:.0f} МБ, "
          f"архив: {zip_path.stat().st_size / 1e6:.0f} МБ")
    return zip_path


def main() -> int:
    ver = version()
    stage = build_stage()
    zip_path = make_zip(stage, ver)
    print("Готово:", zip_path)
    print("Папка для запуска без упаковки:", stage)
    return 0


if __name__ == "__main__":
    sys.exit(main())
