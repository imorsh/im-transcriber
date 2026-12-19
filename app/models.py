"""Каталог моделей: какие скачаны, скачивание с Hugging Face, проверка обновлений.

Все файлы моделей лежат в ``models/<dir>``. В репозиторий они не попадают
(см. .gitignore) — программа скачивает их по требованию.
"""
from __future__ import annotations

import json
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from . import model_downloader, paths

HF = "https://huggingface.co"
MANIFEST = ".hf_manifest.json"     # какой commit репозитория лежит в папке

# id -> описание.  files: [(имя файла на диске, путь в репозитории/URL)]
CATALOG: dict[str, dict] = {
    "v4-rnnt": {
        "label": "GigaAM v4 e2e RNN-T · ru+en (рекомендуется)",
        "kind": "asr",
        "dir": "gigaam_v4_rnnt",
        "repo": "istupakov/gigaam-v4-onnx",
        "files": [
            ("v4_rnnt_encoder.int8.onnx", "v4_rnnt_encoder.int8.onnx"),
            ("v4_rnnt_e2e_decoder.int8.onnx", "v4_rnnt_e2e_decoder.int8.onnx"),
            ("v4_rnnt_e2e_joint.int8.onnx", "v4_rnnt_e2e_joint.int8.onnx"),
            ("v4_rnnt_e2e_vocab.txt", "v4_rnnt_e2e_vocab.txt"),
        ],
        "size_mb": 238,
    },
    "v4-ctc": {
        "label": "GigaAM v4 e2e CTC · ru+en (быстрее)",
        "kind": "asr",
        "dir": "gigaam_v4",
        "repo": "ai-babai/gigaam-v4-onnx",
        "revision": "d39e2a200f596315acef7003d246b65a73e9a327",
        "files": [
            ("model.int8.onnx", "ctc-e2e/model.int8.onnx"),
            ("tokens.txt", "ctc-e2e/tokens.txt"),
        ],
        "size_mb": 231,
    },
    "v3-ctc": {
        "label": "GigaAM v3 e2e CTC · ru (запасной)",
        "kind": "asr",
        "dir": "gigaam",
        "repo": "istupakov/gigaam-v3-onnx",
        "files": [
            ("v3_e2e_ctc.int8.onnx", "v3_e2e_ctc.int8.onnx"),
            ("v3_e2e_ctc_vocab.txt", "v3_e2e_ctc_vocab.txt"),
        ],
        "size_mb": 214,
    },
    "nemo-ru-ctc": {
        "label": "NVIDIA FastConformer-ru CTC (быстрый, черновой)",
        "kind": "asr",
        "dir": "nemo_ru",
        "repo": "istupakov/stt_ru_fastconformer_hybrid_large_pc_onnx",
        "files": [
            ("model.int8.onnx", "model.int8.onnx"),
            ("vocab.txt", "vocab.txt"),
            ("config.json", "config.json"),
        ],
        "size_mb": 125,
    },
    "whisper-large-v3-turbo": {
        "label": "Whisper large-v3-turbo · любые языки",
        "kind": "asr",
        "dir": "",
        "repo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "whisper_name": "large-v3-turbo",
        "files": [
            ("model.bin", "model.bin"),
            ("config.json", "config.json"),
            ("tokenizer.json", "tokenizer.json"),
            ("vocabulary.json", "vocabulary.json"),
        ],
        "size_mb": 1620,
    },
    "whisper-large-v3": {
        "label": "Whisper large-v3 · любые языки, максимум",
        "kind": "asr",
        "dir": "",
        "repo": "Systran/faster-whisper-large-v3",
        "whisper_name": "large-v3",
        "files": [
            ("model.bin", "model.bin"),
            ("config.json", "config.json"),
            ("tokenizer.json", "tokenizer.json"),
            ("vocabulary.json", "vocabulary.json"),
        ],
        "size_mb": 3090,
    },
    "llm-summary": {
        "label": "Qwen2.5-3B-Instruct Q4 · резюме встреч",
        "kind": "llm",
        "dir": "llm",
        "repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "files": [
            ("qwen2.5-3b-instruct-q4_k_m.gguf", "qwen2.5-3b-instruct-q4_k_m.gguf"),
        ],
        "size_mb": 2007,
    },
    "diar-embed": {
        "label": "3D-Speaker CAM++ · голоса для спикеров",
        "kind": "diar",
        "dir": "diarization",
        "repo": "",
        "urls": {
            "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx":
                "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
                "speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
        },
        "files": [
            ("3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
             "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"),
        ],
        "size_mb": 27,
    },
    "diar-seg": {
        "label": "pyannote segmentation 3.0 · разметка речи для спикеров",
        "kind": "diar",
        "dir": "diarization",
        "repo": "",
        "urls": {
            "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2":
                "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
                "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        },
        "files": [
            ("sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
             "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"),
        ],
        "archive": {"type": "tar", "extract": "models/diarization"},
        "check": [
            "models/diarization/segmentation/model.int8.onnx",
            "models/diarization/sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx",
        ],
        "size_mb": 7,
    },
    "llama-server": {
        "label": "llama-server (CPU) · движок для резюме",
        "kind": "llm",
        "dir": "",
        "repo": "",
        "urls": {
            "llama-cpu.zip":
                "https://github.com/ggml-org/llama.cpp/releases/download/"
                "b13525/llama-b13525-bin-win-cpu-x64.zip",
        },
        "files": [("llama-cpu.zip", "llama-cpu.zip")],
        "archive": {"type": "zip", "extract": "vendor/llama"},
        "check": ["vendor/llama/llama-server.exe"],
        "size_mb": 28,
    },
}


def model_dir(model_id: str) -> Path:
    spec = CATALOG[model_id]
    if spec.get("whisper_name"):
        return paths.WHISPER_DIR / spec["whisper_name"]
    return paths.MODELS_DIR / spec["dir"]


def is_installed(model_id: str) -> bool:
    spec = CATALOG.get(model_id)
    if not spec:
        return False
    try:
        if spec.get("check"):
            return any((paths.ROOT / rel).exists() for rel in spec["check"])
        folder = model_dir(model_id)
        return all((folder / local).exists() for local, _ in spec["files"])
    except Exception:  # noqa: BLE001
        return False


def installed_ids() -> list[str]:
    return [mid for mid in CATALOG if is_installed(mid)]


def missing_ids(groups: tuple[str, ...] = ("asr",)) -> list[str]:
    return [mid for mid, spec in CATALOG.items()
            if spec["kind"] in groups and not is_installed(mid)]


def file_url(model_id: str, repo_path: str) -> str:
    spec = CATALOG[model_id]
    if spec.get("urls"):
        return spec["urls"][repo_path]
    rev = spec.get("revision") or "main"
    return f"{HF}/{spec['repo']}/resolve/{rev}/{repo_path}"


def download(model_id: str, on_progress: Callable[[str, int, int], None] | None = None,
             on_status: Callable[[str], None] | None = None) -> Path:
    """Скачивает все файлы модели. Уже скачанные не перекачивает."""
    spec = CATALOG[model_id]
    if spec.get("archive"):
        return _download_archive(model_id, on_progress, on_status)
    folder = model_dir(model_id)
    folder.mkdir(parents=True, exist_ok=True)
    status = on_status or (lambda _m: None)
    for local, repo_path in spec["files"]:
        dest = folder / local
        if dest.exists() and dest.stat().st_size > 0:
            status(f"{local}: уже есть")
            continue
        url = file_url(model_id, repo_path)
        status(f"Скачиваю {local}…")

        def cb(done: int, total: int, name: str = local) -> None:
            if on_progress:
                try:
                    on_progress(name, done, total)
                except Exception:  # noqa: BLE001
                    pass

        model_downloader.download_file(url, dest, on_progress=cb)
        if not dest.exists() or dest.stat().st_size == 0:
            raise RuntimeError(f"файл не скачался: {local}")

    _write_manifest(model_id)
    status(f"{spec['label']}: готово")
    return folder


def _extract_archive(archive: Path, kind: str, target: Path) -> None:
    """Распаковка zip/tar в target с защитой от выхода за пределы каталога."""
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    if kind == "zip":
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                dest = (target / member).resolve()
                if dest == root or root in dest.parents:
                    zf.extract(member, target)
        return
    with tarfile.open(archive, "r:*") as tf:
        try:
            tf.extractall(target, filter="data")
        except TypeError:      # старые версии Python
            tf.extractall(target)


def _download_archive(model_id: str, on_progress, on_status) -> Path:
    """Скачивает архив и распаковывает его (сегментация спикеров, llama-server)."""
    spec = CATALOG[model_id]
    status = on_status or (lambda _m: None)
    local, repo_path = spec["files"][0]
    cache = paths.ROOT / ".cache_downloads"
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / local
    status(f"Скачиваю {local}…")

    def cb(done: int, total: int) -> None:
        if on_progress:
            try:
                on_progress(local, done, total)
            except Exception:  # noqa: BLE001
                pass

    model_downloader.download_file(file_url(model_id, repo_path), archive, on_progress=cb)
    if not archive.exists() or archive.stat().st_size == 0:
        raise RuntimeError(f"файл не скачался: {local}")
    target = paths.ROOT / spec["archive"]["extract"]
    status("Распаковываю…")
    _extract_archive(archive, spec["archive"].get("type", "zip"), target)
    try:
        archive.unlink()
    except OSError:
        pass
    if spec.get("check") and not is_installed(model_id):
        raise RuntimeError(f"после распаковки не найден {spec['check'][0]}")
    status(f"{spec['label']}: готово")
    return target


def _write_manifest(model_id: str) -> None:
    spec = CATALOG[model_id]
    if not spec.get("repo"):
        return
    folder = model_dir(model_id)
    sha, modified = _remote_sha(spec["repo"])
    if sha:
        try:
            (folder / MANIFEST).write_text(
                json.dumps({"repo": spec["repo"], "sha": sha, "modified": modified,
                            "checked": int(time.time())}, ensure_ascii=False),
                encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


def _remote_sha(repo: str) -> tuple[str | None, str | None]:
    """Текущий commit репозитория на Hugging Face (None при ошибке сети)."""
    url = f"{HF}/api/models/{repo}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "local-transcriber/1.0"})
        with urllib.request.urlopen(req, timeout=25) as r:
            data = json.load(r)
        return data.get("sha"), data.get("lastModified")
    except Exception:  # noqa: BLE001
        return None, None


def check_updates(on_status: Callable[[str], None] | None = None) -> list[dict]:
    """Проверяет, не обновились ли репозитории скачанных моделей.

    Возвращает список {"id", "label", "old", "new"}. При первом запуске для модели
    без манифеста просто запоминает текущий commit — ложных «обновлений» нет.
    Скачанное при этом не трогается: обновление только предлагается.
    """
    status = on_status or (lambda _m: None)
    updates: list[dict] = []
    for model_id, spec in CATALOG.items():
        if not spec.get("repo") or not is_installed(model_id):
            continue
        sha, _modified = _remote_sha(spec["repo"])
        if not sha:
            status(f"обновления: {spec['label']} — сервер не ответил")
            continue
        folder = model_dir(model_id)
        manifest = folder / MANIFEST
        old = None
        try:
            if manifest.exists():
                old = json.loads(manifest.read_text(encoding="utf-8")).get("sha")
        except Exception:  # noqa: BLE001
            old = None
        if old is None:
            # первый запуск — запоминаем текущую версию
            try:
                manifest.write_text(json.dumps(
                    {"repo": spec["repo"], "sha": sha, "checked": int(time.time())},
                    ensure_ascii=False), encoding="utf-8")
            except Exception:  # noqa: BLE001
                pass
            continue
        if old != sha:
            updates.append({"id": model_id, "label": spec["label"], "old": old, "new": sha})
            status(f"есть обновление модели: {spec['label']}")
    return updates
