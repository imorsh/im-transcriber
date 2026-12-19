"""Path layout and default settings for the local transcriber."""
from __future__ import annotations

import json
import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
# TRANSCRIBER_ROOT lets tests / moved installs point at another data directory
ROOT = Path(os.environ.get("TRANSCRIBER_ROOT") or APP_DIR.parent).resolve()

MODELS_DIR = ROOT / "models"
WHISPER_DIR = MODELS_DIR / "whisper"
DIAR_DIR = MODELS_DIR / "diarization"
GIGAAM_DIR = MODELS_DIR / "gigaam"
VENDOR_DIR = ROOT / "vendor"
DEFAULT_IN = ROOT / "in"
DEFAULT_OUT = ROOT / "out"
LOGS_DIR = ROOT / "logs"
CONFIG_PATH = ROOT / "config.json"

AUDIO_EXTS = {
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".wma", ".aiff", ".aif", ".amr",
    # видео тоже можно: звуковая дорожка извлекается автоматически
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".ts",
}

# --------------------------------------------------------------------- GigaAM
# Каждый вариант — отдельная модель со своим набором файлов. Порядок в GIGAAM_ORDER
# задаёт приоритет: первый найденный становится вариантом по умолчанию.
GIGAAM_VARIANTS: dict[str, dict] = {
    "v4-rnnt": {
        "dir": "gigaam_v4_rnnt",
        "label": "GigaAM v4 e2e RNN-T · ru+en",
        "backend": "onnx_asr",
        "model_name": "gigaam-v4-e2e-rnnt",
        "files": (
            "v4_rnnt_encoder.int8.onnx",
            "v4_rnnt_e2e_decoder.int8.onnx",
            "v4_rnnt_e2e_joint.int8.onnx",
            "v4_rnnt_e2e_vocab.txt",
        ),
    },
    "v4-ctc": {
        "dir": "gigaam_v4",
        "label": "GigaAM v4 e2e CTC · ru+en",
        "backend": "sherpa",
        "files": ("model.int8.onnx", "tokens.txt"),
    },
    "v3-rnnt": {
        "dir": "gigaam",
        "label": "GigaAM v3 e2e RNN-T · ru",
        "backend": "onnx_asr",
        "model_name": "gigaam-v3-e2e-rnnt",
        "files": (
            "v3_e2e_rnnt_encoder.int8.onnx",
            "v3_e2e_rnnt_decoder.int8.onnx",
            "v3_e2e_rnnt_joint.int8.onnx",
            "v3_e2e_rnnt_vocab.txt",
        ),
    },
    "v3-ctc": {
        "dir": "gigaam",
        "label": "GigaAM v3 e2e CTC · ru",
        "backend": "onnx_asr",
        "model_name": "gigaam-v3-e2e-ctc",
        "files": ("v3_e2e_ctc.int8.onnx", "v3_e2e_ctc_vocab.txt"),
    },
    # Не GigaAM: альтернативная русская модель от NVIDIA, тот же движок onnx-asr.
    "nemo-ru-ctc": {
        "dir": "nemo_ru",
        "label": "NVIDIA FastConformer-ru CTC",
        "backend": "onnx_asr",
        "model_name": "nemo-fastconformer-ru-ctc",
        "files": ("model.int8.onnx", "vocab.txt"),
    },
}
GIGAAM_ORDER = ("v4-rnnt", "v4-ctc", "v3-rnnt", "v3-ctc")
# варианты, которые не показываются в списке GigaAM, но доступны как отдельный движок
EXTRA_VARIANTS = ("nemo-ru-ctc",)
DEFAULT_GIGAAM_VARIANT = "v4-ctc"

DEFAULT_CONFIG: dict = {
    "engine": "whisper",
    "gigaam_model": "",  # пусто = вариант по умолчанию из GIGAAM_ORDER
    "model": "large-v3-turbo",
    "language": "ru",
    "device": "auto",
    "compute_type": "auto",
    "beam_size": 5,
    "vad": True,
    "diarize": True,
    "speakers": 0,
    "max_speakers": 12,
    "min_speakers": 1,
    "formats": ["txt", "srt", "docx"],
    "speakers_in_subtitles": True,
    "timestamps": True,     # таймкоды в TXT и DOCX; в SRT/VTT они нужны всегда
    "speaker_names": "",
    "initial_prompt": "",
    "output_dir": "out",
    "last_dir": "",        # папка, из которой последний раз добавляли файлы
    "recursive": True,
    "num_threads": 4,
    "summary": False,
    "check_model_updates": True,   # проверять обновления моделей в фоне при запуске
    "wizard_done": False,          # мастер первого запуска уже показан
    "cloud_api_key": "",           # ключ API DeepSeek для облачного распознавания
    "cloud_base_url": "https://api.deepseek.com",
    "summary_model": "models/llm/qwen2.5-3b-instruct-q4_k_m.gguf",
    "summary_threads": 6,
    "summary_ctx": 8192,
    "summary_tokens": 900,
    "llama_server": "vendor/llama/llama-server.exe",
    "llm_gpu_layers": 0,   # >0 — сборка llama.cpp с Vulkan/CUDA и слои на GPU
}


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    migrated = False
    try:
        # utf-8-sig: tolerates a BOM that Notepad/PowerShell may add
        with open(CONFIG_PATH, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, dict):
            cfg.update(data)
    except Exception:
        pass
    # Миграция: открытый ключ API из config.json -> зашифрованный файл (.secrets)
    if str(cfg.get("cloud_api_key") or "").strip():
        try:
            from . import secure_key
            secure_key.save(cfg["cloud_api_key"])
            cfg["cloud_api_key"] = ""
            migrated = True
        except Exception:
            pass
    if migrated:
        save_config(cfg)
    return cfg


def save_config(cfg: dict) -> None:
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def resolve_output_dir(value: str | None) -> Path:
    if not value:
        return DEFAULT_OUT
    p = Path(value)
    if not p.is_absolute():
        p = ROOT / p
    return p


def ensure_dirs() -> None:
    for d in (DEFAULT_IN, DEFAULT_OUT, LOGS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def gigaam_dir(variant: str) -> Path:
    """Folder that holds the files of a GigaAM variant."""
    spec = GIGAAM_VARIANTS[variant]
    return MODELS_DIR / spec["dir"]


def available_gigaam_models() -> dict[str, Path]:
    """Installed local ASR variants: variant id -> folder with model files."""
    found: dict[str, Path] = {}
    for variant in (*GIGAAM_ORDER, *EXTRA_VARIANTS):
        spec = GIGAAM_VARIANTS[variant]
        folder = MODELS_DIR / spec["dir"]
        if folder.is_dir() and all((folder / f).exists() for f in spec["files"]):
            found[variant] = folder
    return found


def gigaam_backend_ok(variant: str) -> bool:
    """Whether the runtime needed by this variant is present."""
    backend = GIGAAM_VARIANTS.get(variant, {}).get("backend")
    if backend == "sherpa":
        try:
            import sherpa_onnx  # noqa: F401
            return True
        except Exception:
            return False
    return (VENDOR_DIR / "onnx_asr").is_dir()


def default_gigaam_variant() -> str | None:
    """Preferred installed variant (v4 first, then v3)."""
    installed = available_gigaam_models()
    for variant in GIGAAM_ORDER:
        if variant in installed:
            return variant
    return None


def resolve_gigaam_variant(name: str | None = None) -> str | None:
    """Variant id from config/CLI; empty/unknown -> default installed one."""
    wanted = (name or "").strip().lower()
    if wanted in GIGAAM_VARIANTS and wanted in available_gigaam_models():
        return wanted
    return default_gigaam_variant()


def available_gigaam_model() -> str | None:
    """Path to the folder of the default GigaAM variant (legacy helper)."""
    variant = default_gigaam_variant()
    return str(gigaam_dir(variant)) if variant else None


def gigaam_ready(variant: str | None = None) -> bool:
    """Whether a GigaAM variant (or any variant) can be used right now."""
    if variant:
        return variant in available_gigaam_models() and gigaam_backend_ok(variant)
    current = default_gigaam_variant()
    return bool(current) and gigaam_backend_ok(current)


def gigaam_variant_label(variant: str) -> str:
    return GIGAAM_VARIANTS.get(variant, {}).get("label", variant)


def available_whisper_models() -> dict[str, str]:
    """Installed local CT2 models: name -> path (skips still-downloading ones)."""
    found: dict[str, str] = {}
    if WHISPER_DIR.is_dir():
        for p in sorted(WHISPER_DIR.iterdir()):
            if not p.is_dir():
                continue
            model_bin = p / "model.bin"
            if not model_bin.exists():
                continue
            expected = p / ".expected_size"
            complete = p / ".download_complete"
            if expected.exists() and not complete.exists():
                try:
                    if model_bin.stat().st_size != int(expected.read_text(encoding="utf-8").strip()):
                        continue  # недокачана
                except Exception:
                    continue
            found[p.name] = str(p)
    return found


def available_diar_models() -> tuple[str | None, str | None]:
    """Return (segmentation model path, embedding model path)."""
    seg = None
    for cand in (
        DIAR_DIR / "segmentation" / "model.int8.onnx",
        DIAR_DIR / "segmentation" / "model.onnx",
        DIAR_DIR / "sherpa-onnx-pyannote-segmentation-3-0" / "model.int8.onnx",
        DIAR_DIR / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx",
    ):
        if cand.exists():
            seg = str(cand)
            break
    if seg is None and DIAR_DIR.is_dir():
        for p in sorted(DIAR_DIR.rglob("model*.onnx")):
            if "segmentation" in str(p).lower() or "pyannote" in str(p).lower():
                seg = str(p)
                break
    emb = None
    if DIAR_DIR.is_dir():
        for p in sorted(DIAR_DIR.glob("*.onnx")):
            if "segmentation" not in p.name.lower():
                emb = str(p)
                break
    return seg, emb


def human_size(num: float) -> str:
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if abs(num) < 1024.0:
            return f"{num:3.0f} {unit}"
        num /= 1024.0
    return f"{num:.0f} ТБ"
