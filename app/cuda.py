"""CUDA runtime discovery for CTranslate2 (nvidia-* pip wheels)."""
from __future__ import annotations

import os
import site
import sys

_HANDLES: list = []
# PATH до того, как сюда добавились каталоги CUDA: дочерним процессам (например,
# explorer.exe) отдаём именно его — с «библиотечным» PATH они падают при старте
ORIGINAL_PATH = os.environ.get("PATH", "")


def clean_env() -> dict:
    """Окружение без добавленных нами каталогов DLL — для запуска проводника."""
    env = dict(os.environ)
    if ORIGINAL_PATH:
        env["PATH"] = ORIGINAL_PATH
    return env


def _candidate_site_dirs() -> list[str]:
    dirs: list[str] = []
    for attr in ("getsitepackages", "getusersitepackages"):
        try:
            dirs.extend(getattr(site, attr)())
        except Exception:
            pass
    dirs.append(os.path.join(sys.prefix, "Lib", "site-packages"))
    dirs.append(os.path.join(sys.prefix, "lib", "site-packages"))
    seen: set[str] = set()
    out = []
    for d in dirs:
        if d and d not in seen and os.path.isdir(d):
            seen.add(d)
            out.append(d)
    return out


def setup_cuda_dlls() -> list[str]:
    """Make cuBLAS/cuDNN DLLs from ``nvidia-*`` wheels visible; return dirs used."""
    used: list[str] = []
    for sp in _candidate_site_dirs():
        nvidia = os.path.join(sp, "nvidia")
        if not os.path.isdir(nvidia):
            continue
        for pkg in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
            for sub in ("bin", "lib", os.path.join("lib", "x64")):
                p = os.path.join(nvidia, pkg, *sub.split(os.sep))
                if not os.path.isdir(p) or p in used:
                    continue
                try:
                    _HANDLES.append(os.add_dll_directory(p))
                    used.append(p)
                except Exception:
                    pass
                os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")
    # CTranslate2 >= 4 also finds the wheels by itself; this is a safe belt-and-braces.
    try:
        import ctranslate2  # noqa: F401
    except Exception:
        pass
    return used


def cuda_available() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def cuda_info() -> dict:
    info = {"available": False, "devices": 0, "compute_types": []}
    try:
        import ctranslate2
        info["devices"] = ctranslate2.get_cuda_device_count()
        info["available"] = info["devices"] > 0
        info["compute_types"] = sorted(ctranslate2.get_supported_compute_types("cuda"))
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    info["gpu"] = gpu_name()
    return info


def gpu_name() -> str | None:
    """Query the adapter name/VRAM through nvidia-smi (WMI is unavailable in the sandbox)."""
    import subprocess
    import tempfile
    try:
        fd, tmp = tempfile.mkstemp(suffix=".txt")
        os.close(fd)
        try:
            with open(tmp, "w", encoding="utf-8") as out:
                subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                    stdout=out, stderr=subprocess.DEVNULL, timeout=15,
                )
            text = open(tmp, "r", encoding="utf-8", errors="replace").read().strip()
            return text or None
        finally:
            try:
                os.unlink(tmp)
            except Exception:
                pass
    except Exception:
        return None
