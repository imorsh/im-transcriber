"""Безопасное локальное хранение ключа API DeepSeek.

Ключ шифруется средствами Windows (DPAPI, CryptProtectData) для текущего
пользователя и этого компьютера и лежит в ``.secrets\\deepseek.key``
(в git не попадает). В ``config.json`` ключ не хранится; старый открытый
ключ из config.json при запуске переносится в зашифрованный файл и удаляется.
"""
from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
from pathlib import Path

from . import paths

ENTROPY = b"local-transcriber/deepseek/v1"
CRYPTPROTECT_UI_FORBIDDEN = 0x1


class _Blob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD),
                ("pbData", ctypes.POINTER(ctypes.c_char))]


def _blob(data: bytes) -> tuple[_Blob, ctypes.Array]:
    buf = ctypes.create_string_buffer(data, len(data))
    return _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf


def _api():
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_Blob), wintypes.LPCWSTR, ctypes.POINTER(_Blob),
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_Blob)]
    crypt32.CryptProtectData.restype = wintypes.BOOL
    crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_Blob), ctypes.POINTER(wintypes.LPWSTR), ctypes.POINTER(_Blob),
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_Blob)]
    crypt32.CryptUnprotectData.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    return crypt32, kernel32


def _dpapi(data: bytes, protect: bool) -> bytes:
    crypt32, kernel32 = _api()
    in_blob, _keep_in = _blob(data)
    entropy, _keep_entropy = _blob(ENTROPY)
    out = _Blob()
    if protect:
        ok = crypt32.CryptProtectData(ctypes.byref(in_blob), None,
                                      ctypes.byref(entropy), None, None,
                                      CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(out))
    else:
        ok = crypt32.CryptUnprotectData(ctypes.byref(in_blob), None,
                                        ctypes.byref(entropy), None, None,
                                        CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(out))
    if not ok:
        raise OSError(f"DPAPI: {ctypes.FormatError(ctypes.get_last_error())}")
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32.LocalFree(out.pbData)


def key_file() -> Path:
    return paths.ROOT / ".secrets" / "deepseek.key"


def save(key: str) -> None:
    """Шифрует и сохраняет ключ. Пустая строка — удаляет сохранённый ключ."""
    key = (key or "").strip()
    path = key_file()
    if not key:
        try:
            path.unlink()
        except OSError:
            pass
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(base64.b64encode(_dpapi(key.encode("utf-8"), True)).decode("ascii"),
                    encoding="ascii")


def load() -> str:
    """Возвращает расшифрованный ключ или пустую строку."""
    path = key_file()
    try:
        raw = base64.b64decode(path.read_text(encoding="ascii").strip())
        if not raw:
            return ""
        return _dpapi(raw, False).decode("utf-8")
    except Exception:  # noqa: BLE001 — файла нет, повреждён, другой пользователь/ПК
        return ""


def has() -> bool:
    return bool(load())


def clear() -> None:
    save("")
