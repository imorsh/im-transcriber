"""Облачное распознавание через API DeepSeek (POST /v1/tools/asr).

Официальный API: https://api-docs.deepseek.com/guides/asr/
- multipart/form-data, поле ``file``: 16-битный PCM WAV (или Ogg Opus);
- до 120 секунд и до 8 МиБ на запрос; до 50 одновременных запросов;
- ответ: {"request_id", "text", "duration_ms"} — текст без таймкодов.

Поэтому запись режется на куски по паузам (VAD) до ~110 секунд, каждый кусок
отправляется отдельно, а время сегментов берётся по границам кусков. Внутри
куска время делится между словами пропорционально их длине — этого достаточно
для расстановки спикеров.
"""
from __future__ import annotations

import io
import json
import re
import time
import urllib.error
import urllib.request
import uuid
import wave
from typing import Callable

import numpy as np

from . import paths

SR = 16000
MAX_CHUNK_S = 110.0            # DeepSeek: максимум 120 с на запрос
MAX_REQUEST_BYTES = 8 * 1024 * 1024
DEFAULT_BASE_URL = "https://api.deepseek.com"
ASR_PATH = "/v1/tools/asr"


class CloudError(RuntimeError):
    pass


def wav_bytes(samples: np.ndarray) -> bytes:
    """16-битный PCM WAV, моно, 16 кГц."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def _multipart(field: str, filename: str, content: bytes, content_type: str) -> tuple[bytes, str]:
    boundary = "----transcriber" + uuid.uuid4().hex
    head = (f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n").encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    return head + content + tail, f"multipart/form-data; boundary={boundary}"


def split_words(text: str, start: float, end: float) -> list[dict]:
    """Слова куска с временами, распределёнными пропорционально длине."""
    parts = [p for p in re.split(r"\s+", (text or "").strip()) if p]
    if not parts:
        return []
    total_chars = sum(len(p) for p in parts)
    span = max(0.05, end - start)
    words: list[dict] = []
    cursor = 0
    for p in parts:
        share = span * len(p) / max(1, total_chars)
        w_start = start + cursor
        w_end = min(end, w_start + share)
        words.append({"start": round(w_start, 2), "end": round(w_end, 2), "word": " " + p})
        cursor += share
    return words


SENTENCE_END = re.compile(r"[.!?…]+[\"»)\]]?$")


def text_to_segments(text: str, start: float, end: float) -> list[dict]:
    """Текст куска -> сегменты по предложениям, слова с временами."""
    words = split_words(text, start, end)
    if not words:
        return []
    segments: list[dict] = []
    current: list[dict] = []
    for w in words:
        current.append(w)
        if SENTENCE_END.search(w["word"].strip()):
            segments.append(_segment(current))
            current = []
    if current:
        segments.append(_segment(current))
    return segments


def _segment(words: list[dict]) -> dict:
    text = "".join(w["word"] for w in words).strip()
    return {
        "start": round(words[0]["start"], 2),
        "end": round(max(words[-1]["end"], words[0]["start"] + 0.2), 2),
        "text": text,
        "words": words,
    }


class CloudEngine:
    """Распознавание через DeepSeek ASR. Контракт как у локальных движков."""

    def __init__(self, api_key: str, base_url: str = "", timeout: int = 150,
                 on_status: Callable[[str], None] | None = None):
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout
        self.on_status = on_status or (lambda _m: None)
        self.device = "cloud"
        self.compute_type = "api"
        self.chunk_max_s = MAX_CHUNK_S

    def describe(self) -> str:
        return f"DeepSeek ASR ({self.base_url})"

    def load(self, on_status: Callable[[str], None] | None = None) -> None:
        """Проверка настроек перед работой (как у локальных движков)."""
        if not self.api_key:
            raise CloudError(
                "не задан ключ API DeepSeek — укажите его в настройках (config.json: cloud_api_key)")
        (on_status or self.on_status)(f"Облачное распознавание: {self.base_url}")

    # ------------------------------------------------------------------ HTTP
    def _request(self, wav: bytes) -> str:
        body, ctype = _multipart("file", "audio.wav", wav, "audio/wav")
        url = self.base_url + ASR_PATH
        last: str = ""
        for attempt in range(4):
            req = urllib.request.Request(url, data=body, method="POST", headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": ctype,
                "Accept": "application/json",
                "User-Agent": "local-transcriber/1.0",
            })
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return str(data.get("text") or "")
            except urllib.error.HTTPError as e:
                detail = ""
                try:
                    detail = e.read().decode("utf-8", "replace")[:300]
                except Exception:  # noqa: BLE001
                    pass
                last = f"HTTP {e.code}: {detail}".strip()
                if e.code in (408, 429, 503, 504) and attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                raise CloudError(f"DeepSeek ASR: {last}") from e
            except urllib.error.URLError as e:
                last = f"{type(e).__name__}: {e.reason}"
                if attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                raise CloudError(f"DeepSeek ASR: сервер недоступен ({last})") from e
            except Exception as e:  # noqa: BLE001
                raise CloudError(f"DeepSeek ASR: {type(e).__name__}: {e}") from e
        raise CloudError(f"DeepSeek ASR: не удалось после повторов ({last})")

    # ------------------------------------------------------------- recognize
    def transcribe(self, samples: np.ndarray, language: str | None = "ru", vad: bool = True,
                   initial_prompt: str | None = None,
                   on_progress: Callable[[float, float], None] | None = None) -> dict:
        if not self.api_key:
            raise CloudError(
                "не задан ключ API DeepSeek — укажите его в настройках (config.json: cloud_api_key)")
        from .gigaam import _chunk_spans

        total_s = float(len(samples)) / SR
        chunks: list[tuple[int, int]] = []
        for a, b in _chunk_spans(samples, self.chunk_max_s, vad, pad_ms=200):
            # страховка по размеру: WAV 16 кГц моно 16 бит ≈ 32 КБ/с
            limit = int(MAX_REQUEST_BYTES / 32000 * SR * 0.95)
            while b - a > limit:
                step = max(int(1.0 * SR), (b - a) // 2)
                chunks.append((a, a + step))
                a = a + step
            chunks.append((a, b))

        segments: list[dict] = []
        for i, (a, b) in enumerate(chunks):
            text = self._request(wav_bytes(samples[a:b]))
            start, end = a / SR, b / SR
            if text.strip():
                segments.extend(text_to_segments(text, start, end))
            if on_progress:
                try:
                    on_progress(min(end, total_s), total_s)
                except Exception:  # noqa: BLE001
                    pass
        self.on_status(f"DeepSeek ASR: обработано {len(chunks)} фрагмент(ов)")
        return {
            "segments": segments,
            "language": language or "ru",
            "language_probability": 1.0,
            "duration": total_s,
            "device": "cloud",
            "compute_type": "api",
        }
