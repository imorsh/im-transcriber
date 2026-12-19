"""ASR engine (faster-whisper / CTranslate2) with GPU auto-selection and CPU fallback."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np

from . import cuda


class AsrError(RuntimeError):
    pass


def decode_audio_16k(path: str | Path) -> np.ndarray:
    """Decode any audio/video file to mono float32 16 kHz using bundled FFmpeg (PyAV)."""
    from faster_whisper.audio import decode_audio
    return decode_audio(str(path), sampling_rate=16000)


class AsrEngine:
    def __init__(self, model_path: str | Path, device: str = "auto",
                 compute_type: str = "auto", beam_size: int = 5, cpu_threads: int = 4):
        self.model_path = str(model_path)
        self.requested_device = device
        self.requested_compute = compute_type
        self.beam_size = beam_size
        self.cpu_threads = cpu_threads
        self.model = None
        self.device = None
        self.compute_type = None
        cuda.setup_cuda_dlls()

    # ---------------------------------------------------------------- loading
    def _pick(self) -> tuple[str, str]:
        if self.requested_device == "auto":
            device = "cuda" if cuda.cuda_available() else "cpu"
        else:
            device = self.requested_device
        if self.requested_compute != "auto":
            return device, self.requested_compute
        if device == "cuda":
            try:
                import ctranslate2
                types = ctranslate2.get_supported_compute_types("cuda")
                if "int8_float16" in types:
                    return device, "int8_float16"
                if "float16" in types:
                    return device, "float16"
            except Exception:
                pass
            return device, "float16"
        return device, "int8"

    def load(self, on_status: Callable[[str], None] | None = None) -> None:
        from faster_whisper import WhisperModel

        device, compute = self._pick()
        attempts = [(device, compute)]
        if device == "cuda":
            attempts.append(("cpu", "int8"))  # fallback if VRAM/driver problems
        last_err = None
        for dev, ct in attempts:
            try:
                if on_status:
                    on_status(f"Загружаю модель ({dev}, {ct})…")
                self.model = WhisperModel(
                    self.model_path,
                    device=dev,
                    compute_type=ct,
                    cpu_threads=self.cpu_threads,
                    num_workers=1,
                )
                self.device, self.compute_type = dev, ct
                if on_status:
                    on_status(f"Модель загружена: {Path(self.model_path).name} ({dev}, {ct})")
                return
            except Exception as e:  # noqa: BLE001
                last_err = e
                if on_status:
                    on_status(f"Не удалось загрузить на {dev}: {type(e).__name__}: {e}")
        raise AsrError(f"модель не загрузилась: {last_err}")

    # ------------------------------------------------------------ recognition
    def transcribe(
        self,
        samples: np.ndarray,
        language: str | None = "ru",
        vad: bool = True,
        initial_prompt: str | None = None,
        on_progress: Callable[[float, float], None] | None = None,
    ) -> dict:
        if self.model is None:
            self.load()
        duration = float(len(samples)) / 16000.0
        seg_iter, info = self.model.transcribe(
            samples,
            language=language or None,
            task="transcribe",
            beam_size=self.beam_size,
            vad_filter=vad,
            vad_parameters=dict(min_silence_duration_ms=400, speech_pad_ms=200) if vad else None,
            word_timestamps=True,
            condition_on_previous_text=False,
            initial_prompt=initial_prompt or None,
            temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            without_timestamps=False,
        )
        segments: list[dict] = []
        for seg in seg_iter:
            words = [
                {"start": round(float(w.start or seg.start), 2),
                 "end": round(float(w.end or seg.end), 2),
                 "word": w.word}
                for w in (seg.words or [])
            ]
            text = (seg.text or "").strip()
            if not text:
                continue
            segments.append({
                "start": round(float(seg.start), 2),
                "end": round(float(seg.end), 2),
                "text": text,
                "words": words,
            })
            if on_progress:
                try:
                    on_progress(min(float(seg.end), duration), duration)
                except Exception:
                    pass
        if on_progress:
            try:
                on_progress(duration, duration)
            except Exception:
                pass
        return {
            "segments": segments,
            "language": getattr(info, "language", language),
            "language_probability": float(getattr(info, "language_probability", 1.0) or 0.0),
            "duration": duration,
            "device": self.device,
            "compute_type": self.compute_type,
        }
