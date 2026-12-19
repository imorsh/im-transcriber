"""GigaAM engines (Russian speech, Sber) — v3 via onnx-asr, v4 via sherpa-onnx.

Both variants are CPU-only and need no GPU/VRAM. They give punctuation,
capitalisation and number normalisation out of the box, and run much faster than
real time on a modern CPU.

``GigaAmEngine``      — v3 e2e CTC / RNN-T through the vendored ``onnx-asr`` package.
``GigaAmSherpaEngine`` — v4 e2e CTC through ``sherpa-onnx`` (NeMo CTC loader).

Audio is split by Silero VAD into chunks <= 19 s (these models work on short
windows), each chunk is decoded with token timestamps, then words are rebuilt and
grouped into subtitle-sized cues so the rest of the pipeline (speakers, SRT, DOCX)
works unchanged.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import paths

SR = 16000
CHUNK_MAX_S = 19.0
CHUNK_MERGE_GAP_S = 0.6
BATCH_SIZE = 8
CUE_MAX_S = 12.0
CUE_MAX_CHARS = 170
SENTENCE_END = (".", "!", "?", "…")
PAD_MS = 200            # паддинг VAD для onnx-asr моделей
SHERPA_PAD_MS = 350     # GigaAM v4 ставит точку в конце фразы, только если слышит паузу
MIN_SILENCE_MS = 400    # пауза, на которой режем поток на чанки
FEATURE_DIM = 64        # mel-бины GigaAM (все версии)


class GigaAmError(RuntimeError):
    pass


def _ensure_vendor() -> None:
    vendor = paths.ROOT / "vendor"
    if vendor.is_dir() and str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))


def _quiet_cut(samples: np.ndarray, start: int, end: int, target: int, window_s: float = 1.2) -> int:
    """Find the quietest 100 ms position around ``target`` (avoid cutting words)."""
    win = int(0.1 * SR)
    lo = max(start + win, target - int(window_s * SR))
    hi = min(end - win, target + int(window_s * SR))
    if hi <= lo:
        return min(max(target, start), end)
    step = int(0.02 * SR)
    best, best_energy = target, None
    for pos in range(lo, hi, step):
        chunk = samples[pos:pos + win]
        energy = float(np.mean(chunk * chunk)) if chunk.size else 0.0
        if best_energy is None or energy < best_energy:
            best, best_energy = pos, energy
    return best


def _chunk_spans(samples: np.ndarray, max_chunk_s: float, use_vad: bool,
                 pad_ms: int = PAD_MS) -> list[tuple[int, int]]:
    """Return speech chunks in samples (start, end)."""
    total = len(samples)
    if use_vad:
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps
            spans = get_speech_timestamps(
                samples,
                VadOptions(
                    threshold=0.45,
                    neg_threshold=0.3,
                    min_speech_duration_ms=150,
                    max_speech_duration_s=max_chunk_s,
                    min_silence_duration_ms=MIN_SILENCE_MS,
                    speech_pad_ms=pad_ms,
                ),
                sampling_rate=SR,
            )
            merged: list[list[int]] = []
            for span in spans:
                a, b = int(span["start"]), int(span["end"])
                if merged and a - merged[-1][1] <= int(CHUNK_MERGE_GAP_S * SR):
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            chunks: list[tuple[int, int]] = []
            limit = int(max_chunk_s * SR)
            for a, b in merged:
                while b - a > limit:  # режем в самом тихом месте рядом с лимитом
                    cut = _quiet_cut(samples, a, b, a + limit)
                    if cut <= a + int(0.5 * SR):
                        cut = a + limit
                    chunks.append((a, cut))
                    a = cut
                if b - a >= int(0.25 * SR):
                    chunks.append((a, b))
            if chunks:
                return chunks
        except Exception:
            pass
    # fallback: простое окно
    limit = int(max_chunk_s * SR)
    return [(a, min(a + limit, total)) for a in range(0, total, limit)] or [(0, total)]


# ------------------------------------------------------------------ words/cues
def _words_from_result(result, offset: float, chunk: int | None = None) -> list[dict]:
    """Rebuild word list with absolute times from onnx-asr character tokens."""
    tokens = result.tokens or []
    times = result.timestamps or []
    return _words_from_tokens(tokens, times, offset, chunk=chunk)


def _words_from_tokens(tokens, times, offset: float,
                       vocab: list[str] | None = None,
                       chunk: int | None = None) -> list[dict]:
    """Group character/subword tokens into words using token timestamps.

    Handles both detokenised pieces (onnx-asr: " привет") and SentencePiece
    style pieces (sherpa-onnx: "▁привет" or separate space tokens), as well as
    bare token ids.
    """
    if not tokens or not times:
        return []
    n = min(len(tokens), len(times))
    events: list[tuple[str, float]] = []
    for i in range(n):
        tok, ts = tokens[i], times[i]
        if tok is None or ts is None:
            continue
        if isinstance(tok, (int, np.integer)):
            tok = vocab[int(tok)] if vocab and 0 <= int(tok) < len(vocab) else ""
        tok = str(tok)
        if not tok:
            continue
        events.append((tok, float(ts)))

    words: list[dict] = []
    break_next = True          # начало записи = начало слова
    for i, (tok, ts) in enumerate(events):
        nxt = events[i + 1][1] if i + 1 < len(events) else ts + 0.06
        end = max(nxt, ts + 0.02)
        if not tok.strip():    # отдельный пробельный токен = граница слова
            break_next = True
            continue
        starts_word = break_next or tok.startswith("▁") or tok.startswith(" ")
        text = tok.replace("▁", "").strip()
        if not text:
            break_next = True
            continue
        if starts_word or not words:
            words.append({"start": offset + ts, "end": offset + end, "word": text})
        else:
            words[-1]["word"] += text
            words[-1]["end"] = offset + end
        break_next = False
    for w in words:
        w["word"] = w["word"].strip()
        if chunk is not None:
            w["chunk"] = chunk
    return [w for w in words if w["word"]]


def _words_from_plain(text: str, start: float, end: float,
                      chunk: int | None = None) -> list[dict]:
    """Fallback when a model gives no token timestamps: spread words over a chunk."""
    parts = [p for p in (text or "").split() if p]
    if not parts:
        return []
    step = max(0.02, (end - start) / len(parts))
    words = [{"start": start + i * step, "end": start + (i + 1) * step, "word": p}
             for i, p in enumerate(parts)]
    if chunk is not None:
        for w in words:
            w["chunk"] = chunk
    return words


def _cue_segments(words: list[dict]) -> list[dict]:
    """Group words into subtitle-sized cues ending at sentence boundaries."""
    cues: list[list[dict]] = []
    current: list[dict] = []
    for word in words:
        if current:
            last = current[-1]
            text_len = sum(len(w["word"]) + 1 for w in current)
            too_long = (word["end"] - current[0]["start"]) > CUE_MAX_S or text_len + len(word["word"]) > CUE_MAX_CHARS
            sentence_done = last["word"].rstrip().endswith(SENTENCE_END)
            # разные чанки распознавались независимо: не склеиваем их в одну фразу,
            # иначе на стыке теряется точка и фразы слипаются
            chunk_changed = (word.get("chunk") is not None
                             and word.get("chunk") != current[0].get("chunk"))
            if sentence_done or too_long or chunk_changed:
                cues.append(current)
                current = []
        current.append(word)
    if current:
        cues.append(current)
    segments = []
    for idx, cue in enumerate(cues):
        text = " ".join(w["word"] for w in cue).strip()
        if not text:
            continue
        # Кусок, оборванный на границе чанка, модель часто не закрывает точкой
        # (она не слышит продолжения паузы). Ставим её сами, но только если фраза
        # кончается словом, а не запятой/тире — иначе испортим незакрытую мысль.
        next_is_new_chunk = (idx + 1 < len(cues)
                            and cues[idx + 1][0].get("chunk") != cue[0].get("chunk"))
        if (next_is_new_chunk or idx == len(cues) - 1) and text[-1].isalnum():
            text += "."
            cue[-1]["word"] += "."   # текст ниже собирается из слов заново (диаризация)
        segments.append({
            "start": round(cue[0]["start"], 2),
            "end": round(max(cue[-1]["end"], cue[0]["start"] + 0.2), 2),
            "text": text,
            "words": [{"start": round(w["start"], 2), "end": round(w["end"], 2),
                       "word": (" " + w["word"])} for w in cue],
        })
    return segments


def _progress_tail(on_progress: Callable[[float, float], None] | None,
                   done: float, duration: float) -> None:
    if on_progress:
        try:
            on_progress(min(done, duration), duration)
        except Exception:
            pass


def _read_tokens(path: Path) -> list[str]:
    """Read ``tokens.txt`` of a sherpa-onnx model: ``▁ 0`` per line."""
    vocab: list[str] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                vocab.append(parts[0])
            else:
                vocab.append(line)
    except Exception:
        return []
    return vocab


# ---------------------------------------------------------------------- engine
class GigaAmEngine:
    """GigaAM v3 (e2e CTC / e2e RNN-T) via the vendored onnx-asr package."""

    def __init__(self, model_dir: str | Path | None = None, num_threads: int = 4,
                 chunk_max_s: float = CHUNK_MAX_S, variant: str = "v3-ctc"):
        self.variant = variant if variant in paths.GIGAAM_VARIANTS else "v3-ctc"
        if model_dir:
            self.model_dir = Path(model_dir)
        else:
            self.model_dir = paths.gigaam_dir(self.variant)
        self.num_threads = max(1, int(num_threads))
        self.chunk_max_s = chunk_max_s
        self.device = "cpu"
        self.compute_type = "int8"
        self._model = None
        self._ts_model = None

    def load(self, on_status: Callable[[str], None] | None = None) -> None:
        _ensure_vendor()
        try:
            import onnx_asr  # noqa: F401
        except Exception as e:  # noqa: BLE001
            raise GigaAmError(
                "не найден пакет onnx-asr — папка vendor отсутствует или повреждена "
                f"({type(e).__name__}: {e})") from e
        try:
            import onnxruntime as rt
        except Exception as e:  # noqa: BLE001
            raise GigaAmError(f"нет onnxruntime: {e}") from e

        spec = paths.GIGAAM_VARIANTS[self.variant]
        if not self.model_dir.is_dir():
            raise GigaAmError(f"нет папки с моделью GigaAM: {self.model_dir}")
        missing = [f for f in spec["files"] if not (self.model_dir / f).exists()]
        if missing:
            raise GigaAmError(
                f"в {self.model_dir} не хватает файлов модели {self.variant}: "
                + ", ".join(missing))
        if on_status:
            on_status(f"Загружаю {spec['label']}…")
        t0 = time.time()
        sess = rt.SessionOptions()
        sess.intra_op_num_threads = self.num_threads
        sess.inter_op_num_threads = 1
        sess.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._model = onnx_asr.load_model(
            spec["model_name"],
            path=str(self.model_dir),
            quantization="int8",
            providers=["CPUExecutionProvider"],
            sess_options=sess,
        )
        self._ts_model = self._model.with_timestamps()
        if on_status:
            on_status(f"{spec['label']} загружена за {time.time() - t0:.1f} c (CPU, int8)")

    def transcribe(self, samples: np.ndarray, language: str | None = "ru", vad: bool = True,
                   initial_prompt: str | None = None,
                   on_progress: Callable[[float, float], None] | None = None) -> dict:
        if self._ts_model is None:
            self.load()
        duration = float(len(samples)) / SR
        chunks = _chunk_spans(samples, self.chunk_max_s, vad)
        all_words: list[dict] = []
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            arrays = [samples[a:b] for a, b in batch]
            results = self._ts_model.recognize(arrays, sample_rate=SR)
            if not isinstance(results, list):
                results = [results]
            for j, ((a, b), res) in enumerate(zip(batch, results)):
                chunk_id = i + j
                words = _words_from_result(res, a / SR, chunk=chunk_id)
                if not words:
                    words = _words_from_plain(getattr(res, "text", "") or "", a / SR, b / SR,
                                              chunk=chunk_id)
                all_words.extend(words)
            _progress_tail(on_progress, batch[-1][1] / SR, duration)
        segments = _cue_segments(all_words)
        _progress_tail(on_progress, duration, duration)
        return {
            "segments": segments,
            "language": "ru",
            "language_probability": 1.0,
            "duration": duration,
            "device": self.device,
            "compute_type": self.compute_type,
        }

    def describe(self) -> str:
        return paths.gigaam_variant_label(self.variant) + " (ONNX int8, CPU)"


class GigaAmSherpaEngine:
    """GigaAM v4 e2e CTC via sherpa-onnx (NeMo CTC export, CPU)."""

    def __init__(self, model_dir: str | Path | None = None, num_threads: int = 4,
                 chunk_max_s: float = CHUNK_MAX_S, variant: str = "v4-ctc"):
        self.variant = variant
        self.model_dir = Path(model_dir) if model_dir else paths.gigaam_dir(variant)
        self.num_threads = max(1, int(num_threads))
        self.chunk_max_s = chunk_max_s
        self.device = "cpu"
        self.compute_type = "int8"
        self._rec = None
        self._vocab: list[str] = []

    def load(self, on_status: Callable[[str], None] | None = None) -> None:
        try:
            import sherpa_onnx
        except Exception as e:  # noqa: BLE001
            raise GigaAmError(f"нет sherpa-onnx: {e}") from e
        spec = paths.GIGAAM_VARIANTS[self.variant]
        model_file = self.model_dir / "model.int8.onnx"
        tokens_file = self.model_dir / "tokens.txt"
        missing = [str(p.name) for p in (model_file, tokens_file) if not p.exists()]
        if missing:
            raise GigaAmError(f"в {self.model_dir} не хватает файлов модели: "
                              + ", ".join(missing)
                              + " (ожидаются model.int8.onnx и tokens.txt)")
        if on_status:
            on_status(f"Загружаю {spec['label']}…")
        t0 = time.time()
        self._vocab = _read_tokens(tokens_file)
        try:
            self._rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
                model=str(model_file),
                tokens=str(tokens_file),
                num_threads=self.num_threads,
                sample_rate=SR,
                feature_dim=FEATURE_DIM,
                decoding_method="greedy_search",
                provider="cpu",
                debug=False,
            )
        except Exception as e:  # noqa: BLE001
            raise GigaAmError(f"модель не загрузилась ({type(e).__name__}: {e})") from e
        if on_status:
            on_status(f"{spec['label']} загружена за {time.time() - t0:.1f} c (CPU, int8)")

    def transcribe(self, samples: np.ndarray, language: str | None = "ru", vad: bool = True,
                   initial_prompt: str | None = None,
                   on_progress: Callable[[float, float], None] | None = None) -> dict:
        if self._rec is None:
            self.load()
        duration = float(len(samples)) / SR
        chunks = _chunk_spans(samples, self.chunk_max_s, vad, pad_ms=SHERPA_PAD_MS)
        all_words: list[dict] = []
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            streams = []
            for a, b in batch:
                stream = self._rec.create_stream()
                stream.accept_waveform(SR, np.ascontiguousarray(samples[a:b], dtype=np.float32))
                streams.append(stream)
            self._rec.decode_streams(streams)
            for j, ((a, b), stream) in enumerate(zip(batch, streams)):
                chunk_id = i + j
                res = stream.result
                tokens = getattr(res, "tokens", None)
                times = getattr(res, "timestamps", None)
                words: list[dict] = []
                try:
                    if tokens is not None and times is not None and len(tokens) and len(times):
                        words = _words_from_tokens(list(tokens), list(times), a / SR,
                                                   self._vocab, chunk=chunk_id)
                except Exception:
                    words = []
                if not words:
                    words = _words_from_plain(getattr(res, "text", "") or "", a / SR, b / SR,
                                              chunk=chunk_id)
                all_words.extend(words)
            _progress_tail(on_progress, batch[-1][1] / SR, duration)
        segments = _cue_segments(all_words)
        _progress_tail(on_progress, duration, duration)
        return {
            "segments": segments,
            "language": "ru",
            "language_probability": 1.0,
            "duration": duration,
            "device": self.device,
            "compute_type": self.compute_type,
        }

    def describe(self) -> str:
        return paths.gigaam_variant_label(self.variant) + " (NeMo CTC int8, CPU)"


def create_engine(variant: str | None = None, num_threads: int = 4,
                  model_dir: str | Path | None = None):
    """Build the engine for a GigaAM variant (default: the best installed one)."""
    resolved = paths.resolve_gigaam_variant(variant)
    if not resolved:
        raise GigaAmError(
            "не найдена ни одна модель GigaAM. Ожидались "
            + ", ".join(f"{v} → {paths.gigaam_dir(v)}" for v in paths.GIGAAM_ORDER))
    spec = paths.GIGAAM_VARIANTS[resolved]
    if spec["backend"] == "sherpa":
        return GigaAmSherpaEngine(model_dir=model_dir, num_threads=num_threads,
                                  variant=resolved)
    return GigaAmEngine(model_dir=model_dir, num_threads=num_threads, variant=resolved)
