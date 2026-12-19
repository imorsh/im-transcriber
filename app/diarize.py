"""Speaker diarization built on sherpa-onnx models with our own clustering.

Why not the built-in threshold clustering: on long recordings (meetings) it keeps
splitting the speech into new "speakers" — a 1-hour meeting with 8-10 participants
gave 40 clusters, because the cluster count grows with the number of embeddings.

Pipeline
--------
1. sherpa-onnx (pyannote segmentation + 3D-Speaker embeddings) produces fine-grained
   turns. Its clustering is deliberately over-segmented (fixed base K) and is used
   only for segmentation.
2. For each turn we compute a speaker embedding (1.5 s windows, averaged).
3. Turns are clustered by average linkage on cosine distance; the number of speakers
   is chosen by silhouette score with a parsimony bias, or forced by the user.
4. Tiny "noise" clusters (laughs, coughs, music, crosstalk) are merged into the nearest
   real cluster — this removes phantom speakers.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np
import sherpa_onnx

from . import paths

SR = 16000
BASE_CLUSTERS = 16          # over-clustering for the base pass (segmentation only)
EMB_WINDOW_S = 1.5
EMB_MAX_WINDOWS = 3
MAX_TURNS = 2500            # safety cap for the clustering
SMALL_CLUSTER_RATIO = 0.02  # cluster must hold >= 2 % of speech time ...
SMALL_CLUSTER_SEC = 3.0     # ... and at least 3 seconds to be considered real
SILHOUETTE_MARGIN = 0.01    # parsimony: prefer fewer speakers only when almost equal


class DiarizationError(RuntimeError):
    pass


# --------------------------------------------------------------------- base pass
def _make_base_config(seg_model: str, embed_model: str, k: int, num_threads: int):
    kwargs = dict(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=seg_model),
            num_threads=num_threads,
            provider="cpu",
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=embed_model,
            num_threads=num_threads,
            provider="cpu",
        ),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=int(k), threshold=0.5),
        min_duration_on=0.25,
        min_duration_off=0.35,
    )
    try:
        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(**kwargs)
    except TypeError:
        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig()
        for key, value in kwargs.items():
            setattr(cfg, key, value)
    cfg.validate()
    return cfg


def _base_turns_isolated(samples: np.ndarray, seg_model: str, embed_model: str,
                         threads: int, k: int) -> list[dict]:
    """Сегментация в отдельном процессе.

    sherpa-onnx держит GIL всё время работы (~10 % длительности записи), поэтому из
    другого потока не обновляются ни прогресс, ни интерфейс — снаружи это выглядит
    зависанием. Отдельный процесс оставляет родителя свободным. Аудио передаётся
    через временный .npy, результат — через json (без каналов и пайпов).
    """
    import json
    import subprocess
    import tempfile
    import uuid

    tmpdir = Path(tempfile.gettempdir())
    npy = tmpdir / f"_diar_{uuid.uuid4().hex}.npy"
    out = npy.with_suffix(".json")
    try:
        np.save(npy, samples)
        cmd = [sys.executable, "-m", "app.diarize_child",
               str(npy), seg_model, embed_model, str(threads), str(k), str(out)]
        proc = subprocess.run(cmd, cwd=str(paths.ROOT), stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=None)
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(f"дочерний процесс завершился с кодом {proc.returncode}")
        return json.loads(out.read_text(encoding="utf-8"))
    except Exception:
        # если отдельный процесс недоступен — считаем на месте, как раньше
        return _base_turns(samples, seg_model, embed_model, threads, k)
    finally:
        for path in (npy, out):
            try:
                path.unlink()
            except Exception:
                pass


def _base_turns(samples: np.ndarray, seg_model: str, embed_model: str,
                num_threads: int, k: int) -> list[dict]:
    last_error: Exception | None = None
    for attempt_k in (k, min(k, 8), min(k, 4), 2):
        try:
            cfg = _make_base_config(seg_model, embed_model, attempt_k, num_threads)
            sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
            result = sd.process(samples)
            return [{"start": float(seg.start), "end": float(seg.end),
                     "speaker": str(seg.speaker)} for seg in result.sort_by_start_time()]
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise DiarizationError(f"сегментация не удалась: {type(last_error).__name__}: {last_error}")


def _merge_adjacent(turns: list[dict], max_gap: float = 0.3) -> list[dict]:
    merged: list[dict] = []
    for turn in turns:
        if merged and merged[-1]["speaker"] == turn["speaker"] and turn["start"] - merged[-1]["end"] <= max_gap:
            merged[-1]["end"] = max(merged[-1]["end"], turn["end"])
        else:
            merged.append(dict(turn))
    return [t for t in merged if t["end"] - t["start"] >= 0.2]


# -------------------------------------------------------------------- embeddings
def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.maximum(norms, 1e-9)


def _extract_embeddings(samples: np.ndarray, turns: list[dict], embed_model: str,
                        num_threads: int,
                        on_progress: Callable[[float], None] | None = None) -> np.ndarray:
    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=embed_model, num_threads=num_threads, provider="cpu")
    cfg.validate()
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    window = int(EMB_WINDOW_S * SR)
    vectors: list[np.ndarray] = []
    for i, turn in enumerate(turns):
        a = max(0, int(turn["start"] * SR))
        b = min(len(samples), int(turn["end"] * SR))
        segment = samples[a:b]
        if segment.size < int(0.3 * SR):
            segment = np.pad(segment, (0, int(0.3 * SR) - segment.size))
        if segment.size <= window:
            chunks = [segment]
        else:
            starts = np.linspace(0, segment.size - window, num=EMB_MAX_WINDOWS).astype(int)
            chunks = [segment[s:s + window] for s in starts]
        vecs = []
        for chunk in chunks:
            stream = extractor.create_stream()
            stream.accept_waveform(SR, chunk.astype(np.float32))
            stream.input_finished()
            vec = np.asarray(extractor.compute(stream), dtype=np.float32)
            if vec.size:
                vecs.append(vec)
        if vecs:
            vectors.append(_normalize(np.mean(np.stack(vecs), axis=0)))
        if on_progress and turns:
            on_progress((i + 1) / len(turns))
    if len(vectors) != len(turns):
        raise DiarizationError("не удалось посчитать эмбеддинги для всех реплик")
    return np.stack(vectors)


# --------------------------------------------------------------------- clustering
def _compact(labels: np.ndarray) -> np.ndarray:
    """Relabel clusters to 0..K-1 ordered by first appearance."""
    mapping: dict[int, int] = {}
    out = np.empty_like(labels)
    for i, label in enumerate(labels):
        key = int(label)
        if key not in mapping:
            mapping[key] = len(mapping)
        out[i] = mapping[key]
    return out


def _linkage(D: np.ndarray, max_k: int) -> dict[int, np.ndarray]:
    """Average-linkage agglomerative clustering; returns K -> labels snapshots."""
    n = D.shape[0]
    dist = D.astype(np.float64, copy=True)
    np.fill_diagonal(dist, np.inf)
    sizes = np.ones(n, dtype=np.float64)
    cluster_of = np.arange(n)
    snapshots: dict[int, np.ndarray] = {}
    k = n
    while k > 1:
        flat = int(np.argmin(dist))
        a, b = divmod(flat, n)
        if not np.isfinite(dist[a, b]):
            break
        sa, sb = sizes[a], sizes[b]
        dist[a, :] = (sa * dist[a, :] + sb * dist[b, :]) / (sa + sb)
        dist[a, a] = np.inf
        dist[:, a] = dist[a, :]
        dist[b, :] = np.inf
        dist[:, b] = np.inf
        sizes[a] = sa + sb
        sizes[b] = 0.0
        cluster_of[cluster_of == b] = a
        k -= 1
        if k <= max_k:
            snapshots[k] = _compact(cluster_of.copy())
        if k == 1:
            snapshots[1] = np.zeros(n, dtype=int)
    return snapshots


def _silhouette(D: np.ndarray, labels: np.ndarray,
                weights: np.ndarray | None = None) -> float:
    n = len(labels)
    k = int(labels.max()) + 1
    if k < 2 or k >= n:
        return -1.0
    mask = np.zeros((n, k), dtype=np.float64)
    mask[np.arange(n), labels] = 1.0
    sizes = mask.sum(axis=0)
    sums = D @ mask
    with np.errstate(divide="ignore", invalid="ignore"):
        means = sums / sizes
    own = labels
    a = means[np.arange(n), own]
    means[np.arange(n), own] = np.inf
    b = means.min(axis=1)
    denom = np.maximum(a, b)
    scores = np.where(denom > 1e-9, (b - a) / denom, 0.0)
    if weights is not None and np.asarray(weights).sum() > 0:
        return float(np.average(scores, weights=weights))
    return float(scores.mean())


def _cluster_turns(emb: np.ndarray, durations: np.ndarray, num_speakers: int,
                   min_speakers: int, max_speakers: int) -> np.ndarray:
    n = emb.shape[0]
    if n == 1:
        return np.zeros(1, dtype=int)
    D = np.clip(1.0 - emb @ emb.T, 0.0, 2.0).astype(np.float64)
    np.fill_diagonal(D, 0.0)

    max_k = max(2, min(int(max_speakers), n - 1))
    snapshots = _linkage(D, max_k)
    if not snapshots:
        return np.zeros(n, dtype=int)

    if num_speakers and num_speakers > 0:
        # Явно заданное число спикеров соблюдаем точно: никакой склейки «шумовых» кластеров,
        # иначе пользователь просит 10, а получает 4.
        wanted = min(int(num_speakers), max(snapshots))
        labels = snapshots.get(wanted)
        if labels is None:
            labels = snapshots[min(snapshots, key=lambda k: abs(k - wanted))]
        return labels

    # Evaluate every candidate K *after* phantom clusters are merged away and with
    # duration-weighted silhouette (short turns are noise and must not drive K).
    candidates: list[tuple[float, int, int, np.ndarray]] = []
    lo = max(2, int(min_speakers))
    for k, labels in snapshots.items():
        if k < lo:
            continue
        merged = _merge_noise_clusters(emb, labels, durations)
        n_clusters = int(merged.max()) + 1
        if n_clusters < max(1, int(min_speakers)):
            continue
        score = _silhouette(D, merged, weights=durations) if n_clusters > 1 else 0.0
        candidates.append((score, n_clusters, k, merged))

    if not candidates:
        return np.zeros(n, dtype=int)

    best_score = max(c[0] for c in candidates)
    if best_score <= 0:
        return np.zeros(n, dtype=int)
    # Берём вариант с лучшим взвешенным silhouette; при почти равном счёте — с меньшим
    # числом спикеров (защита от дробления одного голоса на два).
    near = [c for c in candidates if c[0] >= best_score - SILHOUETTE_MARGIN]
    _, n_clusters, _, labels = max(near, key=lambda c: (c[0], -c[1]))
    return labels


def _merge_noise_clusters(emb: np.ndarray, labels: np.ndarray,
                          durations: np.ndarray) -> np.ndarray:
    labels = _compact(labels)
    for _ in range(6):
        k = int(labels.max()) + 1
        if k <= 1:
            break
        dur_by = np.array([durations[labels == c].sum() for c in range(k)])
        total = float(dur_by.sum()) or 1.0
        floor = max(SMALL_CLUSTER_SEC, SMALL_CLUSTER_RATIO * total)
        small = [c for c in range(k) if dur_by[c] < floor]
        if not small or len(small) == k:
            break
        big = [c for c in range(k) if c not in small]
        centroids = _normalize(np.stack([emb[labels == c].mean(axis=0) for c in big]))
        for c in small:
            idx = np.where(labels == c)[0]
            target = big[int(np.argmax(centroids @ emb[idx].mean(axis=0)))]
            labels[idx] = target
        labels = _compact(labels)
    return labels


def _normalize_speakers(turns: list[dict]) -> list[dict]:
    order: dict[str, str] = {}
    for turn in turns:
        key = str(turn["speaker"])
        if key not in order:
            order[key] = f"SPEAKER_{len(order) + 1:02d}"
    for turn in turns:
        turn["speaker"] = order[str(turn["speaker"])]
    return turns


# ------------------------------------------------------------------------- public
def diarize(
    samples: np.ndarray,
    sample_rate: int,
    seg_model: str,
    embed_model: str,
    num_speakers: int = 0,
    threshold: float = 0.65,   # kept for compatibility: the new clustering ignores it
    num_threads: int = 4,
    on_progress: Callable[[float], None] | None = None,
    on_status: Callable[[str], None] | None = None,
    max_speakers: int = 12,
    min_speakers: int = 1,
) -> list[dict]:
    """Return [{start, end, speaker}] sorted by time."""
    if sample_rate != SR:
        raise DiarizationError("диаризация ждёт аудио 16 кГц")
    if samples.size == 0:
        raise DiarizationError("пустое аудио")

    status = on_status or (lambda _m: None)

    def progress(value: float) -> None:
        if on_progress:
            try:
                on_progress(max(0.0, min(1.0, value)))
            except Exception:
                pass

    progress(0.02)
    # Сегментация — самая долгая часть (≈10 % длительности записи) и внутри неё нет
    # обратной связи, поэтому снаружи она выглядит как зависание. Показываем оценку
    # и «сердцебиение» с прошедшим временем.
    seconds = float(len(samples)) / SR
    estimate = max(15.0, seconds * 0.11)
    status(f"Диаризация: сегментация речи (≈{estimate / 60:.1f} мин, это самая долгая часть)…")
    started = time.time()
    stop_beat = threading.Event()

    def heartbeat() -> None:
        while not stop_beat.wait(10):
            spent = int(time.time() - started)
            status(f"Диаризация: сегментация речи — прошло {spent // 60}:{spent % 60:02d} "
                   f"из ~{int(estimate) // 60}:{int(estimate) % 60:02d}…")
            # ведём полосу прогресса по времени, иначе она стоит и кажется, что всё встало
            progress(0.7 * min(1.0, spent / estimate))

    beat = threading.Thread(target=heartbeat, daemon=True)
    beat.start()
    try:
        base = _base_turns_isolated(samples, seg_model, embed_model, max(1, num_threads),
                                    max(BASE_CLUSTERS, num_speakers or 0))
    finally:
        stop_beat.set()
    took = time.time() - started
    status(f"Диаризация: сегментация за {took:.0f} c, реплик {len(base)}; считаю голоса…")
    if not base:
        return []
    turns = _merge_adjacent(base)
    if not turns:
        return []
    if len(turns) > MAX_TURNS:
        step = len(turns) / MAX_TURNS
        turns = [turns[int(i * step)] for i in range(MAX_TURNS)]
    progress(0.7)

    status(f"Диаризация: эмбеддинги для {len(turns)} реплик…")
    emb = _extract_embeddings(samples, turns, embed_model, max(1, num_threads),
                              on_progress=lambda frac: progress(0.7 + 0.25 * frac))
    durations = np.array([max(0.0, t["end"] - t["start"]) for t in turns])
    status("Диаризация: кластеризация голосов…")
    labels = _cluster_turns(emb, durations, num_speakers, min_speakers, max_speakers)
    if not (num_speakers and num_speakers > 0):
        labels = _merge_noise_clusters(emb, labels, durations)
    progress(0.98)

    ordered = _compact(labels)
    result: list[dict] = []
    for turn, label in zip(turns, ordered):
        speaker = f"#{int(label)}"
        if result and result[-1]["speaker"] == speaker and turn["start"] - result[-1]["end"] <= 0.5:
            result[-1]["end"] = max(result[-1]["end"], turn["end"])
        else:
            result.append({"start": turn["start"], "end": turn["end"], "speaker": speaker})
    progress(1.0)
    return _normalize_speakers(result)


def speakers_count(turns) -> int:
    return len({t["speaker"] for t in turns})


def estimated_cost_minutes(duration_s: float) -> float:
    return round(duration_s * 0.12 / 60.0, 1)
