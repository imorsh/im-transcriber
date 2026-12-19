"""Command line interface and processing pipeline."""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from . import cuda, paths
from . import secure_key
from .asr import AsrEngine, AsrError, decode_audio_16k
from .cloud import CloudEngine, CloudError
from .diarize import DiarizationError, diarize
from .gigaam import GigaAmError, create_engine
from .merge import merge_short, split_by_speaker
from .summarize import Summarizer, SummaryError, write_summary_md
from .writers import fmt_hms, write_all

FORMATS_ALL = ["txt", "srt", "vtt", "docx", "json"]


class Cancelled(RuntimeError):
    pass


def setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def collect_files(inputs: list[str], recursive: bool = True) -> list[Path]:
    found: list[Path] = []
    for raw in inputs:
        p = Path(raw).expanduser()
        if p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            found.extend(sorted(f for f in it if f.is_file() and f.suffix.lower() in paths.AUDIO_EXTS))
        elif p.is_file():
            if p.suffix.lower() not in paths.AUDIO_EXTS:
                print(f"! пропускаю (не аудио/видео): {p}", file=sys.stderr)
                continue
            found.append(p)
        else:
            print(f"! не найден: {p}", file=sys.stderr)
    # remove duplicates, keep order
    seen: set[str] = set()
    uniq: list[Path] = []
    for f in found:
        key = str(f.resolve()).lower()
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return uniq


def resolve_model(name: str) -> str:
    installed = paths.available_whisper_models()
    if name in installed:
        return installed[name]
    p = Path(name)
    if p.is_dir() and (p / "model.bin").exists():
        return str(p)
    aliases = {"turbo": "large-v3-turbo", "large": "large-v3"}
    alias = aliases.get(name.lower())
    if alias and alias in installed:
        return installed[alias]
    raise AsrError(
        f"модель «{name}» не найдена. Установлены: {', '.join(installed) or '—'}.\n"
        f"Скачайте модель в {paths.WHISPER_DIR} или укажите путь к папке с model.bin."
    )


def unique_out_base(out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / stem
    i = 2
    while any(base.with_suffix("." + f).exists() for f in FORMATS_ALL):
        base = out_dir / f"{stem}_{i}"
        i += 1
    return base


class Pipeline:
    """Loads heavy components once and reuses them for every file."""

    def __init__(self, cfg: dict, on_status: Callable[[str], None] | None = None):
        self.cfg = cfg
        self.on_status = on_status or (lambda _msg: None)
        self.engine_kind = (cfg.get("engine") or "whisper").lower()
        self.gigaam_variant: str | None = None
        if self.engine_kind == "gigaam":
            self.gigaam_variant = paths.resolve_gigaam_variant(cfg.get("gigaam_model"))
            self.engine = create_engine(self.gigaam_variant,
                                        num_threads=int(cfg.get("num_threads", 4)))
        elif self.engine_kind == "nemo":
            self.gigaam_variant = "nemo-ru-ctc"
            self.engine = create_engine("nemo-ru-ctc",
                                        num_threads=int(cfg.get("num_threads", 4)))
        elif self.engine_kind == "cloud":
            self.engine = CloudEngine(
                api_key=(cfg.get("cloud_api_key") or os.environ.get("DEEPSEEK_API_KEY", "")
                         or secure_key.load()),
                base_url=cfg.get("cloud_base_url") or "",
                on_status=self.on_status,
            )
        else:
            self.engine = AsrEngine(
                resolve_model(cfg["model"]),
                device=cfg.get("device", "auto"),
                compute_type=cfg.get("compute_type", "auto"),
                beam_size=int(cfg.get("beam_size", 5)),
                cpu_threads=int(cfg.get("num_threads", 4)),
            )
        self.seg_model, self.emb_model = paths.available_diar_models()
        self.diar_ready = bool(self.seg_model and self.emb_model)
        self._cuda_info = cuda.cuda_info()
        self.summarizer: Summarizer | None = None
        if cfg.get("summary"):
            summarizer = Summarizer(
                threads=int(cfg.get("summary_threads", 5)),
                ctx=int(cfg.get("summary_ctx", 8192)),
                max_tokens=int(cfg.get("summary_tokens", 900)),
                on_status=self.on_status,
            )
            if summarizer.available():
                self.summarizer = summarizer
            else:
                self.on_status("! Суммаризатор не установлен (нет llama-server или GGUF-модели)")

    # ------------------------------------------------------------------ info
    def preflight(self) -> None:
        self.engine.load(self.on_status)
        if self.cfg.get("diarize") and not self.diar_ready:
            self.on_status("! Модели диаризации не найдены — работаю без разделения спикеров")

    # --------------------------------------------------------------- process
    def process(
        self,
        path: Path,
        out_dir: Path,
        formats: list[str],
        on_progress: Callable[[float, str], None] | None = None,
        cancel_event: threading.Event | None = None,
        on_stage: Callable[[int, int, str], None] | None = None,
    ) -> dict:
        t0 = time.time()
        on_progress = on_progress or (lambda f, m: None)
        names = ["декодирование звука", "распознавание речи"]
        diarize_on = bool(self.cfg.get("diarize")) and self.diar_ready
        if diarize_on:
            names.append("определение спикеров")
        if self.summarizer is not None:
            names.append("резюме встречи")
        names.append("запись файлов")
        stage_t0 = {"t": time.time()}

        def stage(title: str) -> None:
            stage_t0["t"] = time.time()
            if on_stage:
                try:
                    on_stage(names.index(title) + 1, len(names), title)
                except Exception:
                    pass

        name = path.name
        self.on_status(f"Файл: {name}")

        def check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise Cancelled("остановлено пользователем")

        # 1. decode
        stage("декодирование звука")
        on_progress(0.0, "декодирую звук…")
        samples = decode_audio_16k(path)
        duration = len(samples) / 16000.0
        if duration < 0.1:
            raise RuntimeError("в файле нет звуковой дорожки или она пустая")
        self.on_status(f"Звук декодирован за {time.time() - stage_t0['t']:.1f} c "
                       f"({fmt_hms(duration)})")
        check_cancel()

        # 2. ASR (0 … 0.75)
        stage("распознавание речи")
        self.on_status(f"Распознаю речь ({fmt_hms(duration)})…")

        def asr_progress(done: float, total: float) -> None:
            check_cancel()
            on_progress(0.75 * (done / total if total else 0.0), "распознавание")

        res = self.engine.transcribe(
            samples,
            language=self.cfg.get("language", "ru"),
            vad=bool(self.cfg.get("vad", True)),
            initial_prompt=self.cfg.get("initial_prompt") or None,
            on_progress=asr_progress,
        )
        segments = res["segments"]
        if not segments:
            self.on_status("! речь не найдена")
            return {"file": str(path), "outputs": [], "duration": duration, "segments": 0}
        self.on_status(f"Распознавание готово за {time.time() - stage_t0['t']:.1f} c, "
                       f"фрагментов {len(segments)}")

        # 3. diarization (0.75 … 0.9)
        turns: list[dict] = []
        if diarize_on:
            stage("определение спикеров")
            self.on_status(f"Определяю спикеров (обычно ~10 % длительности записи, "
                           f"для этой — около {max(1, int(duration * 0.11)) // 60 or 1} мин)…")

            def diar_progress(frac: float) -> None:
                check_cancel()
                on_progress(0.75 + 0.15 * frac, "диаризация")

            try:
                turns = diarize(
                    samples,
                    sample_rate=16000,
                    seg_model=self.seg_model,
                    embed_model=self.emb_model,
                    num_speakers=int(self.cfg.get("speakers", 0) or 0),
                    num_threads=max(1, int(self.cfg.get("num_threads", 4)) // 2),
                    on_progress=diar_progress,
                    on_status=self.on_status,
                    max_speakers=int(self.cfg.get("max_speakers", 12) or 12),
                    min_speakers=int(self.cfg.get("min_speakers", 1) or 1),
                )
            except DiarizationError as e:
                self.on_status(f"! диаризация не удалась: {e}")
            else:
                self.on_status(f"Спикеры готовы за {time.time() - stage_t0['t']:.1f} c: "
                               f"{len({t['speaker'] for t in turns})} голос(а)")
        check_cancel()

        # 4. merge speakers into segments
        if turns:
            segments = split_by_speaker(segments, turns)
        segments = merge_short(segments)

        # 5. summary (0.9 … 1.0)
        summary_text: str | None = None
        if self.summarizer is not None:
            stage("резюме встречи")
            self.on_status("Делаю резюме встречи (локальная LLM)…")
            on_progress(0.9, "резюме")
            try:
                summary_text = self.summarizer.summarize(
                    self._transcript_lines(segments, self.cfg.get("speaker_names")),
                    {"duration": duration, "speakers": self._speaker_ids(segments)},
                )
            except SummaryError as e:
                self.on_status(f"! резюме не удалось: {e}")
            check_cancel()
            on_progress(0.98, "резюме")
            if summary_text:
                self.on_status(f"Резюме готово за {time.time() - stage_t0['t']:.1f} c")

        # 6. write results
        stage("запись файлов")
        out_base = unique_out_base(out_dir, path.stem)
        meta = {
            "file": str(path),
            "duration": duration,
            "language": res.get("language") or self.cfg.get("language"),
            "language_probability": res.get("language_probability"),
            "model": (paths.gigaam_variant_label(self.gigaam_variant)
                      if self.engine_kind in ("gigaam", "nemo") and self.gigaam_variant
                      else self.cfg["model"]),
            "device": self.engine.device,
            "compute_type": self.engine.compute_type,
            "speaker_names": self.cfg.get("speaker_names") or "",
        }
        written = write_all(
            segments, meta, out_base, formats,
            speakers_in_subs=bool(self.cfg.get("speakers_in_subtitles", True)),
            summary=summary_text,
            with_timestamps=bool(self.cfg.get("timestamps", True)),
        )
        if summary_text:
            written.append(write_summary_md(summary_text, out_base, meta))
        return {
            "file": str(path),
            "outputs": [str(p) for p in written],
            "duration": duration,
            "segments": len(segments),
            "speakers": len({s.get("speaker") for s in segments if s.get("speaker")}),
            "elapsed": time.time() - t0,
            "language": meta["language"],
            "summary": bool(summary_text),
        }

    @staticmethod
    def _speaker_ids(segments: list[dict]) -> list[str]:
        seen: list[str] = []
        for seg in segments:
            spk = seg.get("speaker")
            if spk and spk not in seen:
                seen.append(spk)
        return seen

    @staticmethod
    def _transcript_lines(segments: list[dict], speaker_names: str | None) -> list[str]:
        from .writers import make_speaker_labels
        speakers = Pipeline._speaker_ids(segments)
        labels = make_speaker_labels(speaker_names, speakers)
        lines = []
        for seg in segments:
            spk = seg.get("speaker")
            label = labels.get(spk, "Участник") if spk else "Участник"
            lines.append(f"[{fmt_hms(seg['start'])}] {label}: {seg['text']}")
        return lines


# ------------------------------------------------------------------ CLI part
def build_parser(cfg: dict) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="transcribe",
        description="Локальный транскрибатор: речь → текст/субтитры/DOCX, с разделением спикеров.",
    )
    p.add_argument("inputs", nargs="*", help="аудио/видео файлы или папки")
    p.add_argument("--out", default=None, help="папка для результатов (по умолчанию out/)")
    p.add_argument("--engine", default=cfg.get("engine", "whisper"), choices=["whisper", "gigaam", "nemo", "cloud"],
                   help="движок распознавания: whisper (любые языки), gigaam (Сбер, CPU), "
                        "nemo (NVIDIA FastConformer-ru, CPU), cloud (DeepSeek API)")
    p.add_argument("--cloud-key", default=None,
                   help="ключ API DeepSeek (по умолчанию из config.json или DEEPSEEK_API_KEY)")
    p.add_argument("--cloud-url", default=None, help="базовый URL API (по умолчанию DeepSeek)")
    p.add_argument("--model", default=cfg["model"], help="имя установленной модели Whisper или путь к папке")
    p.add_argument("--gigaam-model", default=cfg.get("gigaam_model", ""),
                   help="вариант GigaAM: " + ", ".join(paths.GIGAAM_ORDER)
                        + " (по умолчанию — лучший установленный)")
    p.add_argument("--language", default=cfg["language"], help="язык: ru / en / auto")
    p.add_argument("--formats", default=",".join(cfg["formats"]),
                   help="txt,srt,vtt,docx,json через запятую")
    p.add_argument("--no-diarize", action="store_true", help="без разделения по спикерам")
    p.add_argument("--diarize", action="store_true", help="включить разделение по спикерам")
    p.add_argument("--speakers", type=int, default=int(cfg.get("speakers", 0)),
                   help="точное число спикеров (0 = авто)")
    p.add_argument("--max-speakers", type=int, default=int(cfg.get("max_speakers", 12)),
                   help="верхняя граница спикеров при автоопределении (по умолчанию 12)")
    p.add_argument("--min-speakers", type=int, default=int(cfg.get("min_speakers", 1)),
                   help="нижняя граница спикеров при автоопределении (по умолчанию 1)")
    p.add_argument("--speaker-names", default=cfg.get("speaker_names", ""),
                   help='имена спикеров через запятую: "Иван,Мария"')
    p.add_argument("--device", default=cfg.get("device", "auto"), choices=["auto", "cuda", "cpu"])
    p.add_argument("--compute-type", default=cfg.get("compute_type", "auto"))
    p.add_argument("--beam", type=int, default=int(cfg.get("beam_size", 5)))
    p.add_argument("--prompt", default=cfg.get("initial_prompt", ""),
                   help="подсказка модели: имена, термины, стиль пунктуации")
    p.add_argument("--no-vad", action="store_true", help="отключить VAD (поиск речи)")
    p.add_argument("--summary", action="store_true", help="сделать краткое резюме встречи (локальная LLM)")
    p.add_argument("--no-summary", action="store_true", help="не делать резюме, даже если включено в конфиге")
    p.add_argument("--no-recursive", action="store_true", help="не заходить в подпапки")
    p.add_argument("--no-subs-speakers", action="store_true", help="не писать спикера в SRT/VTT")
    p.add_argument("--no-timestamps", action="store_true",
                   help="не вставлять таймкоды в TXT и DOCX (субтитры не затрагиваются)")
    p.add_argument("--list-models", action="store_true", help="показать установленные модели")
    p.add_argument("--check", action="store_true", help="диагностика: GPU, модели, окружение")
    p.add_argument("--quiet", action="store_true", help="меньше вывода")
    return p


def do_list_models() -> int:
    models = paths.available_whisper_models()
    print("Модели распознавания Whisper:")
    if not models:
        print("  — не найдено")
    for name, path in models.items():
        size = sum(f.stat().st_size for f in Path(path).glob("*") if f.is_file())
        print(f"  {name:20} {paths.human_size(size):>10}  {path}")
    installed = paths.available_gigaam_models()
    print("\nGigaAM (Сбер, русский, CPU):")
    if not installed:
        print("  — не найдено")
    for variant in paths.GIGAAM_ORDER:
        spec = paths.GIGAAM_VARIANTS[variant]
        folder = paths.gigaam_dir(variant)
        mark = "  " if variant in installed else "! "
        if variant in installed:
            size = sum((folder / f).stat().st_size for f in spec["files"])
            print(f"{mark}{spec['label']:30} {paths.human_size(size):>10}  {folder}")
        else:
            print(f"{mark}{spec['label']:30} {'— нет':>10}  {folder}")
    default = paths.default_gigaam_variant()
    if default:
        print(f"\nПо умолчанию: {paths.gigaam_variant_label(default)}")

    print("\nАльтернативные модели (CPU):")
    installed_all = paths.available_gigaam_models()
    for variant in paths.EXTRA_VARIANTS:
        spec = paths.GIGAAM_VARIANTS[variant]
        folder = paths.gigaam_dir(variant)
        if variant in installed_all:
            size = sum((folder / f).stat().st_size for f in spec["files"])
            print(f"  {spec['label']:30} {paths.human_size(size):>10}  {folder}")
        else:
            print(f"! {spec['label']:30} {'— нет':>10}  {folder}")
    seg, emb = paths.available_diar_models()
    print("\nДиаризация (спикеры):")
    print(f"  сегментация: {seg or '— не найдена'}")
    print(f"  эмбеддинги : {emb or '— не найдена'}")
    return 0


def do_check() -> int:
    print(f"Проект      : {paths.ROOT}")
    print(f"Python      : {sys.version.split()[0]} ({sys.executable})")
    info = cuda.cuda_info()
    print(f"CUDA        : {'да' if info['available'] else 'нет'}"
          f" (устройств: {info['devices']}, типы: {', '.join(info['compute_types']) or '—'})")
    if info.get("gpu"):
        print(f"Видеокарта  : {info['gpu']}")
    if info.get("error"):
        print(f"  ошибка    : {info['error']}")
    models = paths.available_whisper_models()
    print(f"Модели ASR  : {', '.join(models) or '—'}")
    gigaam_installed = {v: p for v, p in paths.available_gigaam_models().items()
                        if v in paths.GIGAAM_ORDER}
    if gigaam_installed:
        default = paths.default_gigaam_variant()
        extra = [v for v in gigaam_installed if v != default]
        line = f"GigaAM      : {paths.gigaam_variant_label(default)}" if default else ""
        if extra:
            line += "; ещё: " + ", ".join(paths.gigaam_variant_label(v) for v in extra)
        print(line)
        if not paths.gigaam_ready():
            print("            : ! не хватает нужной библиотеки (vendor/onnx_asr или sherpa-onnx)")
    else:
        print("GigaAM      : нет моделей")
    nemo_ok = "nemo-ru-ctc" in paths.available_gigaam_models()
    print(f"NeMo ru     : {paths.gigaam_variant_label('nemo-ru-ctc') if nemo_ok else 'нет модели'}")
    cloud_key = (os.environ.get("DEEPSEEK_API_KEY") or secure_key.load()
                 or paths.load_config().get("cloud_api_key") or "")
    print(f"Облако      : {'ключ API задан' if cloud_key else 'ключ API не задан (движок cloud)'}")
    seg, emb = paths.available_diar_models()
    print(f"Диаризация  : {'готова' if seg and emb else 'нет моделей'}")
    print(f"Папка in    : {paths.DEFAULT_IN}")
    print(f"Папка out   : {paths.DEFAULT_OUT}")
    summ = Summarizer(on_status=lambda _m: None)
    if summ.available():
        where = (f"слоёв на GPU: {summ.gpu_layers}" if summ.gpu_layers
                 else "CPU")
        print(f"Суммаризатор: готов ({summ.server_exe.parent.name}, {where})")
    else:
        print("Суммаризатор: не установлен (llama-server + GGUF)")
    return 0


def main(argv: list[str] | None = None) -> int:
    setup_console()
    cfg = paths.load_config()
    args = build_parser(cfg).parse_args(argv)

    if args.list_models:
        return do_list_models()
    if args.check:
        return do_check()
    if not args.inputs:
        print("Не указаны файлы. Пример: transcribe.bat \"%USERPROFILE%\\Downloads\\запись.mp3\"",
              file=sys.stderr)
        return 2

    files = collect_files(args.inputs, recursive=not args.no_recursive)
    if not files:
        print("Аудиофайлы не найдены.", file=sys.stderr)
        return 2

    formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
    bad = [f for f in formats if f not in FORMATS_ALL]
    if bad:
        print(f"Неизвестные форматы: {bad}. Доступны: {FORMATS_ALL}", file=sys.stderr)
        return 2

    run_cfg = dict(cfg)
    run_cfg.update({
        "engine": args.engine,
        "gigaam_model": args.gigaam_model,
        "model": args.model,
        "language": args.language,
        "device": args.device,
        "compute_type": args.compute_type,
        "beam_size": args.beam,
        "vad": not args.no_vad,
        "diarize": (not args.no_diarize) and (args.diarize or cfg.get("diarize", True)),
        "speakers": args.speakers,
        "max_speakers": args.max_speakers,
        "min_speakers": args.min_speakers,
        "speaker_names": args.speaker_names,
        "initial_prompt": args.prompt,
        "formats": formats,
        "speakers_in_subtitles": not args.no_subs_speakers,
        "timestamps": bool(cfg.get("timestamps", True)) and not args.no_timestamps,
        "summary": args.summary or (bool(cfg.get("summary")) and not args.no_summary),
        "cloud_api_key": args.cloud_key if args.cloud_key is not None else cfg.get("cloud_api_key", ""),
        "cloud_base_url": args.cloud_url if args.cloud_url is not None else cfg.get("cloud_base_url", ""),
    })
    out_dir = paths.resolve_output_dir(args.out or cfg.get("output_dir"))

    quiet = args.quiet
    state = {"last_pct": -10, "file": 0}

    def on_status(msg: str) -> None:
        if not quiet:
            print(msg, flush=True)

    def make_progress(idx: int, total_files: int):
        def cb(frac: float, note: str) -> None:
            pct = int(frac * 100)
            overall = (idx + frac) / max(1, total_files)
            if pct - state["last_pct"] >= 5 or pct >= 100:
                state["last_pct"] = pct
                line = (f"  [{idx + 1}/{total_files}] {note}: {pct:3d}%  "
                        f"(общий прогресс {overall * 100:3.0f}%)")
                if sys.stdout.isatty():
                    print("\r" + line.ljust(78), end="", flush=True)
                else:
                    print(line, flush=True)
        return cb

    def make_stage(idx: int, total_files: int):
        def cb(number: int, count: int, title: str) -> None:
            if not quiet:
                print(f"\n  [{idx + 1}/{total_files}] этап {number}/{count}: {title}…", flush=True)
        return cb

    if run_cfg.get("engine") == "gigaam":
        variant = paths.resolve_gigaam_variant(run_cfg.get("gigaam_model"))
        engine_label = (paths.gigaam_variant_label(variant) + " (CPU)" if variant
                        else "GigaAM — модель не найдена")
    elif run_cfg.get("engine") == "nemo":
        engine_label = paths.gigaam_variant_label("nemo-ru-ctc") + " (CPU)"
    elif run_cfg.get("engine") == "cloud":
        engine_label = "DeepSeek ASR (облако, API)"
    else:
        engine_label = f"Whisper {run_cfg['model']}"
    print(f"Движок: {engine_label} | язык: {run_cfg['language']} | "
          f"спикеры: {'да' if run_cfg['diarize'] else 'нет'} | формат: {','.join(formats)}")
    print(f"Файлов: {len(files)} → {out_dir}\n")

    try:
        pipe = Pipeline(run_cfg, on_status=on_status)
        pipe.preflight()
    except Exception as e:  # noqa: BLE001
        print(f"Ошибка инициализации: {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    ok, failed = 0, 0
    t_start = time.time()
    for idx, f in enumerate(files):
        state["last_pct"] = -10
        print(f"\n[{idx + 1}/{len(files)}] {f}")
        try:
            res = pipe.process(f, out_dir, formats, on_progress=make_progress(idx, len(files)),
                               on_stage=make_stage(idx, len(files)))
            if not res["outputs"]:
                print("  ! речь не найдена, файл пропущен")
            else:
                spk = f", спикеров: {res['speakers']}" if res.get("speakers") else ""
                print(f"  готово за {res['elapsed']:.1f} c (x{res['duration'] / max(res['elapsed'], 0.1):.1f} "
                      f"от реального времени), фрагментов: {res['segments']}{spk}")
                for out in res["outputs"]:
                    print(f"    → {out}")
            ok += 1
        except Cancelled:
            print("\nОстановлено пользователем.")
            return 130
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  ✗ ошибка: {type(e).__name__}: {e}", file=sys.stderr)

    total = time.time() - t_start
    print(f"\nИтого: успешно {ok}, ошибок {failed}, время {fmt_hms(total)}")
    if out_dir.exists() and ok:
        print(f"Результаты: {out_dir}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
