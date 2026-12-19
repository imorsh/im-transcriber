"""Minimal Tkinter GUI for the local transcriber."""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import cuda, models, paths, secure_key
from .transcribe import FORMATS_ALL, Cancelled, Pipeline, collect_files, resolve_model

TITLE = "Локальный транскрибатор"
VERSION = "1.0.7"
AUDIO_FILTER = [
    ("Аудио и видео", "*.mp3 *.wav *.m4a *.aac *.ogg *.opus *.flac *.wma *.amr "
                      "*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.wmv *.flv *.ts"),
    ("Все файлы", "*.*"),
]


class _DropTarget:
    """Приём файлов, перетащенных из Проводника (WM_DROPFILES).

    Tk не умеет drag&drop сам, поэтому окну включается приём файлов средствами
    Windows и подменяется оконная процедура: на WM_DROPFILES достаём список путей
    и передаём его в приложение.
    """

    WM_DROPFILES = 0x0233
    GWLP_WNDPROC = -4

    def __init__(self, root: tk.Misc, on_paths) -> None:
        import ctypes
        from ctypes import wintypes

        self.root = root
        self.on_paths = on_paths
        # Пути складываем сюда, а разбираем уже в обычном цикле Tk (_poll): вызывать
        # Tk (after, виджеты) прямо из оконной процедуры нельзя — это ломает GIL
        # и роняет процесс.
        self.pending: list[list[str]] = []
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        self.user32, self.shell32 = user32, shell32
        self.hwnd = root.winfo_id()

        shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
        shell32.DragQueryFileW.argtypes = [wintypes.HANDLE, wintypes.UINT,
                                           wintypes.LPWSTR, wintypes.UINT]
        shell32.DragQueryFileW.restype = wintypes.UINT
        shell32.DragFinish.argtypes = [wintypes.HANDLE]
        user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        user32.SetWindowLongPtrW.restype = ctypes.c_void_p
        user32.CallWindowProcW.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT,
                                           wintypes.WPARAM, wintypes.LPARAM]
        user32.CallWindowProcW.restype = ctypes.c_ssize_t

        self._proc_type = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT,
                                             wintypes.WPARAM, wintypes.LPARAM)
        self._proc = self._proc_type(self._wndproc)
        self._old = user32.SetWindowLongPtrW(
            self.hwnd, self.GWLP_WNDPROC, ctypes.cast(self._proc, ctypes.c_void_p))

        windows = {self.hwnd}
        try:
            parent = user32.GetParent(self.hwnd)
            if parent:
                windows.add(parent)
        except Exception:  # noqa: BLE001
            pass
        for hwnd in windows:
            shell32.DragAcceptFiles(hwnd, True)
            # если программа запущена с правами повыше проводника — разрешаем сообщение
            try:
                user32.ChangeWindowMessageFilterEx(hwnd, self.WM_DROPFILES, 1, None)
                user32.ChangeWindowMessageFilterEx(hwnd, 0x0049, 1, None)   # WM_COPYGLOBALDATA
            except Exception:  # noqa: BLE001
                pass

    def _wndproc(self, hwnd, msg, wparam, lparam):
        if msg == self.WM_DROPFILES:
            try:
                paths = self._query(wparam)
                if paths:
                    self.pending.append(paths)     # только Python, без Tk
            except Exception:  # noqa: BLE001
                pass
            finally:
                try:
                    self.shell32.DragFinish(wparam)
                except Exception:  # noqa: BLE001
                    pass
            return 0
        return self.user32.CallWindowProcW(self._old, hwnd, msg, wparam, lparam)

    def _query(self, hdrop) -> list[str]:
        import ctypes
        count = self.shell32.DragQueryFileW(hdrop, 0xFFFFFFFF, None, 0)
        out: list[str] = []
        for i in range(count):
            length = self.shell32.DragQueryFileW(hdrop, i, None, 0)
            buf = ctypes.create_unicode_buffer(length + 1)
            self.shell32.DragQueryFileW(hdrop, i, buf, length + 1)
            if buf.value:
                out.append(buf.value)
        return out


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"{TITLE} · версия {VERSION}")
        # все стандартные шрифты Tk — на 20 % крупнее; вместе со шрифтами
        # растягиваются кнопки, списки, поля ввода и подписи
        self._enlarge_fonts()
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        # размеры Tk уже в «логических» пикселях — учитывают масштаб Windows (125/150/225 %);
        # окно уменьшено на 20 %, затем ещё на 10 % (1040x880 -> 832x704 -> 749x634)
        width = min(749, screen_w - 20)
        height = min(634, screen_h - 40)
        x = max(0, (screen_w - width) // 2)
        y = max(0, (screen_h - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(min(547, width), min(324, height))
        self.cfg = paths.load_config()
        self.files: list[Path] = []
        self.queue: queue.Queue = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.pipeline: Pipeline | None = None
        self.start_time: float | None = None
        self._opening = False
        self._build()
        try:
            self._drop = _DropTarget(self, self._on_drop)
        except Exception as e:  # noqa: BLE001
            self._drop = None
            self._log(f"! перетаскивание файлов недоступно: {type(e).__name__}: {e}")
        self._sync_engine()
        self.after(120, self._poll)
        self.after(1000, self._tick)
        self.after(400, self._startup_model_check)
        if self.cfg.get("check_model_updates", True):
            self.after(2500, self._start_update_check)

    # ---------------------------------------------------------------- модели
    def _startup_model_check(self) -> None:
        """При запуске: если ни одной модели распознавания нет — предложить скачать."""
        installed = [m for m in models.installed_ids()
                     if models.CATALOG[m]["kind"] == "asr"]
        if installed:
            return
        rec = "v4-rnnt"
        label = models.CATALOG[rec]["label"]
        size = models.CATALOG[rec].get("size_mb", 0)
        if messagebox.askyesno(TITLE, "Модели распознавания не найдены.\n\n"
                                      f"Скачать {label} (~{size} МБ)?\n\n"
                                      "Файлы моделей в комплект не входят и скачиваются один раз."):
            self._download_model_async(rec)

    def _start_update_check(self) -> None:
        """Фоновая проверка обновлений скачанных моделей (не мешает работе)."""
        def worker() -> None:
            try:
                updates = models.check_updates(
                    on_status=lambda m: self.queue.put(("log", m)))
            except Exception as e:  # noqa: BLE001
                self.queue.put(("log", f"проверка обновлений не удалась: {type(e).__name__}: {e}"))
                return
            if updates:
                names = ", ".join(u["label"] for u in updates)
                self.queue.put(("log", "есть обновления моделей: " + names
                                      + " — «Модели…» → «Проверить обновления»"))
        threading.Thread(target=worker, daemon=True).start()

    def _download_model_async(self, model_id: str) -> None:
        self._download_models_async([model_id])

    def _download_models_async(self, model_ids: list[str]) -> None:
        """Скачивает одну или несколько моделей подряд с общим прогрессом."""
        if getattr(self, "_downloading", None):
            messagebox.showinfo(TITLE, "Скачивание модели уже идёт.")
            return
        model_ids = [m for m in model_ids if not models.is_installed(m)]
        if not model_ids:
            messagebox.showinfo(TITLE, "Выбранные модели уже установлены.")
            return
        self._downloading = ",".join(model_ids)
        labels = [models.CATALOG[m]["label"] for m in model_ids]
        self._log("Скачиваю модели: " + ", ".join(labels))
        self.status_var.set("Скачивание модели: " + labels[0])
        total_size = sum(models.CATALOG[m].get("size_mb", 0) for m in model_ids) or 1.0
        done_mb = {"v": 0.0}

        def worker() -> None:
            try:
                for index, mid in enumerate(model_ids, 1):
                    spec = models.CATALOG[mid]
                    names = [f[0] for f in spec["files"]]
                    label = spec["label"]

                    def on_progress(name: str, done: int, total: int,
                                    mid: str = mid, label: str = label, index: int = index,
                                    spec: dict = spec, names: list[str] = names) -> None:
                        k = names.index(name) if name in names else 0
                        file_frac = (done / total) if total and total > 0 else 0.0
                        model_frac = (k + min(1.0, file_frac)) / max(1, len(names))
                        overall = (done_mb["v"] + spec.get("size_mb", 0) * model_frac) / total_size * 100
                        text = (f"({index}/{len(model_ids)}) {label} — {name}  "
                                f"{int(model_frac * 100)}%")
                        self.queue.put(("models_progress", min(100.0, overall), text))

                    models.download(mid,
                                    on_progress=on_progress,
                                    on_status=lambda m, mid=mid: self.queue.put(
                                        ("log", "   " + m)))
                    done_mb["v"] += spec.get("size_mb", 0)
                    self.queue.put(("log", f"✓ модель установлена: {label}"))
                    self.queue.put(("models_changed", None))
            except Exception as e:  # noqa: BLE001
                self.queue.put(("log", f"✗ ошибка скачивания: {type(e).__name__}: {e}"))
                self.queue.put(("models_progress", None, f"Ошибка: {e}"))
            finally:
                self._downloading = None
                self.queue.put(("models_done", None))

        threading.Thread(target=worker, daemon=True).start()

    def _refresh_model_lists(self) -> None:
        """Перечитывает установленные модели после скачивания."""
        all_models = paths.available_gigaam_models()
        giga_installed = {v: p for v, p in all_models.items() if v in paths.GIGAAM_ORDER}
        self._giga_variant_by_label = {
            paths.gigaam_variant_label(v): v for v in paths.GIGAAM_ORDER if v in giga_installed}
        self.giga_cb.configure(values=list(self._giga_variant_by_label))
        if self._giga_variant_by_label and self.giga_var.get() not in self._giga_variant_by_label:
            self.giga_var.set(list(self._giga_variant_by_label)[0])
        wmodels = list(paths.available_whisper_models())
        if wmodels:
            self.model_cb.configure(values=wmodels)
            if self.model_var.get() not in wmodels:
                self.model_var.set(wmodels[0])
        whisper_label = "whisper (GPU)" if self._gpu else "whisper (CPU)"
        values = [whisper_label]
        if giga_installed:
            values.append("gigaam (CPU)")
        if "nemo-ru-ctc" in all_models:
            values.append("nemo (CPU)")
        values.append("облако (DeepSeek)")
        self.engine_cb.configure(values=values)
        if self.engine_var.get() not in values:
            self.engine_var.set(values[0])
        self._sync_engine()

    def _open_models_window(self) -> None:
        """Окно со списком моделей: что установлено, что можно скачать."""
        win = getattr(self, "_models_win", None)
        try:
            if win is not None and win.winfo_exists():
                win.lift()
                self._fill_models_list()
                return
        except Exception:  # noqa: BLE001
            pass
        win = tk.Toplevel(self)
        self._models_win = win
        win.title("Модели")
        win.geometry("720x420")
        win.transient(self)
        body = ttk.Frame(win)
        body.pack(fill="both", expand=True, padx=10, pady=8)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self._models_list = tk.Listbox(body, activestyle="dotbox", selectmode="extended")
        self._models_list.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(body, orient="vertical", command=self._models_list.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self._models_list.configure(yscrollcommand=sb.set)
        prog = ttk.Frame(win)
        prog.pack(fill="x", padx=10, pady=(0, 4))
        self._models_progress_var = tk.StringVar(value="Ctrl/Shift — выбрать несколько моделей")
        ttk.Label(prog, textvariable=self._models_progress_var, foreground="#333").pack(anchor="w")
        self._models_bar = ttk.Progressbar(prog, mode="determinate", maximum=100)
        self._models_bar.pack(fill="x", pady=(2, 0))
        foot = ttk.Frame(win)
        foot.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Button(foot, text="Скачать выбранные", command=self._download_selected).pack(side="left")
        ttk.Button(foot, text="Проверить обновления", command=self._check_updates_click).pack(side="left", padx=6)
        ttk.Button(foot, text="Закрыть", command=win.destroy).pack(side="right")
        self._fill_models_list()

    def _fill_models_list(self) -> None:
        lst = getattr(self, "_models_list", None)
        if lst is None:
            return
        lst.delete(0, "end")
        self._models_order = list(models.CATALOG)
        for mid in self._models_order:
            spec = models.CATALOG[mid]
            mark = "✓" if models.is_installed(mid) else " "
            kind = {"asr": "ASR", "llm": "LLM", "diar": "голоса"}.get(spec["kind"], "")
            lst.insert("end", f" [{mark}] {spec['label']}  ·  {kind}  ·  ~{spec.get('size_mb', 0)} МБ")

    def _download_selected(self) -> None:
        lst = getattr(self, "_models_list", None)
        if lst is None:
            return
        sel = lst.curselection()
        if not sel:
            messagebox.showinfo(TITLE, "Выберите одну или несколько моделей в списке.")
            return
        chosen = [self._models_order[i] for i in sel]
        todo = [m for m in chosen if not models.is_installed(m)]
        already = [models.CATALOG[m]["label"] for m in chosen if models.is_installed(m)]
        if already:
            self._log("уже установлены (пропускаю): " + ", ".join(already))
        if not todo:
            messagebox.showinfo(TITLE, "Выбранные модели уже установлены.")
            return
        self._download_models_async(todo)

    def _check_updates_click(self) -> None:
        self._log("Проверяю обновления моделей…")

        def worker() -> None:
            try:
                updates = models.check_updates(on_status=lambda m: self.queue.put(("log", m)))
                if not updates:
                    self.queue.put(("log", "обновлений моделей нет (скачанные актуальны)"))
            except Exception as e:  # noqa: BLE001
                self.queue.put(("log", f"✗ проверка не удалась: {type(e).__name__}: {e}"))

        threading.Thread(target=worker, daemon=True).start()

    def _enlarge_fonts(self) -> None:
        """Делает стандартные шрифты Tk на 32 % крупнее исходных (1.2 × 1.1)."""
        import tkinter.font as tkfont
        for name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont", "TkMenuFont",
                     "TkFixedFont", "TkCaptionFont", "TkSmallCaptionFont",
                     "TkIconFont", "TkTooltipFont"):
            try:
                font = tkfont.nametofont(name, root=self)
                size = int(font.cget("size"))
                if size:
                    font.configure(size=int(round(size * 1.32)))
            except Exception:  # noqa: BLE001
                continue

    # ------------------------------------------------------------- engine ui
    VARIANT_HINTS = {
        "v4-rnnt": "русский + английский · самая точная, чуть медленнее",
        "v4-ctc": "русский + английский · быстрее RNN-T",
        "v3-rnnt": "только русский · немного точнее v3 CTC",
        "v3-ctc": "только русский · самый быстрый вариант",
    }

    def _sync_engine(self) -> None:
        chosen = self.engine_var.get()
        # цветная плашка в шапке: локально (зелёная) / облако (красная) — видна всегда
        if chosen.startswith("облако"):
            self.mode_badge.configure(text="ОБЛАКО · DeepSeek", foreground="#c62828")
            self.mode_hint.configure(text="аудио уходит на сервер DeepSeek",
                                     foreground="#c62828")
        else:
            self.mode_badge.configure(text="локально", foreground="#1b7f3b")
            self.mode_hint.configure(text="аудио не покидает компьютер", foreground="#666")
        if chosen.startswith("облако"):
            self.model_cb.configure(state="disabled")
            self.giga_cb.configure(state="disabled")
            self.lang_cb.configure(state="disabled")
            self.engine_hint.configure(text="DeepSeek API · ключ и URL — в настройках")
            self.giga_hint.configure(text="")
            return
        if chosen.startswith(("gigaam", "nemo")):
            self.model_cb.configure(state="disabled")
            self.lang_cb.configure(state="disabled")
            if chosen.startswith("gigaam"):
                self.giga_cb.configure(state="readonly")
                self.engine_hint.configure(text="Сбер · CPU · пунктуация · без GPU")
                self._sync_variant_hint()
            else:
                self.giga_cb.configure(state="disabled")
                self.engine_hint.configure(text="NVIDIA · CPU · только русский")
                self.giga_hint.configure(text="альтернатива GigaAM — сравните на своих записях")
        else:
            self.model_cb.configure(state="readonly")
            self.giga_cb.configure(state="disabled")
            self.lang_cb.configure(state="readonly")
            self.engine_hint.configure(
                text="GPU · любые языки" if self._gpu else "CPU · любые языки · видеокарты NVIDIA нет")

    def _sync_variant_hint(self) -> None:
        variant = self._giga_variant_by_label.get(self.giga_var.get())
        self.giga_hint.configure(text=self.VARIANT_HINTS.get(variant, ""))

    # ------------------------------------------------------------------- UI
    def _build(self) -> None:
        pad = {"padx": 8, "pady": 3}
        style = ttk.Style(self)
        try:
            style.theme_use("vista")
        except Exception:
            pass

        header = ttk.Frame(self)
        header.pack(fill="x", **pad)
        header_line1 = ttk.Frame(header)
        header_line1.pack(fill="x")
        ttk.Label(header_line1, text="🎙  Транскрибатор аудио",
                  font=("Segoe UI", 19, "bold")).pack(side="left")
        self.mode_badge = ttk.Label(header_line1, text="локально",
                                    font=("Segoe UI", 14, "bold"), foreground="#1b7f3b")
        self.mode_badge.pack(side="right")
        header_line2 = ttk.Frame(header)
        header_line2.pack(fill="x")
        ttk.Label(header_line2, text="русский · спикеры",
                  foreground="#666").pack(side="left")
        self.mode_hint = ttk.Label(header_line2, text="аудио не покидает компьютер",
                                   foreground="#666")
        self.mode_hint.pack(side="left", padx=10)

        # --- вкладки: при 200–225 % масштаба окно высотой ~400 px, и держать все блоки
        # одновременно на экране невозможно — каждому даём свою вкладку
        bottom = ttk.Frame(self)
        bottom.pack(side="bottom", fill="x", padx=8, pady=(0, 6))
        self.bottom = bottom

        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True, padx=8, pady=(0, 4))
        self.tabs = tabs

        # --- вкладка «Файлы»
        files_tab = ttk.Frame(tabs)
        tabs.add(files_tab, text="  Файлы  ")
        row = ttk.Frame(files_tab)
        row.pack(fill="x", padx=6, pady=6)
        ttk.Button(row, text="Добавить файлы…", command=self._add_files).pack(side="left")
        ttk.Button(row, text="Добавить папку…", command=self._add_folder).pack(side="left", padx=6)
        ttk.Button(row, text="Очистить", command=self._clear_files).pack(side="left")
        self.count_label = ttk.Label(row, text="ничего не выбрано", foreground="#666")
        self.count_label.pack(side="right")

        list_row = ttk.Frame(files_tab)
        list_row.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        list_row.rowconfigure(0, weight=1)
        list_row.columnconfigure(0, weight=1)
        self.file_list = tk.Listbox(list_row, activestyle="none")
        self.file_list.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(list_row, orient="vertical", command=self.file_list.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.file_list.configure(yscrollcommand=sb.set)

        # --- вкладка «Настройки» (внутри своя прокрутка)
        cfg_tab = ttk.Frame(tabs)
        tabs.add(cfg_tab, text="  Настройки  ")
        cfg_tab.rowconfigure(0, weight=1)
        cfg_tab.columnconfigure(0, weight=1)
        canvas = tk.Canvas(cfg_tab, highlightthickness=0, borderwidth=0)
        vbar = ttk.Scrollbar(cfg_tab, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vbar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        inner = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        self.canvas = canvas
        self.vbar = vbar

        def _fit_scroll(_event=None) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))

        inner.bind("<Configure>", _fit_scroll)
        canvas.bind("<Configure>", lambda e: (canvas.itemconfigure(window_id, width=e.width),
                                              _fit_scroll()))

        def _wheel(event) -> None:
            canvas.yview_scroll(int(-event.delta / 120), "units")

        # колесо крутит настройки только когда курсор над ними — журнал скроллится сам
        canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", _wheel))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))

        # --- options
        opts = ttk.Frame(inner)
        opts.pack(fill="both", expand=True, padx=2, pady=4)

        engine_row = ttk.Frame(opts)
        engine_row.pack(fill="x", padx=8, pady=(8, 0))
        ttk.Label(engine_row, text="Движок:").pack(side="left")
        all_models = paths.available_gigaam_models()
        gigaam_installed = {v: p for v, p in all_models.items() if v in paths.GIGAAM_ORDER}
        gigaam_ok = paths.gigaam_ready()
        nemo_ok = "nemo-ru-ctc" in all_models
        self._gpu = cuda.cuda_available()
        whisper_label = "whisper (GPU)" if self._gpu else "whisper (CPU)"
        wanted = (self.cfg.get("engine") or "whisper").lower()
        if wanted == "gigaam" and gigaam_ok:
            default_engine = "gigaam (CPU)"
        elif wanted == "nemo" and nemo_ok:
            default_engine = "nemo (CPU)"
        elif wanted == "cloud":
            default_engine = "облако (DeepSeek)"
        else:
            default_engine = whisper_label
        self.engine_var = tk.StringVar(value=default_engine)
        engine_values = [whisper_label]
        if gigaam_installed:
            engine_values.append("gigaam (CPU)")
        if nemo_ok:
            engine_values.append("nemo (CPU)")
        engine_values.append("облако (DeepSeek)")
        self.engine_cb = ttk.Combobox(engine_row, textvariable=self.engine_var, values=engine_values,
                                      state="readonly", width=16)
        self.engine_cb.pack(side="left", padx=4)
        self.engine_cb.bind("<<ComboboxSelected>>", lambda _e: self._sync_engine())
        self.engine_hint = ttk.Label(engine_row, text="", foreground="#666")
        self.engine_hint.pack(side="left", padx=8)

        # вариант GigaAM (v4 / v3 rnnt / v3 ctc) — активен только для GigaAM
        variant_row = ttk.Frame(opts)
        variant_row.pack(fill="x", padx=8, pady=(4, 0))
        ttk.Label(variant_row, text="Модель GigaAM:").pack(side="left")
        self._giga_variant_by_label = {
            paths.gigaam_variant_label(v): v for v in paths.GIGAAM_ORDER if v in gigaam_installed
        }
        self.giga_var = tk.StringVar()
        self.giga_cb = ttk.Combobox(variant_row, textvariable=self.giga_var, state="readonly",
                                    width=30, values=list(self._giga_variant_by_label))
        self.giga_cb.pack(side="left", padx=4)
        self.giga_cb.bind("<<ComboboxSelected>>", lambda _e: self._sync_variant_hint())
        current_variant = paths.resolve_gigaam_variant(self.cfg.get("gigaam_model"))
        if current_variant:
            self.giga_var.set(paths.gigaam_variant_label(current_variant))
        self.giga_hint = ttk.Label(variant_row, foreground="#666", text="")
        self.giga_hint.pack(side="left", padx=8)

        grid = ttk.Frame(opts)
        grid.pack(fill="x", padx=8, pady=8)
        grid.columnconfigure(1, weight=1)
        grid.columnconfigure(3, weight=1)

        models = list(paths.available_whisper_models().keys()) or ["large-v3-turbo"]
        ttk.Label(grid, text="Модель Whisper:").grid(row=0, column=0, sticky="w")
        self.model_var = tk.StringVar(value=self.cfg.get("model", models[0]))
        self.model_cb = ttk.Combobox(grid, textvariable=self.model_var, values=models,
                                     state="readonly", width=24)
        self.model_cb.grid(row=0, column=1, sticky="w", padx=(4, 16))

        ttk.Label(grid, text="Язык:").grid(row=0, column=2, sticky="w")
        self.lang_var = tk.StringVar(value=self.cfg.get("language", "ru"))
        self.lang_cb = ttk.Combobox(grid, textvariable=self.lang_var, values=["ru", "en", "auto"],
                                    state="readonly", width=8)
        self.lang_cb.grid(row=0, column=3, sticky="w", padx=4)

        ttk.Label(grid, text="Папка результатов:").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.out_var = tk.StringVar(value=str(paths.resolve_output_dir(self.cfg.get("output_dir"))))
        self.out_entry = ttk.Entry(grid, textvariable=self.out_var)
        self.out_entry.grid(row=1, column=1, columnspan=2,
                            sticky="ew", padx=(4, 4), pady=(8, 0))
        self._attach_entry_menu(self.out_entry)
        ttk.Button(grid, text="…", width=3, command=self._pick_out).grid(row=1, column=3,
                                                                        sticky="w", pady=(8, 0))

        diar_row = ttk.Frame(opts)
        diar_row.pack(fill="x", padx=8, pady=(0, 4))
        self.diar_var = tk.BooleanVar(value=bool(self.cfg.get("diarize", True)))
        ttk.Checkbutton(diar_row, text="Разделять по спикерам", variable=self.diar_var).pack(side="left")
        ttk.Label(diar_row, text="  спикеров:").pack(side="left")
        self.speakers_var = tk.StringVar(value=str(self.cfg.get("speakers", 0)))
        ttk.Spinbox(diar_row, from_=0, to=20, width=4,
                    textvariable=self.speakers_var).pack(side="left", padx=2)
        ttk.Label(diar_row, text="(0 = авто)   макс.:").pack(side="left")
        self.maxspk_var = tk.StringVar(value=str(self.cfg.get("max_speakers", 12)))
        ttk.Spinbox(diar_row, from_=2, to=30, width=4,
                    textvariable=self.maxspk_var).pack(side="left", padx=2)

        names_row = ttk.Frame(opts)
        names_row.pack(fill="x", padx=8, pady=(0, 6))
        ttk.Label(names_row, text="Имена спикеров (через запятую):").pack(side="left")
        self.names_var = tk.StringVar(value=self.cfg.get("speaker_names", ""))
        self.names_entry = ttk.Entry(names_row, textvariable=self.names_var)
        self.names_entry.pack(side="left", fill="x", expand=True, padx=6)
        self._attach_entry_menu(self.names_entry)

        fmt_row = ttk.Frame(opts)
        fmt_row.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Label(fmt_row, text="Форматы:").pack(side="left")
        self.fmt_vars: dict[str, tk.BooleanVar] = {}
        for fmt in FORMATS_ALL:
            var = tk.BooleanVar(value=fmt in self.cfg.get("formats", ["txt", "srt", "docx"]))
            self.fmt_vars[fmt] = var
            ttk.Checkbutton(fmt_row, text=fmt.upper(), variable=var).pack(side="left", padx=4)

        ts_row = ttk.Frame(opts)
        ts_row.pack(fill="x", padx=8, pady=(0, 8))
        self.ts_var = tk.BooleanVar(value=bool(self.cfg.get("timestamps", True)))
        ttk.Checkbutton(ts_row, text="Таймкоды в тексте (TXT и DOCX)",
                        variable=self.ts_var).pack(side="left")

        cloud_key_row = ttk.Frame(opts)
        cloud_key_row.pack(fill="x", padx=8, pady=(0, 4))
        ttk.Label(cloud_key_row, text="Ключ API DeepSeek:").pack(side="left")
        # ключ хранится зашифрованным (DPAPI); в поле — звёздочки, чтобы было видно,
        # что ключ задан. Сам ключ в config.json не пишется.
        saved_key = secure_key.load()
        self.cloud_key_var = tk.StringVar(value=saved_key)
        self.cloud_key_entry = ttk.Entry(cloud_key_row, textvariable=self.cloud_key_var,
                                         show="•", width=30)
        self.cloud_key_entry.pack(side="left", padx=6)
        ttk.Button(cloud_key_row, text="Вставить", width=9,
                   command=lambda: self._paste_entry(self.cloud_key_entry)).pack(side="left")
        self.cloud_key_state = tk.StringVar(
            value="ключ сохранён (зашифрован)" if saved_key else "ключ не задан")
        ttk.Label(cloud_key_row, textvariable=self.cloud_key_state,
                  foreground="#666").pack(side="left", padx=6)

        cloud_url_row = ttk.Frame(opts)
        cloud_url_row.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Label(cloud_url_row, text="URL API:").pack(side="left")
        self.cloud_url_var = tk.StringVar(value=self.cfg.get("cloud_base_url", "https://api.deepseek.com"))
        self.cloud_url_entry = ttk.Entry(cloud_url_row, textvariable=self.cloud_url_var, width=38)
        self.cloud_url_entry.pack(side="left", padx=6)
        ttk.Label(cloud_url_row, text="по умолчанию: api.deepseek.com",
                  foreground="#666").pack(side="left", padx=6)
        self._attach_entry_menu(self.cloud_key_entry)
        self._attach_entry_menu(self.cloud_url_entry)
        self.cloud_key_entry.bind("<FocusOut>", lambda _e: self._commit_cloud_key())
        self.cloud_key_entry.bind("<Return>", lambda _e: self._commit_cloud_key())

        model_row = ttk.Frame(opts)
        model_row.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Button(model_row, text="Модели…", command=self._open_models_window).pack(side="left")
        self.upd_var = tk.BooleanVar(value=bool(self.cfg.get("check_model_updates", True)))
        ttk.Checkbutton(model_row, text="проверять обновления моделей при запуске",
                        variable=self.upd_var).pack(side="left", padx=10)

        summary_row = ttk.Frame(opts)
        summary_row.pack(fill="x", padx=8, pady=(0, 8))
        self.summary_var = tk.BooleanVar(value=bool(self.cfg.get("summary", False)))
        ttk.Checkbutton(summary_row, text="Сделать резюме встречи (локальная LLM)",
                        variable=self.summary_var).pack(side="left")
        ttk.Label(summary_row, text="  локально; несколько минут для длинной встречи",
                  foreground="#666").pack(side="left")

        # --- progress / actions (нижний блок всегда на экране)
        act = ttk.Frame(bottom)
        act.pack(fill="x", pady=(2, 2))
        self.start_btn = ttk.Button(act, text="▶  Начать", command=self._start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(act, text="■  Остановить", command=self._stop, state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        ttk.Button(act, text="Открыть папку результатов",
                   command=self._open_out).pack(side="right")

        prog = ttk.Frame(bottom)
        prog.pack(fill="x", pady=(0, 2))
        head = ttk.Frame(prog)
        head.pack(fill="x")
        self.phase_var = tk.StringVar(value="Готов к работе")
        ttk.Label(head, textvariable=self.phase_var, font=("Segoe UI", 13, "bold")).pack(side="left")
        self.elapsed_var = tk.StringVar(value="")
        ttk.Label(head, textvariable=self.elapsed_var, foreground="#666").pack(side="right")
        self.progress = ttk.Progressbar(prog, mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(2, 0))
        self.activity = ttk.Progressbar(prog, mode="indeterminate")
        self.status_var = tk.StringVar(value="")
        self.status_label = ttk.Label(prog, textvariable=self.status_var, foreground="#444",
                                      wraplength=760, justify="left")
        self.status_label.pack(anchor="w", pady=2)

        # --- вкладка «Журнал»
        log_tab = ttk.Frame(tabs)
        tabs.add(log_tab, text="  Журнал  ")
        log_tab.rowconfigure(0, weight=1)
        log_tab.columnconfigure(0, weight=1)
        self.log = tk.Text(log_tab, height=6, state="disabled", wrap="word")
        self.log.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=6)
        lsb = ttk.Scrollbar(log_tab, orient="vertical", command=self.log.yview)
        lsb.grid(row=0, column=1, sticky="ns", pady=6, padx=(0, 6))
        self.log.configure(yscrollcommand=lsb.set)

    # -------------------------------------------------------------- helpers
    def _log(self, msg: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _refresh_files(self) -> None:
        self.file_list.delete(0, "end")
        for f in self.files:
            self.file_list.insert("end", str(f))
        self.count_label.configure(
            text=f"выбрано: {len(self.files)}" if self.files else "ничего не выбрано")

    def _add_files(self) -> None:
        try:
            chosen = filedialog.askopenfilenames(title="Выберите аудио или видео",
                                                 filetypes=AUDIO_FILTER,
                                                 initialdir=self._last_dir())
        except Exception as e:  # noqa: BLE001
            self._log(f"✗ не удалось открыть диалог выбора файлов: {type(e).__name__}: {e}")
            messagebox.showerror(TITLE, f"Не удалось открыть диалог выбора файлов:\n{e}")
            return
        if chosen:
            self.cfg["last_dir"] = str(Path(chosen[0]).parent)
            self._save_settings()
        for c in chosen:
            p = Path(c)
            if p not in self.files:
                self.files.append(p)
        self._refresh_files()

    def _add_folder(self) -> None:
        try:
            d = filedialog.askdirectory(title="Выберите папку с записями",
                                        initialdir=self._last_dir())
        except Exception as e:  # noqa: BLE001
            self._log(f"✗ не удалось открыть диалог выбора папки: {type(e).__name__}: {e}")
            messagebox.showerror(TITLE, f"Не удалось открыть диалог выбора папки:\n{e}")
            return
        if d:
            self.cfg["last_dir"] = str(Path(d))
            self._save_settings()
            found = collect_files([d], recursive=True)
            for p in found:
                if p not in self.files:
                    self.files.append(p)
            self._refresh_files()
            if not found:
                messagebox.showinfo(TITLE, "В папке не найдено аудио или видео файлов.")

    def _clear_files(self) -> None:
        self.files.clear()
        self._refresh_files()

    def _on_drop(self, dropped: list[str]) -> None:
        """Файлы/папки, перетащенные в окно (из Проводника)."""
        found: list[Path] = []
        for raw in dropped:
            try:
                p = Path(raw)
                if p.is_dir():
                    found.extend(collect_files([str(p)], recursive=True))
                elif p.is_file() and p.suffix.lower() in paths.AUDIO_EXTS:
                    found.append(p)
            except Exception:  # noqa: BLE001
                continue
        added = 0
        for p in found:
            if p not in self.files:
                self.files.append(p)
                added += 1
        self._refresh_files()
        if dropped:
            try:
                first = Path(dropped[0])
                self.cfg["last_dir"] = str(first if first.is_dir() else first.parent)
                self._save_settings()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.tabs.select(0)
        except Exception:  # noqa: BLE001
            pass
        if found:
            self._log(f"перетащено: добавлено {added} (всего файлов: {len(self.files)})")
            if added == 0:
                self._log("   все эти файлы уже в списке")
        else:
            self._log("! среди перетащенных нет аудио/видео")
            messagebox.showinfo(TITLE, "Перетащите аудио/видео файл или папку с записями.")

    def _pick_out(self) -> None:
        d = filedialog.askdirectory(title="Папка для результатов")
        if d:
            self.out_var.set(d)

    def _last_dir(self) -> str:
        saved = str(self.cfg.get("last_dir") or "").strip()
        if saved:
            try:
                if Path(saved).is_dir():
                    return saved
            except Exception:  # noqa: BLE001
                pass          # чужая/недоступная папка (PermissionError) — берём запасную
        for candidate in (paths.DEFAULT_IN, paths.ROOT):
            try:
                if candidate.is_dir():
                    return str(candidate)
            except Exception:  # noqa: BLE001
                continue
        return ""

    def _paste_entry(self, entry) -> None:
        """Вставляет текст из буфера обмена в поле (кнопка «Вставить»/меню)."""
        try:
            data = self.clipboard_get()
        except Exception:  # noqa: BLE001
            return
        if not data:
            return
        try:
            entry.focus_set()
            if entry is getattr(self, "cloud_key_entry", None):
                # ключ вставляется целиком, а не дописывается к уже сохранённому
                entry.delete(0, "end")
            elif entry.selection_present():
                entry.delete("sel.first", "sel.last")
            entry.insert("insert", data)
        except Exception:  # noqa: BLE001
            pass
        try:
            if entry is getattr(self, "cloud_key_entry", None):
                self._commit_cloud_key()
        except Exception:  # noqa: BLE001
            pass

    def _commit_cloud_key(self) -> None:
        """Шифрует ключ (DPAPI) и оставляет в поле звёздочки как признак сохранения."""
        key = self.cloud_key_var.get().strip()
        if not key:
            # поле очистили — если ключ уже сохранён, показываем его снова звёздочками
            try:
                saved = secure_key.load()
            except Exception:  # noqa: BLE001
                saved = ""
            if saved:
                self.cloud_key_var.set(saved)
            self.cloud_key_state.set("ключ сохранён (зашифрован)" if saved else "ключ не задан")
            return
        try:
            previous = secure_key.load()
        except Exception:  # noqa: BLE001
            previous = ""
        try:
            if key != previous:
                secure_key.save(key)
                self._log("ключ API DeepSeek сохранён (зашифрован локально)")
            self.cloud_key_state.set("ключ сохранён (зашифрован)")
        except Exception as e:  # noqa: BLE001
            self._log(f"✗ не удалось сохранить ключ: {type(e).__name__}: {e}")

    def _attach_entry_menu(self, entry) -> None:
        """Правая кнопка мыши в поле: Вставить / Копировать / Вырезать / Очистить."""
        menu = tk.Menu(self, tearoff=False)
        menu.add_command(label="Вставить", command=lambda e=entry: self._paste_entry(e))
        menu.add_command(label="Копировать", command=lambda e=entry: e.event_generate("<<Copy>>"))
        menu.add_command(label="Вырезать", command=lambda e=entry: e.event_generate("<<Cut>>"))
        menu.add_command(label="Выделить всё",
                         command=lambda e=entry: (e.focus_set(), e.selection_range(0, "end")))
        menu.add_separator()
        menu.add_command(label="Очистить", command=lambda e=entry: e.delete(0, "end"))

        def popup(event, e=entry, m=menu):
            try:
                e.focus_set()
            except Exception:  # noqa: BLE001
                pass
            try:
                m.tk_popup(event.x_root, event.y_root)
            finally:
                m.grab_release()

        entry.bind("<Button-3>", popup)

        def ctrl_key(event, e=entry):
            # раскладка может быть русской: Ctrl+«в» приходит как Cyrillic_em,
            # поэтому ориентируемся ещё и на виртуальный код клавиши V (86)
            keysym = str(event.keysym).lower()
            if event.keycode == 86 or keysym in ("v", "cyrillic_em", "insert"):
                self._paste_entry(e)
                return "break"
            return None

        entry.bind("<Control-KeyPress>", ctrl_key)

    def _save_settings(self, cfg: dict | None = None) -> None:
        """Сохраняет настройки и последнюю открытую папку."""
        keys = ("engine", "gigaam_model", "model", "language", "formats", "timestamps", "diarize",
                "speakers", "max_speakers", "speaker_names", "output_dir", "summary", "last_dir",
                "cloud_api_key", "cloud_base_url", "check_model_updates")
        src = cfg or self.cfg
        try:
            paths.save_config({**self.cfg, **{k: src[k] for k in keys if k in src}})
        except Exception:
            pass

    def _open_out(self) -> None:
        p = Path(self.out_var.get())
        p.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(p))  # type: ignore[attr-defined]
        except Exception:
            subprocess.Popen(["explorer", str(p)])

    # ------------------------------------------------------------- behaviour
    def _collect_cfg(self) -> dict:
        cfg = dict(self.cfg)
        chosen = self.engine_var.get()
        cfg.update({
            "engine": ("gigaam" if chosen.startswith("gigaam")
                       else "nemo" if chosen.startswith("nemo")
                       else "cloud" if chosen.startswith("облако") else "whisper"),
            "gigaam_model": (self._giga_variant_by_label.get(self.giga_var.get())
                             or paths.default_gigaam_variant() or ""),
            "model": self.model_var.get(),
            "language": self.lang_var.get(),
            "formats": [f for f, v in self.fmt_vars.items() if v.get()] or ["txt"],
            "timestamps": bool(self.ts_var.get()),
            "diarize": bool(self.diar_var.get()),
            "speakers": int(self.speakers_var.get() or 0),
            "max_speakers": int(self.maxspk_var.get() or 12),
            "speaker_names": self.names_var.get().strip(),
            "output_dir": self.out_var.get(),
            "summary": bool(self.summary_var.get()),
            # ключ хранится зашифрованным отдельно, в config.json его нет
            "cloud_api_key": "",
            "cloud_base_url": self.cloud_url_var.get().strip(),
            "check_model_updates": bool(self.upd_var.get()),
        })
        return cfg

    def _start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        if not self.files:
            messagebox.showwarning(TITLE, "Сначала добавьте файлы или папку.")
            return
        cfg = self._collect_cfg()
        if cfg["engine"] == "whisper":
            try:
                resolve_model(cfg["model"])
            except Exception as e:  # noqa: BLE001
                messagebox.showerror(TITLE, str(e))
                return
        elif cfg["engine"] == "nemo":
            if not paths.gigaam_ready("nemo-ru-ctc"):
                messagebox.showerror(TITLE, "Модель NeMo не установлена (models\\nemo_ru).\n"
                                            "Проверьте: transcribe.bat --check")
                return
        elif cfg["engine"] == "cloud":
            self._commit_cloud_key()
            if not (secure_key.has() or os.environ.get("DEEPSEEK_API_KEY")):
                messagebox.showerror(TITLE, "Для облачного распознавания укажите ключ API DeepSeek "
                                            "(вкладка «Настройки», поле «Ключ API DeepSeek»).")
                return
        elif not paths.gigaam_ready(cfg.get("gigaam_model")):
            messagebox.showerror(TITLE, "Модель GigaAM не установлена или не хватает библиотеки.\n"
                                        "Проверьте: transcribe.bat --check")
            return
        self._save_settings(cfg)
        self.cfg = cfg
        self.cancel_event.clear()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.progress.configure(value=0)
        self.tabs.select(2)          # показываем журнал, чтобы был виден ход работы
        self.start_time = time.time()
        self.phase_var.set("Подготовка…")
        self.status_var.set("")
        self.elapsed_var.set("0:00")
        self._activity(True)
        self.worker = threading.Thread(target=self._run, args=(cfg,), daemon=True)
        self.worker.start()

    def _activity(self, running: bool) -> None:
        """«Живой» индикатор для этапов, где нет точного процента."""
        if running:
            if not self.activity.winfo_ismapped():
                self.activity.pack(fill="x", pady=(2, 0), before=self.status_label)
            try:
                self.activity.start(15)
            except Exception:
                pass
        else:
            try:
                self.activity.stop()
            except Exception:
                pass
            if self.activity.winfo_ismapped():
                self.activity.pack_forget()

    def _tick(self) -> None:
        if self.worker is not None and self.worker.is_alive() and self.start_time:
            spent = int(time.time() - self.start_time)
            self.elapsed_var.set(f"прошло {spent // 60}:{spent % 60:02d}")
        self.after(1000, self._tick)

    def _stop(self) -> None:
        self.cancel_event.set()
        self.status_var.set("Останавливаю…")

    def _run(self, cfg: dict) -> None:
        q = self.queue
        files = list(self.files)
        out_dir = Path(cfg["output_dir"])

        def status(msg: str) -> None:
            q.put(("status", msg))

        try:
            pipe = Pipeline(cfg, on_status=status)
            pipe.preflight()
        except Exception as e:  # noqa: BLE001
            q.put(("error", f"Ошибка инициализации: {type(e).__name__}: {e}"))
            return

        total = len(files)
        ok = failed = 0
        for i, f in enumerate(files):
            if self.cancel_event.is_set():
                break
            q.put(("log", f"\n[{i + 1}/{total}] {f.name}"))

            def progress(frac: float, note: str, i=i) -> None:
                q.put(("progress", (i + frac) / total * 100, note, i + 1, total))

            def stage(number: int, count: int, title: str) -> None:
                q.put(("stage", number, count, title))

            try:
                res = pipe.process(f, out_dir, cfg["formats"],
                                   on_progress=progress, cancel_event=self.cancel_event,
                                   on_stage=stage)
                if res["outputs"]:
                    ok += 1
                    spk = f", спикеров: {res['speakers']}" if res.get("speakers") else ""
                    q.put(("log", f"   готово за {res['elapsed']:.1f} с, фрагментов: "
                                  f"{res['segments']}{spk}"))
                    for out in res["outputs"]:
                        q.put(("log", f"   → {Path(out).name}"))
                else:
                    q.put(("log", "   ! речь не найдена"))
                    ok += 1
            except Cancelled:
                q.put(("log", "   остановлено"))
                break
            except Exception as e:  # noqa: BLE001
                failed += 1
                q.put(("log", f"   ✗ {type(e).__name__}: {e}"))
        q.put(("done", ok, failed))

    # ---------------------------------------------------------------- queue
    def _poll(self) -> None:
        drop = getattr(self, "_drop", None)
        if drop is not None and drop.pending:
            batches = drop.pending[:]
            drop.pending.clear()
            for paths in batches:
                try:
                    self._on_drop(paths)
                except Exception as e:  # noqa: BLE001
                    self._log(f"✗ ошибка обработки перетащенных файлов: {type(e).__name__}: {e}")
        try:
            while True:
                msg = self.queue.get_nowait()
                kind = msg[0]
                if kind == "status":
                    text = msg[1]
                    self.status_var.set(text)
                    # «сердцебиение» диаризации/резюме дублируем в журнал, чтобы процесс
                    # не выглядел зависшим, даже если смотреть только в журнал
                    if "прошло" in text:
                        self._log("   " + text)
                elif kind == "log":
                    self._log(msg[1])
                elif kind == "models_changed":
                    self._refresh_model_lists()
                    if getattr(self, "_models_list", None) is not None:
                        self._fill_models_list()
                elif kind == "models_progress":
                    pct, text = msg[1], msg[2]
                    bar = getattr(self, "_models_bar", None)
                    if bar is not None and bar.winfo_exists():
                        if pct is not None:
                            bar.configure(value=float(pct))
                        if text:
                            self._models_progress_var.set(text)
                    if text:
                        self.status_var.set(text)
                elif kind == "models_done":
                    bar = getattr(self, "_models_bar", None)
                    if bar is not None and bar.winfo_exists():
                        bar.configure(value=100)
                        self._models_progress_var.set("Готово")
                elif kind == "stage":
                    number, count, title = msg[1], msg[2], msg[3]
                    self.phase_var.set(f"Этап {number} из {count}: {title}")
                    self._log(f"▶ этап {number}/{count}: {title}")
                    # у этих этапов нет точного процента — включаем «живой» индикатор
                    self._activity(title in ("определение спикеров", "резюме встречи"))
                elif kind == "progress":
                    pct, note, idx, total = msg[1:]
                    self.progress.configure(value=pct)
                elif kind == "error":
                    self._log("✗ " + msg[1])
                    self._activity(False)
                    self.phase_var.set("Ошибка")
                    self.status_var.set("")
                    messagebox.showerror(TITLE, msg[1])
                    self._reset_buttons()
                elif kind == "done":
                    ok, failed = msg[1], msg[2]
                    self.progress.configure(value=100 if failed == 0 and ok else self.progress["value"])
                    self._activity(False)
                    self.phase_var.set(f"Готово: успешно {ok}, ошибок {failed}")
                    self.status_var.set("")
                    self._log(f"\nИтого: успешно {ok}, ошибок {failed}")
                    self._reset_buttons()
        except queue.Empty:
            pass
        self.after(120, self._poll)

    def _reset_buttons(self) -> None:
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.start_time = None


def main() -> int:
    # DPI-осознанность НЕ объявляем: окно масштабирует сама Windows, как обычные
    # программы. С SetProcessDpiAwareness(1) при 225 % Tk видел экран 2880x1920
    # и рисовал окно в физических пикселях — оно казалось мельче остальных.
    paths.ensure_dirs()
    app = App()
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
